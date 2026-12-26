"""Statistical STAGE: an independent, inference-only numerical implementation."""
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch
from torch.nn import functional as F


def _restart(log_kernel):
    """Dual restart with the last potential fixed to zero to remove gauge freedom."""
    n = len(log_kernel)
    mass = np.full(n, 1. / n)

    def evaluate(v, refine=False):
        potential = np.append(v, 0.)
        logits = log_kernel + potential
        normalizer = logsumexp(logits, axis=1)
        conditional = np.exp(logits - normalizer[:, None])
        value = (mass @ normalizer - mass @ potential) * n
        if refine:
            columns = mass @ conditional
        else:
            columns = (mass[:, None] * conditional).sum(axis=0)
        return value, (columns - mass) * n, conditional

    for refine in (False, True):
        def objective(v):
            value, gradient, _ = evaluate(v, refine)
            return value, gradient[:-1]

        fit = minimize(objective, np.zeros(n-1), method="L-BFGS-B", jac=True,
                       options={"maxiter": 5000, "maxls": 50, "gtol": 1e-10, "ftol": 1e-15})
        v = fit.x
        if refine:
            for _ in range(80):
                _, grad, prob = evaluate(v, True)
                if abs(grad).max() / n <= 1e-11:
                    break
                hessian = n * (np.diag(mass @ prob) - prob.T @ (mass[:, None] * prob))
                step = np.linalg.lstsq(hessian[:-1, :-1], -grad[:-1], rcond=1e-14)[0]
                step *= min(1., 50 / max(abs(step).max(), 1e-300))
                for j in range(40):
                    trial = v + step * .5**j
                    if np.linalg.norm(evaluate(trial, True)[1]) < np.linalg.norm(grad):
                        v = trial
                        break
                else:
                    break
        potential = np.append(v, 0.)
        u = np.log(mass) - logsumexp(log_kernel + potential, axis=1)
        p = np.exp(log_kernel + u[:, None] + potential)
        if max(abs(p.sum(i) - mass).max() for i in (0, 1)) <= 1e-8:
            return p
    raise FloatingPointError("Transport restart failed the marginal check")


def _transport(cost):
    n = len(cost)
    log_kernel = -cost / .035
    log_mass = np.log(1. / n)
    u = np.zeros(n)
    for step in range(20000):
        v = log_mass - logsumexp(log_kernel + u[:, None], axis=0)
        u = log_mass - logsumexp(log_kernel + v, axis=1)
        if step % 10 == 0:
            plan = np.exp(log_kernel + u[:, None] + v)
            if np.linalg.norm(plan.sum(0) - 1/n) < 1e-8:
                break
    else:
        plan = _restart(log_kernel)
    residual = max(np.max(abs(plan.sum(axis) - 1/n)) for axis in (0, 1))
    if not np.isfinite(plan).all() or residual > 2e-7:
        raise FloatingPointError(f"Unbalanced transport: residual {residual}")
    return plan


def _radial(x):
    x = torch.from_numpy(x)
    radius = x.norm(dim=1, keepdim=True)
    if (radius < 1e-12).any():
        raise ValueError("Zero feature vector")
    relative = (radius / radius.median()).log().clamp(-1, 1)
    return x / radius * (.5 * (.25 * relative).exp())


def _align(x, y, plan):
    n, d = x.shape
    prob = plan / plan.sum(1, keepdims=True)
    entropy = -(prob * np.log(prob.clip(min=1e-15))).sum(1) / math.log(n)
    weights = .25 + .75 * np.maximum(1 - entropy, 0.)
    coupling = plan * (weights / weights.mean())[:, None]
    mass = coupling.sum()
    mx = (coupling.sum(1)[:, None] * x).sum(0) / mass
    my = (coupling.sum(0)[:, None] * y).sum(0) / mass
    a, b = x - mx, y - my
    cov = a.T @ coupling @ b
    reg = .1 * np.linalg.norm(cov, 2)
    left, _, right = np.linalg.svd(cov + reg * np.eye(d))
    return a @ (left @ right) + my


@torch.no_grad()
def stage(query, gallery):
    """Return log transport masses, not a hard assignment. No persistent state."""
    def matrix(value):
        z = torch.as_tensor(value, dtype=torch.float32, device="cpu")
        if z.ndim != 2 or min(z.shape) < 2 or not torch.isfinite(z).all() or (z.norm(dim=1) < 1e-12).any():
            raise ValueError("Expected a finite matrix with nonzero rows")
        return F.normalize(z, dim=1).double().numpy()

    q, g = matrix(query), matrix(gallery)
    if q.shape != g.shape:
        raise ValueError("Query and gallery must have equal shapes")
    ratio = (g.std(0) + 1e-6) / (q.std(0) + 1e-6)
    x = q * ratio + (g.mean(0) - q.mean(0) * ratio)
    y = _radial(g)
    scale = torch.cdist(y, y).square().median().clamp_min(1e-8)

    def plan_for(features):
        cost = torch.cdist(features, y).square() / scale
        return _transport(cost.numpy())

    aligned = x
    for _ in range(3):
        aligned = _align(x, g, plan_for(_radial(aligned)))
    # Retain the reference projection arithmetic at the zero-update identity.
    z = _radial(aligned)
    basis = torch.linalg.svd(torch.cat([z, y]), full_matrices=False).Vh[:16].T.contiguous()
    projected = z @ basis
    z = z - projected @ basis.T + projected @ basis.T
    return np.log(plan_for(z).clip(min=1e-300))
