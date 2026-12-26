"""Source-only objectives. Both stages consume externally prepared visual features."""
import numpy as np
import torch
from torch.nn import functional as F

from .bwc import BWC, descriptors, normalize
from .encoder import FusedEncoder
from .retrieval import Prototypes


def moments(h, windows):
    def aggregate(value):
        return torch.einsum("nct,pt->pc", value, windows.double()) / len(h)
    m = aggregate(h.double())
    return m.float(), (aggregate(h.double().square()) - m.square()).clamp_min(1e-6).float()


def augment(x, rng):
    n = len(x)
    shift = torch.randint(-4, 5, (n, 1), generator=rng).to(x.device)
    rate = (.9 + .2 * torch.rand(n, 1, generator=rng)).to(x.device)
    t = (torch.arange(175, device=x.device) - 87) * rate + 87 + shift
    t = 174 - (t.remainder(348) - 174).abs()
    idx = t.long()[:, None].expand_as(x)
    lo, hi = x.gather(-1, idx), x.gather(-1, (idx+1).clamp_max(174))
    warped = lo + (t - t.floor())[:, None] * (hi - lo)
    gain = (.15 * torch.randn(n, 17, 1, generator=rng)).clamp(-.4, .4).exp().to(x.device)
    alpha = (.25 * torch.rand(n, 1, 1, generator=rng)).to(x.device)
    smooth = F.avg_pool1d(F.pad(warped, (2, 2), mode="reflect"), 5, stride=1)
    return gain * ((1-alpha) * warped + alpha * smooth), rate, shift


@torch.no_grad()
def recolor(x, paired):
    def root(data, exponent):
        a = normalize(data).double().transpose(0, 1).flatten(1)
        cov = a @ a.T / a.shape[1]
        d, u = torch.linalg.eigh(.9 * cov + .1 * torch.eye(17, device=x.device))
        return (u * d.clamp_min(1e-4).pow(exponent)) @ u.T
    transfer = (root(paired, .5) @ root(x, -.5)).float()
    return .5 * (x + torch.einsum("ij,njt->nit", transfer, x))


def mix_style(h, paired, weights, rng):
    def stats(values):
        m = torch.einsum("nct,pt->npc", values, weights)
        sq = torch.einsum("nct,pt->npc", values.square(), weights)
        return m, (sq - m.square()).clamp_min(1e-5).sqrt()
    m, std = stats(h)
    pm, pstd = stats(paired)
    a = (.2 + .6 * torch.rand(len(h), 3, 1, generator=rng)).to(h.device)
    standardized = (h[:, None] - m[..., None]) / std[..., None]
    colored = standardized * ((1-a)*std + a*pstd)[..., None] + ((1-a)*m + a*pm)[..., None]
    return torch.einsum("npct,pt->nct", colored, weights / weights.sum(0).clamp_min(1e-12))


def encoder_loss(model, x, paired, bank, ids, rng):
    """Paired records are different source people viewing the same images."""
    def supervised(raw):
        labels = bank[ids]
        diff = (raw.mean(0) - labels.mean(0)).square().sum()
        std = lambda v: v.var(0, unbiased=False).clamp_min(1e-6).sqrt()
        diff = diff + (std(raw) - std(labels)).square().sum()
        return F.cross_entropy(F.normalize(raw) @ bank.T / .07, ids) + .01 * diff

    windows = model.windows()[0]
    stem = lambda v: model.stem(model.canonicalize(v))
    parts = lambda h: model.parts(h, moments(h, windows))
    raw = model.fuse(parts(stem(x)))
    aug, rate, shift = augment(x, rng)
    with torch.no_grad():
        donor = stem(paired)
        teacher = F.normalize(torch.stack(model.heads(parts(donor)), 1), dim=-1)
    mixed = mix_style(stem(recolor(aug, paired)), donor, windows, rng)
    hidden = parts(mixed)
    heads = model.heads(hidden)
    retrieval = .5 * (supervised(raw) + supervised(model.fuse(hidden)))
    auxiliary = torch.stack([supervised(h) for h in heads]).mean()
    consistency = (1 - (F.normalize(torch.stack(heads, 1), dim=-1) * teacher).sum(-1)).mean()
    r0, s0 = model.timing_parameters(x)
    r1, s1 = model.timing_parameters(aug)
    equiv = ((rate.log() + r1.log() - r0.detach().log()) / .15).square().mean()
    equiv = equiv + ((rate * s1 + shift - s0.detach()) / 12).square().mean()
    identity = (r0.log() / .15).square().mean() + (s0 / 12).square().mean()
    return retrieval + .2*auxiliary + .05*consistency + .05*equiv + .01*identity


def episode(order, start, size=200):
    if len(order) < 2 * size or not 0 <= start < len(order):
        raise ValueError("Need disjoint query and context sets")
    q = order[start:start+size]
    return q, order[(start + len(q) + torch.arange(size)) % len(order)]


def correction_loss(encoder, phase, bwc, clean, context, teacher, bank, ids, delta):
    x = bwc.operator.simulate(clean, delta)
    ctx = bwc.operator.simulate(context, delta)
    corrected, code = bwc(x, ctx)
    identity, _ = bwc(clean, context)
    views = encoder(corrected, phase)
    ce = [F.cross_entropy(views[:, i] @ bank[i].T / .07, ids) for i in range(4)]
    retention = (1 - (views * teacher).sum(-1)).mean()
    return (ce[0] + .1 * torch.stack(ce[1:]).mean() + .5 * retention
            + .2 * F.mse_loss(corrected, clean) + .02 * F.mse_loss(identity, clean)
            + .001 * code.square().sum() / 41)


def update(model, optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


def fit_encoder(people, visual, device, *, seed=2025):
    torch.manual_seed(seed)
    encoder = FusedEncoder().to(device)
    bank = torch.as_tensor(visual, device=device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4, betas=(.9, .995), weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 40)
    order, pairs, aug = [torch.Generator().manual_seed(seed+k) for k in (911, 2711, 1811)]
    for epoch in range(40):
        for i in torch.randperm(len(people), generator=order).tolist():
            others = [p for j, p in enumerate(people) if j != i]
            for ids in torch.randperm(len(bank), generator=order).split(512):
                paired = others[int(torch.randint(len(others), (), generator=pairs))]
                loss = encoder_loss(encoder, people[i](ids, device), paired(ids, device),
                                    bank, ids.to(device), aug)
                update(encoder, optimizer, loss)
        schedule.step()
        print(f"encoder epoch {epoch+1}/40", flush=True)
    return encoder.eval().requires_grad_(False)


@torch.no_grad()
def source_phase(encoder, people, n, device):
    def pool(rows):
        m = sum(k*a.double() for k, a, _ in rows) / sum(k for k, _, _ in rows)
        s = sum(k*(b.double()+a.double().square()) for k, a, b in rows) / sum(k for k, _, _ in rows)
        return m.float(), (s - m.square()).clamp_min(1e-6).float()

    cohort = []
    for person in people:
        rows = []
        for ids in torch.arange(n).split(512):
            h = encoder.stem(encoder.canonicalize(person(ids, device)))
            rows.append((len(ids), *moments(h, encoder.windows()[0])))
        cohort.append((n, *pool(rows)))
    return pool(cohort)


@torch.no_grad()
def source_statistics(encoder, phase, people, visual, device):
    n = len(visual)
    total = np.zeros(271)
    squares = np.zeros(271)
    views = np.zeros((n, 4, 1024))
    for person in people:
        for ids in torch.arange(n).split(512):
            x = encoder.canonicalize(person(ids, device))
            d = descriptors(x).double().cpu().numpy()
            total += d.sum(0)
            squares += (d*d).sum(0)
            views[ids.numpy()] += encoder(x, phase).cpu().numpy()
    count = len(people) * n
    mean = total / count
    scale = np.sqrt(np.maximum(squares/count - mean**2, 0)).clip(min=.05)
    return Prototypes.fit(visual, views / len(people)), mean, scale


def fit_bwc(encoder, phase, people, visual, device, *, seed=3201):
    encoder.eval().requires_grad_(False)
    proto, mean, scale = source_statistics(encoder, phase, people, visual, device)
    bank = torch.as_tensor(proto.project(visual), device=device, dtype=torch.float32)
    bank = F.normalize(bank.transpose(0, 1), dim=-1).contiguous()
    torch.manual_seed(seed)
    # Match the original initializer stream: the frozen encoder was rebuilt
    # immediately before constructing the independently trained nine-output head.
    FusedEncoder()
    bwc = BWC().to(device)
    bwc.mean.copy_(torch.from_numpy(mean))
    bwc.scale.copy_(torch.from_numpy(scale))
    optimizer = torch.optim.AdamW(bwc.parameters(), lr=1e-4, weight_decay=.01)
    generator = torch.Generator(device=device).manual_seed(seed + 77)
    for epoch in range(6):
        rng = np.random.default_rng(seed + epoch)
        for i in rng.permutation(len(people)):
            order = torch.from_numpy(rng.permutation(len(visual)).astype(np.int64))
            for start in range(0, len(order), 200):
                q, ctx = episode(order, start)
                with torch.no_grad():
                    x = encoder.canonicalize(people[i](q, device))
                    context = encoder.canonicalize(people[i](ctx, device))
                    teacher = encoder(x, phase)
                    delta = (2 * torch.rand(41, generator=generator, device=device) - 1) * .7
                    if torch.rand((), generator=generator, device=device) < .1:
                        delta.zero_()
                loss = correction_loss(encoder, phase, bwc, x, context, teacher,
                                       bank, q.to(device), delta)
                update(bwc, optimizer, loss)
        print(f"BWC epoch {epoch+1}/6", flush=True)
    return bwc.eval().requires_grad_(False), proto
