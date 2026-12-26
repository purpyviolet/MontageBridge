"""Nine-output batch-wise correction and source-only distortion simulator."""
import torch
from torch import nn
from torch.nn import functional as F


AXES = "P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split()
FILTERS = ((.25, .5, .25), (.1, .2, .4, .2, .1), (0., 0., .15, .25, .6))


def normalize(x):
    if x.ndim != 3 or x.shape[1:] != (17, 175) or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Expected nonempty finite [N,17,175] EEG")
    x = x - x.mean(-1, keepdim=True)
    return x / x.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)


def filter_residual(x, kernel):
    r = len(kernel) // 2
    padded = torch.cat([x[..., 1:r+1].flip(-1), x, x[..., -r-1:-1].flip(-1)], -1)
    weights = x.new_tensor(kernel).view(1, 1, -1).expand(17, 1, -1)
    return F.conv1d(padded, weights, groups=17) - x


def descriptors(x):
    x = normalize(x)
    cov = x @ x.transpose(1, 2) / 175
    power = cov.diagonal(dim1=1, dim2=2).clamp_min(1e-6)
    corr = cov / (power[:, :, None] * power[:, None, :]).sqrt()
    i, j = torch.triu_indices(17, 17, 1, device=x.device)

    def relative_energy(segments):
        energies = torch.stack([v.square().mean(-1) for v in segments], dim=1)
        return (energies / power[:, None]).clamp_min(1e-6).log().flatten(1)

    phases = relative_energy(x.split((50, 50, 75), -1))
    envelope = F.adaptive_avg_pool1d(x.square().mean(1, keepdim=True), 16)
    bands = relative_energy(filter_residual(x, h) for h in FILTERS)
    return torch.cat([power.log(), corr[:, i, j], phases, envelope.flatten(1), bands], 1)


def coordinates(z, radius=10.):
    t = torch.arange(175, dtype=z.dtype, device=z.device)
    bending = sum(torch.sin(t * (torch.pi / 174) * k) / k * z[k+1] for k in (1, 2, 3))
    # The bound applies to the global displacement, not the whole time map.
    return (t - 87) * (.08 * z[1]).exp() + 87 + 6 * (z[0] * (radius / 6)) + 2 * bending


def interpolate(x, grid):
    """Reflected boundaries; a shared grid or one grid per record."""
    folded = 174 - (grid.remainder(348) - 174).abs()
    left = folded.floor().long()
    right = (left + 1).clamp_max(174)
    frac = folded - left
    if grid.ndim == 1:
        return x[..., left] * (1 - frac) + x[..., right] * frac
    lo = x.gather(-1, left[:, None].expand_as(x))
    hi = x.gather(-1, right[:, None].expand_as(x))
    return lo * (1 - frac[:, None]) + hi * frac[:, None]


def mixing(x, coeff, basis):
    u, v = basis
    return .12 * torch.einsum("cr,r,dr,ndt->nct", u, coeff, v, x)


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3201)
        blocks = []
        for _ in range(4):
            q = torch.linalg.qr(torch.randn(17, 8, generator=g)).Q
            blocks.append(torch.stack(q.chunk(2, dim=1)))
        self.register_buffer("bases", torch.stack(blocks))

    def forward(self, x, z):
        if z.shape != (9,):
            raise ValueError("Expected one 5T+4S code")
        warped = interpolate(x, coordinates(z))
        return warped + mixing(warped, z[5:], self.bases[0])

    @torch.no_grad()
    def simulate(self, x, delta):
        """Training only: shared distortion from a wider family than the inverse."""
        if delta.shape != (41,):
            raise ValueError("Expected one shared 41-parameter source distortion")
        w = interpolate(x, coordinates(delta, radius=10 / .7))
        y = w * (.2 * delta[5:22, None]).exp() + mixing(w, delta[22:26], self.bases[0])
        for i, kernel in enumerate(FILTERS):
            residual = filter_residual(w, kernel)
            y = y + .12 * delta[38+i] * residual
            y = y + mixing(residual, delta[26+4*i:30+4*i], self.bases[1+i])
        return y


class BWC(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(271))
        self.register_buffer("scale", torch.ones(271))
        self.operator = Response()
        self.estimator = nn.Sequential(
            nn.Linear(271, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 9))
        nn.init.zeros_(self.estimator[-1].weight)
        nn.init.zeros_(self.estimator[-1].bias)

    def forward(self, x, context=None):
        d = descriptors(x if context is None else context).mean(0)
        z = self.estimator(((d - self.mean) / self.scale).clamp(-4, 4)).tanh()
        return self.operator(x, z), z
