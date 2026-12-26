"""Frozen per-record canonicalizer and multi-window EEG encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from .bwc import interpolate, normalize


class FusedEncoder(nn.Module):
    def __init__(self, *, deployment=False):
        super().__init__()
        self.spatial = nn.Conv1d(17, 32, 1)
        self.temporal = nn.ModuleList(
            nn.Sequential(nn.Conv1d(32, 32, k, padding=k//2, groups=32),
                          nn.Conv1d(32, 32, 1), nn.GELU()) for k in (7, 15, 31))
        self.center_offset = nn.Parameter(torch.zeros(3))
        self.width_offset = nn.Parameter(torch.zeros(3))
        self.phase_affine = nn.Parameter(torch.ones(3, 96))
        self.phase_bias = nn.Parameter(torch.zeros(3, 96))
        self.phase_project = nn.Linear(576, 256)
        self.gate = nn.Sequential(nn.Linear(256, 32), nn.GELU(), nn.Linear(32, 1))
        self.project = nn.Linear(768, 1024)
        self.residual = nn.Sequential(nn.GELU(), nn.Dropout(.1), nn.Linear(1024, 1024))
        for layer in (self.project, self.residual[-1]):
            nn.init.normal_(layer.weight, std=.002)
            nn.init.zeros_(layer.bias)
        if not deployment:
            self.auxiliary_heads = nn.ModuleList(nn.Linear(256, 1024) for _ in range(3))
        self.timing = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 2))
        nn.init.zeros_(self.timing[-1].weight)
        nn.init.zeros_(self.timing[-1].bias)

    def timing_parameters(self, x):
        energy = normalize(x).square().mean(1, keepdim=True).clamp_min(1e-8).sqrt()
        env = F.adaptive_avg_pool1d(energy, 16).squeeze(1)
        a, b = self.timing(env / env.mean(-1, keepdim=True).clamp_min(1e-6)).tanh().chunk(2, -1)
        return (.15 * a).exp(), 12 * b

    def canonicalize(self, x):
        rate, shift = self.timing_parameters(x)
        grid = (torch.arange(175, device=x.device) - 87) * rate + 87 + shift
        return normalize(interpolate(x, grid))

    def windows(self):
        t = torch.arange(175, device=self.center_offset.device) / 250
        center = t.new_tensor([.1, .275, .525]) + .025 * self.center_offset.tanh()
        width = t.new_tensor([.085, .105, .15]) * (1 + .2 * self.width_offset.tanh())
        offsets = torch.linspace(-1.25, 1.25, 6, device=t.device)
        distance = t - center[:, None, None] - width[:, None, None] * offsets[:, None]
        bins = (-.5 * (distance / (.4 * width[:, None, None])).square()).exp()
        windows = (-.5 * ((t - center[:, None]) / width[:, None]).square()).exp()
        return windows / windows.sum(-1, keepdim=True), bins / bins.sum(-1, keepdim=True)

    def stem(self, canonical_eeg):
        z = self.spatial(canonical_eeg)
        return torch.cat([layer(z) for layer in self.temporal], dim=1)

    def parts(self, h, phase):
        mean, var = phase
        h = (h[:, None] - mean[..., None]) / var[..., None].sqrt()
        h = h * self.phase_affine[..., None] + self.phase_bias[..., None]
        pooled = torch.einsum("npct,pbt->npcb", h, self.windows()[1])
        return F.gelu(self.phase_project(pooled.flatten(2)))

    def fuse(self, parts):
        weights = .5 + 1.5 * self.gate(parts).squeeze(-1).softmax(-1)
        latent = self.project((parts * weights[..., None]).flatten(1))
        return latent + self.residual(latent)

    def heads(self, parts):
        return [head(parts[:, i]) for i, head in enumerate(self.auxiliary_heads)]

    def forward(self, canonical_eeg, phase, *, fused_only=False):
        """No second A0 or waveform normalization after correction."""
        parts = self.parts(self.stem(canonical_eeg), phase)
        fused = self.fuse(parts)
        if fused_only:
            return F.normalize(fused, dim=-1)
        if not hasattr(self, "auxiliary_heads"):
            raise ValueError("A deployment encoder only supports fused_only=True")
        return F.normalize(torch.stack([fused, *self.heads(parts)], dim=1), dim=-1)
