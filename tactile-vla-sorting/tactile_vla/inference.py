"""Receding-horizon execution: H=16 chunk, replan every 8 steps, temporal ensembling.

Overlapping chunks give several predictions for the same future step. They are combined with
exponential weights w_i = exp(-k * i), i = 0 for the oldest prediction (ACT-style ensembling).
"""
import torch


class TemporalEnsembler:
    def __init__(self, horizon: int, k: float = 0.01):
        self.H, self.k = horizon, k
        self.buf = {}

    def reset(self):
        self.buf.clear()

    def add_chunk(self, t: int, chunk: torch.Tensor):
        """chunk: (H, A) predicted at control step t, covering steps t .. t+H-1."""
        for i in range(self.H):
            self.buf.setdefault(t + i, []).append(chunk[i])

    def get(self, t: int) -> torch.Tensor:
        preds = torch.stack(self.buf.pop(t))                      # (n_preds, A), oldest first
        w = torch.exp(-self.k * torch.arange(len(preds), dtype=preds.dtype, device=preds.device))
        w = w / w.sum()
        return (w[:, None] * preds).sum(dim=0)


class ChunkController:
    """Wraps a policy exposing `.act(batch) -> (1, H, A)` and `.cfg.horizon`."""

    def __init__(self, policy, execute_every: int = 8, k: float = 0.01):
        self.policy, self.execute_every = policy, execute_every
        self.ens = TemporalEnsembler(policy.cfg.horizon, k)
        self.t = 0

    def reset(self):
        self.t = 0
        self.ens.reset()

    def step(self, obs: dict) -> torch.Tensor:
        """obs: batch dict with batch size 1. Returns the action (A,) for this control step."""
        if self.t % self.execute_every == 0:
            self.ens.add_chunk(self.t, self.policy.act(obs)[0])
        a = self.ens.get(self.t)
        self.t += 1
        return a
