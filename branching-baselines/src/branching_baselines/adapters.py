"""Thin inference adapters; upstream model definitions remain untouched."""
import numpy as np
import torch

from .observation import BranchingObservation


class TreeGateAdapter:
    def __init__(self, policy, device="cpu"):
        self.policy = policy.to(device).eval()
        self.device = torch.device(device)

    @torch.no_grad()
    def scores(self, observation):
        o = observation.validate()
        c = torch.as_tensor(np.asarray(o.candidates), dtype=torch.float32, device=self.device)
        n = torch.as_tensor(np.asarray(o.node), dtype=torch.float32, device=self.device)
        m = torch.as_tensor(np.asarray(o.mip), dtype=torch.float32, device=self.device)
        # Original TreeGatePolicy expects the concatenated node+MIP state.
        score = self.policy(c, n, m)
        score = score.reshape(-1)
        if score.numel() != c.shape[0] or not torch.isfinite(score).all():
            raise ValueError("TreeGate returned an invalid candidate score vector")
        return score


class TBranTAdapter:
    def __init__(self, policy, device="cpu", graph=False):
        self.policy = policy.to(device).eval()
        self.device = torch.device(device)
        self.graph = bool(graph)

    @torch.no_grad()
    def scores(self, observation, tree_batch=None):
        o = observation.validate()
        c = torch.as_tensor(np.asarray(o.candidates), dtype=torch.float32, device=self.device).unsqueeze(0)
        n = torch.as_tensor(np.asarray(o.node), dtype=torch.float32, device=self.device).unsqueeze(0)
        m = torch.as_tensor(np.asarray(o.mip), dtype=torch.float32, device=self.device).unsqueeze(0)
        # Zero means a real candidate; no padding is introduced for one live SCIP state.
        mask = torch.zeros(c.shape[:2], dtype=torch.long, device=self.device)
        if self.graph and tree_batch is None:
            raise ValueError("graph-enabled T-BranT requires the current B&B tree batch")
        output = self.policy(c, mask, n, m, tree_batch=tree_batch) if self.graph else self.policy(c, mask, n, m)
        score = output[0].reshape(-1)
        if score.numel() != c.shape[1] or not torch.isfinite(score).all():
            raise ValueError("T-BranT returned an invalid candidate score vector")
        return score


def choose_candidate(scores):
    """Deterministic argmax with an explicit finite-value and length check."""
    if scores.ndim != 1 or scores.numel() == 0 or not torch.isfinite(scores).all():
        raise ValueError("scores must be a non-empty finite vector")
    return int(torch.argmax(scores).item())
