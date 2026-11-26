"""Shared, solver-independent feature contract used by policy adapters."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BranchingObservation:
    candidates: np.ndarray  # [candidate_count, 25]
    node: np.ndarray        # [8]
    mip: np.ndarray         # [53]

    def validate(self):
        c = np.asarray(self.candidates)
        n = np.asarray(self.node)
        m = np.asarray(self.mip)
        if c.ndim != 2 or c.shape[1] != 25 or c.shape[0] == 0:
            raise ValueError(f"candidates must have shape [n>0,25], got {c.shape}")
        if n.shape != (8,):
            raise ValueError(f"node must have shape [8], got {n.shape}")
        if m.shape != (53,):
            raise ValueError(f"mip must have shape [53], got {m.shape}")
        if not (np.isfinite(c).all() and np.isfinite(n).all() and np.isfinite(m).all()):
            raise ValueError("observation contains non-finite features")
        return self
