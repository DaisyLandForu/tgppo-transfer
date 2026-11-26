"""Online Mamba-branching sequence adapter for the upstream model pair."""
from collections import deque

import torch

from .observation import BranchingObservation


class MambaBranchingAdapter:
    """Turn SCIP feature observations into upstream alternating state/action tokens.

    `embedding` is the upstream `TreeGateNet(infimum=8)` and `sequence` is the
    upstream `GroupedMamba(d_model=8, max_seq_length=...)`. The caller retains
    SCIP's root RELPSCOST/prefix policy and calls `commit_action` only after a
    candidate has actually been branched.
    """
    def __init__(self, embedding, sequence, device="cpu", max_seq_groups=49):
        self.device = torch.device(device)
        self.embedding = embedding.to(self.device).eval()
        self.sequence = sequence.to(self.device).eval()
        self.history = deque(maxlen=int(max_seq_groups))
        self.pending_candidate_embeddings = None

    @torch.no_grad()
    def observe(self, observation):
        o = observation.validate()
        candidates = torch.as_tensor(o.candidates, dtype=torch.float32, device=self.device).unsqueeze(0)
        state = torch.as_tensor(list(o.node) + list(o.mip), dtype=torch.float32,
                                device=self.device).unsqueeze(0)
        candidate_embeddings, _ = self.embedding(candidates, state)
        if candidate_embeddings.ndim != 3 or candidate_embeddings.shape[-1] != 8:
            raise ValueError("Mamba candidate embedding must have shape [1,n,8]")
        self.pending_candidate_embeddings = candidate_embeddings
        self.history.append(candidate_embeddings)
        return candidate_embeddings

    @torch.no_grad()
    def scores_current(self):
        if self.pending_candidate_embeddings is None:
            raise RuntimeError("observe() must be called before scores_current()")
        groups = list(self.history)
        candidate_counts = [int(x.shape[1]) for x in groups]
        position_ids = torch.zeros((1, sum(candidate_counts)), dtype=torch.long, device=self.device)
        position = 0
        offset = 0
        for i, count in enumerate(candidate_counts):
            position_ids[:, offset:offset + count] = position
            if i % 2 == 1:
                position += 1
            offset += count
        tokens = torch.cat(groups, dim=1)
        outputs = self.sequence(tokens, position_ids)
        current_count = int(self.pending_candidate_embeddings.shape[1])
        logits = outputs[:, -current_count:, :].mean(dim=-1).reshape(-1)
        if logits.numel() != current_count or not torch.isfinite(logits).all():
            raise ValueError("Mamba produced invalid scores for current candidates")
        return logits

    @torch.no_grad()
    def scores(self, observation):
        self.observe(observation)
        return self.scores_current()

    @torch.no_grad()
    def commit_action(self, candidate_index):
        if self.pending_candidate_embeddings is None:
            raise RuntimeError("scores() must be called before commit_action()")
        count = int(self.pending_candidate_embeddings.shape[1])
        if candidate_index < 0 or candidate_index >= count:
            raise IndexError("candidate index is outside the current candidate set")
        chosen = self.pending_candidate_embeddings[:, candidate_index:candidate_index + 1, :]
        self.history.append(chosen)
        self.pending_candidate_embeddings = None

    def discard_pending_state(self):
        """Undo a candidate group when SCIP did not actually branch on it."""
        if self.pending_candidate_embeddings is None:
            return
        if self.history and self.history[-1] is self.pending_candidate_embeddings:
            self.history.pop()
        self.pending_candidate_embeddings = None


def load_upstream_mamba_checkpoint(checkpoint, embedding, sequence, map_location="cpu"):
    """Load the frozen project checkpoint's explicit embedding/sequence state."""
    state = torch.load(checkpoint, map_location=map_location)
    embedding.load_state_dict(state["embedding"], strict=True)
    sequence.load_state_dict(state["sequence"], strict=True)
    return {"epoch": state.get("progress", {}).get("epoch"),
            "source_run_sha256": state.get("run_sha256"),
            "selected_il_epoch": 50}
