#!/usr/bin/env python3
"""Load the frozen Mamba checkpoint and exercise its CPU reference path."""
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(ROOT / "research/mamba-branching/code")]


def main():
    import numpy as np
    import torch
    from network import TreeGateNet, GroupedMamba
    import mamba_ssm.modules.mamba_simple as mamba_simple
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    from branching_baselines.mamba_adapter import MambaBranchingAdapter, load_upstream_mamba_checkpoint
    from branching_baselines.observation import BranchingObservation

    started = time.time()
    checkpoint = ROOT / "research/mamba-branching/runs/milp-s-seed0-20261027/training/il/epochs/epoch-0050-200ea864153b409e983bf211ed29559f.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    embedding = TreeGateNet(infimum=8)
    # Checkpoint position_embed has 100 learned group positions.
    sequence = GroupedMamba(8, 100)
    provenance = load_upstream_mamba_checkpoint(checkpoint, embedding, sequence)

    # This environment contains CUDA-only fused kernels and the current host
    # exposes no GPU. Force Mamba-1's transparent PyTorch reference scan solely
    # to exercise shapes/checkpoint compatibility, not production throughput.
    mamba_simple.causal_conv1d_fn = None
    mamba_simple.selective_scan_fn = selective_scan_ref
    adapter = MambaBranchingAdapter(embedding, sequence, device="cpu", max_seq_groups=49)
    rng = np.random.default_rng(7)
    first = BranchingObservation(rng.normal(size=(7, 25)).astype("float32"),
                                 rng.normal(size=8).astype("float32"),
                                 rng.normal(size=53).astype("float32"))
    second = BranchingObservation(rng.normal(size=(4, 25)).astype("float32"),
                                  rng.normal(size=8).astype("float32"),
                                  rng.normal(size=53).astype("float32"))
    try:
        scores1 = adapter.scores(first)
        action1 = int(torch.argmax(scores1).item())
        adapter.commit_action(action1)
        scores2 = adapter.scores(second)
        report = {
            "status": "passed", "python": sys.version, "torch": torch.__version__,
            "mamba_ssm": __import__("importlib.metadata", fromlist=["version"]).version("mamba-ssm"),
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": sha,
            "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_provenance": provenance,
            "first_candidates": int(scores1.numel()), "second_candidates": int(scores2.numel()),
            "first_scores_finite": bool(torch.isfinite(scores1).all()),
            "second_scores_finite": bool(torch.isfinite(scores2).all()),
            "history_groups_after_two_states": len(adapter.history),
            "elapsed_seconds": time.time() - started,
            "scope": "frozen checkpoint + CPU reference-kernel shape smoke; not target-SCIP integration or performance evidence",
        }
    except Exception:
        report = {"status": "failed", "checkpoint_sha256": sha,
                  "elapsed_seconds": time.time() - started, "error": traceback.format_exc(),
                  "scope": "bounded model integration smoke; no training/evaluation"}
    out = PROJECT / "docs/MAMBA_CHECKPOINT_SMOKE.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
