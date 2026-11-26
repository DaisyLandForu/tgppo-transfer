#!/usr/bin/env python3
"""Bounded end-to-end Mamba callback smoke on the target SCIP 6 feature binding."""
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
    import pyscipopt as scip
    from network import TreeGateNet, GroupedMamba
    import mamba_ssm.modules.mamba_simple as mamba_simple
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    from branching_baselines.mamba_adapter import MambaBranchingAdapter, load_upstream_mamba_checkpoint
    from branching_baselines.observation import BranchingObservation

    started = time.time()
    checkpoint = ROOT / "research/mamba-branching/runs/milp-s-seed0-20261027/training/il/epochs/epoch-0050-200ea864153b409e983bf211ed29559f.pt"
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = {"status": "failed", "scope": "bounded SCIP6 callback smoke; CPU Mamba reference kernel; not performance evidence",
              "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": checkpoint_sha,
              "time_limit_seconds": 20, "node_limit": 12, "error": None}
    try:
        if abs(scip.Model().version() - 6.01) > 0.001:
            raise RuntimeError("SCIP 6.0.1 binding is not active")
        torch.set_num_threads(1)
        mamba_simple.causal_conv1d_fn = None
        mamba_simple.selective_scan_fn = selective_scan_ref
        embedding = TreeGateNet(infimum=8)
        sequence = GroupedMamba(8, 100)
        provenance = load_upstream_mamba_checkpoint(checkpoint, embedding, sequence)
        adapter = MambaBranchingAdapter(embedding, sequence, "cpu", max_seq_groups=49)

        model = scip.Model()
        model.hideOutput()
        model.setHeuristics(scip.SCIP_PARAMSETTING.OFF)
        model.setParam("limits/time", 20.0)
        model.setParam("limits/nodes", 12)
        model.setIntParam("randomization/permutationseed", 0)
        model.setBoolParam("randomization/permutevars", True)
        instance = ROOT / "research/tgppo/datasets/train_instances/misc03.mps.gz"
        model.readProblem(str(instance))
        evidence = []

        class MambaSmokeBrancher(scip.Branchrule):
            def branchexeclp(self, allowaddcons):
                candidates, positions, candidate_features = self.model.getCandsState(25, len(evidence) + 1)
                node = self.model.getNodeState(8)
                mip = self.model.getMIPState(53)
                observation = BranchingObservation(np.asarray(candidate_features, dtype=np.float32),
                                                   np.asarray(node, dtype=np.float32),
                                                   np.asarray(mip, dtype=np.float32)).validate()
                adapter.observe(observation)
                depth = self.model.getCurrentNode().getDepth()
                if depth == 0 and not report.get("root_relpscost_used"):
                    result = self.model.executeBranchRule("relpscost", allowaddcons)
                    report["root_relpscost_used"] = result == scip.SCIP_RESULT.BRANCHED
                    if result == scip.SCIP_RESULT.BRANCHED:
                        _, selected, *_ = self.model.getChildren()[0].getBranchInfos()
                        lp_pos = selected.getCol().getLPPos()
                        if lp_pos not in positions:
                            raise RuntimeError("RELPSCOST root choice is absent from current candidate positions")
                        adapter.commit_action(positions.index(lp_pos))
                    else:
                        adapter.discard_pending_state()
                    evidence.append({"depth": int(depth), "rule": "relpscost-root",
                                     "candidates": len(candidates)})
                    return {"result": result}

                scores = adapter.scores_current()
                action = int(torch.argmax(scores).item())
                self.model.branchVar(candidates[action])
                adapter.commit_action(action)
                evidence.append({"depth": int(depth), "rule": "mamba", "candidates": len(candidates),
                                 "score_finite": bool(torch.isfinite(scores).all()),
                                 "feature_shape": list(candidate_features.shape)})
                return {"result": scip.SCIP_RESULT.BRANCHED}

        model.includeBranchrule(MambaSmokeBrancher(), "mamba_baseline_smoke",
                                "bounded Mamba/SCIP6 adapter smoke", 100000000, -1, 1.0)
        model.optimize()
        report.update(status="passed", scip_version=model.version(), pyscipopt_version=scip.__version__,
                      pyscipopt_module=scip.__file__, solver_status=str(model.getStatus()), nodes=int(model.getNNodes()),
                      callbacks=len(evidence), neural_policy_calls=sum(x["rule"] == "mamba" for x in evidence),
                      callback_examples=evidence[:8], checkpoint_provenance=provenance,
                      elapsed_seconds=time.time() - started)
        model.freeProb()
    except Exception:
        report.update(error=traceback.format_exc(), elapsed_seconds=time.time() - started)
    out = PROJECT / "docs/MAMBA_SCIP6_SMOKE.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
