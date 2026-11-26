#!/usr/bin/env python3
"""Bounded SCIP-6 callback/feature smoke test using an untrained TreeGate net.

This checks only runtime compatibility and does not create an evaluation result.
The model uses the upstream TreeGate architecture with random initialization.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/tgppo/setup/TBranT"
BINDING = ROOT / "research/tgppo/experiments/stage4/metrics_binding/src"
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / ".deps/python38"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="misc03")
    parser.add_argument("--nodes", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=20)
    args = parser.parse_args()

    sys.path[:0] = [str(SOURCE), str(BINDING)]
    import numpy as np
    import torch
    import pyscipopt as scip
    from models.feedforward import TreeGatePolicy
    from models.transformer import BranchFormer
    from branching_baselines.adapters import TreeGateAdapter, choose_candidate
    from branching_baselines.observation import BranchingObservation
    from branching_baselines.adapters import TBranTAdapter
    from branching_baselines.compat import make_device_safe_tbrant
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader

    report = {"status": "failed", "scope": "bounded interface smoke; random untrained weights; not a baseline result",
              "instance": args.instance, "node_limit": args.nodes, "time_limit_seconds": args.seconds,
              "python": sys.version, "torch": torch.__version__, "pyscipopt": scip.__version__,
              "scip_version": None, "callbacks": 0, "policy_calls": 0, "error": None}
    start = time.time()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(0)
        # T-BranT's official graph configuration is also exercised with a tiny
        # synthetic search tree; the compatibility layer removes hard-coded
        # CUDA allocations while preserving the upstream model weights/layout.
        tbrant = BranchFormer(var_dim=25, node_dim=8, mip_dim=53, hidden_size=80,
                              nhead=8, num_encoder_layers=2, dim_feedforward=80,
                              tree_gate=True, graph=True).cpu().eval()
        make_device_safe_tbrant(tbrant)
        graph = Data(tree_feature=torch.zeros((2, 86)),
                     edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long))
        graph.num_tree_nodes = 2
        tree_batch = next(iter(DataLoader([graph], batch_size=1, shuffle=False)))
        synthetic_obs = BranchingObservation(np.zeros((5, 25), dtype=np.float32),
                                             np.zeros(8, dtype=np.float32),
                                             np.zeros(53, dtype=np.float32))
        tbrant_scores = TBranTAdapter(tbrant, device="cpu", graph=True).scores(synthetic_obs, tree_batch)
        report["tbrant_synthetic_graph_forward"] = {
            "status": "passed", "scores_shape": list(tbrant_scores.shape),
            "tree_nodes": int(tree_batch.tree_feature.shape[0]),
            "weights": "random initialization; shape/interface check only",
        }
        model = scip.Model()
        report["scip_version"] = model.version()
        assert abs(model.version() - 6.01) < 0.001, model.version()
        path = ROOT / "research/tgppo/datasets/train_instances" / (args.instance + ".mps.gz")
        if not path.is_file():
            raise FileNotFoundError(path)
        model.hideOutput()
        model.setHeuristics(scip.SCIP_PARAMSETTING.OFF)
        model.setParam("limits/time", float(args.seconds))
        model.setParam("limits/nodes", int(args.nodes))
        model.setIntParam("randomization/permutationseed", 0)
        model.setBoolParam("randomization/permutevars", True)
        model.readProblem(str(path))

        # Match the upstream TreeGate inference architecture (train_TreeGate.sh).
        policy = TreeGatePolicy(var_dim=25, node_dim=8, mip_dim=53, hidden_size=64,
                                depth=5, dim_reduce_factor=2, infimum=8)
        adapter = TreeGateAdapter(policy, device="cpu")
        evidence = []

        class SmokeBrancher(scip.Branchrule):
            def branchexeclp(self, allowaddcons):
                report["callbacks"] += 1
                if self.model.getNNodes() == 1:
                    result = self.model.executeBranchRule("relpscost", allowaddcons)
                else:
                    cands, positions, cand_features = self.model.getCandsState(25, report["callbacks"])
                    node = self.model.getNodeState(8)
                    mip = self.model.getMIPState(53)
                    obs = BranchingObservation(np.asarray(cand_features, dtype=np.float32),
                                               np.asarray(node, dtype=np.float32),
                                               np.asarray(mip, dtype=np.float32)).validate()
                    if len(positions) != len(cands):
                        raise AssertionError("candidate positions and variables do not align")
                    scores = adapter.scores(obs)
                    action = choose_candidate(scores)
                    self.model.branchVar(cands[action])
                    report["policy_calls"] += 1
                    evidence.append({"candidate_count": len(cands), "selected_position": int(positions[action]),
                                     "feature_shape": list(cand_features.shape), "node_shape": list(node.shape),
                                     "mip_shape": list(mip.shape)})
                    result = scip.SCIP_RESULT.BRANCHED
                return {"result": result}

        model.includeBranchrule(SmokeBrancher(), "baseline_interface_smoke",
                                "bounded baseline adapter preflight", 100000000, -1, 1.0)
        model.optimize()
        report.update(status="passed", solver_status=str(model.getStatus()), nodes=int(model.getNNodes()),
                      policy_call_examples=evidence[:5], elapsed_seconds=time.time() - start,
                      model_provenance="upstream TreeGatePolicy architecture; random initialization")
        model.freeProb()
    except Exception:
        report["error"] = traceback.format_exc()
        report["elapsed_seconds"] = time.time() - start

    out = PROJECT / "docs/SCIP_SMOKE.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
