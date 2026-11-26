#!/usr/bin/env python3
"""Bounded T-BranT graph-model callback smoke on the target SCIP 6 binding."""
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/tgppo/setup/TBranT"
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / ".deps/python38"), str(SOURCE)]


def main():
    import numpy as np
    import torch
    import pyscipopt as scip
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from models.transformer import BranchFormer
    from branching_baselines.adapters import TBranTAdapter, choose_candidate
    from branching_baselines.compat import make_device_safe_tbrant
    from branching_baselines.observation import BranchingObservation

    start = time.time()
    report = {"status": "failed", "scope": "bounded SCIP6 + T-BranT graph callback smoke; random weights; not a baseline result",
              "instance": "misc03", "time_limit_seconds": 20, "node_limit": 12, "error": None}
    try:
        if abs(scip.Model().version() - 6.01) > 0.001:
            raise RuntimeError("SCIP 6.0.1 binding is not active")
        torch.set_num_threads(1)
        torch.manual_seed(2)
        policy = BranchFormer(var_dim=25, node_dim=8, mip_dim=53, hidden_size=80,
                              nhead=8, num_encoder_layers=2, dim_feedforward=80,
                              tree_gate=True, graph=True).cpu().eval()
        make_device_safe_tbrant(policy)
        adapter = TBranTAdapter(policy, device="cpu", graph=True)
        history = {}
        edges = []
        calls = []

        model = scip.Model()
        model.hideOutput()
        model.setHeuristics(scip.SCIP_PARAMSETTING.OFF)
        model.setParam("limits/time", 20.0)
        model.setParam("limits/nodes", 12)
        model.setIntParam("randomization/permutationseed", 0)
        model.setBoolParam("randomization/permutevars", True)
        model.readProblem(str(ROOT / "research/tgppo/datasets/train_instances/misc03.mps.gz"))

        class TBranTSmokeBrancher(scip.Branchrule):
            def update_history(self, scip_id, parent_id, node, mip, chosen_features, candidates):
                if scip_id in history:
                    history[scip_id] = (node.copy(), mip.copy(), chosen_features.copy(), candidates.copy())
                    return
                history[scip_id] = (node.copy(), mip.copy(), chosen_features.copy(), candidates.copy())
                if parent_id in history:
                    parent = list(history).index(parent_id)
                    current = list(history).index(scip_id)
                    edges.extend(([current, parent], [parent, current]))

            def tree_batch(self):
                feats = []
                for node, mip, chosen, _ in history.values():
                    feats.append(np.concatenate((node, mip, chosen)).astype(np.float32))
                edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
                graph = Data(tree_feature=torch.as_tensor(np.asarray(feats), dtype=torch.float32),
                             edge_index=torch.as_tensor(edge_index, dtype=torch.long))
                graph.num_tree_nodes = len(feats)
                graph.num_nodes = len(feats)
                return next(iter(DataLoader([graph], batch_size=1, shuffle=False)))

            def branchexeclp(self, allowaddcons):
                candidates, positions, features = self.model.getCandsState(25, len(calls) + 1)
                node = np.asarray(self.model.getNodeState(8), dtype=np.float32)
                mip = np.asarray(self.model.getMIPState(53), dtype=np.float32)
                features = np.asarray(features, dtype=np.float32)
                depth = int(self.model.getCurrentNode().getDepth())
                current_id = self.model.getCurrentNode().getNumber()
                parent_id = None if depth == 0 else self.model.getCurrentNode().getParent().getNumber()

                if depth == 0 and not history:
                    result = self.model.executeBranchRule("relpscost", allowaddcons)
                    if result == scip.SCIP_RESULT.BRANCHED:
                        _, chosen, *_ = self.model.getChildren()[0].getBranchInfos()
                        chosen_pos = chosen.getCol().getLPPos()
                        chosen_index = positions.index(chosen_pos)
                        self.update_history(current_id, None, node, mip, features[chosen_index], features)
                    calls.append({"depth": depth, "rule": "relpscost-root", "candidates": len(candidates)})
                    return {"result": result}

                obs = BranchingObservation(features, node, mip).validate()
                scores = adapter.scores(obs, tree_batch=self.tree_batch())
                action = choose_candidate(scores)
                self.model.branchVar(candidates[action])
                self.update_history(current_id, parent_id, node, mip, features[action], features)
                calls.append({"depth": depth, "rule": "tbrant", "candidates": len(candidates),
                              "score_finite": bool(torch.isfinite(scores).all()),
                              "tree_nodes": len(history)})
                return {"result": scip.SCIP_RESULT.BRANCHED}

        model.includeBranchrule(TBranTSmokeBrancher(), "tbrant_baseline_smoke",
                                "bounded T-BranT/SCIP6 adapter smoke", 100000000, -1, 1.0)
        model.optimize()
        report.update(status="passed", scip_version=model.version(), pyscipopt_version=scip.__version__,
                      solver_status=str(model.getStatus()), nodes=int(model.getNNodes()),
                      callbacks=len(calls), tbrant_policy_calls=sum(c["rule"] == "tbrant" for c in calls),
                      tree_nodes_seen=len(history), callback_examples=calls[:8], elapsed_seconds=time.time() - start,
                      model_provenance="upstream BranchFormer T-BranT graph configuration; random initialization; local device-safe graph encoder")
        model.freeProb()
    except Exception:
        report.update(error=traceback.format_exc(), elapsed_seconds=time.time() - start)
    out = PROJECT / "docs/TBRANT_SCIP6_SMOKE.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
