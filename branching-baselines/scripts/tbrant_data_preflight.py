#!/usr/bin/env python3
"""Record one bounded misc03 episode and verify it with the original T-BranT loader."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import traceback


PROJECT = Path(__file__).resolve().parents[1]
TGPPO = PROJECT.parent / "tgppo"
UPSTREAM = TGPPO / "setup/TBranT"
BINDING = TGPPO / "experiments/stage4/metrics_binding/src"
INSTANCE = TGPPO / "datasets/train_instances/misc03.mps.gz"
sys.path[:0] = list(map(str, (PROJECT / "src", PROJECT / ".deps/python38", BINDING, UPSTREAM)))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(nodes, seconds, report):
    import numpy as np
    import pyscipopt as scip
    from branching_baselines.tbrant_data import Decision, History, NO_ACTION, ROOT_PARENT

    tracked_sources = [UPSTREAM / name for name in (
        "src/branchers.py", "dataset/hdf5_dataloader.py", "convert_multi_instance_pickle_to_hdf5.py",
    )]
    solver_library = (TGPPO / "solver/lib/libscip.so").resolve(strict=True)
    extension = Path(sys.modules["pyscipopt.scip"].__file__).resolve()
    require(extension.parent == BINDING / "pyscipopt", f"unexpected PySCIPOpt extension: {extension}")
    mapped_libraries = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                        if "/libscip.so" in line}
    require(mapped_libraries == {str(solver_library)}, f"unexpected libscip mapping: {mapped_libraries}")
    protected = [*tracked_sources, solver_library, extension, INSTANCE]
    report["protected_inputs_sha256"] = {str(p): sha256(p) for p in protected}

    rules = {getattr(scip.SCIP_RESULT, name): name for name in dir(scip.SCIP_RESULT) if name.isupper()}
    records, history = [], History()

    class Recorder(scip.Branchrule):
        error = None

        def branchexeclp(self, allowaddcons):
            if self.error:
                return {"result": scip.SCIP_RESULT.DIDNOTRUN}
            try:
                result = self.record(allowaddcons)
            except Exception:
                self.error = traceback.format_exc()
                self.model.interrupt()
                result = scip.SCIP_RESULT.DIDNOTRUN
            return {"result": result}

        def record(self, allowaddcons):
            model = self.model
            current = model.getCurrentNode()
            scip_id, depth = current.getNumber(), current.getDepth()
            parent_id = current.getParent().getNumber() if depth else ROOT_PARENT
            step = len(records)
            candidates, positions, features = model.getCandsState(25, step)
            var_ids = np.asarray([var.getIndex() for var in candidates], dtype=np.int64)
            require(var_ids.tolist() == [var.getIndex() for var in model.getLPBranchCands()],
                    "feature rows and live LP candidate sequence disagree")
            node = np.array(model.getNodeState(8), dtype=np.float32, copy=True)
            mip = np.array(model.getMIPState(53), dtype=np.float32, copy=True)
            features = np.array(features, dtype=np.float32, copy=True)
            role = "expert" if history.rows else "explorer"
            require(not model.getChildren(), "unexpected children before rule invocation")
            result = model.executeBranchRule("relpscost", allowaddcons)
            children = model.getChildren()
            child_data = []
            action = NO_ACTION
            if result == scip.SCIP_RESULT.BRANCHED:
                for child in children:
                    require(child.getParent().getNumber() == scip_id and child.getDepth() == depth + 1,
                            "child does not belong to the branch callback's focus node")
                    _, variable, *_ = child.getBranchInfos()
                    child_data.append((child.getNumber(), variable.getIndex()))
                require(bool(child_data), "BRANCHED without observed children")
                match = np.flatnonzero(var_ids == child_data[0][1])
                require(len(match) == 1, "executed branch variable is missing or ambiguous in pre-call candidates")
                action = int(match[0])
            else:
                require(not children, "non-branch result created children")
            record = Decision(step, scip_id, parent_id, depth, action, role, "relpscost", rules[result],
                              node, mip, features, var_ids, np.asarray(positions, dtype=np.int64),
                              np.asarray(child_data, dtype=np.int64).reshape(-1, 2))
            history.append(record)
            records.append(record)
            return result

    model = scip.Model()
    try:
        require(abs(model.version() - 6.01) < 0.001, "SCIP 6.0.1 binding is not active")
        model.hideOutput()
        model.setHeuristics(scip.SCIP_PARAMSETTING.OFF)
        parameters = {"limits/time": seconds, "limits/nodes": nodes, "timing/clocktype": 2,
                      "lp/threads": 1, "parallel/maxnthreads": 1, "presolving/maxrestarts": 0,
                      "randomization/permutevars": True, "randomization/permutationseed": 0}
        for key, value in parameters.items():
            model.setParam(key, value)
        actual = {key: model.getParam(key) for key in parameters}
        require(actual == parameters, "effective solver parameters differ from requested limits")
        model.readProblem(str(INSTANCE))
        recorder = Recorder()
        model.includeBranchrule(recorder, "tbrant_data_smoke", "bounded graph supervision recorder", 100000000, -1, 1.0)
        report.update(scip_version=model.version(), pyscipopt_version=scip.__version__, solver_parameters=actual,
                      instance_file=str(INSTANCE), solver_seed=0, cutoff=None, heuristics="off",
                      explorer_rule="relpscost", explorer_branches=1, expert_rule="relpscost")
        start = time.monotonic()
        model.optimize()
        report.update(optimize_wall_seconds=time.monotonic() - start, scip_seconds=model.getSolvingTime(),
                      solver_status=model.getStatus(), nodes=model.getNNodes(), callbacks=len(records),
                      actual_branches=len(history.rows), observed_children=len(history.created_children),
                      callback_results={result: sum(r.result == result for r in records)
                                        for result in sorted({r.result for r in records})})
        require(not recorder.error, recorder.error)
        require(model.getNNodes() <= nodes, "solver exceeded the node limit")
        require(report["protected_inputs_sha256"] == {str(p): sha256(p) for p in protected},
                "a protected input changed during the smoke")
        return records
    finally:
        model.freeProb()


def verify(run, records, metadata, *, recheck=False):
    import numpy as np
    import pyscipopt as scip
    from src.branchers import Tree
    from dataset.hdf5_dataloader import collate_fn_transformer_graph, dataset_h5_graph
    from branching_baselines.tbrant_data import (History, MIP_DIM, NODE_DIM, ROOT_PARENT, VAR_DIM, read_episode,
                                               supervision_samples, write_episode, write_upstream_h5)

    def same(actual, expected):
        require(actual.dtype == expected.dtype, f"dtype changed: {actual.dtype} != {expected.dtype}")
        np.testing.assert_array_equal(actual, expected)

    raw = run / "episode.h5"
    if not recheck:
        write_episode(raw, records, metadata)
    restored_meta, restored = read_episode(raw)
    require(restored_meta == metadata and len(restored) == len(records), "episode metadata or length changed")
    for record, original in zip(restored, records):
        for field, expected in vars(original).items():
            value = getattr(record, field)
            if isinstance(expected, np.ndarray):
                same(value, expected)
            else:
                require(value == expected, f"roundtrip changed {field}")

    samples = list(supervision_samples(restored))
    graphs = {record.callback: graph for record, graph in samples}
    require(bool(samples), "no expert branch with multiple candidates and a nonempty history")
    tree = Tree()
    for record in restored:
        graph = graphs.get(record.callback)
        if graph is not None:
            require(record.scip_id not in graph.scip_ids, "current label leaked into history")
            same(graph.scip_ids, np.asarray(tree.scip_id_list, dtype=np.int64))
            same(graph.tree_feature, np.concatenate((tree.node_feature, tree.mip_feature, tree.var_feature), axis=1))
            same(graph.edge_index, np.asarray(tree.edge_index, dtype=np.int64).reshape(-1, 2).T)
        if record.branched:
            parent = None if record.parent_scip_id == ROOT_PARENT else record.parent_scip_id
            tree.update(record.scip_id, parent, record.node, record.mip, record.candidates[record.action],
                        record.candidates, scip.SCIP_RESULT.BRANCHED)

    legacy = run / "upstream-loader-smoke.h5"
    if not recheck:
        write_upstream_h5(legacy, samples)
    ds = dataset_h5_graph(str(legacy), NODE_DIM, MIP_DIM, VAR_DIM)
    try:
        require(len(ds) == len(samples), "upstream reader yielded a different sample count")
        items = []
        for i, (record, graph) in enumerate(samples):
            item = ds[i]
            expected = (np.array([record.action], dtype=np.int64), record.node, record.mip, record.candidates,
                        graph.tree_feature, graph.edge_index)
            for observed, wanted in zip(item, expected):
                same(observed.numpy(), wanted)
            items.append(item)
        # Two graphs are enough to check ragged candidate padding and PyG edge offsets.
        batch_items = items[:2]
        target, _, _, _, padding, batch = collate_fn_transformer_graph(batch_items)
        counts = [int(i[4].shape[0]) for i in batch_items]
        require(batch.num_tree_nodes.tolist() == counts, "batched tree counts disagree")
        require((padding == 0).sum(1).tolist() == [int(i[3].shape[0]) for i in batch_items],
                "batched candidate mask disagrees")
        require(target.tolist() == [s[0].action for s in samples[:2]], "batch labels disagree")
        same(batch.edge_index.numpy(), np.concatenate([i[5].numpy() + sum(counts[:idx])
                                                       for idx, i in enumerate(batch_items)], axis=1))
    finally:
        ds.h5_file.close()

    record = samples[0][0]
    corruptions = [
        (replace(record, action=(record.action + 1) % len(record.candidates)), "branch variable", "wrong action with valid index"),
        (replace(record, parent_scip_id=record.parent_scip_id + 1), "recorded parent", "wrong SCIP parent"),
    ]
    no_branch = next((r for r in restored if not r.branched), None)
    if no_branch is not None:
        corruptions.append((replace(no_branch, action=0), "cannot carry an action", "label on a non-branch callback"))
    for bad, error, _ in corruptions:
        try:
            history = History()
            for prior in restored[:bad.callback]:
                history.append(prior)
            history.append(bad)
        except ValueError as exc:
            require(error in str(exc), f"wrong rejection reason: {exc}")
        else:
            raise ValueError(f"corrupt row unexpectedly accepted: {error}")

    return {
        "canonical_roundtrip_callbacks": len(records), "upstream_loader_roundtrip_samples": len(samples),
        "upstream_tree_matches": len(samples), "pyg_batch_graphs": len(batch_items),
        "rejected_corruptions": [description for _, _, description in corruptions],
        "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in (raw, legacy)},
        "samples": [{"callback": r.callback, "scip_node": r.scip_id, "scip_parent": r.parent_scip_id,
                     "candidates": len(r.candidates), "action": r.action, "action_var_index": int(r.candidate_var_indices[r.action]),
                     "tree_nodes": len(g.scip_ids), "edges": g.edge_index.shape[1]} for r, g in samples],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True, help="directory name directly under runs/")
    parser.add_argument("--recheck", action="store_true", help="verify an existing run without invoking SCIP optimize")
    parser.add_argument("--nodes", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("--run-name must be a simple directory name")
    if not (1 <= args.nodes <= 12 and 0 < args.seconds <= 20):
        parser.error("misc03 preflight requires 1–12 nodes and 0 < seconds <= 20")
    runs = PROJECT / "runs"
    if runs.resolve() != runs:
        parser.error("runs/ must stay inside branching-baselines")
    runs.mkdir(exist_ok=True)
    run = runs / args.run_name
    if args.recheck:
        if run.resolve() != run or not run.is_dir() or (run / "recheck.json").exists():
            parser.error("--recheck requires an existing run without a recheck.json")
    else:
        run.mkdir(exist_ok=False)
    start = time.monotonic()
    report = {"status": "failed", "instance": "misc03", "training_ready": False,
              "scope": "bounded SCIP6 callback and serialization only", "run": str(run), "error": None}
    try:
        if args.recheck:
            from branching_baselines.tbrant_data import read_episode

            metadata, records = read_episode(run / "episode.h5")
            require(metadata.get("instance") == "misc03" and metadata.get("run") == str(run), "unexpected episode provenance")
            expected = metadata["protected_inputs_sha256"]
            require(expected == {name: sha256(Path(name)) for name in expected}, "protected input hash changed")
            report.update(metadata, mode="offline recheck; solver timings are from the archived run")
        else:
            records = collect(args.nodes, args.seconds, report)
            metadata = {key: value for key, value in report.items() if key not in {"status", "error"}}
        report.update(verify(run, records, metadata, recheck=args.recheck), status="passed")
        json.dumps(report, allow_nan=False)
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        report.pop("samples", None)
    report["wall_seconds"] = time.monotonic() - start
    body = json.dumps(report, indent=2, allow_nan=False)
    with (run / ("recheck.json" if args.recheck else "result.json")).open("x") as stream:
        stream.write(body + "\n")
    print(body)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
