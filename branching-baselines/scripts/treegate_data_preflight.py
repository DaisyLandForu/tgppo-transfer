#!/usr/bin/env python3
"""Check the archived training trajectories and run one CPU TreeGate forward."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import monotonic, process_time
import traceback

import h5py

from branching_baselines.treegate_data import (
    MIP_DIM, NODE_DIM, VAR_DIM, audit_trajectory, convert_trajectory,
)


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[1]
ARCHIVE = WORKSPACE / "research/mamba-branching/runs/milp-s-seed0-20261027"
COLLECTION = ARCHIVE / "collection"
REPORT_PATH = PROJECT / "docs/TREEGATE_DATA_PREFLIGHT.json"
SMOKE_TASK = "air04-s0-r0"


def load_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def index_by(rows, key):
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), f"duplicate {key} in archive metadata")
    return result


def verify_file(path, task, manifest_row, target_train, target_test):
    relative = path.relative_to(ARCHIVE).as_posix()
    require(len(path.relative_to(COLLECTION).parts) == 3 and path.parent.name.startswith("attempt-"),
            "unexpected trajectory directory layout")
    require(task["instance"] in target_train and task["instance"] not in target_test,
            "instance is outside the allowed target training split; HDF5 not opened")
    require(not path.is_symlink() and path.resolve() == path, "symlinked trajectory; HDF5 not opened")
    done = load_json(path.parent.parent / "done.json")
    require(done["status"] == "passed" and done["task"] == task,
            "completion marker disagrees with frozen task")
    require(manifest_row["path"] == relative and manifest_row["split"] == task["split"],
            "manifest path or source split disagrees with frozen task")
    digest = sha256(path)
    require(digest == manifest_row["sha256"] == done["artifacts"].get(relative),
            "trajectory SHA256 disagrees with manifest/completion marker")
    return digest


def smoke(source, digest):
    import torch
    from torch.utils.data import DataLoader
    from dataset.hdf5_dataloader import collate_fn_original, dataset_h5_ori
    from train_utils import get_policy

    torch.set_num_threads(1)
    build = dict(policy_type="TreeGatePolicy", hidden_size=64, depth=5,
                 dim_reduce_factor=2, infimum=8, dropout=0.0, norm="none")
    torch.manual_seed(777)
    model, policy_name = get_policy(argparse.Namespace(**build))
    model = model.cpu().eval()

    runs = PROJECT / "runs"
    require(runs.resolve() == runs, "smoke output must stay under project runs/")
    runs.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="treegate-data-preflight-", dir=runs)) / "sample.h5"
    require(convert_trajectory(source, output, step=0) == 1, "expected one exported row")
    ds = dataset_h5_ori(str(output), NODE_DIM, MIP_DIM, VAR_DIM)
    try:
        require(len(ds) == 1, "upstream loader did not see exactly one sample")
        loader = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=collate_fn_original)
        [(target, node, mip, candidates)] = next(iter(loader))
        with h5py.File(source, "r") as handle:
            state = handle["states"][0]
            count = int(handle["counts"][0])
            action = int(handle["actions"][0])
            expected_candidates = handle["candidates"][0].reshape(count, VAR_DIM)
        require(target.shape == (1,) and target.dtype == torch.long and target.item() == action,
                "upstream loader changed the action")
        for label, value, expected in (
            ("node", node, state[:NODE_DIM]),
            ("MIP", mip, state[NODE_DIM:]),
            ("candidates", candidates, expected_candidates),
        ):
            require(value.dtype == torch.float32 and value.shape == expected.shape
                    and value.numpy().tobytes() == expected.tobytes(),
                    f"upstream loader changed {label} values or ordering")
        require(0 <= target.item() < count, "loaded target does not select a candidate")
        with torch.inference_mode():
            logits = model(candidates, node, mip).transpose(1, 0)
            require(logits.shape == (1, count) and torch.isfinite(logits).all().item(),
                    "invalid TreeGate logits")
            loss = torch.nn.functional.cross_entropy(logits, target)
            require(torch.isfinite(loss).item() and not logits.requires_grad, "invalid inference-only loss")
        require(all(p.grad is None for p in model.parameters()), "unexpected model gradients")
    finally:
        ds.h5_file.close()
    require("pyscipopt" not in sys.modules, "unexpected solver import")
    return {
        "status": "passed", "source": source.relative_to(ARCHIVE).as_posix(), "source_sha256": digest,
        "raw_step": 0, "artifact": output.relative_to(PROJECT).as_posix(),
        "artifact_sha256": sha256(output), "samples": 1, "action": action, "candidate_count": count,
        "input_shapes": {"target": list(target.shape), "node": list(node.shape),
                         "mip": list(mip.shape), "candidates": list(candidates.shape)},
        "logits_shape": list(logits.shape), "bitwise_input_roundtrip": True,
        "finite_logits": True, "cross_entropy": loss.item(), "device": "cpu",
        "model": policy_name, "model_config": build, "random_init_seed": 777, "torch": torch.__version__,
        "loader": "dataset_h5_ori + collate_fn_original", "autograd": False, "optimizer_steps": 0,
    }


def summary(rows):
    keys = ("rows_checked", "rows_passed", "rows_failed", "single_candidate_rows",
            "training_eligible_rows", "candidate_rows")
    failures = Counter()
    for row in rows:
        failures.update(row["rows_by_failure"])
    ranges = {}
    for name in ("candidate_count", "action"):
        for suffix, func in (("min", min), ("max", max)):
            key = f"{name}_{suffix}"
            ranges[key] = func((x[key] for x in rows if x[key] is not None), default=None)
    return {"trajectories_passed": len(rows), **{k: sum(x[k] for x in rows) for k in keys},
            **ranges, "rows_by_failure": dict(failures)}


def run_preflight():
    started, cpu = monotonic(), process_time()
    assets = load_json(PROJECT / "configs/asset_paths.json")
    protocol_path = WORKSPACE / assets["target_protocol"]
    protocol = load_json(protocol_path)
    target_train, target_test = set(protocol["train"]), set(protocol["test"])
    require(len(target_train) == 25 and len(target_test) == 66 and not target_train & target_test,
            "expected a disjoint 25/66 target instance split")
    config, run = (load_json(ARCHIVE / name) for name in ("config.json", "run.json"))
    plan_path, manifest_path = ARCHIVE / "plan.json", ARCHIVE / "dataset/manifest.json"
    metadata = load_json(manifest_path)
    plan, manifest = index_by(load_json(plan_path), "id"), index_by(metadata["trajectories"], "id")
    require(sha256(ARCHIVE / "config.json") == run["config_sha256"]
            and sha256(plan_path) == run["plan_sha256"] == metadata["plan_sha256"]
            and sha256(ARCHIVE / "run.json") == metadata["run_sha256"], "archive metadata hash mismatch")
    expected = {
        f"{name}-s{seed}-r{prefix}": (name, seed, prefix, "valid" if seed == 4 else "train")
        for name in config["instances"] for seed in config["solver_seeds"] for prefix in config["prefixes"]
    }
    require(len(expected) == 475 and expected == {
        k: (v["instance"], v["solver_seed"], v["random_prefix_steps"], v["split"]) for k, v in plan.items()
    }, "expected the original 19-instance × 5-seed × 5-prefix task grid")
    require(set(manifest) == set(plan), "manifest/plan task sets disagree")
    snapshots = {}
    for name in ("code/env.py", "scripts/formal_data.py", "scripts/formal_jobs.py"):
        snapshots[name] = sha256(ARCHIVE / "source_snapshot" / name)
        require(snapshots[name] == run["sources"][name], f"collection source hash mismatch: {name}")

    paths = sorted(COLLECTION.rglob("trajectory.h5"))
    smoke_report = {"status": "failed"}
    try:
        source = ARCHIVE / manifest[SMOKE_TASK]["path"]
        require(source in paths, "committed smoke source not found")
        digest = verify_file(source, plan[SMOKE_TASK], manifest[SMOKE_TASK], target_train, target_test)
        smoke_report = smoke(source, digest)
    except Exception:
        smoke_report["error"] = traceback.format_exc()

    accepted, checked, rejected = [], [], []
    instances = set()
    match_count = 0
    for path in paths:
        task_id = path.relative_to(COLLECTION).parts[0]
        stage = "provenance"
        stats = None
        try:
            require(task_id in plan, f"unknown task {task_id}; HDF5 not opened")
            task = plan[task_id]
            instances.add(task["instance"])
            verify_file(path, task, manifest[task_id], target_train, target_test)
            match_count += 1
            stage = "arrays"
            stats = audit_trajectory(path)
            checked.append(stats)
            require(stats["rows_checked"] > 0 and stats["rows_failed"] == 0, "invalid trajectory rows")
            require(stats["rows_checked"] == manifest[task_id]["raw_states"]
                    and stats["training_eligible_rows"] == manifest[task_id]["eligible_states"]
                    and stats["single_candidate_rows"] == manifest[task_id]["single_candidate_excluded"],
                    "row totals disagree with source manifest")
            accepted.append((task, stats))
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
            failure = {"path": path.relative_to(COLLECTION).as_posix(), "stage": stage, "error": str(error)}
            if stats is not None:
                failure["rows"] = stats
            rejected.append(failure)

    by_instance, by_split = defaultdict(list), defaultdict(list)
    for task, stats in accepted:
        by_instance[task["instance"]].append(stats)
        by_split[task["split"]].append(stats)
    split_instances = {split: sorted({task["instance"] for task, _ in accepted if task["split"] == split})
                       for split in by_split}
    discovered = {p.relative_to(ARCHIVE).as_posix() for p in paths}
    missing_tasks = sorted(k for k, row in manifest.items() if row["path"] not in discovered)
    return {
        "status": "passed" if not rejected and not missing_tasks and smoke_report["status"] == "passed" else "failed",
        "scope": {"training_runs": 0, "optimizer_steps": 0, "scip_solves": 0, "test_instance_files_opened": 0},
        "collection": COLLECTION.relative_to(WORKSPACE).as_posix(),
        "source_provenance": {
            "plan_sha256": run["plan_sha256"], "manifest_sha256": sha256(manifest_path),
            "collection_code_sha256": snapshots, "trajectory_sha256_matches": match_count,
            "solver": "SCIP 8.0.4", "cutoff": None, "expert": "relpscost after the optional random prefix",
            "action": "zero-based row of the saved candidate matrix, computed from the chosen child's LP column",
            "limit": "The archive has no variable IDs, scores or search tree; solver identity cannot be replayed.",
        },
        "format": {
            "source_shapes": {"states": ["T", 61], "counts": ["T"], "actions": ["T"], "candidates": ["T"]},
            "source_dtypes": {"states": "float32", "counts": "int32", "actions": "int64", "candidates": "vlen float32"},
            "output": "HDF5 dataset[T] vlen float32: [action, node(8), mip(53), K*25, candidates(K,25) flattened]",
            "treegate_graph_required": False, "tbrant_graph_required": True,
            "tbrant_graph_missing": ["history node/MIP/variable features", "edge_index"],
        },
        "trajectories": {
            "expected": len(plan), "found": len(paths), "passed": len(accepted),
            "failed": len(rejected), "missing_committed_tasks": missing_tasks, "rejected": rejected,
        },
        "row_validation": {k: v for k, v in summary(checked).items() if k != "trajectories_passed"},
        "target_split": {
            "protocol": protocol_path.relative_to(WORKSPACE).as_posix(),
            "target_train_count": len(target_train), "target_test_count": len(target_test),
            "usable_train_instances": sorted(by_instance), "missing_train_instances": sorted(target_train - set(by_instance)),
            "instances_outside_target_train": sorted(instances - target_train),
            "target_test_overlap": sorted(instances & target_test),
            "treegate_split_policy": "All accepted instances belong to the target training pool. No new train/validation split is assigned.",
        },
        "source_split": {
            "training_solver_seeds": [0, 1, 2, 3], "validation_solver_seeds": [4],
            "random_prefix_steps": config["prefixes"],
            "instances_in_both": sorted(set(split_instances.get("train", [])) & set(split_instances.get("valid", []))),
            "counts": {k: summary(rows) for k, rows in sorted(by_split.items())},
        },
        "per_instance": {k: summary(rows) for k, rows in sorted(by_instance.items())},
        "smoke": smoke_report,
        "remaining": [
            "Six target training instances have no reusable trajectories; no full train/validation export was performed.",
            "A future instance-level validation holdout must be assigned within the target training pool.",
            "Matching widths and a finite forward do not verify SCIP 8/no-cutoff to SCIP 6/cutoff feature semantics.",
            "The upstream training main opens train, validation and test inputs; it was not invoked in preflight.",
        ],
        "wall_seconds": round(monotonic() - started, 3),
        "cpu_seconds": round(process_time() - cpu, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true", help="save docs/TREEGATE_DATA_PREFLIGHT.json")
    args = parser.parse_args()
    try:
        report = run_preflight()
    except Exception:
        report = {"status": "failed", "error": traceback.format_exc()}
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write_report:
        REPORT_PATH.write_text(payload, encoding="utf-8")
        print(REPORT_PATH, file=sys.stderr)
    print(payload, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
