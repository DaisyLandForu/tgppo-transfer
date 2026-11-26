#!/usr/bin/env python3
"""Read-only audit of protocol data, model artifacts, environments and SCIP bindings."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_versions(python):
    code = (
        "import importlib.metadata as m,json,sys; names=['torch','torch-geometric',"
        "'torch-scatter','torch-sparse','pyscipopt','mamba-ssm','causal-conv1d',"
        "'numpy','h5py']; out={};\n"
        "for n in names:\n"
        " try: out[n]=m.version(n)\n"
        " except m.PackageNotFoundError: out[n]=None\n"
        "print(json.dumps({'python':sys.version.split()[0],'packages':out}))"
    )
    env = dict(os.environ)
    # Do not let this project's isolated compatibility wheels leak into the
    # separately audited Mamba environment.
    env.pop("PYTHONPATH", None)
    r = subprocess.run([str(python), "-c", code], text=True, capture_output=True,
                       timeout=20, env=env)
    if r.returncode:
        return {"error": r.stderr[-2000:], "returncode": r.returncode}
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    paths = read(PROJECT / "configs/asset_paths.json")
    protocol = read(ROOT / paths["target_protocol"])
    manifest = read(ROOT / paths["target_dataset"] / "download_manifest.json")
    data = {x["name"]: x for x in manifest}
    expected = {"train": set(protocol["train"]), "test": set(protocol["test"])}
    dataset_checks = {}
    for split, names in expected.items():
        actual = {name for name, item in data.items() if item["split"] == split}
        missing = sorted(names - actual)
        extra = sorted(actual - names)
        bad_hashes = []
        absent_files = []
        for name in sorted(names & actual):
            entry = data[name]
            # Manifest paths are relative to the dataset's parent (the
            # research/tgppo directory) and already include ``datasets/``.
            path = ROOT / paths["target_dataset"] / ".." / entry["path"]
            if not path.exists():
                absent_files.append(name)
            elif sha(path) != entry["sha256"]:
                bad_hashes.append(name)
        dataset_checks[split] = {
            "expected": len(names), "manifest_count": len(actual),
            "missing": missing, "unexpected": extra,
            "absent_files": absent_files, "sha256_mismatch": bad_hashes,
        }

    tbrant_root = ROOT / paths["tbrant_treegate_source"]
    weight_extensions = {".pt", ".pth", ".ckpt", ".pth.tar"}
    tbrant_checkpoints = [str(p.relative_to(ROOT)) for p in tbrant_root.rglob("*")
                          if p.is_file() and (p.suffix in weight_extensions or p.name.endswith(".pth.tar"))]
    selected = read(ROOT / paths["mamba_selection_record"])
    mamba_checkpoint = ROOT / paths["mamba_source"] / "runs/milp-s-seed0-20261027" / selected["checkpoint"]
    mamba_record = {
        "frozen": selected.get("frozen"), "train_seed": selected.get("seed"),
        "selected_cl_epoch": selected.get("cl_epoch_1based"),
        "selected_il_epoch": selected.get("il_epoch_1based"),
        "checkpoint_exists": mamba_checkpoint.is_file(),
        "checkpoint_hash_matches": mamba_checkpoint.is_file() and sha(mamba_checkpoint) == selected.get("checkpoint_sha256"),
        "checkpoint_bytes": mamba_checkpoint.stat().st_size if mamba_checkpoint.is_file() else None,
    }
    env_paths = {
        "tgppo": Path(paths["env_tgppo"]) / "bin/python",
        "mamba": Path(paths["env_mamba"]) / "bin/python",
    }
    binding = ROOT / paths["python38_custom_binding"] / "scip.cpython-38-x86_64-linux-gnu.so"
    scip_lib = ROOT / paths["target_solver"] / "lib/libscip.so"
    mamba_collection = ROOT / paths["mamba_source"] / "runs/milp-s-seed0-20261027/collection"
    trajectories = sorted(mamba_collection.glob("*/attempt-*/trajectory.h5"))
    trajectory_instances = sorted({p.parent.parent.name.rsplit("-s", 1)[0] for p in trajectories})
    source_files = [
        paths["tbrant_treegate_source"] + "/models/feedforward.py",
        paths["tbrant_treegate_source"] + "/models/transformer.py",
        paths["tbrant_treegate_source"] + "/models/treeGNN.py",
        paths["tbrant_treegate_source"] + "/src/branchers.py",
        paths["tbrant_treegate_source"] + "/scripts/train_TreeGate.sh",
        paths["tbrant_treegate_source"] + "/scripts/train_TBranT.sh",
        paths["mamba_source"] + "/code/network.py",
        paths["mamba_source"] + "/code/env.py",
        paths["mamba_selection_record"],
    ]
    source_hashes = {name: sha(ROOT / name) for name in source_files if (ROOT / name).is_file()}
    target_train = expected["train"]
    target_test = expected["test"]
    binding_python = env_paths["tgppo"]
    binding_env = dict(os.environ)
    binding_env["PYTHONPATH"] = os.pathsep.join([
        str(ROOT / Path(paths["python38_custom_binding"]).parent),
        str(ROOT / paths["tbrant_treegate_source"]),
    ])
    binding_env["LD_LIBRARY_PATH"] = str(scip_lib.parent)
    binding_probe = subprocess.run(
        [str(binding_python), "-c",
         "import pyscipopt as s; m=s.Model(); print(s.__version__,m.version(),"
         "all(hasattr(m,n) for n in ['getCandsState','getNodeState','getMIPState']))"],
        text=True, capture_output=True, timeout=30, env=binding_env,
    ) if binding_python.is_file() else None
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "gpu_tool_available": shutil.which("nvidia-smi") is not None,
        "protocol_instance_counts": {"train": len(expected["train"]), "test": len(expected["test"])},
        "dataset_checks": dataset_checks,
        "tbrant_treegate": {
            "source_exists": tbrant_root.is_dir(),
            "checkpoint_files_found": tbrant_checkpoints,
            "checkpoint_count": len(tbrant_checkpoints),
        },
        "mamba_selected_artifact": mamba_record,
        "environments": {
            name: {"python_exists": p.is_file(), "versions": package_versions(p) if p.is_file() else None}
            for name, p in env_paths.items()
        },
        "scip6_binding": {
            "python38_extension_exists": binding.is_file(),
            "solver_library_exists": scip_lib.is_file(),
            "scip_config_version": "6.0.1",
            "runtime_probe_passed": bool(binding_probe and binding_probe.returncode == 0),
            "runtime_probe_stdout": binding_probe.stdout.strip() if binding_probe else None,
            "runtime_probe_error": binding_probe.stderr[-1000:] if binding_probe and binding_probe.returncode else None,
        },
        "expert_trajectory_inventory": {
            "mamba_run": str(mamba_collection.relative_to(ROOT)),
            "trajectory_h5_count": len(trajectories),
            "unique_instances": trajectory_instances,
            "instances_overlap_target_train": sorted(set(trajectory_instances) & target_train),
            "instances_overlap_target_test": sorted(set(trajectory_instances) & target_test),
            "target_train_instances_without_mamba_trajectory": sorted(target_train - set(trajectory_instances)),
            "tbrant_source_hdf5_files": [str(p.relative_to(ROOT)) for p in tbrant_root.rglob("*.h5")],
            "tbrant_source_checkpoint_files": tbrant_checkpoints,
        },
        "upstream_source_sha256": source_hashes,
    }
    report["data_passed"] = all(not x["missing"] and not x["absent_files"] and not x["sha256_mismatch"]
                                for x in dataset_checks.values())
    output = PROJECT / "docs/ASSET_AUDIT.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "data_passed": report["data_passed"],
        "train_instances_verified": len(expected["train"]) - len(dataset_checks["train"]["absent_files"]) - len(dataset_checks["train"]["sha256_mismatch"]),
        "test_instances_verified": len(expected["test"]) - len(dataset_checks["test"]["absent_files"]) - len(dataset_checks["test"]["sha256_mismatch"]),
        "tbrant_treegate_checkpoints": len(tbrant_checkpoints),
        "mamba_checkpoint_hash_matches": mamba_record["checkpoint_hash_matches"],
        "mamba_training_trajectories": len(trajectories),
        "scip6_runtime_probe_passed": bool(binding_probe and binding_probe.returncode == 0),
        "report": str(output),
    }, indent=2, ensure_ascii=False))
    return 0 if report["data_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
