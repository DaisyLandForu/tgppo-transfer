#!/usr/bin/env python3
"""Run one CUDA-only Mamba-1 / SCIP6 smoke and preserve raw process evidence."""

import argparse
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import faulthandler
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
RESEARCH = PROJECT.parent
DOCS = PROJECT / "docs"
BINDING = PROJECT / ".deps/pyscipopt310-build-preflight/lib.linux-x86_64-cpython-310"
SCIP_LIB = RESEARCH / "tgppo/solver/lib/libscip.so.6.0.1.0"
MAMBA = RESEARCH / "mamba-branching"
CHECKPOINT = (MAMBA / "runs/milp-s-seed0-20261027/training/il/epochs"
              / "epoch-0050-200ea864153b409e983bf211ed29559f.pt")
CHECKPOINT_SHA = "c1d1761e1085f8e7c92947a40d765d0d05e5a471bca618aa3fdc38e725ac2a74"
INSTANCE = RESEARCH / "tgppo/datasets/train_instances/misc03.mps.gz"
INSTANCE_SHA = "541b96ab0d74601623f29c736ab527af01d91f2471a1409db91ebbcbc388c16d"
TIME_LIMIT = 20
NODE_LIMIT = 12
MIN_NEURAL = 3
PROCESS_LIMIT = 120


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(path, report):
    # Keep the previous snapshot intact if the worker is killed mid-write.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f"{path.stem}.partial-", suffix=".json",
                                     delete=False) as stream:
        scratch = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def command_output(*argv):
    result = {"argv": list(argv)}
    try:
        proc = subprocess.run(argv, capture_output=True, timeout=5, check=False)
        return dict(result, returncode=proc.returncode,
                    stdout=decode(proc.stdout), stderr=decode(proc.stderr))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(result, error=str(exc), stdout=decode(getattr(exc, "stdout", None)),
                    stderr=decode(getattr(exc, "stderr", None)))


def decode(raw):
    return (raw or b"").decode("utf-8", errors="replace")


def mapped_libraries(prefix):
    with open("/proc/self/maps", encoding="utf-8") as stream:
        paths = [line.split(maxsplit=5)[-1].rstrip("\n") for line in stream]
    return sorted({str(Path(path).resolve()) for path in paths
                   if path.startswith("/") and Path(path).name.startswith(prefix)})


def bundled_runtime():
    paths = mapped_libraries("libcudart")
    result = {"mapped_libraries": paths}
    if len(paths) == 1:
        runtime = ctypes.CDLL(paths[0], mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        for symbol in ("cudaRuntimeGetVersion", "cudaDriverGetVersion"):
            api = getattr(runtime, symbol)
            api.argtypes = [ctypes.POINTER(ctypes.c_int)]
            api.restype = ctypes.c_int
            value = ctypes.c_int()
            status = api(ctypes.byref(value))
            result[symbol] = {"returncode": status, "version_int": value.value}
    return result


def check_binding(scip, model, report):
    extension = Path(scip.scip.__file__).resolve()
    loaded = mapped_libraries("libscip")
    expected = SCIP_LIB.resolve(strict=True)
    info = report["scip"] = {
        "pyscipopt_version": scip.__version__, "pyscipopt_module": scip.__file__,
        "extension": str(extension), "expected_library": str(expected), "mapped_libraries": loaded,
        "python_api_version": model.version(),
    }
    require(extension.is_relative_to(BINDING.resolve()) and scip.__version__ == "1.4.9",
            "Expected project .deps PySCIPOpt 1.4.9 extension")
    require(loaded == [str(expected)], f"Unexpected mapped SCIP libraries: {loaded!r}")
    lib = ctypes.CDLL(str(expected), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    version = []
    for symbol in ("SCIPmajorVersion", "SCIPminorVersion", "SCIPtechVersion"):
        api = getattr(lib, symbol)
        api.argtypes = []
        api.restype = ctypes.c_int
        version.append(api())
    info.update(version=version, extension_sha256=sha256(extension), library_sha256=sha256(expected))
    require(version == [6, 0, 1], f"Expected SCIP 6.0.1, got {version}")
    priority = lib.SCIPvarGetBranchPriority
    priority.argtypes = [ctypes.c_void_p]
    priority.restype = ctypes.c_int
    return priority


class FusedEvidence:
    """Count calls through the original CUDA extension entry points in MambaInnerFn."""

    def __init__(self, mamba_simple, scan, torch, device, report, stack):
        self.active = False
        self.torch, self.device = torch, device
        self.calls = dict(mamba_inner_fn=0, causal_conv1d_fwd=0, selective_scan_fwd=0)
        report["mamba_fused"] = {"calls_returned": self.calls}
        conv = scan.causal_conv1d_cuda
        select = scan.selective_scan_cuda
        require(mamba_simple.causal_conv1d_fn is not None and conv is not None,
                "causal-conv1d CUDA extension unavailable; Mamba-1 fast path is disabled")
        report["mamba_fused"].update(causal_conv1d_extension=conv.__file__, selective_scan_extension=select.__file__)
        require(all(Path(module.__file__).suffix == ".so" for module in (conv, select)),
                "Mamba CUDA operators must come from compiled extensions")

        for module, name, key in ((conv, "causal_conv1d_fwd", "causal_conv1d_fwd"),
                                  (select, "fwd", "selective_scan_fwd")):
            stack.enter_context(patch.object(module, name, self.wrap_cuda(getattr(module, name), key)))

        original = mamba_simple.mamba_inner_fn

        def inner(xz, *args, **kwargs):
            self.on_device(xz, "Mamba-1 inner input")
            self.active = True
            try:
                result = original(xz, *args, **kwargs)
            finally:
                self.active = False
            self.on_device(result, "Mamba-1 inner output")
            self.calls["mamba_inner_fn"] += 1
            return result

        def reject_fallback(*args, **kwargs):
            raise RuntimeError("Mamba-1 attempted its non-fused selective_scan_fn path")

        stack.enter_context(patch.object(mamba_simple, "mamba_inner_fn", inner))
        stack.enter_context(patch.object(mamba_simple, "selective_scan_fn", reject_fallback))

    def on_device(self, tensor, label):
        require(self.torch.is_tensor(tensor) and tensor.device == self.device,
                f"{label} did not use {self.device}")

    def wrap_cuda(self, original, key):
        def wrapped(tensor, *args, **kwargs):
            require(self.active, f"{key} ran outside Mamba-1's fused path")
            self.on_device(tensor, key)
            result = original(tensor, *args, **kwargs)
            self.calls[key] += 1
            return result
        return wrapped


def child_branches(model):
    children = []
    for child in model.getChildren():
        bound, variable, _, bound_type, redundant = child.getBranchInfos()
        require(math.isfinite(bound), "SCIP child has a non-finite branching bound")
        children.append((variable.ptr(), {"node": child.getNumber(), "variable": variable.name,
                                          "bound": bound, "bound_type": int(bound_type),
                                          "redundant": bool(redundant)}))
    return children


def run_solve(path, report, model, priority, scip, adapter, fused, torch, np, Observation):
    branches = report["callbacks"]
    results = {value: name for name, value in vars(scip.SCIP_RESULT).items()
               if name.isupper() and isinstance(value, int)}
    callback_errors = []
    root_branches = neural_branches = 0

    class SmokeBrancher(scip.Branchrule):
        def branchexeclp(self, allowaddcons):
            nonlocal root_branches, neural_branches
            if callback_errors:
                return {"result": scip.SCIP_RESULT.DIDNOTRUN}
            result = scip.SCIP_RESULT.DIDNOTRUN
            row = {"index": len(branches) + 1}
            branches.append(row)
            try:
                node = self.model.getCurrentNode()
                depth = node.getDepth()
                row.update(node=node.getNumber(), depth=depth, rule="relpscost" if depth == 0 else "mamba")
                candidates, positions, features = self.model.getCandsState(25, len(branches))
                cand_ptrs = [var.ptr() for var in candidates]
                require(cand_ptrs == [var.ptr() for var in self.model.getLPBranchCands()],
                        "Feature rows do not match SCIP's LP candidate list")
                require(len(cand_ptrs) == len(set(cand_ptrs)) == len(positions) == len(features) > 0,
                        "Malformed SCIP candidate set")
                priorities = [priority(ptr) for ptr in cand_ptrs]
                best_priority = max(priorities)
                legal = [i for i, value in enumerate(priorities) if value == best_priority]
                if self.model.getParam("branching/preferbinary"):
                    legal = [i for i in legal if candidates[i].vtype() == "BINARY"] or legal
                row.update(candidates=len(candidates), feature_shape=list(features.shape), legal_candidates=len(legal))
                observation = Observation(np.asarray(features, dtype=np.float32),
                                          np.asarray(self.model.getNodeState(8), dtype=np.float32),
                                          np.asarray(self.model.getMIPState(53), dtype=np.float32))
                embedding = adapter.observe(observation)
                fused.on_device(embedding, "candidate embeddings")
                require(bool(torch.isfinite(embedding).all()), "Mamba candidate embeddings are non-finite")
                require(not self.model.getChildren(), "Unexpected children before branching")
                if depth == 0:
                    result = self.model.executeBranchRule("relpscost", allowaddcons)
                    row.update(scip_result=int(result), scip_result_name=results.get(result))
                    if result != scip.SCIP_RESULT.BRANCHED:
                        adapter.discard_pending_state()
                        write_report(path, report)
                        return {"result": result}
                    children = child_branches(self.model)
                    require(bool(children) and children[0][0] in cand_ptrs,
                            "Root RELPSCOST choice is absent from the LP candidates")
                    action = cand_ptrs.index(children[0][0])
                else:
                    require(root_branches > 0, "Neural callback occurred before a verified root RELPSCOST branch")
                    previous = fused.calls.copy()
                    scores = adapter.scores_current()
                    torch.cuda.synchronize(fused.device)
                    calls = {key: count - previous[key] for key, count in fused.calls.items()}
                    row["synchronized_fused_calls"] = calls
                    require(all(count == 1 for count in calls.values()), f"Unexpected Mamba-1 fused calls: {calls!r}")
                    fused.on_device(scores, "SCIP policy scores")
                    require(scores.shape == (len(candidates),) and bool(torch.isfinite(scores).all()),
                            "Mamba scores are not finite or do not match the candidate count")
                    actions = torch.tensor(legal, device=fused.device, dtype=torch.long)
                    action = legal[int(torch.argmax(scores[actions]).item())]
                    lp_value = candidates[action].getLPSol()
                    require(math.isfinite(lp_value) and not lp_value.is_integer(),
                            f"Neural action is not fractional in the LP: {lp_value!r}")
                    row.update(score_finite=True, scores_device=str(scores.device),
                               score=float(scores[action].item()), lp_value=lp_value)
                    self.model.branchVar(candidates[action])
                    result = scip.SCIP_RESULT.BRANCHED
                    children = child_branches(self.model)

                row.update(action=action, variable=candidates[action].name,
                           children=[record for _, record in children],
                           scip_result=int(result), scip_result_name=results.get(result))
                require(action in legal and len(children) >= 2 and
                        all(ptr == cand_ptrs[action] for ptr, _ in children), "SCIP branch is not on the legal action")
                if depth != 0:
                    # SCIP_BOUNDTYPE_LOWER=0, SCIP_BOUNDTYPE_UPPER=1.
                    actual = sorted((record["bound_type"], record["bound"]) for _, record in children)
                    require(actual == [(0, math.ceil(lp_value)), (1, math.floor(lp_value))],
                            f"Unexpected neural child bounds for LP value {lp_value}: {actual!r}")
                adapter.commit_action(action)
                row["legal_branch"] = True
                if depth == 0:
                    root_branches += 1
                else:
                    neural_branches += 1
                write_report(path, report)
                return {"result": result}
            except Exception as exc:
                # Old Cython callbacks can swallow Python exceptions. Preserve the
                # original traceback and interrupt SCIP through the supported API.
                callback_errors.append(exc)
                row["error"] = traceback.format_exc()
                self.model.interrupt()
                return {"result": result}

    model.hideOutput()
    model.setHeuristics(scip.SCIP_PARAMSETTING.OFF)
    params = {"limits/time": float(TIME_LIMIT), "limits/nodes": NODE_LIMIT, "timing/clocktype": 2,
              "randomization/permutationseed": 0, "randomization/permutevars": True}
    for name, value in params.items():
        model.setParam(name, value)
    report["scip"]["params"] = {name: model.getParam(name) for name in params}
    require(report["scip"]["params"] == params, "SCIP parameter readback failed")
    model.readProblem(str(INSTANCE))  # No objective cutoff: preserve root branching on misc03.
    model.includeBranchrule(SmokeBrancher(), "mamba_cuda_scip6_smoke", "bounded Mamba-1 smoke",
                            100000000, -1, 1.0)
    # SIGALRM uses the OS default termination action, even if a native call stalls.
    # The supervisor records the signal and the last snapshot in that case.
    report["stage"] = "optimize"
    write_report(path, report)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    started = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, TIME_LIMIT)
    try:
        model.optimize()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        report["solve"] = {"optimize_wall_seconds": time.monotonic() - started,
                           "root_relpscost_branches": root_branches, "neural_branches": neural_branches}
    report["solve"].update(status=str(model.getStatus()), nodes=model.getNNodes(),
                           scip_seconds=model.getSolvingTime())
    if callback_errors:
        raise callback_errors[0]
    require(0 < report["solve"]["nodes"] <= NODE_LIMIT, "SCIP processed nodes outside the smoke limit")
    require(report["solve"]["optimize_wall_seconds"] <= TIME_LIMIT and
            report["solve"]["scip_seconds"] <= TIME_LIMIT, "SCIP exceeded the smoke time limit")
    require(root_branches >= 1 and neural_branches >= MIN_NEURAL,
            f"Insufficient callback coverage: {root_branches} root RELPSCOST, {neural_branches} neural")


def worker(path):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    faulthandler.enable()
    report = json.loads(path.read_text())
    started = time.monotonic()
    try:
        gpu = report["gpu"] = {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
            "device_entries": sorted(str(p) for p in Path("/dev").glob("nvidia*")),
            "nvidia_smi": command_output("nvidia-smi"),
            "nvidia_smi_query": command_output("nvidia-smi", "--query-gpu=name,uuid,pci.bus_id,driver_version",
                                              "--format=csv"),
            "nvcc": command_output("nvcc", "--version"),
        }
        for package in ("torch", "mamba-ssm", "causal-conv1d"):
            try:
                report["versions"][package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                report["versions"][package] = None
        report["stage"] = "check_inputs"
        write_report(path, report)
        require(sys.version_info[:2] == (3, 10), "Use the isolated Python 3.10 Mamba environment")
        for label, asset, expected in (("checkpoint", CHECKPOINT, CHECKPOINT_SHA), ("instance", INSTANCE, INSTANCE_SHA)):
            digest = sha256(asset)
            report[label]["sha256"] = digest
            require(digest == expected, f"Unexpected {label} SHA256: {digest}")
        require(BINDING.is_dir(), f"Missing target PySCIPOpt 1.4.9 .deps build: {BINDING}")
        sys.path[:0] = [str(BINDING), str(PROJECT / "src"), str(MAMBA / "code")]

        report["stage"] = "import_torch_and_scip"
        write_report(path, report)
        import torch
        report["versions"].update(torch_imported=torch.__version__, torch_build_cuda=torch.version.cuda,
                                  torch_module=torch.__file__)
        torch.set_num_threads(1)
        import pyscipopt as scip
        model = scip.Model()
        try:
            priority = check_binding(scip, model, report)
            report["stage"] = "cuda_init"
            gpu["runtime_api"] = bundled_runtime()
            gpu["torch_cuda_available"] = torch.cuda.is_available()
            gpu["torch_device_count"] = torch.cuda.device_count()
            write_report(path, report)
            torch.cuda.init()  # Preserve PyTorch's actual diagnostic if no driver/device is visible.
            device = torch.device("cuda:0")
            torch.cuda.set_device(device)
            props = torch.cuda.get_device_properties(device)
            gpu["selected"] = {"torch_device": str(device), "name": props.name,
                               "capability": [props.major, props.minor], "total_memory_bytes": props.total_memory}
            gpu["torch_get_arch_list"] = torch.cuda.get_arch_list()
            supported = (("V100" in props.name and (props.major, props.minor) == (7, 0)) or
                         ("A100" in props.name and (props.major, props.minor) == (8, 0)))
            require(supported, f"Expected an allocated NVIDIA V100 or A100, got {props.name}")
            api = gpu["runtime_api"]
            require(all(api.get(name, {}).get("returncode") == 0 and api[name]["version_int"] > 0
                        for name in ("cudaRuntimeGetVersion", "cudaDriverGetVersion")),
                    f"CUDA runtime/driver API version query failed: {api!r}")

            report["stage"] = "load_cuda_model"
            write_report(path, report)
            import numpy as np
            import mamba_ssm
            from mamba_ssm.modules import mamba_simple
            from mamba_ssm.ops import selective_scan_interface
            from network import GroupedMamba, TreeGateNet
            from branching_baselines.mamba_adapter import MambaBranchingAdapter, load_upstream_mamba_checkpoint
            from branching_baselines.observation import BranchingObservation

            report["versions"].update(mamba_ssm_imported=mamba_ssm.__version__, mamba_ssm_module=mamba_ssm.__file__)
            embedding, sequence = TreeGateNet(infimum=8), GroupedMamba(8, 100)
            require(type(sequence.mamba) is mamba_simple.Mamba and sequence.mamba.use_fast_path,
                    "Checkpoint architecture must use Mamba-1 with use_fast_path=True")
            provenance = load_upstream_mamba_checkpoint(CHECKPOINT, embedding, sequence)
            report["checkpoint"]["provenance"] = provenance
            require(provenance["epoch"] == 50, f"Unexpected frozen checkpoint provenance: {provenance!r}")
            adapter = MambaBranchingAdapter(embedding, sequence, device, max_seq_groups=49)
            with ExitStack() as stack:
                fused = FusedEvidence(mamba_simple, selective_scan_interface, torch, device, report, stack)
                run_solve(path, report, model, priority, scip, adapter, fused, torch, np, BranchingObservation)
            gpu["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        finally:
            model.freeProb()
        report.update(status="passed", stage="complete")
        return 0
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc),
                                               "traceback": traceback.format_exc()})
        traceback.print_exc()
        return 1
    finally:
        report.update(worker_elapsed_seconds=time.monotonic() - started,
                      worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_report(path, report)


def supervise(path):
    now = datetime.now(timezone.utc)
    report = {"schema": "mamba-cuda-scip6-smoke-v1", "status": "running", "stage": "launcher",
              "started_utc": now.isoformat(), "hostname": socket.gethostname(), "argv": sys.argv,
              "scope": "one misc03 smoke; CUDA fused only; no training or performance comparison",
              "solver_seed": 0, "objective_cutoff": None, "time_limit_seconds": TIME_LIMIT,
              "node_limit": NODE_LIMIT, "min_neural_branches": MIN_NEURAL, "process_limit_seconds": PROCESS_LIMIT,
              "versions": {"python": sys.version, "python_executable": sys.executable},
              "checkpoint": {"path": str(CHECKPOINT), "expected_sha256": CHECKPOINT_SHA},
              "instance": {"path": str(INSTANCE), "expected_sha256": INSTANCE_SHA},
              "script_sha256": sha256(Path(__file__)), "callbacks": [], "error": None}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    started = time.monotonic()
    process = {"returncode": None, "stdout": "", "stderr": ""}
    try:
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--output", str(path), "--worker"]
        proc = subprocess.run(cmd, capture_output=True, timeout=PROCESS_LIMIT, check=False)
        process.update(returncode=proc.returncode, stdout=decode(proc.stdout), stderr=decode(proc.stderr))
        if proc.returncode < 0:
            process["signal"] = signal.Signals(-proc.returncode).name
    except (OSError, subprocess.TimeoutExpired) as exc:
        process.update(error=str(exc), stdout=decode(getattr(exc, "stdout", None)),
                       stderr=decode(getattr(exc, "stderr", None)))

    report = json.loads(path.read_text())
    report.update(process=process, elapsed_seconds=time.monotonic() - started,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    if process["returncode"] != 0 or report["status"] != "passed":
        report["status"] = "failed"
        if report["error"] is None:
            message = process.get("error") or (f"Worker exit: {process['returncode']} "
                                               f"({process.get('signal', 'no signal')}) at {report['stage']}")
            report["error"] = {"type": "WorkerFailure", "message": message, "traceback": None}
    write_report(path, report)
    for name, stream in (("stdout", sys.stdout), ("stderr", sys.stderr)):
        if process[name]:
            print(process[name], file=stream, end="")
    print(f"{report['status']}: {path}", flush=True)
    if report["status"] != "passed":
        print(report["error"]["message"], file=sys.stderr)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new docs/MAMBA_CUDA_SMOKE*.json; defaults to a unique UTC filename")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = (args.output or DOCS / f"MAMBA_CUDA_SMOKE_{stamp}_{os.getpid()}.json").resolve()
    if path.parent != DOCS.resolve() or not path.match("MAMBA_CUDA_SMOKE*.json"):
        parser.error("--output must be a docs/MAMBA_CUDA_SMOKE*.json path")
    return worker(path) if args.worker else supervise(path)


if __name__ == "__main__":
    sys.exit(main())
