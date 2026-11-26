"""Read native Mamba trajectories and write the upstream TreeGate IL format."""
from pathlib import Path

import h5py
import numpy as np


NODE_DIM, MIP_DIM, VAR_DIM = 8, 53, 25
STATE_DIM = NODE_DIM + MIP_DIM
VLEN_FLOAT = h5py.vlen_dtype(np.dtype("float32"))
MAX_FLAT_SIZE = 2**24  # The upstream float32 row header must store integer lengths exactly.


def _arrays(source):
    names = ("states", "candidates", "counts", "actions")
    if set(source) != set(names):
        raise ValueError(f"expected datasets {names}, found {sorted(source)}")
    states, candidates, counts, actions = (source[name] for name in names)
    if not all(isinstance(x, h5py.Dataset) for x in (states, candidates, counts, actions)):
        raise ValueError("trajectory fields must be HDF5 datasets")
    if states.ndim != 2 or states.shape[1] != STATE_DIM:
        raise ValueError(f"states has shape {states.shape}, expected (T, {STATE_DIM})")
    n = states.shape[0]
    if any(x.shape != (n,) for x in (candidates, counts, actions)):
        raise ValueError(
            f"row counts disagree: states={n}, candidates={candidates.shape}, "
            f"counts={counts.shape}, actions={actions.shape}"
        )
    for name, dataset, dtype in (
        ("states", states, np.dtype("float32")),
        ("counts", counts, np.dtype("int32")),
        ("actions", actions, np.dtype("int64")),
    ):
        if dataset.dtype != dtype:
            raise ValueError(f"{name} dtype is {dataset.dtype}, expected {dtype}")
    if h5py.check_vlen_dtype(candidates.dtype) != np.dtype("float32"):
        raise ValueError("candidates must be variable-length float32")
    return states, candidates, counts, actions


def audit_trajectory(path):
    """Validate every row, reporting failures without skipping or fixing them."""
    failures = dict.fromkeys((
        "nonpositive_candidate_count", "candidate_count_too_large_for_export",
        "negative_action", "action_at_or_above_count", "candidate_length_mismatch",
        "nonfinite_node_features", "nonfinite_mip_features", "nonfinite_candidate_features",
    ), 0)
    with h5py.File(path, "r") as source:
        states, candidates, counts, actions = _arrays(source)
        counts = counts[:]
        actions = actions[:]
        n = len(states)
        invalid_count = (counts <= 0) | (counts > MAX_FLAT_SIZE // VAR_DIM)
        invalid_action = (actions < 0) | (actions >= counts)
        failures["nonpositive_candidate_count"] = int((counts <= 0).sum())
        failures["candidate_count_too_large_for_export"] = int((counts > MAX_FLAT_SIZE // VAR_DIM).sum())
        failures["negative_action"] = int((actions < 0).sum())
        failures["action_at_or_above_count"] = int((actions >= counts).sum())
        valid = ~(invalid_count | invalid_action)
        for start in range(0, n, 256):
            stop = min(start + 256, n)
            finite = np.isfinite(states[start:stop])
            for key, features in (
                ("nonfinite_node_features", finite[:, :NODE_DIM]),
                ("nonfinite_mip_features", finite[:, NODE_DIM:]),
            ):
                bad = ~features.all(axis=1)
                failures[key] += int(bad.sum())
                valid[start:stop] &= ~bad
            for idx, row in enumerate(candidates[start:stop], start):
                if row.shape != (int(counts[idx]) * VAR_DIM,):
                    failures["candidate_length_mismatch"] += 1
                    valid[idx] = False
                if not np.isfinite(row).all():
                    failures["nonfinite_candidate_features"] += 1
                    valid[idx] = False
        return {
            "rows_checked": n,
            "rows_passed": int(valid.sum()),
            "rows_failed": int((~valid).sum()),
            "single_candidate_rows": int((valid & (counts == 1)).sum()),
            "training_eligible_rows": int((valid & (counts > 1)).sum()),
            "candidate_rows": int(counts[valid].sum(dtype=np.int64)),
            "candidate_count_min": int(counts[valid].min()) if valid.any() else None,
            "candidate_count_max": int(counts[valid].max()) if valid.any() else None,
            "action_min": int(actions[valid].min()) if valid.any() else None,
            "action_max": int(actions[valid].max()) if valid.any() else None,
            "rows_by_failure": failures,
        }


def _record(state, flat, count, action):
    # The upstream loader stores the number of floats, not the number of candidates.
    length = int(count) * VAR_DIM
    if (not 0 < length <= MAX_FLAT_SIZE or flat.shape != (length,)
            or not 0 <= action < count):
        raise ValueError(f"candidate length {flat.shape}, count {count}, action {action} disagree")
    if not (np.isfinite(state).all() and np.isfinite(flat).all()):
        raise ValueError("nonfinite features")
    return np.concatenate((np.array([action], dtype=np.float32), state,
                           np.array([length], dtype=np.float32), flat))


def convert_trajectory(source_path, output_path, *, step=None):
    """Write nontrivial decisions in original order; optionally export one raw step.

    The caller selects trajectories by instance before conversion. The writer
    exclusively creates a new file and never modifies the source or an existing
    output. As in the upstream exporter, single-candidate rows are not used.
    """
    output_path = Path(output_path)
    created = False
    try:
        with h5py.File(source_path, "r") as source:
            states, candidates, counts, actions = _arrays(source)
            if step is None:
                rows = range(len(counts))
                n_output = int((counts[:] > 1).sum())
            elif 0 <= step < len(counts) and counts[step] > 1:
                rows = [step]
                n_output = 1
            else:
                raise ValueError(f"step {step} is out of range or has fewer than two candidates")
            if not n_output:
                raise ValueError("trajectory has no multi-candidate rows")
            with h5py.File(output_path, "x") as output:
                created = True
                dataset = output.create_dataset("dataset", (n_output,), dtype=VLEN_FLOAT)
                i = 0
                for idx in rows:
                    count = counts[idx]
                    record = _record(states[idx], candidates[idx], count, actions[idx])
                    if count > 1:
                        dataset[i] = record
                        i += 1
    except BaseException:
        if created:
            output_path.unlink()
        raise
    return n_output
