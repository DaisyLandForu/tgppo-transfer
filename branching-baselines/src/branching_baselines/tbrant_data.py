"""T-BranT supervision: typed callback records and pre-decision tree replay."""
from dataclasses import dataclass
import json

import h5py
import numpy as np


SCHEMA = "tbrant-graph-episode-v1"
NODE_DIM, MIP_DIM, VAR_DIM = 8, 53, 25
TREE_DIM = NODE_DIM + MIP_DIM + VAR_DIM
ROOT_PARENT = -1
NO_ACTION = -1
NONBRANCH_RESULTS = {"CUTOFF", "CONSADDED", "REDUCEDDOM", "SEPARATED", "DIDNOTRUN", "DIDNOTFIND"}

_ARRAYS = ("node", "mip", "candidates", "candidate_var_indices", "candidate_lp_positions", "children")
_INTS = ("callback", "scip_id", "parent_scip_id", "depth", "action")
_TEXT = ("role", "rule", "result")


@dataclass(frozen=True)
class Decision:
    """One LP callback, with an observation from before running the named rule.

    children has shape (C, 2): SCIP child number and its observed branching
    variable index. Each child belongs to scip_id. Index identity is episode
    local; the action is a zero-based row of candidates, not a SCIP index.
    """

    callback: int
    scip_id: int
    parent_scip_id: int
    depth: int
    action: int
    role: str
    rule: str
    result: str
    node: np.ndarray
    mip: np.ndarray
    candidates: np.ndarray
    candidate_var_indices: np.ndarray
    candidate_lp_positions: np.ndarray
    children: np.ndarray

    @property
    def branched(self):
        return self.result == "BRANCHED"

    def validate(self):
        if self.candidates.ndim != 2:
            raise ValueError("candidates must be a matrix")
        k = len(self.candidates)
        if self.callback < 0 or self.scip_id <= 0 or self.depth < 0:
            raise ValueError("invalid callback, SCIP node number or depth")
        if (self.depth == 0 and self.parent_scip_id != ROOT_PARENT) or (
            self.depth > 0 and self.parent_scip_id <= 0
        ):
            raise ValueError("SCIP parent number does not match root status")
        if self.role not in ("explorer", "expert") or not self.rule or k == 0:
            raise ValueError("invalid role, rule or empty candidate set")
        for name, shape in (("node", (NODE_DIM,)), ("mip", (MIP_DIM,)), ("candidates", (k, VAR_DIM))):
            a = getattr(self, name)
            if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"invalid float32 features: {name}")
        for name in ("candidate_var_indices", "candidate_lp_positions"):
            a = getattr(self, name)
            if a.dtype != np.int64 or a.shape != (k,) or (a < 0).any() or len(set(a)) != k:
                raise ValueError(f"unaligned or ambiguous candidate identity: {name}")
        if self.children.dtype != np.int64 or self.children.ndim != 2 or self.children.shape[1] != 2:
            raise ValueError("children must be int64 with shape [child count, 2]")
        if self.branched:
            if not 0 <= self.action < k or not len(self.children):
                raise ValueError("BRANCHED requires a candidate row and observed children")
            ids, variables = self.children.T
            if (ids <= 0).any() or len(set(ids)) != len(ids) or (ids == self.scip_id).any():
                raise ValueError("invalid or duplicate child node number")
            if not (variables == self.candidate_var_indices[self.action]).all():
                raise ValueError("branch variable in child does not match candidate action")
        elif self.result not in NONBRANCH_RESULTS or self.action != NO_ACTION or len(self.children):
            raise ValueError("callback without an observed branch cannot carry an action or children")


@dataclass(frozen=True)
class GraphSnapshot:
    tree_feature: np.ndarray  # float32 [N,86], node8 | mip53 | executed candidate25
    edge_index: np.ndarray    # int64 [2,E], local row indices, both directions
    scip_ids: np.ndarray     # int64 [N], maps row -> original SCIP node number
    parent_scip_ids: np.ndarray  # int64 [N], same ordering; -1 denotes root


class History:
    """Insert successful LP branches in callback order, after taking the snapshot."""

    def __init__(self):
        self.rows = {}
        self.parents = []
        self.features = []
        self.edges = []
        self.created_children = {}
        self.next_callback = 0
        self.root_id = None

    def snapshot(self):
        return GraphSnapshot(
            np.asarray(self.features, dtype=np.float32).reshape(-1, TREE_DIM),
            np.asarray(self.edges, dtype=np.int64).reshape(-1, 2).T,
            np.asarray(list(self.rows), dtype=np.int64),
            np.asarray(self.parents, dtype=np.int64),
        )

    def append(self, record):
        record.validate()
        if record.callback != self.next_callback:
            raise ValueError("missing or out-of-order LP callback")
        self.next_callback += 1
        current, parent = record.scip_id, record.parent_scip_id
        if current in self.rows:
            raise ValueError("callback at a previously branched node; restart or unsupported rebranch")
        if parent == ROOT_PARENT:
            if self.root_id is not None and self.root_id != current:
                raise ValueError("multiple SCIP roots in one replay")
            self.root_id = current
        elif self.created_children.get(current) != (parent, record.depth):
            raise ValueError("node was not created by the recorded parent at the previous depth")
        if not record.branched:
            return
        row = len(self.rows)
        if parent != ROOT_PARENT:
            parent_row = self.rows[parent]
            self.edges.extend(((row, parent_row), (parent_row, row)))
        self.rows[current] = row
        self.parents.append(parent)
        self.features.append(np.concatenate((record.node, record.mip, record.candidates[record.action])))
        for child in record.children[:, 0]:
            if child in self.created_children or child in self.rows:
                raise ValueError("SCIP child number reused")
            self.created_children[child] = (current, record.depth + 1)


def supervision_samples(records):
    """Use the same nontrivial-history and multi-candidate filter as the upstream converter."""
    history = History()
    for record in records:
        eligible = record.branched and record.role == "expert" and len(record.candidates) > 1 and bool(history.rows)
        graph = history.snapshot() if eligible else None
        history.append(record)
        if eligible:
            yield record, graph


def write_episode(path, records, metadata):
    """Save an isolated episode. History is stored once as a sequence of decisions."""
    history = History()
    with h5py.File(path, "x") as archive:
        archive.attrs["schema"] = SCHEMA
        archive.attrs["metadata_json"] = json.dumps(metadata, allow_nan=False, sort_keys=True)
        callbacks = archive.create_group("callbacks")
        for record in records:
            history.append(record)
            group = callbacks.create_group(str(record.callback))
            for name in _INTS + _TEXT:
                group.attrs[name] = getattr(record, name)
            for name in _ARRAYS:
                group.create_dataset(name, data=getattr(record, name))
        archive.attrs["sealed"] = True


def read_episode(path):
    history, records = History(), []
    with h5py.File(path, "r") as archive:
        if archive.attrs.get("schema") != SCHEMA or not archive.attrs.get("sealed", False):
            raise ValueError("unknown or incomplete T-BranT episode")
        metadata = json.loads(archive.attrs["metadata_json"])
        callbacks = archive["callbacks"]
        for index in range(len(callbacks)):
            group = callbacks[str(index)]
            ids = {name: group.attrs[name] for name in _INTS}
            if any(not isinstance(value, np.int64) for value in ids.values()):
                raise ValueError("callback, SCIP IDs, depth and action must be stored as int64")
            record = Decision(**{name: int(value) for name, value in ids.items()},
                              **{name: group.attrs[name] for name in _TEXT},
                              **{name: group[name][()] for name in _ARRAYS})
            history.append(record)
            records.append(record)
    return metadata, records


def write_upstream_h5(path, samples):
    """Export selected (Decision, GraphSnapshot) pairs to dataset_h5_graph's float32 layout."""
    with h5py.File(path, "x") as archive:
        dataset = archive.create_dataset("dataset", (len(samples),), dtype=h5py.vlen_dtype(np.float32))
        for i, (record, graph) in enumerate(samples):
            integers = [record.action, record.candidates.size, graph.tree_feature.size, graph.edge_index.shape[1]]
            if max(integers + [int(graph.edge_index.max()) if graph.edge_index.size else 0]) > 2**24:
                raise ValueError("graph exceeds the exact integer range of the upstream float32 format")
            dataset[i] = np.concatenate((
                np.asarray([record.action], dtype=np.float32), record.node, record.mip,
                np.asarray([record.candidates.size], dtype=np.float32), record.candidates.ravel(),
                np.asarray([graph.tree_feature.size], dtype=np.float32), graph.tree_feature.ravel(),
                np.asarray([graph.edge_index.shape[1]], dtype=np.float32), graph.edge_index.ravel(),
            ))
