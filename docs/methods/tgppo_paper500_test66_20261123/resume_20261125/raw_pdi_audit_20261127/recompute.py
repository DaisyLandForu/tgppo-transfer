#!/usr/bin/env python3
"""Reproduce fixed500 tables from the verified projection and pinned author workbooks.

With --raw-index and --task-manifest, first rebuild the projection from the original JSON.
Uses only the Python standard library. Does not import or call SCIP.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SEEDS = set(range(5))
LABELS = dict(native="relpscost", b0_new_s11="B0", mlp_s11="MLP", mlp_bc_s11="MLP+BC")
PDI = "primalDualIntegral"
MID = "pdi_horizon_midpoint"
STOP = "pdi_native_complete_at_stop"
NATIVE = "pdi_native_raw_before_flush"
FIELDS = ("label instance solver_seed nnodes status proof_completed scip_solve_time "
          f"{PDI} {NATIVE} {STOP} {MID} result_path result_sha256").split()
WORKBOOKS = {
    "easy": ("finished_instances.xlsx", "2912c915b35b60a17ebefff96cbb54326f7defd07a8691e9e1842dc249da5b45"),
    "hard": ("timelimit_instances.xlsx", "6055363ce9f65ac46e71075bd82faff9f7950193c506efcdd42d1a9686d4c22b"),
}
METHODS = {"brant", "ltbrant", "pscost", "random", "relpscost", "tbrant", "tree", "tgppo"}
PROOFS = {"optimal", "infeasible"}
GROUPS = ("official_excel", "status_reclassified")
UNCLASSIFIED = "opm2-z7-s2"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def csv_out(out, file, rows, fields=None):
    with (out / file).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def task_key(row):
    return row["label"], row["instance"], int(row["solver_seed"])


def read_originals(index, task_manifest):
    plan = {task_key(r): r["job_id"] for r in read_csv(task_manifest)}
    assert len(plan) == 1320
    records, size, indexed_proof_differences = [], 0, 0
    for row in read_csv(index):
        label, instance, seed = key = task_key(row)
        path = Path(row["result_path"])
        data = path.read_bytes()
        size += len(data)
        assert sha(data) == row["result_sha256"], path
        raw = json.loads(data)
        assert (raw["instance_name"], raw["solver_seed"], raw["job_id"]) == (instance, seed, plan[key]), path
        assert raw["episode_id"] == raw["job_id"] and path.stem == plan[key], path
        assert raw["valid"] and raw["task_terminal"] and raw["mode"] == ("native" if label == "native" else "eval"), path
        assert raw["time_limit_seconds"] == raw["pdi_horizon_seconds"] == 3600, path
        assert raw["pdi_horizon_lower"] <= raw[MID] <= raw["pdi_horizon_upper"], path
        assert type(raw["proof_completed"]) is bool, path
        assert (int(row["nnodes"]), float(row["scip_solve_time"]), float(row["pdi"])) == (
            raw["nnodes"], raw["scip_solve_time"], raw[MID]), path
        indexed_proof = raw["proof_completed"] and raw["scip_solve_time"] <= 3600
        assert (row["proof_completed"] == "True") == indexed_proof, path
        indexed_proof_differences += raw["proof_completed"] != indexed_proof
        records.append(dict(label=label, instance=instance, **{f: raw[f] for f in FIELDS[2:-2]},
                            result_path=str(path), result_sha256=row["result_sha256"]))
    assert {task_key(r) for r in records} == set(plan)
    return records, dict(raw_rows_sha256=sha(index.read_bytes()),
                         task_manifest_sha256=sha(task_manifest.read_bytes()),
                         original_jsons=len(records), original_json_bytes=size,
                         raw_proof_flags_differing_from_index=indexed_proof_differences)


def read_projection(path):
    records = read_csv(path)
    for r in records:
        for field in ("solver_seed", "nnodes"):
            r[field] = int(r[field])
        for field in ("scip_solve_time", PDI, NATIVE, STOP, MID):
            r[field] = float(r[field])
        assert r["proof_completed"] in ("True", "False")
        r["proof_completed"] = r["proof_completed"] == "True"
    return records


def load_author():
    rows, original = [], {}
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    for group, (filename, checksum) in WORKBOOKS.items():
        path = HERE / "author" / filename
        assert sha(path.read_bytes()) == checksum, path
        with ZipFile(path) as archive:
            names = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            strings = []
            if "xl/sharedStrings.xml" in archive.namelist():
                strings = ["".join(x.itertext()) for x in
                           ET.fromstring(archive.read("xl/sharedStrings.xml"))]
            for line, row in enumerate(names.findall(f"./{ns}sheetData/{ns}row"), 1):
                values = []
                for cell in row:
                    if cell.get("t") == "inlineStr":
                        value = "".join(cell.find(f"{ns}is").itertext())
                    else:
                        value = cell.findtext(f"{ns}v")
                        if cell.get("t") == "s":
                            value = strings[int(value)]
                    values.append(value)
                if line == 1:
                    assert values == ["Instance", "Policy", "Seed", "Status", "Nnodes", "Gap", "Integral"]
                    continue
                inst, method, seed, status, nodes, gap, integral = values
                assert original.setdefault(inst, group) == group
                rows.append(dict(instance=inst, method=method, solver_seed=int(seed), status=status,
                                 nnodes=int(nodes), gap=float(gap), raw_pdi=float(integral),
                                 proof_completed=status in PROOFS, workbook=filename, excel_row=line))
    assert Counter(original.values()) == {"easy": 33, "hard": 32}
    assert len(rows) == 2600
    assert {r["method"] for r in rows} == METHODS
    assert {(r["instance"], r["method"], r["solver_seed"]) for r in rows} == {
        (i, m, s) for i in original for m in METHODS for s in SEEDS}
    assert {r["status"] for r in rows} <= PROOFS | {"timelimit", "unknown"}
    by_instance = defaultdict(list)
    for r in rows:
        by_instance[r["instance"]].append(r)
    assignments = []
    for inst in sorted(set(original) | {UNCLASSIFIED}):
        relevant = [r for r in by_instance[inst] if r["method"] != "random"]
        issues = [r for r in relevant if not r["proof_completed"]]
        assignments.append(dict(instance=inst, official_excel=original.get(inst, "unclassified"),
                                status_reclassified=("unclassified" if not relevant
                                                     else "hard" if issues else "easy"),
                                author_nonrandom_tasks=len(relevant),
                                author_nonrandom_proofs=len(relevant) - len(issues),
                                author_nonrandom_timelimit=sum(r["status"] == "timelimit" for r in issues),
                                author_nonrandom_unknown=sum(r["status"] == "unknown" for r in issues),
                                nonproof_method_seed_status=";".join(
                                    f"{r['method']}:{r['solver_seed']}:{r['status']}" for r in issues)))
    assert Counter(a["status_reclassified"] for a in assignments) == {
        "easy": 40, "hard": 25, "unclassified": 1}
    return rows, assignments


def sgm(values, shift=0):
    values = list(values)
    assert all(math.isfinite(x) and x >= 0 for x in values)
    if shift == 0 and 0 in values:
        return 0.0
    return math.exp(mean(math.log(x + shift) for x in values)) - shift


def metrics(rows, local):
    raw = sgm(r["raw_pdi"] for r in rows)
    corrected = sgm(r["corrected_pdi"] for r in rows) if local else None
    proved = sum(r["proof_completed"] for r in rows)
    return dict(tasks=len(rows), nodes_sgm_shift100=sgm((r["nnodes"] for r in rows), 100),
                raw_pdi_sgm_shift0=raw, corrected_pdi_sgm_shift0=corrected,
                raw_pdi_arithmetic_mean=mean(r["raw_pdi"] for r in rows),
                corrected_pdi_arithmetic_mean=mean(r["corrected_pdi"] for r in rows) if local else None,
                proof_count=proved, proof_rate=proved / len(rows),
                proof_within_3600_count=sum(r["proof_completed"] and r["scip_solve_time"] <= 3600
                                            for r in rows) if local else None)


def score(actual, reference):
    return "tie" if actual == reference else "win" if actual < reference else "loss"


def pdi_diff(rows):
    diffs = [r[MID] - r[PDI] for r in rows]
    raw_sgm = sgm(r[PDI] for r in rows)
    corrected_sgm = sgm(r[MID] for r in rows)
    return dict(tasks=len(rows), raw_pdi_sgm=raw_sgm, corrected_pdi_sgm=corrected_sgm,
                corrected_minus_raw_sgm=corrected_sgm - raw_sgm,
                corrected_minus_raw_sgm_percent=100 * (corrected_sgm / raw_sgm - 1) if raw_sgm else None,
                completed_at_stop_sgm=sgm(r[STOP] for r in rows),
                raw_pdi_arithmetic_mean=mean(r[PDI] for r in rows),
                corrected_pdi_arithmetic_mean=mean(r[MID] for r in rows),
                mean_corrected_minus_raw=mean(diffs), min_corrected_minus_raw=min(diffs),
                max_corrected_minus_raw=max(diffs), max_abs_delta=max(map(abs, diffs)),
                corrected_higher=sum(x > 0 for x in diffs), corrected_lower=sum(x < 0 for x in diffs),
                corrected_equal=sum(x == 0 for x in diffs), raw_before_flush_mismatch=sum(r[PDI] != r[NATIVE] for r in rows),
                mean_tail_at_stop=mean(r[STOP] - r[NATIVE] for r in rows))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=HERE)
    args.add_argument("--raw-index", type=Path)
    args.add_argument("--task-manifest", type=Path)
    opts = args.parse_args()
    assert bool(opts.raw_index) == bool(opts.task_manifest)
    out = opts.out
    out.mkdir(parents=True, exist_ok=True)
    authors, assignments = load_author()
    if opts.raw_index:
        local, receipt = read_originals(opts.raw_index, opts.task_manifest)
    else:
        local = read_projection(HERE / "fixed500_raw_pdi.csv")
    instances = {a["instance"] for a in assignments}
    assert len(local) == len({r["result_path"] for r in local}) == len({r["result_sha256"] for r in local}) == 1320
    assert {task_key(r) for r in local} == {(l, i, s) for l in LABELS for i in instances for s in SEEDS}
    for r in local:
        assert r[PDI] == r[NATIVE] <= r[STOP]
        assert all(math.isfinite(r[f]) and r[f] >= 0 for f in (PDI, MID, STOP, "scip_solve_time", "nnodes"))
    local.sort(key=task_key)
    csv_out(out, "fixed500_raw_pdi.csv", local, FIELDS)
    if opts.raw_index:
        receipt["fixed500_raw_pdi_sha256"] = sha((out / "fixed500_raw_pdi.csv").read_bytes())
        (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    csv_out(out, "author_rows.csv", authors)
    csv_out(out, "instance_groups.csv", assignments)
    csv_out(out, "unclassified_opm2-z7-s2.csv", [r for r in local if r["instance"] == UNCLASSIFIED], FIELDS)
    all_runs = defaultdict(list)
    for r in authors:
        all_runs["author", r["method"], r["instance"]].append(r)
    for r in local:
        all_runs["local", LABELS[r["label"]], r["instance"]].append(
            dict(r, raw_pdi=r[PDI], corrected_pdi=r[MID]))
    by_instance = {k: metrics(v, k[0] == "local") for k, v in all_runs.items()}
    csv_out(out, "instance_metrics.csv", [
        dict(source=s, method=m, instance=i, **v) for (s, m, i), v in sorted(by_instance.items())])
    diffs = [dict(scheme="all", difficulty="all", method=m, **pdi_diff([r for r in local if r["label"] == label]))
             for label, m in LABELS.items()]
    csv_out(out, "unclassified_summary.csv", [
        dict(method=m, **metrics(all_runs["local", m, UNCLASSIFIED], True))
        for m in LABELS.values()])
    delta_rows = [dict(label=r["label"], instance=r["instance"], solver_seed=r["solver_seed"],
                       completed_minus_raw=r[STOP] - r[PDI], corrected_minus_completed=r[MID] - r[STOP],
                       corrected_minus_raw=r[MID] - r[PDI],
                       corrected_minus_raw_percent=100 * (r[MID] / r[PDI] - 1) if r[PDI] else None)
                  for r in local]
    csv_out(out, "local_pdi_task_differences.csv", delta_rows)
    wins = []
    for scheme in GROUPS:
        summary = []
        for group, primary in (("easy", "nodes_sgm_shift100"), ("hard", "raw_pdi_sgm_shift0")):
            names = sorted(a["instance"] for a in assignments if a[scheme] == group)
            for source, methods in (("author", sorted(METHODS)), ("local", LABELS.values())):
                for method in methods:
                    data = [r for i in names for r in all_runs[source, method, i]]
                    aggregate = metrics(data, source == "local")
                    for baseline in ("author", "local"):
                        comparisons = [(primary, primary)]
                        if group == "hard" and source == baseline == "local":
                            comparisons += [("corrected_pdi_sgm_shift0", "corrected_pdi_sgm_shift0")]
                        for metric, base_metric in comparisons:
                            outcomes = Counter()
                            for i in names:
                                value = by_instance[source, method, i][metric]
                                ref = by_instance[baseline, "relpscost", i][base_metric]
                                outcome = score(value, ref)
                                outcomes[outcome] += 1
                                wins.append(dict(scheme=scheme, difficulty=group, source=source, method=method,
                                                 reference_source=baseline, instance=i, metric=metric,
                                                 method_sgm=value, relpscost_sgm=ref, outcome=outcome))
                            if baseline == source:
                                for outcome in ("win", "tie", "loss"):
                                    prefix = "" if metric == primary else "corrected_pdi_"
                                    aggregate[prefix + {"win": "wins", "tie": "ties", "loss": "losses"}[outcome] + "_vs_relpscost"] = outcomes[outcome]
                                aggregate[prefix + "win_rate_vs_relpscost"] = outcomes["win"] / len(names)
                    for k in ("corrected_pdi_wins_vs_relpscost", "corrected_pdi_ties_vs_relpscost",
                              "corrected_pdi_losses_vs_relpscost", "corrected_pdi_win_rate_vs_relpscost"):
                        aggregate.setdefault(k, None)
                    summary.append(dict(difficulty=group, source=source, method=method, instances=len(names),
                                        primary_metric=primary, **aggregate))
            for label, method in LABELS.items():
                subset = [r for r in local if r["label"] == label and r["instance"] in names]
                diffs.append(dict(scheme=scheme, difficulty=group, method=method, **pdi_diff(subset)))
        fields = list(dict.fromkeys(k for r in summary for k in r))
        csv_out(out, "summary_" + scheme + ".csv", summary, fields)
    csv_out(out, "wins_by_instance.csv", wins)
    win_groups = defaultdict(Counter)
    for r in wins:
        key = tuple(r[k] for k in ("scheme", "difficulty", "source", "method", "reference_source", "metric"))
        win_groups[key][r["outcome"]] += 1
    csv_out(out, "win_rates.csv", [
        dict(zip(("scheme", "difficulty", "source", "method", "reference_source", "metric"), k),
             wins=v["win"], ties=v["tie"], losses=v["loss"], instances=sum(v.values()),
             win_rate=v["win"] / sum(v.values())) for k, v in sorted(win_groups.items())])
    csv_out(out, "local_pdi_differences.csv", diffs)
    time_rows = []
    for method in sorted(METHODS):
        for status in sorted({r["status"] for r in authors if r["method"] == method}):
            vals = [r["raw_pdi"] for r in authors if r["method"] == method and r["status"] == status]
            time_rows.append(dict(method=method, status=status, tasks=len(vals),
                                  maximum_integral=max(vals), integral_above_360000=sum(v > 360000 for v in vals),
                                  min_solve_seconds_if_native_percent_seconds=max(vals) / 100))
    csv_out(out, "author_time_evidence.csv", time_rows)
    pigeon = []
    for r in authors:
        if r["instance"] == "pigeon-10":
            assert r["status"] == "timelimit"
            # Same-sign bounds: convert SCIP's min-denominator gap to the max-denominator gap.
            # The quotient is a scale diagnostic; it would equal elapsed time only at constant gap.
            final_percent_gap = 100 * r["gap"] / (1 + r["gap"])
            pigeon.append(dict(method=r["method"], solver_seed=r["solver_seed"], status=r["status"],
                               excel_row=r["excel_row"], raw_pdi=r["raw_pdi"], final_scip_gap=r["gap"],
                               estimated_final_percent_gap=final_percent_gap,
                               pdi_divided_by_final_percent_gap_seconds=(r["raw_pdi"] / final_percent_gap
                                                                       if final_percent_gap else None)))
    assert len(pigeon) == 40
    csv_out(out, "author_pigeon10_time_check.csv", pigeon)


if __name__ == "__main__":
    main()
