"""Frozen500, training seed11, full66 x solver0..4. No solve on import."""
import hashlib
import json
import math
from pathlib import Path
import uuid

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]
BASE = ROOT / 'tgppo/experiments/paper-aligned-20261106'
NEW = ROOT / 'tgppo/experiments/paper-trainmode-20261108'
RUN = ROOT / 'tgppo/runs/paper500-test66-20261123'
DOCS = ROOT / 'docs/methods/tgppo_paper500_test66_20261123'
CURVES = ROOT / 'docs/methods/tgppo_seed11_final500_20261123'
TRAINING_SEEDS = {'native': 0, 'b0_new_s11': 11, 'mlp_s11': 11, 'mlp_bc_s11': 11}
LABELS = tuple(TRAINING_SEEDS)
SHARDS = tuple(range(3))
SOLVER_SEEDS = tuple(range(5))
TIME_LIMIT = 3600
WATCHDOG = 4200
TOTAL = 1320


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def plan():
    return read(PACKAGE / 'plan.json')


def selected(shard):
    if shard not in SHARDS:
        raise ValueError('shard must be 0, 1 or 2')
    return [i for i in plan()['instances'] if i['shard'] == shard]


def task_resources(name, workers=4):
    if workers not in (4, 8):
        raise ValueError('workers must be 4 or 8')
    large = name == 'mspp16'
    return dict(workers=1 if large else workers,
        address_space_limit_bytes=(24 if large else 6)*1024**3,
        watchdog_seconds=WATCHDOG, phase='large_serial' if large else 'ordinary')


def specs(shard):
    tasks = []
    for index, item in enumerate(selected(shard)):
        for seed in SOLVER_SEEDS:
            offset = (index + seed) % len(LABELS)
            for label in LABELS[offset:] + LABELS[:offset]:
                tasks.append(dict(instance=item['name'], label=label, solver_seed=seed,
                    job_id='s{}-e{:04d}-{}-r{}'.format(shard, len(tasks), label, seed),
                    canonical_sampling_job_id='paper-test-{}-s{}'.format(item['name'], seed)))
    return tasks


def panel_key(spec):
    return spec['instance'], spec['solver_seed']


def verify(release=True):
    p = plan()
    assert p['authorized'] and p['episodes'] == 500 and p['solver_seeds'] == list(SOLVER_SEEDS)
    assert p['labels'] == list(LABELS) and p['total_tasks'] == TOTAL
    canonical = ROOT / 'migration/2026-10-22/server-run/test66.json'
    assert sha(canonical) == p['canonical_test66_sha256']
    names = [i['name'] for i in p['instances']]
    assert len(names) == len(set(names)) == 66 and set(names) == set(read(canonical))
    assert not set(names) & set(read(BASE / 'configs/protocol.json')['train'])
    assert [len(selected(s)) for s in SHARDS] == [22, 22, 22]
    all_specs = [t for s in SHARDS for t in specs(s)]
    assert len(all_specs) == len({t['job_id'] for t in all_specs}) == TOTAL
    assert len({(t['instance'], t['label'], t['solver_seed']) for t in all_specs}) == TOTAL
    for package in (BASE, NEW):
        r = read(package / 'docs/release.json')
        assert r['passed']
        for name, digest in r['files'].items():
            assert sha(package / name) == digest, ('Frozen training package changed', name)
        for name, digest in r['inputs'].items():
            assert sha(ROOT / name) == digest, ('Frozen input changed', name)
        for name, digest in read(package / 'docs/protected_sources.json').items():
            assert sha(ROOT / name) == digest, ('Protected source changed', name)
    assert {m['label']: m['training_seed'] for m in p['models']} == {k: v for k, v in TRAINING_SEEDS.items() if k != 'native'}
    assert sha(BASE / 'docs/author_subset_audit.json') == p['author_subset_audit_sha256']
    for m in p['models']:
        assert m['episode'] == m['progress']['next_episode'] == 500
        assert sha(ROOT / m['frozen_actor']) == sha(ROOT / m['source_actor']) == m['actor_sha256']
    for i in p['instances']:
        assert sha(ROOT / i['path']) == i['sha256']
    if release:
        r = read(PACKAGE / 'release.json')
        assert r['passed']
        for name, digest in r['files'].items():
            assert sha(PACKAGE / name) == digest, ('Evaluation package changed', name)
    return dict(models=3, training_seed=11, instances=66, solver_seeds=list(SOLVER_SEEDS),
                tasks=TOTAL, training_packages_unchanged=True)


def validate_row(row, spec):
    if not row.get('valid'):
        return False
    expected_mode = 'native' if spec['label'] == 'native' else 'eval'
    assert row['job_id'] == spec['job_id'] and row['mode'] == expected_mode
    assert row['instance_name'] == spec['instance'] and row['solver_seed'] == spec['solver_seed']
    key = str(TRAINING_SEEDS[spec['label']]) + ':' + spec['canonical_sampling_job_id']
    assert row['sampling_seed'] == int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    assert row['time_limit_seconds'] == row['pdi_horizon_seconds'] == TIME_LIMIT
    assert row['measurement_version'] == 'native-pdi-snapshot-horizon-v2'
    assert row['address_space_limit_bytes'] == task_resources(spec['instance'])['address_space_limit_bytes']
    assert row['worker_cpu_complete'] and not row['cuda_initialized']
    for key in ('pdi_horizon_lower', 'pdi_horizon_midpoint', 'pdi_horizon_upper',
                'scip_solve_time', 'optimize_wall_seconds', 'worker_wall_seconds', 'nnodes'):
        assert math.isfinite(row[key]) and row[key] >= 0, (key, row.get(key))
    assert row['pdi_horizon_lower'] <= row['pdi_horizon_midpoint'] <= row['pdi_horizon_upper']
    assert row.get('fallback_action_count', 0) == 0
    if expected_mode == 'eval':
        assert row['callback_seconds']['critic'] == 0
    return True


def scan(shard, folder=None):
    """First valid rows; four-method instance/solver panels never cross cohorts."""
    folder = Path(folder) if folder is not None else RUN / ('shard-' + str(shard))
    expected = {s['job_id']: s for s in specs(shard)}
    cohorts = {}
    for attempt in sorted((folder / 'attempts').glob('*')):
        manifest = attempt / 'manifest.json'
        if not manifest.exists():
            continue
        m = read(manifest)
        assert m['plan_sha256'] == sha(PACKAGE / 'plan.json')
        cid = m['cohort_id']
        group = cohorts.setdefault(cid, dict(rows={}, first_attempt=attempt.name, environment=m['environment']))
        assert group['environment'] == m['environment'] and fingerprint(m['environment'])[:24] == cid
        for job in m['tasks']:
            spec = expected[job['job_id']]
            assert job['spec'] == spec
            path = attempt / 'raw' / (job['job_id'] + '.json')
            if not path.exists():
                continue
            row = read(path)
            if validate_row(row, spec) and spec['job_id'] not in group['rows']:
                workers = m['environment'].get('workers', 4)
                wanted = m['environment']['cores'][:task_resources(spec['instance'], workers)['workers']]
                assert row['cpu_affinity'] == wanted
                group['rows'][spec['job_id']] = dict(row, label=spec['label'], cohort_id=cid,
                    result_path=str(path), result_sha256=sha(path))
    panels = {}
    grouped = {}
    for s in expected.values():
        grouped.setdefault(panel_key(s), []).append(s)
    for cid, group in sorted(cohorts.items(), key=lambda x: x[1]['first_attempt']):
        for key, subset in grouped.items():
            if key not in panels and all(s['job_id'] in group['rows'] for s in subset):
                panels[key] = [group['rows'][s['job_id']] for s in subset]
    return panels, cohorts
