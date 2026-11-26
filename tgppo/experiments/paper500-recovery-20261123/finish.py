"""Finish the frozen 500-episode evaluation, with a single high-memory panel retry."""
import argparse
import fcntl
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time

import analyze
import common
import runner

TARGET = ('neos-4722843-widden', 0)
HIGHMEM_RUN = common.RUN / 'memory-recovery-20261125' / 'shard-0'
TAIL_RUN = common.RUN / 'parallel-tail-20261125' / 'shard-2'
TAIL_SEEDS = (3, 4)
TAIL_INSTANCE = 'mspp16'
COMBINED_DOCS = common.DOCS / 'resume_20261125'
STANDARD_RESOURCES = common.task_resources


def highmem_resources(name, workers=4):
    # Use the existing large-task settings; only the target panel can enter this run.
    if name == TARGET[0]:
        return STANDARD_RESOURCES('mspp16', workers)
    return STANDARD_RESOURCES(name, workers)


def highmem_fingerprint(environment):
    # runner.evaluate calls this once on its environment dict before writing the
    # manifest. Distinguish the resource policy even on identical host/cores.
    environment['resource_policy'] = 'shard0-target-panel-24gib-serial'
    return common.fingerprint(environment)


def highmem_scan(shard):
    # The sealed scanner validates real resource values. Load a separate instance
    # for the isolated retry so the original 6 GiB rows keep their original checks.
    spec = importlib.util.spec_from_file_location('fixed500_highmem_common', common.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.task_resources = highmem_resources
    panels, cohorts = module.scan(shard, folder=HIGHMEM_RUN)
    for group in cohorts.values():
        if group['environment'].get('resource_policy') != 'shard0-target-panel-24gib-serial':
            raise ValueError('Missing high-memory resource identity')
        if any((row['instance_name'], row['solver_seed']) != TARGET for row in group['rows'].values()):
            raise ValueError('Unexpected task in the isolated memory recovery directory')
    return panels, cohorts


def scan(shard):
    panels, cohorts = common.scan(shard)
    if shard == 2:
        for seed in TAIL_SEEDS:
            extra, new_cohorts = common.scan(shard, folder=TAIL_RUN / ('seed-' + str(seed)))
            key = (TAIL_INSTANCE, seed)
            if set(extra) - {key} or cohorts.keys() & new_cohorts.keys():
                raise ValueError('Unexpected parallel recovery panel or overlapping cohort')
            for group in new_cohorts.values():
                env = group['environment']
                if (env.get('resource_policy') != 'mspp16-parallel-seed-panel' or
                        env.get('lane_solver_seed') != seed or len(env['cores']) != 1 or
                        any((row['instance_name'], row['solver_seed']) != key
                            for row in group['rows'].values())):
                    raise ValueError('Unexpected parallel seed/core identity')
            if key in extra:
                panels.setdefault(key, extra[key])
            cohorts.update(new_cohorts)
        return panels, cohorts
    if shard != 0:
        return panels, cohorts
    repaired, new_cohorts = highmem_scan(shard)
    if set(repaired) - {TARGET} or cohorts.keys() & new_cohorts.keys():
        raise ValueError('Unexpected recovered panel or overlapping resource identities')
    # Prefer any complete original panel; never fill holes from another cohort.
    for key, rows in repaired.items():
        panels.setdefault(key, rows)
    cohorts.update(new_cohorts)
    return panels, cohorts


def active(shard):
    path = common.RUN / ('shard-' + str(shard)) / 'execution.lock'
    if not path.exists():
        return False
    with path.open('r') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def configure_summary():
    analyze.scan = scan
    analyze.DOCS = COMBINED_DOCS
    runner.scan = scan


def run(shard, workers, parallel_tail=False):
    folder = common.RUN / ('shard-' + str(shard))
    folder.mkdir(parents=True, exist_ok=True)
    # Share the original lock even when writing recovery attempts elsewhere.
    with (folder / 'execution.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Shard {} still holds the execution lock. Stop the original job and wait.'.format(shard))
        if shard == 0:
            panels, _ = scan(shard)
            missing = {common.panel_key(s) for s in common.specs(shard)} - set(panels)
            if not missing:
                analyze.summarize()
                return
            if missing != {TARGET}:
                raise ValueError('This retry is scoped to {}'.format(TARGET))
            runner.task_resources = highmem_resources
            runner.fingerprint = highmem_fingerprint
            HIGHMEM_RUN.mkdir(parents=True, exist_ok=True)
            runner.evaluate(shard, HIGHMEM_RUN, workers=workers)
        elif parallel_tail:
            run_parallel_tail(workers)
        else:
            runner.evaluate(shard, folder, workers=workers)


def distinct_cores(count):
    """Choose different physical cores from this container's allowed CPU set."""
    selected, seen = [], set()
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path('/sys/devices/system/cpu') / ('cpu' + str(cpu)) / 'topology/thread_siblings_list'
        siblings = path.read_text().strip()
        if siblings not in seen:
            seen.add(siblings)
            selected.append(cpu)
        if len(selected) == count:
            return selected
    raise RuntimeError('Could not reserve {} distinct CPU cores'.format(count))


def run_lane(seed, cpu, workers):
    # Isolate configuration patches in this lane's process. Reuse the frozen
    # solver, worker, input checks, time limit, and standard large-task budget.
    import server
    original_preflight = server.preflight

    def preflight(root, config, device):
        info = original_preflight(root, config, device)
        if cpu not in info['allowed_cpus']:
            raise RuntimeError('Designated CPU no longer in job affinity')
        return dict(info, allowed_cpus=[cpu])

    def lane_fingerprint(env):
        env.update(resource_policy='mspp16-parallel-seed-panel', lane_solver_seed=seed)
        return common.fingerprint(env)

    def lane_scan(shard):
        # Count just this panel for the frozen evaluator's completion check.
        panel, cohorts = scan(shard)
        key = (TAIL_INSTANCE, seed)
        return {key: panel[key]} if key in panel else {}, cohorts

    server.preflight = preflight
    runner.fingerprint = lane_fingerprint
    runner.scan = lane_scan
    runner.selected = lambda shard: [
        item for item in common.selected(shard) if item['name'] == TAIL_INSTANCE]
    runner.specs = lambda shard: [
        spec for spec in common.specs(shard) if common.panel_key(spec) == (TAIL_INSTANCE, seed)]
    runner.SOLVER_SEEDS = (seed,)
    folder = TAIL_RUN / ('seed-' + str(seed))
    folder.mkdir(parents=True, exist_ok=True)
    print('mspp16 solver seed {}: serial four-method panel pinned to CPU {}'.format(seed, cpu), flush=True)
    runner.evaluate(2, folder, workers=workers)


def run_parallel_tail(workers):
    if workers != 8:
        raise ValueError('Request 8 CPU, 64 GiB and pass --workers 8 for the parallel tail')
    panels, _ = scan(2)
    missing = {common.panel_key(s) for s in common.specs(2)} - set(panels)
    if missing - {(TAIL_INSTANCE, s) for s in TAIL_SEEDS}:
        raise ValueError('Parallel tail requires all earlier panels to be complete')
    seeds = [s for s in TAIL_SEEDS if (TAIL_INSTANCE, s) in missing]
    if not seeds:
        analyze.summarize()
        return
    cpus = distinct_cores(len(seeds))
    # Parent holds the primary shard lock throughout. Children do not share
    # result paths and each lane retains its own serial ordering and CPU affinity.
    lanes = []
    stopped = []

    def forward(signum, _frame):
        stopped.append(signum)
        for proc in lanes:
            if proc.is_alive():
                os.kill(proc.pid, signum)

    handlers = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        ctx = multiprocessing.get_context('fork')
        for seed, cpu in zip(seeds, cpus):
            if stopped:
                break
            proc = ctx.Process(target=run_lane, args=(seed, cpu, workers))
            proc.start()
            lanes.append(proc)
            if stopped and proc.is_alive():
                os.kill(proc.pid, stopped[-1])
        # Poll instead of joining one lane indefinitely so both can be reaped.
        while any(proc.is_alive() for proc in lanes):
            time.sleep(.5)
        for proc in lanes:
            proc.join()
        result = analyze.summarize()
        if stopped or len(lanes) != len(seeds) or any(proc.exitcode != 0 for proc in lanes):
            raise RuntimeError('Parallel tail ended early; valid results retained for explicit --resume')
        if any(x['shard'] == 2 for x in result['missing_panels']):
            raise RuntimeError('Shard 2 still has incomplete panels')
    finally:
        for proc in lanes:
            if proc.is_alive():
                proc.terminate()
            proc.join()
            proc.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status', 'summarize'))
    parser.add_argument('--shard', type=int, choices=(0, 2))
    parser.add_argument('--workers', type=int, choices=(4, 8), default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--parallel-tail', action='store_true', help='run mspp16 seeds 3 and 4 in separate single-core lanes')
    args = parser.parse_args()
    if args.command == 'run' and (args.shard is None or not args.resume):
        parser.error('run requires --shard 0|2 and --resume')
    if args.parallel_tail and (args.command != 'run' or args.shard != 2 or args.workers != 8):
        parser.error('--parallel-tail requires run --shard 2 --workers 8 --resume')
    common.verify()
    configure_summary()
    if args.command == 'run':
        run(args.shard, args.workers, args.parallel_tail)
    else:
        result = analyze.summarize()
        result['active_shards'] = [s for s in common.SHARDS if active(s)]
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
