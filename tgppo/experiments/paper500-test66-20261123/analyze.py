"""Full1320 paired summaries; solver repeats are not independent instances."""
import csv
import fcntl
import math
from collections import defaultdict
from common import (BASE, DOCS, LABELS, PACKAGE, ROOT, RUN, SHARDS, SOLVER_SEEDS,
                    TOTAL, plan, read, scan, selected, specs, panel_key, write)


def mean(values):
    return sum(values)/len(values)


def sgm(values, shift=0):
    assert values and all(v >= 0 and math.isfinite(v) for v in values)
    if shift == 0 and any(v == 0 for v in values):
        return 0.
    return math.exp(mean([math.log(v+shift) for v in values]))-shift


def proved(row):
    return bool(row['proof_completed'] and row['scip_solve_time'] <= 3600)


def statistics(rows, label):
    calls = sum(r.get('branch_count', 0) for r in rows)
    proofs = sum(proved(r) for r in rows)
    return dict(label=label, tasks=len(rows), instances=len({r['instance_name'] for r in rows}),
        mean_pdi=mean([r['pdi_horizon_midpoint'] for r in rows]),
        mean_pdi_lower=mean([r['pdi_horizon_lower'] for r in rows]),
        mean_pdi_upper=mean([r['pdi_horizon_upper'] for r in rows]),
        sgm_pdi_shift0=sgm([r['pdi_horizon_midpoint'] for r in rows]),
        sgm_nodes_shift100=sgm([r['nnodes'] for r in rows],100), proofs=proofs, proof_rate=proofs/len(rows),
        mean_optimize_seconds=mean([r['optimize_wall_seconds'] for r in rows]),
        par2=mean([r['scip_solve_time'] if proved(r) else 7200 for r in rows]), branch_calls=calls,
        actor_mean_ms=1000*sum(r.get('callback_seconds',{}).get('actor',0) for r in rows)/calls if calls else None,
        summed_worker_wall_seconds=sum(r['worker_wall_seconds'] for r in rows))


def comparisons():
    return [(a,b,e) for a,b,e in plan()['eligible_increment_comparisons']] + [
        (a,'native',a+'_vs_relpscost') for a in LABELS if a != 'native']


def paired(rows):
    idx = {(r['label'],r['instance_name'],r['solver_seed']):r for r in rows}
    keys = sorted({(r['instance_name'],r['solver_seed']) for r in rows})
    result = []
    for a,b,effect in comparisons():
        for name,seed in keys:
            aa,bb = idx[a,name,seed],idx[b,name,seed]
            assert aa['cohort_id'] == bb['cohort_id']
            result.append(dict(effect=effect,instance=name,solver_seed=seed,method=a,reference=b,
                method_pdi=aa['pdi_horizon_midpoint'],reference_pdi=bb['pdi_horizon_midpoint'],
                pdi_difference=aa['pdi_horizon_midpoint']-bb['pdi_horizon_midpoint'],
                pdi_difference_lower=aa['pdi_horizon_lower']-bb['pdi_horizon_upper'],
                pdi_difference_upper=aa['pdi_horizon_upper']-bb['pdi_horizon_lower'],
                method_proved=proved(aa),reference_proved=proved(bb),same_environment=True))
    return result


def instance_statistics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['label'],row['instance_name']].append(row)
    result = []
    for (label,name),group in sorted(groups.items()):
        assert {r['solver_seed'] for r in group} == set(SOLVER_SEEDS)
        result.append(dict(instance=name,**statistics(group,label)))
    return result


def csvwrite(path, rows):
    assert rows
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize():
    DOCS.mkdir(parents=True,exist_ok=True)
    with (DOCS/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows,missing,hardware,progress = [],[],{},[]
        for shard in SHARDS:
            panels,cohorts = scan(shard)
            rows.extend(r for values in panels.values() for r in values)
            hardware.update({cid:g['environment'] for cid,g in cohorts.items()})
            keys = sorted({panel_key(s) for s in specs(shard)})
            missing.extend(dict(shard=shard,instance=name,solver_seed=seed) for name,seed in keys if (name,seed) not in panels)
            valid = sum(max([sum((r['instance_name'],r['solver_seed']) == key for r in g['rows'].values())
                            for g in cohorts.values()] or [0]) for key in keys)
            progress.append(dict(shard=shard,complete_panels=len(panels),total_panels=len(keys),
                completed_paired_tasks=len(LABELS)*len(panels),best_cohort_valid_tasks=valid,
                total_tasks=len(specs(shard))))
        snapshot = dict(complete=not missing,requested_tasks=TOTAL,completed_paired_tasks=len(rows),
            valid_tasks=sum(s['best_cohort_valid_tasks'] for s in progress),missing_panels=missing,
            shards=progress,ranking=None if missing else 'summary.csv')
        write(DOCS/'progress.json',snapshot)
        if missing:
            print('Valid rows {}/{}; complete paired rows {}/{}. No partial ranking.'.format(
                snapshot['valid_tasks'],TOTAL,len(rows),TOTAL),flush=True)
            return snapshot
        assert len(rows) == TOTAL
        assert {(r['label'],r['instance_name'],r['solver_seed']) for r in rows} == {
            (label,i['name'],seed) for label in LABELS for i in plan()['instances'] for seed in SOLVER_SEEDS}
        table = [statistics([r for r in rows if r['label'] == label],label) for label in LABELS]
        pairs = paired(rows)
        per_instance = instance_statistics(rows)
        by_instance = {(r['label'],r['instance']):r for r in per_instance}
        audit = read(BASE/'docs/author_subset_audit.json')
        subsets = dict(all66=[i['name'] for i in plan()['instances']],
            author_easy33=audit['finished_instances.xlsx']['instances'],
            author_hard32=audit['timelimit_instances.xlsx']['instances'],
            author_unassigned=audit['missing_test_instances'])
        participation = defaultdict(list)
        for name in subsets['all66']:
            flags = [r.get('branch_count',0)>0 for r in rows if r['instance_name']==name and r['label']!='native']
            participation['common_actor' if all(flags) else 'no_actor' if not any(flags) else 'mixed'].append(name)
        effects = []
        for a,b,effect in comparisons():
            for panel,names in dict(subsets,**participation).items():
                group = [p for p in pairs if p['effect']==effect and p['instance'] in names]
                if not group:
                    continue
                m,ref = mean([p['method_pdi'] for p in group]),mean([p['reference_pdi'] for p in group])
                effects.append(dict(effect=effect,panel=panel,instances=len(names),tasks=len(group),
                    method_mean_pdi=m,reference_mean_pdi=ref,
                    relative_change_percent=100*(m/ref-1) if ref else None,
                    proof_rate_difference=mean([int(p['method_proved'])-int(p['reference_proved']) for p in group]),
                    midpoint_seed_pair_wins=sum(p['pdi_difference']<0 for p in group),
                    separated_seed_pair_wins=sum(p['pdi_difference_upper']<0 for p in group),
                    separated_seed_pair_losses=sum(p['pdi_difference_lower']>0 for p in group),
                    mean_pdi_difference_lower=mean([p['pdi_difference_lower'] for p in group]),
                    mean_pdi_difference_upper=mean([p['pdi_difference_upper'] for p in group])))
        paper = [dict(subset=subset,**statistics([r for r in rows if r['label']==label and r['instance_name'] in names],label))
                 for subset,names in subsets.items() for label in LABELS if names]
        dominance = []
        for a,b,effect in comparisons():
            for subset,metric in [('author_easy33','sgm_nodes_shift100'),('author_hard32','sgm_pdi_shift0')]:
                names = subsets[subset]
                wins = sum(by_instance[a,n][metric] < by_instance[b,n][metric] for n in names)
                ties = sum(by_instance[a,n][metric] == by_instance[b,n][metric] for n in names)
                dominance.append(dict(effect=effect,subset=subset,metric=metric,instances=len(names),
                                      wins=wins,ties=ties,losses=len(names)-wins-ties,win_rate=wins/len(names)))
        csvwrite(DOCS/'summary.csv',table)
        csvwrite(DOCS/'paired.csv',pairs)
        csvwrite(DOCS/'independent_effects.csv',effects)
        csvwrite(DOCS/'instance_metrics.csv',per_instance)
        csvwrite(DOCS/'paper_subset_metrics.csv',paper)
        csvwrite(DOCS/'paper_dominance.csv',dominance)
        csvwrite(DOCS/'raw_rows.csv',[dict(label=r['label'],instance=r['instance_name'],solver_seed=r['solver_seed'],
            cohort_id=r['cohort_id'],pdi=r['pdi_horizon_midpoint'],pdi_lower=r['pdi_horizon_lower'],
            pdi_upper=r['pdi_horizon_upper'],proof_completed=proved(r),scip_solve_time=r['scip_solve_time'],
            optimize_wall_seconds=r['optimize_wall_seconds'],nnodes=r['nnodes'],branch_count=r.get('branch_count',0),
            result_path=r['result_path'],result_sha256=r['result_sha256']) for r in rows])
        write(DOCS/'results.json',dict(complete=True,tasks=TOTAL,episodes=500,training_seeds=[11],
            solver_seeds=list(SOLVER_SEEDS),summary=table,independent_effects=effects,
            actor_participation=dict(participation),paper_subset_metrics=paper,paper_dominance=dominance,
            frozen_models=plan()['models'],environments=hardware,historical_test_exposure=True,
            test_used_for_selection=False,measurement_bounds_are_not_CI=True))
        lines = ['# seed11固定500：完整66实例×5个solver种子评测','',
            '1320/1320有效：每条件330项，三模型＋新relpscost。单次3600秒，CPU Actor-only。','',
            '| 方法 | 平均PDI↓ | 证明完成↑ | Actor决策路径ms↓ |','|---|---:|---:|---:|']
        for t in table:
            lines.append('| {} | {:.3f} | {}/330（{:.2%}） | {} |'.format(t['label'],t['mean_pdi'],t['proofs'],t['proof_rate'],
                '{:.3f}'.format(t['actor_mean_ms']) if t['actor_mean_ms'] is not None else '—'))
        lines += ['',
            '结构增量＝MLP−新B0；BC增量＝MLP＋BC−MLP；整体增量＝MLP＋BC−新B0。三者均同训练seed11。',
            '同实例、同solver种子的四方法同环境配对；换环境仅保留已完整面板，不跨环境拼接缺项。',
            'paper_subset_metrics/paper_dominance按作者固定easy33/hard32统计；缺分组opm2-z7-s2仍纳入完整66。',
            '先按实例汇总五个solver种子，再比较实例胜率；五种子不等于五份独立训练，尚无跨训练种子结论。',
            'Actor ms包含输入/检查/网络/动作路径，不是纯forward或端到端求解加速比。',
            '当前为论文主要设置＋既有标准GAE/逐episode/微批修复；不是作者最终运行产物的原样复刻。',
            '测试集有历史暴露，不按本轮结果选择checkpoint或调参。PDI上下界为测量界，非统计置信区间。',
            '共同Actor/无Actor/混合实例另列；不将未调用网络的变化归因于Actor。',
            'MLP类GPU→CPU→GPU续训来源保留；固定500不消除训练设备/随机数执行差异。',
            '全量完成后交付分析并停止，不自动训练、扩种子、换模型或追加求解。']
        (DOCS/'REPORT.md').write_text('\n'.join(lines)+'\n')
        print(str(DOCS/'REPORT.md'),flush=True)
        return snapshot
