"""Audit and copy the three fixed500 Actor exports. Never train or solve."""
import gc
import shutil
from common import BASE, NEW, CURVES, PACKAGE, ROOT, RUN, read, sha, write, verify


def main():
    import torch
    from project import runtime as rt
    torch.set_num_threads(1)
    models, snapshots = [], []
    target = RUN / 'frozen'
    target.mkdir(parents=True, exist_ok=True)
    for variant in ('b0', 'mlp', 'mlp_bc'):
        label = ('b0_new' if variant == 'b0' else variant) + '_s11'
        folder = ROOT / 'tgppo/runs/paper-device-resume-20261116/gpu/training' / (variant+'-s11')
        state, summary = read(folder/'state.json'), read(folder/'summary.json')
        assert state['status'] == 'training_complete' and summary['training_complete']
        source, checkpoint = folder/'actor-0500.pt', folder/'episode-0500.pt'
        actor_sha, checkpoint_sha = sha(source), sha(checkpoint)
        payload = rt.read_checkpoint(source, allow_actor_only=True)
        config, provenance = payload['config'], payload['provenance']
        assert payload['schema_version'] == 'actor-only-v1'
        assert provenance['progress']['next_episode'] == 500 and provenance['progress']['phase'] == 'ready'
        assert state['next_episode'] == summary['episodes'] == summary['next_episode'] == 500
        assert summary['actor_sha256'] == actor_sha and summary['checkpoint_sha256'] == checkpoint_sha
        assert config['experiment'] == ('paper-trainmode-20261108' if variant == 'b0' else 'paper-aligned-20261106')
        assert config['variant'] == variant and config['server_training_seed'] == 11
        assert config['task_time_limit'] == 3600 and config['optimizer'] == 'AdamW'
        assert config['actor_kind'] == ('b0' if variant == 'b0' else 'mlp')
        assert config['expert_pretraining'] == ('bc' if variant == 'mlp_bc' else 'none')
        assert config['learner_device'] == 'cuda'
        assert checkpoint_sha == provenance['checkpoint_sha256']
        full = rt.read_checkpoint(checkpoint)
        assert full['config'] == config and full['progress'] == provenance['progress']
        assert full['actor'].keys() == payload['actor'].keys()
        assert all(torch.equal(v, full['actor'][k]) for k, v in payload['actor'].items())
        finite = {part: all(bool(torch.isfinite(v).all()) for v in full[part].values()) for part in ('actor', 'critic')}
        assert all(finite.values()) and full['memory']['num_transitions'] == 0
        assert full['policy_version'] == full['update_counter']
        frozen = target/(label+'-actor-0500.pt')
        if not frozen.exists():
            shutil.copyfile(source, frozen)
            frozen.chmod(0o444)
        assert sha(frozen) == actor_sha == sha(source) and sha(checkpoint) == checkpoint_sha
        continuation = read(folder/'device_continuation.json')
        models.append(dict(label=label, variant=variant, training_seed=11, episode=500,
            source_actor=str(source.relative_to(ROOT)), checkpoint=str(checkpoint.relative_to(ROOT)),
            checkpoint_sha256=checkpoint_sha, frozen_actor=str(frozen.relative_to(ROOT)),
            actor_sha256=actor_sha, configuration_sha256=payload['config_sha256'], configuration=config,
            progress=provenance['progress'], actor_update_mode='train' if variant == 'b0' else 'eval',
            effective_update_dropout=0.05 if variant == 'b0' else 0.0,
            device_continuation=continuation, actor_parameters=sum(v.numel() for v in full['actor'].values())))
        snapshots.append(dict(variant=variant, path=str(folder.relative_to(ROOT.parent)),
            checkpoint_sha256=checkpoint_sha, progress=full['progress'], policy_version=full['policy_version'],
            update_counter=full['update_counter'], memory_transitions=0, finite=finite,
            device='cuda', actor_kind=config['actor_kind'], actor_parameters=models[-1]['actor_parameters'],
            critic_parameters=sum(v.numel() for v in full['critic'].values()), state=state,
            completed_epoch=source.stat().st_mtime, milestones=sorted(p.name for p in folder.glob('actor-*.pt'))))
        del payload, full
        gc.collect()
    for rel in ('project/policy/actor.py', 'project/policy/critic.py', 'project/policy/modules.py',
                'project/policy/light_actor.py', 'project/environment/environment.py', 'project/brancher/brancher.py'):
        assert sha(BASE/'code'/rel) == sha(NEW/'code'/rel)
    old = read(PACKAGE.with_name('paper200-test66-20261113')/'plan.json')
    items = sorted(old['instances'], key=lambda i: __import__('hashlib').sha256(('paper500-seed11-v1:'+i['name']).encode()).hexdigest())
    ordinary = [i for i in items if i['name'] != 'mspp16']
    instances = []
    for index, i in enumerate(ordinary):
        shard = 0 if index < 22 else 1 if index < 44 else 2
        instances.append(dict(i, shard=shard))
    instances += [dict(i, shard=2) for i in items if i['name'] == 'mspp16']
    p = dict(authorized=True, experiment=PACKAGE.name, episodes=500, training_seeds=[11],
        solver_seeds=list(range(5)), labels=['native']+[m['label'] for m in models], total_tasks=1320,
        time_limit_seconds=3600, watchdog_seconds=4200, models=models, instances=instances,
        canonical_test66_sha256=old['canonical_test66_sha256'],
        author_subset_audit_sha256=sha(BASE/'docs/author_subset_audit.json'),
        selection='Fixed500; no checkpoint or instance selection using test outcomes',
        authorization='User requested full evaluation of completed seed11 models in three manual Custom jobs',
        eligible_increment_comparisons=[['mlp_s11','b0_new_s11','structure_seed11'],
            ['mlp_bc_s11','mlp_s11','BC_seed11'], ['mlp_bc_s11','b0_new_s11','combined_seed11']],
        historical_test_exposure=True, reuse_old_evaluation_results=False, total_wall_limit_seconds=None,
        partition='Fixed salted name hash; 22 instances per job; all methods/seeds stay in same shard',
        resume_pairing_unit='instance x solver_seed x all4 methods within a single environment cohort',
        preparation_uses_no_latest=True)
    if (PACKAGE/'plan.json').exists():
        assert read(PACKAGE/'plan.json') == p, 'Do not overwrite a frozen plan'
    else:
        write(PACKAGE/'plan.json', p)
    write(CURVES/'CHECKPOINT_SNAPSHOT.json', snapshots)
    print(verify(release=False), flush=True)


if __name__ == '__main__':
    main()
