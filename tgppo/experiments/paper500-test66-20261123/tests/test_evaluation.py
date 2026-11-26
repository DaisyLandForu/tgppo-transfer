"""Coverage, recovery and statistical-unit checks; zero SCIP optimization."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import common as c
import analyze


def fake_row(spec,pdi=100.):
    key = str(c.TRAINING_SEEDS[spec['label']])+':'+spec['canonical_sampling_job_id']
    return dict(job_id=spec['job_id'],instance_name=spec['instance'],solver_seed=spec['solver_seed'],
        mode='native' if spec['label']=='native' else 'eval',valid=True,
        time_limit_seconds=3600,address_space_limit_bytes=c.task_resources(spec['instance'])['address_space_limit_bytes'],
        worker_cpu_complete=True,cuda_initialized=False,pdi_horizon_lower=pdi-1,pdi_horizon_midpoint=pdi,
        pdi_horizon_upper=pdi+1,scip_solve_time=100.,optimize_wall_seconds=101.,worker_wall_seconds=102.,
        nnodes=4,proof_completed=True,cpu_affinity=[0,1,2,3],cohort_id='fake',label=spec['label'],
        sampling_seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16),
        measurement_version='native-pdi-snapshot-horizon-v2',pdi_horizon_seconds=3600,
        callback_seconds=dict(actor=.002,critic=0),branch_count=0 if spec['label']=='native' else 2,
        result_path='/synthetic/'+spec['job_id']+'.json',result_sha256='synthetic-only')


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.specs = c.specs(0)[:4]
        self.env = dict(stack={'cpu':'a'},host='node-a',cores=[0,1,2,3],workers=4)

    def tearDown(self):
        self.temp.cleanup()

    def attempt(self,name,specs,env=None,pdi=100.):
        env = env or self.env
        path = self.folder/'attempts'/name
        c.write(path/'manifest.json',dict(plan_sha256=c.sha(c.PACKAGE/'plan.json'),
            cohort_id=c.fingerprint(env)[:24],environment=env,
            tasks=[dict(job_id=s['job_id'],spec=s) for s in specs]))
        for spec in specs:
            c.write(path/'raw'/(spec['job_id']+'.json'),fake_row(spec,pdi))
        return path

    def test_full_matrix_and_shard_coverage(self):
        tasks = [s for shard in c.SHARDS for s in c.specs(shard)]
        self.assertEqual([440]*3,[len(c.specs(s)) for s in c.SHARDS])
        self.assertEqual(1320,len({t['job_id'] for t in tasks}))
        self.assertEqual(1320,len({(t['label'],t['instance'],t['solver_seed']) for t in tasks}))
        self.assertEqual(set(range(5)),{t['solver_seed'] for t in tasks})

    def test_same_action_stream_and_distinct_solver_streams(self):
        self.assertEqual(1,len({s['canonical_sampling_job_id'] for s in self.specs}))
        a = next(s for s in c.specs(0) if s['label']=='mlp_s11' and s['solver_seed']==0)
        b = next(s for s in c.specs(0) if s['label']=='mlp_s11' and s['solver_seed']==1)
        self.assertNotEqual(fake_row(a)['sampling_seed'],fake_row(b)['sampling_seed'])

    def test_wrong_solver_or_action_stream_rejected(self):
        row = fake_row(self.specs[0]); row['solver_seed']=4
        with self.assertRaises(AssertionError): c.validate_row(row,self.specs[0])
        row = fake_row(self.specs[0]); row['sampling_seed']+=1
        with self.assertRaises(AssertionError): c.validate_row(row,self.specs[0])

    def test_same_cohort_partial_resume(self):
        self.attempt('001',self.specs[:3])
        self.assertFalse(c.scan(0,self.folder)[0])
        self.attempt('002',self.specs[3:])
        self.assertEqual(1,len(c.scan(0,self.folder)[0]))

    def test_cross_machine_partial_rows_never_mixed(self):
        self.attempt('001',self.specs[:3])
        other=dict(self.env,host='node-b')
        self.attempt('002',self.specs[3:],other)
        self.assertFalse(c.scan(0,self.folder)[0])
        self.attempt('003',self.specs,other)
        self.assertEqual(1,len(c.scan(0,self.folder)[0]))

    def test_solver_panels_recover_independently(self):
        self.attempt('001',c.specs(0)[:5])
        panels,_=c.scan(0,self.folder)
        self.assertEqual(1,len(panels))
        self.assertEqual(0,next(iter(panels))[1])

    def test_first_valid_result_not_best_result(self):
        self.attempt('001',self.specs,pdi=100.)
        self.attempt('002',self.specs,pdi=10.)
        panels,_=c.scan(0,self.folder)
        self.assertTrue(all(r['pdi_horizon_midpoint']==100 for r in next(iter(panels.values()))))

    def test_invalid_rows_and_watchdogs_are_not_legal_timeouts(self):
        path=self.attempt('001',self.specs)
        row=fake_row(self.specs[0]);row.update(valid=False,status='watchdog_timeout')
        c.write(path/'raw'/(self.specs[0]['job_id']+'.json'),row)
        self.assertFalse(c.scan(0,self.folder)[0])

    def test_large_instance_serial_and_resources(self):
        self.assertEqual(1,c.task_resources('mspp16',8)['workers'])
        self.assertEqual(24*1024**3,c.task_resources('mspp16')['address_space_limit_bytes'])
        self.assertEqual(8,c.task_resources('blend2',8)['workers'])
        self.assertEqual(6*1024**3,c.task_resources('blend2',8)['address_space_limit_bytes'])

    def test_increment_comparisons_are_seed11_and_paired(self):
        pairs=analyze.paired([fake_row(s) for s in self.specs])
        self.assertEqual(6,len(pairs))
        for row in pairs:
            if row['reference']!='native':
                self.assertEqual(11,c.TRAINING_SEEDS[row['method']])
                self.assertEqual(11,c.TRAINING_SEEDS[row['reference']])
        rows=[fake_row(s) for s in self.specs];rows[0]['cohort_id']='different'
        with self.assertRaises(AssertionError): analyze.paired(rows)

    def test_five_repeats_remain_one_instance(self):
        rows=[fake_row(s) for s in c.specs(0)[:20]]
        result=analyze.instance_statistics(rows)
        self.assertEqual(4,len(result))
        self.assertEqual({5},{r['tasks'] for r in result})
        self.assertEqual({1},{r['instances'] for r in result})
        self.assertEqual(0,analyze.sgm([0.,10.]))
        self.assertAlmostEqual(5.,analyze.sgm([5.,5.],100))

    def test_full_summarizer_and_no_early_ranking(self):
        docs=self.folder/'docs'
        docs.mkdir()
        with mock.patch.object(analyze,'DOCS',docs),mock.patch.object(analyze,'scan',return_value=({},{})):
            self.assertFalse(analyze.summarize()['complete'])
            self.assertFalse((docs/'summary.csv').exists())
        def complete(shard):
            panels={}
            for s in c.specs(shard):panels.setdefault(c.panel_key(s),[]).append(fake_row(s))
            return panels,{}
        with mock.patch.object(analyze,'DOCS',docs),mock.patch.object(analyze,'scan',side_effect=complete):
            self.assertTrue(analyze.summarize()['complete'])
            result=c.read(docs/'results.json')
            self.assertEqual(1320,result['tasks'])
            self.assertTrue(all(t['tasks']==330 for t in result['summary']))
            self.assertEqual(12,len(result['paper_dominance']))


if __name__=='__main__':
    unittest.main(verbosity=2)
