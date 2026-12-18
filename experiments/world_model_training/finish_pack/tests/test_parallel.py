"""Partition, migration, dependency, and failure tests for the new scheduler."""
import json, os
from unittest.mock import patch
from dreamnav_finish.parallel import ParallelCoordinator
from dreamnav_finish.parallel_plan import *
import test_workflow as fixtures


# Reuse the tested fake scheduler and fixture construction, not the old
# serial-controller test cases (which still run in test_workflow.py).
class ParallelTests(fixtures.WorkflowTests):
    def setUp(self):
        super().setUp()
        def forbidden(*args, **kwargs):
            raise AssertionError('HPC refuses every scontrol mutation')
        self.scheduler.release=forbidden
        self.scheduler.dependency=forbidden
    def manager(self):
        return ParallelCoordinator(self.root,scheduler=self.scheduler,pack_root=self.pack,
                                   audit=lambda root:{'source_sha256':'unchanged'})
    def state(self):
        return json.loads((self.root/'workflow/finish-parallel/control.json').read_text())
    def finish_worker(self,task):
        j=self.worker_job(task)
        self.write('workflow/finish-parallel/stages/'+task+'.json',{'job_id':j['job_id'],'status':'complete'},True)
        self.scheduler.finish(j['job_id'])
        return j['job_id']
    def parallel_workers(self,stage):
        return [j for j in self.state()['jobs'] if j.get('stage','').startswith(stage) and j.get('role')=='worker']
    def test_all_five_gpu_lanes_queued_with_disjoint_run_assignments(self):
        self.prerequisites()
        ctl=self.begin(); state=self.tick(ctl)
        jobs=self.parallel_workers('train-')
        self.assertEqual(len(jobs),5)
        self.assertEqual({(v,s) for lane in state['training_lanes'] for v,s in lane},{(v,s) for v in VARIANTS for s in SEEDS})
        self.assertEqual(sum(map(len,state['training_lanes'])),12)
        self.assertLessEqual(max(map(len,state['training_lanes'])),3)
        successor=state['controller_job_id']
        self.assertEqual(set(self.scheduler.dependencies[successor]),{ctl}|{j['job_id'] for j in jobs})
        for j in jobs:
            self.assertIn('#SBATCH --gres=gpu:1',open(j['script']).read())
            self.assertFalse(j['held'])
            self.assertEqual(self.scheduler.dependencies[j['job_id']],[ctl])
    def test_initial_unheld_coordinator_and_repeated_start(self):
        self.prerequisites()
        jid=self.begin()
        self.assertFalse(self.scheduler.submitted[0]['held'])
        self.quiet(self.manager().start)
        self.assertEqual(len(self.scheduler.submitted),1)
        self.assertEqual(self.state()['controller_job_id'],jid)
    def test_coordinator_queue_failure_preserves_workers_and_can_resume(self):
        self.prerequisites(); ctl=self.begin()
        # Deny only the next coordinator, after the five GPU jobs are accepted.
        self.scheduler.reject_stage='-ctl-'
        self.scheduler.active[ctl]['state']='RUNNING'
        with patch.dict(os.environ,{'SLURM_JOB_ID':ctl}):
            with self.assertRaisesRegex(Exception,'Next coordinator could not be confirmed'):
                self.quiet(self.manager().tick)
        self.scheduler.finish(ctl,'FAILED')
        self.assertEqual(len(self.parallel_workers('train-')),5)
        self.assertEqual(self.state()['status'],'coordination-paused')
        self.scheduler.reject_stage=None
        self.begin(); self.tick()
        self.assertEqual(len(self.parallel_workers('train-')),5)
    def test_migrate_only_recorded_old_jobs_before_any_new_writer(self):
        self.prerequisites()
        self.original('train','102','RUNNING',worker_status='running')
        self.original('evaluate','103','PENDING',dependency='102',worker_status=None)
        self.original('quantize','104','PENDING',dependency='103',worker_status=None)
        self.scheduler.active['900']={'job_id':'900','name':'unrelated-job','state':'RUNNING','reason':''}
        self.write('workflow/finish/control.json',{'run_id':'aabbcc1122','status':'waiting','jobs':[{'job_id':'105','stage':'coordinator','role':'coordinator','job_name':'dnf-aabbcc-ctl-x','submitted_utc':'2026-12-09T00:00:00Z'}]},True)
        self.scheduler.active['105']={'job_id':'105','name':'dnf-aabbcc-ctl-x','state':'PENDING','reason':'Dependency'}
        ctl=self.begin(); state=self.tick(ctl)
        self.assertEqual(set(self.scheduler.canceled),{'102','103','104','105'})
        self.assertEqual(len(self.parallel_workers('train-')),0)
        self.assertEqual(json.loads((self.root/'workflow/finish/control.json').read_text())['status'],'stopped')
        state=self.tick()
        self.assertEqual(len(self.parallel_workers('train-')),5)
        self.assertIn('900',self.scheduler.active)
        self.assertTrue(state['migration_complete'])
    def test_keep_active_gpu_check(self):
        self.prerequisites()
        self.scheduler.active['101']={'job_id':'101','name':'dreamnav-gpu-check','state':'RUNNING','reason':''}
        ctl=self.begin(); state=self.tick(ctl)
        self.assertNotIn('101',self.scheduler.canceled)
        self.assertEqual(state['current_worker_job_ids'],['101'])
        self.assertEqual(self.parallel_workers('train-'),[])
    def test_five_lanes_finish_before_train_validation(self):
        self.prerequisites(); self.begin(); self.tick()
        for i in range(5): self.finish_worker('train-'+str(i))
        self.write('training-done','1')
        state=self.tick()
        self.assertEqual(state['current_stage'],'train-verify')
        self.assertEqual(len(self.parallel_workers('train-verify')),1)
    def test_software_failure_no_duplicate_no_later_phase(self):
        self.prerequisites(); self.begin(); self.tick()
        for i in range(1,5): self.finish_worker('train-'+str(i))
        failed=self.worker_job('train-0'); self.scheduler.finish(failed['job_id'],'FAILED')
        state=self.tick()
        self.assertFalse(state['final_outcome']['complete'])
        self.assertEqual(state['current_stage'],'export')
        self.assertEqual(len(self.parallel_workers('train-')),5)
    def test_timeout_with_progress_requeues_only_failed_lane(self):
        self.prerequisites(); self.begin(); state=self.tick()
        for i in range(1,5): self.finish_worker('train-'+str(i))
        job=self.worker_job('train-0'); v,s=state['training_lanes'][0][0]
        self.write(str(FULL/v/f'seed{s}'/'resume_position.json'),{'iteration':250},True)
        self.scheduler.finish(job['job_id'],'TIMEOUT')
        state=self.tick()
        self.assertEqual(len(self.parallel_workers('train-')),6)
        self.assertEqual(state['retry_counts']['train-0'],1)
        self.assertEqual(len(self.parallel_workers('train-1')),1)
    def test_capacity_rejection_keeps_accepted_workers(self):
        self.prerequisites(); self.scheduler.reject_stage='train-3'; self.begin(); state=self.tick()
        self.assertEqual(len(self.parallel_workers('train-')),3)
        self.assertEqual(state['current_stage'],'train')
        for i in range(3): self.finish_worker('train-'+str(i))
        self.scheduler.reject_stage=None; self.tick()
        self.assertEqual(len(self.parallel_workers('train-')),5)
    def test_parallel_plan_after_completed_training_and_evaluation(self):
        self.prerequisites(training=True,evaluation=True); self.begin(); state=self.tick()
        self.assertEqual(state['current_stage'],'train-verify')
        self.finish_worker('train-verify'); state=self.tick()
        self.assertEqual(state['current_stage'],'quantization-check')
        self.finish_worker('parallel-quant-check'); self.tick()
        self.finish_worker('quant-prepare'); state=self.tick()
        self.assertEqual(state['current_stage'],'quantization-models')
        self.assertEqual(len(self.parallel_workers('quant-model-')),3)
        for i in range(3): self.finish_worker('quant-model-'+str(i))
        state=self.tick(); self.assertEqual(state['current_stage'],'quantization-flights')
        self.assertEqual(len(self.parallel_workers('quant-flight-')),5)
        for i in range(5): self.finish_worker('quant-flight-'+str(i))
        state=self.tick(); self.assertEqual(state['current_stage'],'quantization-merge')
    def test_development_and_confirmation_barriers(self):
        self.prerequisites(training=True); self.begin(); self.tick(); self.finish_worker('train-verify'); self.tick()
        self.finish_worker('development-prepare'); state=self.tick()
        self.assertEqual(state['current_stage'],'development')
        self.assertEqual(len(self.parallel_workers('dev-')),5)
        for i in range(5): self.finish_worker('dev-'+str(i))
        state=self.tick(); self.assertEqual(state['current_stage'],'freeze')
        self.finish_worker('freeze'); state=self.tick()
        self.assertEqual(state['current_stage'],'confirmation')
        self.assertEqual(len(self.parallel_workers('confirm-')),5)
        for i in range(5): self.finish_worker('confirm-'+str(i))
        state=self.tick(); self.assertEqual(state['current_stage'],'evaluation-merge')

# Suppress inherited serial-controller tests in this subclass.
for _name in list(fixtures.WorkflowTests.__dict__):
    if _name.startswith('test_') and _name not in ParallelTests.__dict__:
        setattr(ParallelTests,_name,None)


def test_disjoint_partition():
    for items,expected in ((development_keys(),120),(confirmation_keys(),12),(flight_keys(range(1460000,1460050)),150)):
        groups=[shard(items,i) for i in range(5)]
        assert sum(map(len,groups))==expected
        assert set().union(*map(set,groups))==set(items)
        assert max(map(len,groups))-min(map(len,groups))<=1


def test_completed_runs_excluded_from_training_partition():
    rows=[{'variant':v,'seed':s,'complete':s==0,'last_saved_update':18000 if s==0 else (12000 if s==1 else 0)} for s in SEEDS for v in VARIANTS]
    groups=training_lanes(rows)
    assert sum(map(len,groups))==8
    assert all(s!=0 for group in groups for _,s in group)
