"""Resumable five-lane Slurm coordination, with migration of older serial jobs.

One coordinator only owns scheduling. All science workers have disjoint output
paths; shared spec/report publication is performed by a single barrier worker.
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime,timezone,timedelta
import os
from pathlib import Path
import shlex
import subprocess
import sys
from . import workflow as w
from .archive import atomic_json, collect_archive, read_json, file_sha256, utc_now
from .parallel_plan import (PHASES,TASKS,FULL,QUANT,SEEDS,VARIANTS,LANES,training_lanes,
                            training_paths,development_keys,confirmation_keys,flight_keys,shard,lane_number)


class ParallelCoordinator(w.Coordinator):
    def __init__(self, project, **kwargs):
        super().__init__(project, **kwargs)
        self.directory=self.root/'workflow/finish-parallel'
        self.path=self.directory/'control.json'
        self.legacy_path=self.root/'workflow/finish/control.json'

    def initialize(self, create=True):
        super().initialize(create=create)
        if self.state.get('parallel_version') not in (None,1):
            raise w.WorkflowError('Unknown parallel automation version')
        if 'parallel_version' not in self.state:
            self.state.update(parallel_version=1,parallel_plan=[[p,list(t)] for p,t in PHASES],done_phases=[],retiring=[])
            if create: self.save()

    def old_control(self):
        return read_json(self.legacy_path,{})

    def legacy_records(self):
        old=self.old_control()
        jobs=old.get('jobs',[])
        if not isinstance(jobs,list): raise w.WorkflowError('Invalid old controller job records')
        records={str(j['job_id']):j for j in self.original_records()+jobs}
        for j in records.values(): w._require_job_id(j['job_id'])
        return list(records.values())

    def all_records(self):
        out={str(j['job_id']):j for j in self.legacy_records()+self.state.get('jobs',[])}
        return list(out.values())

    def refresh(self,*args,**kwargs):
        # Old controller receipts must not be silently lost during the switch.
        old=self.old_control()
        if old.get('pending_submission'):
            raise w.WorkflowError('Older automation has an unresolved submission receipt; resolve it before migration.')
        result=super().refresh(*args,**kwargs)
        old_prefix='dnf-'+str(old.get('run_id',''))[:6]+'-'
        # super.refresh filters active entries to known old jobs, original names,
        # or our own prefix; explicitly recheck any old-prefix untracked job
        # using the raw queue when an old controller exists (migration only).
        if old.get('run_id') and not self.state.get('migration_complete') and kwargs.get('check_untracked',True):
            raw=self.scheduler.snapshot([], (datetime.now(timezone.utc)-timedelta(days=30)).strftime('%Y-%m-%d'))
            tracked={str(j['job_id']) for j in self.all_records()}
            bad=[j for jid,j in raw['active'].items() if j.get('name','').startswith(old_prefix) and jid not in tracked]
            if bad: raise w.WorkflowError('Unrecorded old controller job active: '+str(bad[0]['job_id']))
        return result

    def _script(self,stage,role):
        if role=='coordinator' or stage in ('setup','gpu-check'):
            return super()._script(stage,role)
        if stage not in TASKS: raise w.WorkflowError('Unknown task '+stage)
        if stage.startswith('train-') and stage!='train-verify':
            partition,cpus,memory,duration,gpu=self.runner.RESOURCES['train']
        else:
            partition,cpus,memory,gpu=self.runner.CPU_PARTITION,4,'12G',False
            duration='16:00:00' if stage.startswith(('dev-','confirm-','quant-flight-')) else ('04:00:00' if stage.startswith('quant-model-') else '02:00:00')
        lines=['#!/usr/bin/env bash','#SBATCH --account='+self.runner.ACCOUNT,'#SBATCH --partition='+partition,
               '#SBATCH --cpus-per-task='+str(cpus),'#SBATCH --mem='+memory,'#SBATCH --time='+duration]
        if gpu: lines.append('#SBATCH --gres=gpu:1')
        lines+=['set -euo pipefail','unset PYTHONPATH PYTHONHOME','export PYTHONUNBUFFERED=1',
                'export PYTHONDONTWRITEBYTECODE=1']
        if not gpu: lines+=['export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1']
        lines+=['cd -- '+shlex.quote(str(self.root)),
                'exec bash '+shlex.quote(str(self.pack/'finish.sh'))+' work --stage '+shlex.quote(stage)+' --project '+shlex.quote(str(self.root)), '']
        return '\n'.join(lines),partition

    def task_marker(self,task):
        return self.directory/'stages'/(task+'.json')

    def latest(self,stage):
        # Only the original setup/GPU check are adopted as task receipts. Old
        # serial train/evaluate/quantize jobs must never be mistaken for lanes.
        return super().latest(stage)

    def task_done(self,task):
        if task in ('setup','gpu-check'):
            return super().complete(task)
        job=self.latest(task)
        if not job: return False
        marker=w._safe_read(self.task_marker(task),{})
        rec=self.scheduler_record(job)
        state=w.normalized_state(rec.get('state'))
        if state!='COMPLETED': return False
        if rec.get('exit_code') not in (None,'','0:0'): return False
        return marker.get('job_id')==str(job['job_id']) and marker.get('status')=='complete'

    def progress(self,task):
        try:
            if task.startswith('train-') and task!='train-verify':
                paths=training_paths(self.root,self.state['training_lanes'][lane_number(task)])
                return sum(18000 if w._safe_read(p/'run.json',{}).get('complete') else int(w._safe_read(p/'resume_position.json',{}).get('iteration',0)) for p in paths)
            if task.startswith('dev-'):
                return sum((self.root/FULL/'evaluation/development'/v/f'seed{s}'/c/'metrics.json').is_file() for v,s,c in shard(development_keys(),lane_number(task)))
            if task.startswith('confirm-'):
                return sum((self.root/FULL/'evaluation/confirmation'/v/f'seed{s}'/kind/'metrics.json').is_file() for v,s in shard(confirmation_keys(),lane_number(task)) for kind in ('selected','final'))
            if task.startswith('quant-model-'):
                seed=lane_number(task)
                return int(w._safe_read(self.directory/'progress'/f'qat-{seed}.json',{}).get('saved_update',0)) + 2001*int((self.root/QUANT/'benchmarks'/f'seed{seed}.json').is_file())
            if task.startswith('quant-flight-'):
                return sum((self.root/QUANT/'flights'/f'seed{s}_course{c}.json').is_file() for s,c in shard(flight_keys(range(1460000,1460050)),lane_number(task)))
        except (OSError,ValueError,KeyError,TypeError): return 0
        return 0

    def wait_group(self,jobs,successor,phase,release=True):
        # No holds or post-submission edits: submit the next coordinator with
        # its complete afterany barrier at the end of the current tick.
        ids=list(dict.fromkeys(str(j['job_id']) for j in jobs))
        for job in jobs:
            observed=self.snapshot.get('active',{}).get(str(job['job_id']),{}) if self.snapshot else {}
            if job.get('held') or (release and 'JobHeld' in observed.get('reason','')):
                raise w.WorkflowError('Existing held worker requires inspection; not releasing or duplicating job '+str(job['job_id']))
        successor['dependency']=list(dict.fromkeys([str(self.current_job)]+ids))
        self.state.update(status='waiting',current_stage=phase,current_worker_job_ids=ids,coordinator_errors=0)
        self.save()
        self.event('Parallel barrier planned',stage=phase,job_ids=ids)

    def _successor(self):
        return {'job_id':None,'dependency':[str(self.current_job)]}

    def _queue_next(self,plan):
        # The current coordinator is still running and owns the scheduling
        # lock. Workers and successor can only start after it exits. A fresh
        # snapshot removes jobs that ended while the barrier was planned.
        if self.state.get('status') in ('complete','stopped','archive-failed'):
            return
        current=str(self.current_job)
        try:
            self.refresh()
            # A timeout after Slurm accepted a successor may have left the
            # receipt in the journal. Never create a second successor.
            existing=[j for j in self.state['jobs'] if j.get('role')=='coordinator' and str(j.get('predecessor'))==current]
            if len(existing)>1:
                raise w.WorkflowError('Multiple successor receipts; refusing duplicate scheduling')
            if existing:
                record=existing[0]
            else:
                deps=[current]+[jid for jid in plan['dependency'] if jid!=current and jid in self.snapshot['active']]
                record=self.submit('coordinator','coordinator',after=list(dict.fromkeys(deps)),begin='now+1minute',predecessor=current)
            self.state.setdefault('successors',{})[current]=record['job_id']
            self.state['controller_job_id']=record['job_id']
            self.save()
            self.event('Parallel barrier queued',stage=self.state.get('current_stage'),job_ids=record['dependency'],coordinator_job_id=record['job_id'])
        except Exception as error:
            # Keep accepted workers and all scientific data. If sbatch or the
            # journal is unavailable, do not claim unattended scheduling is
            # healthy. The start command can reconcile and restart the chain.
            self.state.update(status='coordination-paused',error=str(error))
            self.save()
            raise w.WorkflowError('Next coordinator could not be confirmed: '+str(error)+'; run dreamnav_parallel.sh start after checking status.') from error

    def migrate(self,successor):
        if self.state.get('migration_complete'): return True
        old=self.old_control()
        if not self.state.get('migration_started'):
            # We hold the same project lock as the old queue helper/controller.
            # Persist the plan before cancelling anything. Retire only jobs
            # identified by the two existing DreamNav job journals.
            tracked={str(j['job_id']):j for j in self.legacy_records()}
            own_ids={str(j['job_id']) for j in self.state.get('jobs',[])}
            retire=[]
            for jid,item in self.snapshot['active'].items():
                if jid in own_ids or jid not in tracked: continue
                j=tracked[jid]
                if j.get('stage') in ('setup','gpu-check') and j.get('role','worker')=='worker': continue
                if j.get('stage') not in w.ORIGINAL_STAGES+('coordinator','export','quantization-check','quantize-static-qat'):
                    raise w.WorkflowError('Unrecognized older active task '+str(j))
                expected=j.get('job_name') or 'dreamnav-'+j['stage']
                if item.get('name')!=expected:
                    raise w.WorkflowError('Job ID/name mismatch; will not cancel '+jid)
                retire.append({'job_id':jid,'stage':j['stage'],'name':expected,'initial_state':item.get('state')})
            if any(j['stage']=='train' and j['initial_state']=='RUNNING' for j in retire):
                for v in VARIANTS:
                    for seed in SEEDS:
                        name=self.root/FULL/v/f'seed{seed}'/'run.json'
                        try:
                            value=json.loads(name.read_text())
                        except (OSError,ValueError):
                            continue
                        if value.get('variant')==v and value.get('seed')==seed:
                            atomic_json(self.directory/'migration-metadata'/v/f'seed{seed}.json',value)
            atomic_json(self.directory/'legacy-control-before-migration.json',old)
            self.state['retiring']=retire
            self.state['migration_started']=True
            self.save()
        if old and old.get('status') not in ('complete','stopped','archive-failed'):
            old.update(status='stopped',error='Superseded by the parallel completion pack; original outputs preserved.',superseded_utc=utc_now())
            atomic_json(self.legacy_path,old)
        waiting=[]; unknown=[]
        for j in self.state['retiring']:
            jid=j['job_id']; actual=self.snapshot['active'].get(jid)
            if actual:
                if actual.get('name')!=j['name']: raise w.WorkflowError('Migration job name changed: '+jid)
                if w.normalized_state(actual.get('state')) not in ('COMPLETING','COMPLETED','CANCELLED') and not j.get('cancel_requested'):
                    try:
                        self.scheduler.cancel_invalid_pending(jid)
                    except w.SchedulerError:
                        # Retry/reconcile the queue on the next coordinator.
                        raise
                    j['cancel_requested']=utc_now(); self.save()
                    print('Retiring old serial job',jid,j['stage'],flush=True)
                waiting.append(j)
            elif w.normalized_state(self.snapshot['accounting'].get(jid,{}).get('state')) not in w.TERMINAL:
                unknown.append(j)
        if waiting:
            self.wait_group(waiting,successor,'retiring-old-serial-jobs',release=False)
            return False
        if unknown:
            for j in unknown: self._defer_unknown('retiring-old-serial-jobs',j,successor)
            return False
        self.state['migration_complete']=True; self.save()
        self.event('Migration complete; no retired serial writers remain')
        return True

    def phase_tasks(self,phase,tasks):
        if phase=='train':
            if 'training_lanes' not in self.state:
                self.state['training_lanes']=training_lanes(self.runner.training_progress()); self.save()
                print('Five GPU work lists:',self.state['training_lanes'],flush=True)
            return tuple(t for t in tasks if self.state['training_lanes'][lane_number(t)])
        if phase in ('development-prepare','development','freeze','confirmation','evaluation-merge') and self.runner.evaluation_complete():
            return ()
        if phase=='development' and (self.root/FULL/'frozen_study.json').is_file(): return ()
        if phase.startswith('quantization') and phase!='quantization-check' and (self.root/QUANT/'results.json').is_file():
            # Validate in quantization-merge before claiming completion; do
            # not start any writers if a prior completed result already exists.
            if phase!='quantization-merge': return ()
        return tasks

    def task_active(self,task):
        # Only adopt original setup and GPU-check jobs, not retired serial workers.
        if task in ('setup','gpu-check'): return self.active_stage(task)
        own={str(j['job_id']):j for j in self.state.get('jobs',[]) if j.get('stage')==task and j.get('role')=='worker'}
        active=[dict(own[jid],scheduler=a) for jid,a in self.snapshot['active'].items() if jid in own]
        if len(active)>1: raise w.WorkflowError('Multiple active workers for '+task)
        return active[0] if active else None

    def schedule_phase(self,phase,tasks,successor):
        active=[]; todo=[]; errors=[]; uncertain=[]
        for task in tasks:
            job=self.task_active(task)
            if job:
                if self._clear_impossible(job): uncertain.append(job)
                else: active.append(job)
                continue
            if self.task_done(task): continue
            previous=self.latest(task)
            if previous:
                rec=self.scheduler_record(previous); st=w.normalized_state(rec.get('state'))
                if st not in w.TERMINAL:
                    uncertain.append(previous); continue
                if task in ('setup','gpu-check'):
                    allowed,reason=self._retry_allowed(task,previous,rec)
                else:
                    limit=8 if task.startswith(('train-','dev-','confirm-')) else 3
                    retries=self.state.get('retry_counts',{}).get(task,0)
                    allowed=st in w.RESOURCE_RETRY and retries<limit
                    reason='Only bounded resource interruption retries are allowed'
                    if allowed and st=='TIMEOUT' and (task.startswith(('train-','dev-','confirm-','quant-model-','quant-flight-')) and task!='train-verify'):
                        allowed=self.progress(task)>int(previous.get('progress_at_submission') or 0)
                        reason='Timeout must have made durable progress'
                if not allowed:
                    errors.append(f'{task} job {previous["job_id"]}: {st}; {reason}. Read {previous.get("log",previous.get("log_pattern",""))}')
                    continue
            todo.append((task,previous))
        # Do not start additional work after a demonstrated software failure.
        # Finish already-running siblings before creating the diagnostic archive.
        if errors:
            self.state['pending_failure']='; '.join(errors); self.save()
            if active:
                self.wait_group(active,successor,phase); return False
            if uncertain:
                for j in uncertain: self._defer_unknown(phase,j,successor)
                return False
            raise w.WorkflowError(self.state['pending_failure'])
        if uncertain:
            if active: self.wait_group(active,successor,phase)
            else:
                for j in uncertain: self._defer_unknown(phase,j,successor)
            return False
        for task,previous in todo:
            if task in ('setup','gpu-check'): self.runner.preflight(task)
            try:
                job=self.submit(task,held=False,after=[str(self.current_job)])
            except w.SubmissionRejected:
                # If the account limits the number of queued jobs, run the
                # accepted subset, then return for remaining lanes.
                if active:
                    self.wait_group(active,successor,phase); return False
                raise
            active.append(job)
            if previous:
                counts=self.state.setdefault('retry_counts',{}); counts[task]=counts.get(task,0)+1; self.save()
        if active:
            self.wait_group(active,successor,phase); return False
        return True

    def archive_statuses(self):
        return {phase:{'complete':phase in self.state.get('done_phases',[]),
                       'tasks':{task:{'marker':w._safe_read(self.task_marker(task),{}),'latest_job':self.latest(task)} for task in tasks}} for phase,tasks in PHASES}

    def missing_stages(self):
        return [p for p,_ in PHASES if p not in self.state.get('done_phases',[])]

    def summary(self):
        return self.archive_statuses()

    def print_status(self,query=True):
        if query:
            try: self.refresh(recover_pending=False,persist=False,check_untracked=False)
            except w.SchedulerError as e: print('Scheduler status unavailable:',e)
        print('Project:',self.root)
        print('Automation:',self.state.get('status','unknown'))
        print('Current phase:',self.state.get('current_stage','not started'))
        controllers=[j for j in self.state.get('jobs',[]) if j.get('role')=='coordinator']
        active=[j for j in controllers if self.snapshot and str(j['job_id']) in self.snapshot.get('active',{})]
        for j in active or controllers[-1:]:
            rec=self.scheduler_record(j) if self.snapshot else {}
            print('Coordinator: job {} {} ({})'.format(j['job_id'],rec.get('state','accounting unavailable'),rec.get('reason','')))
        if not active and self.state.get('status') not in ('complete','stopped','archive-failed'):
            print('WARNING: no active coordinator confirmed; run dreamnav_parallel.sh start to reconcile and resume.')
        done=set(self.state.get('done_phases',[]))
        for phase,tasks in PHASES+(('export',('export',)),):
            label='complete' if phase in done or (phase=='export' and self.state.get('status')=='complete') else ('active / submitted' if phase==self.state.get('current_stage') else 'waiting')
            print(phase+': '+label)
            for task in tasks:
                job=self.latest(task)
                if not job: continue
                rec=self.scheduler_record(job) if self.snapshot else {}
                marker=self.stage_record(task) if task in ('setup','gpu-check') else w._safe_read(self.task_marker(task),{})
                print('  {}: job {} {}; {}{}'.format(task,job['job_id'],rec.get('state','accounting unavailable'),marker.get('status',''),(' ('+rec.get('reason','')+')') if rec.get('reason') else ''))
                if rec.get('state') in ('RUNNING','PENDING') or marker.get('status')=='failed': print('    log: '+str(job.get('log','')))
                if marker.get('error'): print('    '+str(marker['error']))
        try:
            rows=self.runner.training_progress()
            print('Training: {}/12 runs; {}/216000 saved updates'.format(sum(r['complete'] for r in rows),sum(int(r['last_saved_update']) for r in rows)))
            for r in rows:
                if r['started'] and not r['complete']: print('  {}/seed{}: logged {} / 18000; saved {}'.format(r['variant'],r['seed'],r['last_update'],r['last_saved_update']))
        except Exception as error: print('Training progress temporarily unavailable:',error)
        dev=sum(self.progress('dev-'+str(i)) for i in range(LANES))
        conf=sum(self.progress('confirm-'+str(i)) for i in range(LANES))
        qflights=3*sum(self.progress('quant-flight-'+str(i)) for i in range(LANES))
        print('Development: {}/120 checkpoint groups ({} / 6000 flights committed)'.format(dev,dev*50))
        print('Confirmation: {} unique completed groups of 150 flights; 12-24 groups required depending on aliasing'.format(conf))
        print('Static PTQ/QAT: {}/450 matched flights committed'.format(qflights))
        for seed in SEEDS:
            p=w._safe_read(self.directory/'progress'/f'qat-{seed}.json',{})
            if p: print('  QAT seed {}: saved {}/2000'.format(seed,p.get('saved_update',0)))
        receipt=w._safe_read(self.directory/'archive.json',{})
        if receipt: print('Archive: {} ({}; {:,} bytes)'.format(receipt['path'],receipt['outcome'],receipt['bytes']))
        else: print('Archive: not ready; $HOME/data.zip will be published automatically')
        if self.state.get('error'): print('Reason:',self.state['error'])

    def start(self,dry_run=False):
        with self.locked():
            self.initialize()
            self.scheduler.available()
            self.audit_now()
            self.refresh()
            if dry_run:
                self.print_status(); print('Preview only: no jobs submitted.'); return 0
            if self.state.get('status') in ('complete','stopped','archive-failed'):
                self.print_status()
                return 0 if self.state['status']=='complete' else 2
            controllers=[j for j in self.state['jobs'] if j.get('role')=='coordinator' and str(j['job_id']) in self.snapshot['active']]
            if controllers:
                for j in controllers:
                    reason=self.snapshot['active'][str(j['job_id'])].get('reason','')
                    if j.get('held') or 'JobHeld' in reason:
                        raise w.WorkflowError('Recorded coordinator is held by Slurm: '+str(j['job_id'])+' ('+reason+'). No duplicate submitted.')
                # If the controller and its successor briefly overlap, retain
                # the most recent active coordinator; the lock protects both.
                record=controllers[-1]
                print('AUTOMATION ALREADY QUEUED. Coordinator job(s): '+', '.join(str(j['job_id']) for j in controllers))
            else:
                record=self.submit('coordinator','coordinator',held=False,begin='now+1minute')
                print('New unheld coordinator accepted: '+str(record['job_id']))
            self.state['controller_job_id']=record['job_id']
            if not controllers or self.state.get('status') in ('new','coordination-paused'):
                self.state['status']='queued'; self.state.pop('error',None)
            self.save()
            print('PARALLEL AUTOMATION QUEUED OR ALREADY ACTIVE. Maximum five GPU workers, five evaluation workers, three QAT workers, five matched-flight workers.')
            print('Monitor: bash "$HOME/dreamnav_parallel.sh" status')
            return 0

    def _start_final(self,complete,reason,successor):
        self.state['final_outcome']={'complete':complete,'reason':reason,'decided_utc':utc_now()}
        self.state['status']='exporting'; self.save()
        return self.finish_export(successor)

    def finish_export(self,successor):
        if self.task_done('export'):
            receipt=read_json(self.directory/'archive.json')
            p=Path(receipt['path'])
            # Full file CRC/hash already verified in the archive worker.
            if not receipt.get('crc_verified') or p.stat().st_size!=receipt['bytes']:
                raise w.WorkflowError('Archive receipt invalid')
            self.state.update(status='complete' if receipt['complete'] and self.state['final_outcome']['complete'] else 'stopped',archive=receipt,finished_utc=utc_now(),current_stage=None)
            self.save(); print('DATA ZIP READY:',p,receipt['outcome'],flush=True); return 0
        if not self.schedule_phase('export',('export',),successor): return 0
        raise w.WorkflowError('Archive phase completed without a receipt')

    def tick(self):
        if not self.current_job: raise w.WorkflowError('Use the start command, not internal tick')
        with self.locked():
            self.initialize()
            if self.state.get('status') in ('complete','stopped','archive-failed'): return 0
            if self.state.get('pending_submission'): self.refresh()
            current=self.record_for(self.current_job)
            if not current or current.get('role')!='coordinator': raise w.WorkflowError('Unrecorded coordinator')
            pointer=str(self.state.get('controller_job_id',''))
            if pointer and pointer!=str(self.current_job):
                # Receipt persistence can precede pointer publication. A
                # recorded successor of the old pointer may adopt ownership.
                if str(current.get('predecessor'))!=pointer:
                    print('Superseded coordinator; no work submitted.',flush=True); return 0
            self.state['controller_job_id']=str(self.current_job); self.save()
            successor=self._successor()
            try:
                self.refresh()
                if self.state.get('final_outcome'): return self.finish_export(successor)
                if self.state.get('deferred_error'):
                    active=[j for j in self.all_records() if str(j['job_id']) in self.snapshot['active'] and j.get('role','worker')!='coordinator']
                    if active:
                        self.wait_group(active,successor,'settling-workers'); return 0
                    return self._start_final(False,self.state['deferred_error'],successor)
                if not self.migrate(successor): return 0
                self.audit_now()
                for phase, tasks in PHASES:
                    if phase in self.state['done_phases']: continue
                    tasks=self.phase_tasks(phase,tasks)
                    if not self.schedule_phase(phase,tasks,successor): return 0
                    self.state['done_phases'].append(phase); self.save()
                    print('PHASE COMPLETE:',phase,flush=True)
                return self._start_final(True,'All original corrected-math and static PTQ/QAT experiments completed and verified.',successor)
            except w.SchedulerError as error:
                self.state['coordinator_errors']=self.state.get('coordinator_errors',0)+1
                self.event('Scheduler communication/submission problem',message=str(error))
                if self.state['coordinator_errors']<=w.MAX_COORDINATOR_ERRORS: return 0
                # Never start an export or release uncertain workers while a
                # receipt is unresolved. Leave a clear stopped status instead.
                self.state.update(status='stopped',error=str(error)); self.save(); return 2
            except Exception as error:
                msg=type(error).__name__+': '+str(error); self.state['error']=msg; self.save()
                self.event('Parallel automation stopped safely',message=msg)
                if self.state.get('final_outcome'):
                    self.state.update(status='archive-failed'); self.save(); return 2
                # If an unexpected exception occurred while compute workers
                # are still active, let their writes settle before snapshot.
                active=[j for j in self.all_records() if str(j['job_id']) in self.snapshot.get('active',{}) and j.get('role','worker')!='coordinator' and str(j['job_id'])!=str(self.current_job)] if self.snapshot else []
                if active:
                    self.state['deferred_error']=msg; self.save()
                    self.wait_group(active,successor,'settling-workers'); return 0
                return self._start_final(False,msg,successor)
            finally:
                self._queue_next(successor)

    def work(self,stage):
        if stage not in TASKS or stage in ('setup','gpu-check') or not self.current_job: raise w.WorkflowError('Internal batch worker only')
        self.initialize(create=False)
        j=self.latest(stage)
        if not j or str(j['job_id'])!=str(self.current_job): raise w.WorkflowError('Unrecorded or superseded worker')
        marker={'stage':stage,'job_id':str(self.current_job),'status':'running','started_utc':utc_now()}
        path=self.task_marker(stage); atomic_json(path,marker)
        try:
            if stage=='export':
                from .validation import validate_complete
                outcome=self.state['final_outcome']; missing=self.missing_stages()
                if outcome['complete'] and not missing:
                    self.runner.require_evaluation()
                    validate_complete(self.root/QUANT,project=self.root,full=True)
                try: self.refresh(recover_pending=False,persist=False,check_untracked=False)
                except w.SchedulerError: self.snapshot=w._safe_read(self.directory/'scheduler.json',{})
                # The archive's own live log cannot have stable bytes during collection.
                logs=[item.get('log') for item in self.all_records() if item.get('log') and str(item['job_id']) in self.snapshot.get('active',{})]
                receipt=collect_archive(self.root,self.root.parent/'data.zip',complete=bool(outcome['complete'] and not missing),
                    reason=outcome['reason'],missing_stages=missing,scheduler_snapshot=self.snapshot,pack_root=self.pack,
                    exclude_paths=logs,stage_statuses=self.archive_statuses(),receipt_path=self.directory/'archive.json')
                marker['archive']=receipt
            else:
                from .parallel_worker import execute
                execute(self.root,self.runner,stage,self.state)
            marker.update(status='complete',finished_utc=utc_now(),exit_code=0); atomic_json(path,marker)
            print(stage,'COMPLETE',flush=True); return 0
        except BaseException as e:
            marker.update(status='failed',error=str(e),error_type=type(e).__name__,finished_utc=utc_now()); atomic_json(path,marker); raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('start','tick','work','status','dry-run','logs'))
    parser.add_argument('--project',type=Path,default=Path.home()/'DreamNav_Run')
    parser.add_argument('--stage',choices=TASKS)
    args=parser.parse_args(argv); c=ParallelCoordinator(args.project)
    try:
        if args.command in ('start','dry-run'): return c.start(args.command=='dry-run')
        if args.command=='tick': return c.tick()
        if args.command=='work': return c.work(args.stage)
        c.initialize(create=False)
        if args.command=='logs':
            if not args.stage: raise ValueError('Specify --stage, e.g. --stage train-0')
            job=c.latest(args.stage)
            if not job: print('No submitted task:',args.stage); return 0
            log=Path(job.get('log') or job['log_pattern'].replace('%j',str(job['job_id'])))
            print('Log:',log)
            if not log.is_file(): print('Log has not been created yet'); return 0
            with log.open('rb') as f:
                f.seek(0,2); f.seek(max(0,f.tell()-262144)); print('\n'.join(f.read().decode('utf-8',errors='replace').splitlines()[-80:]))
            return 0
        c.print_status(); return 0
    except Exception as error:
        print('PARALLEL AUTOMATION STOPPED:',error,file=sys.stderr,flush=True); return 2


if __name__=='__main__': sys.exit(main())
