#!/usr/bin/env python3
"""Submit the remaining DreamNav stages as independent, dependent Slurm jobs.

Run from an NYU Cloud Bursting CPU Jupyter terminal:
    python3 "$HOME/queue_dreamnav.py"
    python3 "$HOME/queue_dreamnav.py" --retry-stopped  # after inspecting/fixing a failure
This is an additive scheduler helper. It does not edit the installed project.
"""
import argparse
import fcntl
import getpass
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone


class QueueError(Exception):
    pass


def load_runner(root):
    source = root / 'scripts/experiment.py'
    if not (root / 'run.sh').is_file() or not source.is_file():
        raise QueueError('Project not found at {}. Open a CPU Jupyter session on the same Cloud Bursting filesystem.'.format(root))
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('dreamnav_original_runner', str(source))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    if tuple(runner.STAGES) != ('setup', 'gpu-check', 'train', 'evaluate', 'quantize'):
        raise QueueError('Unexpected workflow version; no jobs were submitted.')
    return runner


def active_jobs(runner, records):
    """Fail closed if the queue cannot be queried or untracked jobs exist."""
    response = subprocess.run(
        ['squeue', '--noheader', '--user', getpass.getuser(), '--format=%i|%j|%T|%R'],
        capture_output=True, text=True)
    if response.returncode != 0:
        raise QueueError('Cannot verify active Slurm jobs: ' + response.stderr.strip())
    names = {'dreamnav-' + s: s for s in runner.STAGES}
    tracked = {str(j['job_id']): j for j in records}
    result = {}
    for line in response.stdout.splitlines():
        fields = line.strip().split('|', 3)
        if len(fields) != 4:
            raise QueueError('Unexpected squeue output: ' + line)
        jid, name, state, reason = (f.strip() for f in fields)
        if jid not in tracked and name not in names:
            continue
        if jid not in tracked:
            raise QueueError('Unrecorded DreamNav job {} ({}) is active. Check the queue and logs before submitting again.'.format(jid, name))
        stage = tracked[jid]['stage']
        if stage not in runner.STAGES:
            raise QueueError('Unexpected recorded job stage: ' + stage)
        if stage in result:
            raise QueueError('Multiple active jobs for {}: {} and {}. Resolve these before proceeding.'.format(stage, result[stage]['job_id'], jid))
        if 'DependencyNeverSatisfied' in reason:
            raise QueueError('Job {} ({}) has an unsatisfied dependency. Let it terminate or cancel that specific job before retrying.'.format(jid, stage))
        result[stage] = dict(tracked[jid], queue_state=state, queue_reason=reason)
    return result


def make_plan(runner, records, active, accounting, retry_stopped=False):
    """Build the entire plan before submitting anything; preserve valid results."""
    latest = {s: next((j for j in reversed(records) if j['stage'] == s), None) for s in runner.STAGES}
    plan = []
    predecessor = None
    for stage in runner.STAGES:
        job = latest[stage]
        state = runner.read_json(runner.state_path(stage), {})
        jid = str(job['job_id']) if job else None
        actual = accounting.get(jid, {}).get('state', '')
        normalized = actual.split()[0].rstrip('+') if actual else ''
        completed = state.get('status') == 'complete' and (not job or str(state.get('job_id')) == jid)
        # An explicit abnormal scheduler result takes precedence over a stale marker.
        if normalized and normalized not in ('COMPLETED',):
            completed = False
        if stage in active:
            existing = active[stage]
            if not job or str(existing['job_id']) != jid:
                raise QueueError('An older {} job is still active. Do not create another job.'.format(stage))
            if predecessor:
                if predecessor['action'] != 'reuse' or str(existing.get('depends_on', '')) != str(predecessor['job_id']):
                    raise QueueError('Active {} job {} does not belong to the required current dependency chain. No new jobs submitted; inspect status.'.format(stage, jid))
            entry = dict(stage=stage, action='reuse', job_id=jid, queue_state=existing['queue_state'])
            plan.append(entry)
            predecessor = entry
            continue
        if completed:
            if predecessor:
                raise QueueError('Inconsistent stage records: {} is complete but earlier {} is unfinished. No new jobs submitted.'.format(stage, predecessor['stage']))
            plan.append(dict(stage=stage, action='skip'))
            continue
        if job or state:
            # squeue was queried successfully. There is no active job for this stage.
            # Do not silently retry CUDA errors, installation failures or timed-out studies.
            if not retry_stopped:
                label = actual or state.get('status', 'completion not recorded')
                raise QueueError('{} has an earlier incomplete job ({}, {}). Read its log before retrying. If it stopped and the cause is resolved, use --retry-stopped.'.format(stage, jid or 'unknown ID', label))
        entry = dict(stage=stage, action='submit', after=predecessor['stage'] if predecessor else None)
        plan.append(entry)
        predecessor = entry
    return plan


def submit_job(runner, stage, dependency):
    root = runner.ROOT
    # The first ready stage gets the original preflight now. Deferred stages
    # get exactly the same original preflight in worker() after their dependency.
    if dependency is None:
        runner.preflight(stage)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '-' + str(os.getpid())
    script = root / 'workflow/jobs' / (stage + '-auto-' + stamp + '.slurm')
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(runner.job_script(stage))
    logs = root / 'workflow/logs'
    logs.mkdir(parents=True, exist_ok=True)
    log_pattern = logs / (stage + '-%j.log')
    command = ['sbatch', '--parsable', '--chdir', str(root), '--output', str(log_pattern)]
    if dependency:
        command += ['--dependency=afterok:' + dependency, '--kill-on-invalid-dep=yes']
    command.append(str(script))
    response = subprocess.run(command, capture_output=True, text=True, cwd=str(root))
    if response.returncode:
        raise QueueError('Slurm did not accept {}: {}. Previously accepted jobs were preserved; inspect status before retrying.'.format(stage, response.stderr.strip()))
    receipt = response.stdout.strip()
    if not re.fullmatch(r'[0-9]+(?:;[A-Za-z0-9_.-]+)?', receipt):
        raise QueueError('Unexpected Slurm receipt for {}: {!r}. Check squeue before retrying.'.format(stage, receipt))
    jid = receipt.split(';', 1)[0]
    record = dict(stage=stage, job_id=jid, submitted_utc=runner.now(), script=str(script),
                  log=str(log_pattern).replace('%j', jid), project_root=str(root),
                  partition=runner.RESOURCES[stage][0], description=runner.DESCRIPTIONS[stage],
                  depends_on=dependency, submitted_by='queue_dreamnav.py')
    jobs_path = root / 'workflow/jobs.json'
    try:
        records = runner.read_json(jobs_path, [])
        records.append(record)
        runner.write_json(jobs_path, records)
    except Exception as error:
        raise QueueError('Slurm accepted {} job {}, but recording it failed: {}. Do not resubmit it; inspect squeue.'.format(stage, jid, error)) from error
    print('Accepted {} job {}{}; log: {}'.format(stage, jid, ' (after successful job ' + dependency + ')' if dependency else '', record['log']), flush=True)
    return jid


def execute(root, retry_stopped=False, dry_run=False):
    if not all(shutil.which(cmd) for cmd in ('sbatch', 'squeue')):
        raise QueueError('sbatch and squeue are required. Run this in an NYU Cloud Bursting CPU Jupyter terminal.')
    runner = load_runner(root)
    workflow = root / 'workflow'
    workflow.mkdir(exist_ok=True)
    with (workflow / '.auto-queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise QueueError('Another automatic queue submission is already running. Do not submit twice.')
        records = runner.read_json(workflow / 'jobs.json', [])
        if not isinstance(records, list):
            raise QueueError('Invalid workflow/jobs.json; no jobs submitted.')
        active = active_jobs(runner, records)
        latest = {s: next((j for j in reversed(records) if j['stage'] == s), None) for s in runner.STAGES}
        accounting, warnings = runner.scheduler_states([str(j['job_id']) for j in latest.values() if j])
        for warning in warnings:
            print('Scheduler notice: ' + warning, flush=True)
        # If a job appeared in the second queue snapshot but not the first,
        # do not risk submitting a duplicate or relying on an inconsistent plan.
        for stage, job in latest.items():
            if job and stage not in active and accounting.get(str(job['job_id']), {}).get('source') == 'squeue':
                raise QueueError('Queue changed while checking {}. Run the helper again.'.format(stage))
        plan = make_plan(runner, records, active, accounting, retry_stopped)
        print('Automatic workflow plan:', flush=True)
        for item in plan:
            label = {'skip': 'already complete; preserve', 'reuse': 'already submitted; reuse job ' + str(item.get('job_id', '')), 'submit': 'submit new job'}[item['action']]
            if item.get('after'):
                label += ' after successful ' + item['after']
            print('  {}: {}'.format(item['stage'], label), flush=True)
        if dry_run:
            print('Preview only: no jobs submitted.')
            return
        predecessor = None
        for item in plan:
            if item['action'] == 'skip':
                continue
            if item['action'] == 'reuse':
                predecessor = str(item['job_id'])
                print('Reusing {} job {} ({})'.format(item['stage'], predecessor, item['queue_state']), flush=True)
                continue
            predecessor = submit_job(runner, item['stage'], predecessor)
        print('\nQUEUE READY. All remaining stages are submitted or already complete.', flush=True)
        print('You may close Jupyter. Slurm will release each dependent job only after its prerequisite succeeds.', flush=True)
        print('Check progress in a new CPU session: bash "$HOME/DreamNav_Run/run.sh" status', flush=True)
        print('If a job fails or reaches its time limit, inspect its log; dependent jobs will be canceled by Slurm. No automatic failure retries are scheduled.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--retry-stopped', action='store_true', help='Explicitly retry earlier stopped/incomplete jobs after reviewing their logs.')
    parser.add_argument('--dry-run', action='store_true', help='Preview the plan without submitting any job.')
    args = parser.parse_args()
    try:
        execute(Path.home() / 'DreamNav_Run', args.retry_stopped, args.dry_run)
    except Exception as error:
        print('\nQUEUE STOPPED: ' + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
