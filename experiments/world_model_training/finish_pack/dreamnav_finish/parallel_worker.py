"""Disjoint workers using the original scientific functions and file formats."""
from __future__ import annotations
import itertools
import json
import os
from pathlib import Path
import sys
import subprocess
from .archive import atomic_json, read_json, utc_now
from .recovery import atomic_bytes
from .parallel_plan import FULL, QUANT, SEEDS, VARIANTS, GRID, LANES, development_keys, confirmation_keys, flight_keys, shard, lane_number, training_paths


def training(root, runner, assigned):
    from .recovery import repair_training, validate_runtime
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No GPU available on allocated A100 worker')
    gpu = torch.cuda.get_device_name(0)
    if 'A100' not in gpu:
        raise RuntimeError('Expected A100 GPU, got '+gpu)
    # All runs must share the runtime identity required by the original freeze gate.
    # Read valid prior run records only; other lanes may be creating theirs.
    for v in VARIANTS:
        for seed in SEEDS:
            path=root/FULL/v/f'seed{seed}'/'run.json'
            try: record=read_json(path,{})
            except (OSError,ValueError): continue
            if record and record.get('runtime'):
                validate_runtime(record,torch)
    for variant, seed in assigned:
        root_run = root/FULL/variant/f'seed{seed}'
        runner.require_environment()
        if (root_run/'run.json').exists():
            try:
                meta = json.loads((root_run/'run.json').read_text())
            except (OSError, ValueError):
                # An unreadable run record with a valid state cannot be silently discarded.
                if (root_run/'trainer_state.pt').exists():
                    backup=root/'workflow/finish-parallel/migration-metadata'/variant/f'seed{seed}.json'
                    if not backup.is_file():
                        raise RuntimeError('Unreadable training metadata with saved state: '+str(root_run))
                    meta=read_json(backup)
                    if meta.get('variant')!=variant or meta.get('seed')!=seed or meta.get('complete'):
                        raise RuntimeError('Migration metadata is incompatible: '+str(root_run))
                    import uuid
                    damaged=root/'workflow/finish-recovery'/('damaged-run-'+uuid.uuid4().hex+'.json')
                    damaged.parent.mkdir(parents=True,exist_ok=True)
                    damaged.write_bytes((root_run/'run.json').read_bytes())
                    atomic_bytes(root_run/'run.json',backup.read_bytes())
                else: meta = {}
            if meta.get('complete'):
                repair_training(root, check_only=True, only={(variant,seed)}, skip_audit=True)
                continue
            if (root_run/'trainer_state.pt').exists():
                validate_runtime(meta, torch)
                if meta['runtime'].get('device') != gpu:
                    raise RuntimeError('Recovery GPU differs from original GPU model: '+gpu)
        if (root_run/'trainer_state.pt').exists() and not (root_run/'run.json').is_file():
            raise RuntimeError('Saved training state has no metadata; preserved: '+str(root_run))
        if (root/FULL/'frozen_study.json').exists():
            raise RuntimeError('Frozen study cannot be retrained')
        runner.preserve_unresumable_run(root_run, variant, seed)
        repair_training(root, only={(variant,seed)}, skip_audit=True)
        command = [runner.project_python(), str(Path(__file__).resolve().with_name('parallel_train_entry.py')), 'train', '--output', root_run,
                   '--world', root/runner.WORLD, '--data', *[root/p for p in runner.DATA],
                   '--windows-cache', root/runner.CACHE, '--variant', variant, '--seed', str(seed),
                   '--iterations','18000','--n','1024','--horizon','16','--device','cuda','--threads','8',
                   '--checkpoint-iterations', *map(str,GRID)]
        if (root_run/'run.json').is_file():
            command.append('--resume')
        runner.run(command)
        repair_training(root, check_only=True, only={(variant,seed)}, skip_audit=True)
        if not read_json(root_run/'run.json',{}).get('complete'):
            raise RuntimeError('Training command did not complete its assigned run')


def dev_spec(root):
    from dreamnav import bptt_study_eval as ev
    expected = ev._course_spec(1430000,50,600)
    ev._check_ledger(expected)
    path = root/FULL/'development_spec.json'
    if path.exists() and ev._read(path) != expected:
        raise ValueError('Existing development specification differs')
    if not path.exists():
        ev._write(path,expected)
    return expected


def prepare_development(root, runner):
    from .recovery import repair_empty_evaluations
    from dreamnav import bptt_study_eval as ev
    runner.require_training()
    repair_empty_evaluations(root)
    if (root/FULL/'frozen_study.json').exists():
        ev._verify_frozen(root/FULL)
    else:
        dev_spec(root)


def dev_worker(root, lane):
    from dreamnav import bptt_study_eval as ev
    study = root/FULL
    if (study/'frozen_study.json').exists():
        ev._verify_frozen(study)
        return
    spec = ev._read(study/'development_spec.json')
    if spec != ev._course_spec(1430000,50,600):
        raise ValueError('Wrong development spec')
    for v,s,c in shard(development_keys(),lane):
        run = study/v/f'seed{s}'
        checkpoint = run/c
        if checkpoint not in ev._checkpoints(run,ev._read(run/'run.json')):
            raise ValueError('Missing checkpoint: '+str(checkpoint))
        directory = study/'evaluation/development'/v/f'seed{s}'/c
        repair_empty_group(root,directory)
        ev._evaluate_one(study,run,checkpoint,spec,directory)
        print('Development group complete:',v,s,c,flush=True)


def repair_empty_group(root, directory):
    """Recover mkdir/spec interruption only for the one exclusively assigned group."""
    if not directory.is_dir() or (directory/'spec.json').exists() or (directory/'metrics.json').exists():
        return
    if directory.is_symlink() or any(not p.is_file() or not p.name.startswith('spec.json.writing') for p in directory.iterdir()):
        raise ValueError('Evaluation has data without a valid spec: '+str(directory))
    import uuid
    dest = root/'workflow/finish-recovery'/('empty-evaluation-'+uuid.uuid4().hex)
    dest.parent.mkdir(parents=True,exist_ok=True)
    os.rename(directory,dest)


def require_dev_groups(study):
    for v,s,c in development_keys():
        if not (study/'evaluation/development'/v/f'seed{s}'/c/'metrics.json').is_file():
            raise RuntimeError('Missing development group: '+f'{v}/seed{s}/{c}')


def freeze(root):
    from dreamnav import bptt_study_eval as ev
    study = root/FULL
    require_dev_groups(study)
    if not (study/'frozen_study.json').is_file():
        # The original routine only verifies/reuses existing completed groups.
        ev.evaluate_study(study,1430000,50,600)
    frozen = ev.freeze_study(study,1440000,150,expected_seeds=SEEDS,max_steps=600)
    locked = {'frozen_sha256': ev._sha(study/'frozen_study.json'), 'spec':frozen['final_spec']}
    path = study/'confirmation_spec.json'
    if path.exists() and ev._read(path)!=locked:
        raise ValueError('Confirmation specification changed')
    if not path.exists(): ev._write(path,locked)


def confirmation_items(study, frozen, pairs):
    for v,s in pairs:
        name = f'{v}/seed{s}'
        kinds = frozen['selections'][name]
        seen=set()
        for kind in ('final','selected'):
            point=kinds[kind]
            if point['policy_sha256'] in seen: continue
            seen.add(point['policy_sha256'])
            yield name,kind,study/point['checkpoint'],study/'evaluation/confirmation'/name/kind


def confirm_worker(root,lane):
    from dreamnav import bptt_study_eval as ev
    study=root/FULL
    frozen=ev._verify_frozen(study)
    locked={'frozen_sha256':ev._sha(study/'frozen_study.json'),'spec':frozen['final_spec']}
    if ev._read(study/'confirmation_spec.json')!=locked:
        raise ValueError('Wrong confirmation specification')
    for name,kind,checkpoint,directory in confirmation_items(study,frozen,shard(confirmation_keys(),lane)):
        repair_empty_group(root,directory)
        ev._evaluate_one(study,study/name,checkpoint,frozen['final_spec'],directory)
        print('Confirmation group complete:',name,kind,flush=True)


def merge_evaluation(root,runner):
    from dreamnav import bptt_study_eval as ev
    study=root/FULL
    frozen=ev._verify_frozen(study)
    for name,kind,checkpoint,directory in confirmation_items(study,frozen,confirmation_keys()):
        if not (directory/'metrics.json').is_file():
            raise RuntimeError('Missing confirmation group: '+name+'/'+kind)
    ev.confirm_study(study)
    ev.summarize_study(study)
    runner.require_evaluation()


def quant_prepare(root):
    # Build exactly the v1 quantization specification. The original module's
    # byte identity is deliberately unchanged, so prior QAT/flight records resume.
    from . import quantization as q
    from .protocol import DEFAULTS,ARMS,VARIANT,PROTOCOL
    from dreamnav.config import EnvConfig,config_dict
    from dreamnav.policy_quantization import study_selection
    from dreamnav.bptt_study import source_identity
    study=root/FULL; output=root/QUANT
    output.mkdir(parents=True,exist_ok=True)
    q.torch.set_num_threads(DEFAULTS['torch_threads'])
    frozen,selections=study_selection(study,False)
    current_source,source_rows=source_identity()
    if current_source!=frozen['shared_config']['source_sha256']:
        raise ValueError('Original study source changed')
    settings=dict(DEFAULTS)
    inputs,input_info=q.prepare_inputs(root,output,frozen,settings,False)
    courses=q.validate_courses(root,frozen,settings,set(inputs['layout_id'].tolist()))
    config=EnvConfig(**frozen['shared_config']['env_config'])
    if config.scenario!='challenge' or config.max_steps!=600:
        raise ValueError('Unexpected evaluation environment')
    path=output/'spec.json'
    engine=q.select_engine(q.read_json(path)['engine'] if path.exists() else None)
    spec={'schema_version':1,'protocol':PROTOCOL,'integration_test':False,
          'project':str(root),'study':str(study),'variant':VARIANT,'arms':list(ARMS),'settings':settings,
          'training_seeds':[s['seed'] for s in selections],'selections':selections,
          'selection_rule':frozen['selection_rule'],'frozen_study_sha256':q.sha256(study/'frozen_study.json'),
          'course_ids':courses,'env_config':config_dict(config),'engine':engine,'torch':str(q.torch.__version__),
          'numpy':str(q.np.__version__),'implementation_sha256':q.sha256(q.__file__),
          'original_source_sha256':current_source,'original_source_files':source_rows,'training_inputs':input_info,
          'qat_objective':'Training-observation four-action-output MSE against the frozen selected FP32 actor.',
          'model_precision':'Static INT8 Linear islands (weights qint8, activations quint8), FP32 Tanh; no dynamic quantization.',
          'course_scope':'Disjoint from supplied training/development/confirmation/old quantization range records; unseen outside the supplied records cannot be independently established.'}
    if path.exists() and q.read_json(path)!=spec:
        raise ValueError('Existing quantization spec differs; saved evidence preserved')
    if not path.exists(): q.write_json(path,spec)
    print('Original PTQ/QAT protocol and inputs locked',flush=True)


def quant_context(root,load_inputs=False):
    from . import quantization as q
    from .protocol import DEFAULTS,PROTOCOL,ARMS
    from dreamnav.bptt_study import source_identity
    output=root/QUANT; spec=q.read_json(output/'spec.json')
    if (spec['protocol']!=PROTOCOL or spec['settings']!=DEFAULTS or spec['integration_test'] is not False
        or spec['arms']!=list(ARMS) or spec['training_seeds']!=list(SEEDS)
        or spec['course_ids']!=list(range(1460000,1460050)) or spec['project']!=str(root)
        or spec['study']!=str(root/FULL) or spec['implementation_sha256']!=q.sha256(q.__file__)
        or spec['frozen_study_sha256']!=q.sha256(root/FULL/'frozen_study.json')
        or spec['original_source_sha256']!=source_identity()[0]
        or spec['torch']!=str(q.torch.__version__) or spec['numpy']!=str(q.np.__version__)):
        raise ValueError('Quantization worker specification/runtime mismatch')
    q.torch.set_num_threads(DEFAULTS['torch_threads']); q.select_engine(spec['engine'])
    inputs=None
    if load_inputs:
        info=spec['training_inputs']
        q.verify_record(output/'training_inputs.npz',info['artifact'])
        q.verify_record(output/'training_input_indices.csv',info['indices_csv'])
        with q.np.load(output/'training_inputs.npz',allow_pickle=False) as f:
            inputs={k:f[k].copy() for k in f.files}
    return q,output,spec,q.sha256(output/'spec.json'),inputs


def quant_model(root,seed):
    q,output,spec,spec_hash,inputs=quant_context(root,True)
    selection=next(s for s in spec['selections'] if s['seed']==seed)
    def progress(seed,update):
        atomic_json(root/'workflow/finish-parallel/progress'/f'qat-{seed}.json',{'seed':seed,'saved_update':update,'utc':utc_now()})
    paths,info=q.export_seed(selection,output,inputs,spec['settings'],spec['engine'],spec_hash,progress)
    path=output/'benchmarks'/f'seed{seed}.json'
    hashes={arm:q.sha256(p) for arm,p in paths.items()}
    if path.exists():
        timing=q.read_json(path)
        if timing['spec_sha256']!=spec_hash or timing['model_sha256']!=hashes:
            raise ValueError('Existing timing provenance differs')
        q.verify_record(path.with_suffix('.csv'),timing['csv_artifact'])
    else:
        timing=q.benchmark(paths,inputs,spec['settings'])
        timing.update(seed=seed,spec_sha256=spec_hash,model_sha256=hashes)
        q.write_csv(path.with_suffix('.csv'),timing['raw_samples'])
        timing['csv_artifact']=q.file_record(path.with_suffix('.csv'))
        q.write_json(path,timing)
    print('Static PTQ/QAT models and matched latency complete:',seed,flush=True)


def quant_flights(root,lane):
    from dreamnav.config import EnvConfig
    from .protocol import ARMS
    q,output,spec,spec_hash,_=quant_context(root)
    selections={s['seed']:s for s in spec['selections']}
    policies={}
    for seed in SEEDS:
        paths={a:output/'policies'/f'seed{seed}'/a/'policy.pt' for a in ARMS}
        info=q.read_json(output/'policies'/f'seed{seed}'/'model_info.json')
        if info['spec_sha256']!=spec_hash or info['source_sha256']!=selections[seed]['policy_sha256']:
            raise ValueError('Model source mismatch')
        for a,p in paths.items(): q.verify_record(p,info['artifacts'][a])
        policies[seed]=paths
    orders=tuple(itertools.permutations(ARMS))
    keys=flight_keys(spec['course_ids'])
    for index,(seed,course) in enumerate(keys):
        if index%LANES!=lane: continue
        q.evaluate_triplet(selections[seed],policies[seed],EnvConfig(**spec['env_config']),course,orders[index%len(orders)],output,spec_hash)
        print('Matched FP32/PTQ/QAT flight triplet committed:',seed,course,flush=True)


def quant_merge(root):
    from . import quantization as q
    from .validation import validate_complete
    out=root/QUANT
    for seed in SEEDS:
        if not (out/'policies'/f'seed{seed}'/'model_info.json').is_file() or not (out/'benchmarks'/f'seed{seed}.json').is_file():
            raise RuntimeError('Missing model/benchmark for seed '+str(seed))
        for course in range(1460000,1460050):
            if not (out/'flights'/f'seed{seed}_course{course}.json').is_file():
                raise RuntimeError('Missing matched flight triplet')
    # Original run verifies every existing artifact, then writes canonical reports.
    q.run(root,out)
    validate_complete(out,project=root,full=True)


def execute(root,runner,task,state):
    root=Path(root).resolve(); os.chdir(root); sys.path.insert(0,str(root))
    # Keep thread budgets fixed on the original GPU jobs; CPU timing uses one thread.
    if task.startswith('train-') and task!='train-verify':
        runner.preflight('train'); training(root,runner,state['training_lanes'][lane_number(task)])
    elif task=='train-verify':
        from .recovery import repair_training
        runner.require_training(); repair_training(root,check_only=True)
    elif task=='development-prepare': prepare_development(root,runner)
    elif task.startswith('dev-'): dev_worker(root,lane_number(task))
    elif task=='freeze': freeze(root)
    elif task.startswith('confirm-'): confirm_worker(root,lane_number(task))
    elif task=='evaluation-merge': merge_evaluation(root,runner)
    elif task=='parallel-quant-check':
        from . import quantization as q
        from dreamnav.policy_quantization import study_selection
        runner.require_evaluation(); study_selection(root/FULL,False); q.self_test()
    elif task=='quant-prepare': quant_prepare(root)
    elif task.startswith('quant-model-'): quant_model(root,lane_number(task))
    elif task.startswith('quant-flight-'): quant_flights(root,lane_number(task))
    elif task=='quant-merge': quant_merge(root)
    else: raise ValueError('Unknown worker task: '+task)
