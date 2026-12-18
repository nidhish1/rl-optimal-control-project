"""Immutable work partitioning; no scientific configuration is changed."""
from pathlib import Path

LANES = 5
SEEDS = (0, 1, 2)
VARIANTS = ("legacy", "conditional", "weighted", "conditional_weighted")
GRID = (0, 250, 500, 1000, 2000, 4000, 8000, 12000, 18000)
FULL = Path("runs/bptt-consistency/full")
QUANT = Path("runs/policy-ptq-qat/full")
PHASES = (
    ("setup", ("setup",)),
    ("gpu-check", ("gpu-check",)),
    ("train", tuple("train-"+str(i) for i in range(LANES))),
    ("train-verify", ("train-verify",)),
    ("development-prepare", ("development-prepare",)),
    ("development", tuple("dev-"+str(i) for i in range(LANES))),
    ("freeze", ("freeze",)),
    ("confirmation", tuple("confirm-"+str(i) for i in range(LANES))),
    ("evaluation-merge", ("evaluation-merge",)),
    ("quantization-check", ("parallel-quant-check",)),
    ("quantization-prepare", ("quant-prepare",)),
    ("quantization-models", tuple("quant-model-"+str(i) for i in SEEDS)),
    ("quantization-flights", tuple("quant-flight-"+str(i) for i in range(LANES))),
    ("quantization-merge", ("quant-merge",)),
)
TASKS = tuple(t for _, tasks in PHASES for t in tasks) + ("export",)


def training_lanes(rows):
    """Longest remaining runs first, assign to least-loaded of 5 GPUs."""
    expected = {(v,s) for v in VARIANTS for s in SEEDS}
    if len(rows) != 12 or {(r['variant'], r['seed']) for r in rows} != expected:
        raise ValueError('Expected exactly the original 12 variant/seed pairs')
    lanes, load = [[] for _ in range(LANES)], [0]*LANES
    pending = []
    for row in rows:
        if row['complete']:
            continue
        update = int(row['last_saved_update'])
        if not 0 <= update <= 18000:
            raise ValueError('Invalid training progress')
        pending.append((max(1,18000-update), row['variant'], row['seed']))
    for remaining,v,s in sorted(pending, reverse=True):
        lane = min(range(LANES), key=lambda i: (load[i], i))
        lanes[lane].append([v,s]); load[lane] += remaining
    return lanes


def shard(items, lane, count=LANES):
    if type(lane) is not int or not 0 <= lane < count:
        raise ValueError('Invalid worker lane')
    return [item for i,item in enumerate(items) if i % count == lane]


def development_keys():
    # Interleave seeds and variants within each update; every checkpoint group exactly once.
    checkpoints = ['ckpt-i%06d'%n for n in GRID]+['ckpt-final']
    return [(v,s,c) for c in checkpoints for s in SEEDS for v in VARIANTS]


def confirmation_keys():
    return [(v,s) for s in SEEDS for v in VARIANTS]


def flight_keys(course_ids):
    return [(s,c) for c in course_ids for s in SEEDS]


def lane_number(task):
    return int(task.rsplit('-',1)[1])


def training_paths(root, assignments):
    return [Path(root)/FULL/v/('seed'+str(s)) for v,s in assignments]
