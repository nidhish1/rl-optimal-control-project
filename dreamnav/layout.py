import numpy as np


def intersects_box(a, b, center, half):
    """Intersect the segment's parameter interval with each axis-aligned slab."""
    enter, leave = 0., 1.
    for origin, step, low, high in zip(a, b - a, center - half, center + half):
        if abs(step) < 1e-12:
            if not low <= origin <= high:
                return False
            continue
        t0, t1 = sorted(((low - origin) / step, (high - origin) / step))
        enter, leave = max(enter, t0), min(leave, t1)
        if enter > leave:
            return False
    return True


def block_first_leg(route, obstacles):
    start, goal = route[:2]
    mid = (start + goal) / 2
    side = np.array([start[1] - goal[1], goal[0] - start[0], 0.])
    side /= np.linalg.norm(side)
    margin = .15
    for index in sorted(range(len(obstacles)), key=lambda i: -obstacles[i][1][2]):
        _, half = obstacles[index]
        center = mid.copy()
        # Keep the box grounded when tall enough, otherwise lift it to span the leg.
        center[2] = max(half[2], mid[2] + .05 - half[2])
        others = obstacles[:index] + obstacles[index + 1:]
        if any(np.all(np.abs(c - center) <= h + half) for c, h in others):
            continue
        boxes = obstacles.copy()
        boxes[index] = (center, half)
        for offset in (.9, -.9, 1.2, -1.2, 1.5, -1.5, 1.8, -1.8):
            bypass = mid + offset * side
            path = np.vstack([start, bypass, route[1:]])
            if np.any(np.abs(path[:, :2]) >= np.array([3.94, 2.94]) - margin):
                continue
            if all(not intersects_box(a, b, c, h + margin)
                   for a, b in zip(path, path[1:]) for c, h in boxes):
                return boxes, bypass
    raise ValueError("No clear lateral bypass for this layout")


def segment_distance(point, a, b):
    delta = b - a
    t = np.clip(np.dot(point - a, delta) / max(np.dot(delta, delta), 1e-9), 0, 1)
    return np.linalg.norm(point - (a + t * delta))


def make_layout(config, seed):
    rng = np.random.default_rng(seed)
    start = np.array([-3.35, 0, 1.2], dtype=float)
    n = config.waypoints
    goals = np.column_stack([np.linspace(-1.1 if n > 1 else 3.2, 3.2, n),
                                 np.array([0.9 * (-1) ** i for i in range(n)]),
                                 np.array([1.2 + 0.25 * (i % 2) for i in range(n)])])
    goals[-1, 1] = 0
    if config.scenario != "empty":
        goals[:, 1] += rng.uniform(-0.2, 0.2, n)
    obstacles = []
    route = np.vstack([start, goals])
    count = {"empty": 0, "sparse": 6, "dense": 12, "blocked": 6}[config.scenario]
    attempts = 0
    while len(obstacles) < count and attempts < 1000:
        attempts += 1
        half = rng.uniform([.15, .2, .35], [.4, .5, 1.1])
        center = np.array([rng.uniform(-2.7, 2.7), rng.uniform(-2.3, 2.3), half[2]])
        # Keep a clear route between waypoints.
        if min(segment_distance(center, a, b) for a, b in zip(route[:-1], route[1:])) < np.linalg.norm(half) + .25:
            continue
        obstacles.append((center.copy(), half.copy()))
    bypass = None
    if config.scenario == "blocked":
        obstacles, bypass = block_first_leg(route, obstacles)
    return start, goals, obstacles, bypass
