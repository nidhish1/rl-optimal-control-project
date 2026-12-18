# DreamNav course project · Blocked-path navigation

**Final update / 最终结果** — [Read the paired evaluation first / 请先读同图对照](report/blocked-final/README.md) · [Two-page report / 两页报告](report/blocked-final/preview.pdf)

The initial 0/30 result below used sparse-only PPO. A separate mixed-training PPO checkpoint achieved 393/400 on new blocked layouts. The early comparison and commands below refer to the original checkpoints.

下文的 0/30 来自早期仅在 sparse 上训练的 PPO。新评估使用混合训练的独立权重，在 400 张新图上成功 393 次。请勿合并两批样本。

## Earlier experiments

Zehao's contribution covers paired obstacle layouts, world-model adaptation and closed-loop MPC evaluation. The original environment reserves a clear route between waypoints. The new `blocked` scenario moves one of the six sparse-layout boxes onto the first leg. The generator checks a lateral route with 0.15 m clearance. Controllers see the usual 44-dimensional observation. The lateral route is used for geometric verification and plotting.

## Results to present

| Comparison on matched maps | Finding |
|---|---|
| Original controllers, 30 sparse and 30 blocked layouts | All three succeeded on every sparse layout. On blocked layouts, guided succeeded on 30, original GRU-MPC on 8 and PPO on 0. |
| GRU adaptation on blocked layouts, a second set of 30 maps | Frozen GRU, sparse-adapted GRU and blocked-adapted GRU succeeded on 9, 6 and 9 maps respectively. |
| Refit collision head, a third set of 30 blocked maps | Against its blocked-adapted parent, the new head changed successes from 5 to 8, collisions from 25 to 9 and timeouts from 0 to 13. |
| Same refitted head and third map set, H=10 → H=5 | Successes rose from 8 to 20, collisions went from 9 to 8, and timeouts from 13 to 2. Both horizons succeeded on all 30 paired sparse maps. |

The H=10 timeout replays attributed 7,190 of 7,192 fallbacks to all candidate sequences being rejected. On layout 2000309, every first rejection was a forecast range at or below −0.25 m. H=5 reduced fallbacks on that map from 569 to 6, but the flight ended in a collision. The final horizon comparison uses the same maps that motivated H=5. The reported success rates describe this checkpoint and these maps.

```mermaid
flowchart TD
    A["Original sparse benchmark"] --> B["Compare horizons on clear routes"]
    A --> C["Block the first leg and compare controllers"]
    C --> D["Adapt GRU and refit collision head"]
    D --> E["Replay collisions and timeouts"]
    B --> F["Compare H=5 and H=10 on paired layouts"]
    E --> F
```

## Files for review

| File or directory | Contents |
|---|---|
| [Evidence index](report/zehao-evidence/jobs.csv) | Nine Slurm jobs, historical branches and local source revision identifiers |
| [Course findings in Chinese](report/blocked-horizon-findings.md) | Final paired comparison and limitations |
| [First-leg analysis](report/blocked-analysis/findings.md) and [trajectory figure](report/blocked-analysis/first-leg.png) | Spatial analysis of the original controllers |
| [horizon](report/zehao-evidence/horizon), [blocked](report/zehao-evidence/blocked) | Original horizon sweep, controller comparison, pilot and episode data |
| [adapt](report/zehao-evidence/adapt), [head](report/zehao-evidence/head) | Fine-tuned checkpoints, training records, validation predictions and flight evaluations |
| [fallback](report/zehao-evidence/fallback), [impact](report/zehao-evidence/impact), [timeouts](report/zehao-evidence/timeouts), [rejections](report/zehao-evidence/rejections) | Matched replay reports and diagnostic CSVs; first-failure counts group candidate entries by decision, rollout step and rule combination |
| [Final H=5 results](report/zehao-evidence/h5/report.md) and [paired outcomes](report/zehao-evidence/h5/paired.csv) | Final map-by-map H=5/H=10 comparison |
| [Layout generator](dreamnav/layout.py), [planner](dreamnav/planner.py) | Paired layout construction and candidate validation |

The original frozen GRU and PPO remain under `runs/world` and `runs/ppo`. The two adapted GRUs are under `report/zehao-evidence/adapt/adapt-{sparse,blocked}/world.pt`. The final collision-head checkpoint is `report/zehao-evidence/head/world-head.pt`.

## Reproduce the final comparison

Install the project in a Python 3.12 environment using the repository [setup instructions](README.md). From the repository root, run:

```bash
python -m dreamnav evaluate --controllers mpc --scenario blocked --world report/zehao-evidence/head/world-head.pt --horizon 5 --seed 300 --split test --episodes 30 --output runs/reproduce-blocked-h5
```

Change the horizon to 10 and choose a new output directory for a fresh baseline. Set the scenario to `sparse` to reproduce the paired control. The shipped H=10 references are in `head/blocked-head` and `head/sparse-head` under the evidence directory.

## Reproduce earlier stages

The following Bash examples use fresh directories for generated outputs. Run them from the repository root after activating the project environment. Training data for the adaptation run are regenerated by its collector. The original raw flight replay dataset used by the team to train the baseline GRU is not included; its trained checkpoint is supplied.

```bash
e=report/zehao-evidence
r=runs/reproduce
mkdir -p "$r"/{blocked,adapt,impact,head,timeouts,rejections,h5,fallback}
bash horizon.sbatch
for scenario in sparse blocked; do
  python -m dreamnav evaluate --controllers guided mpc ppo --world runs/world/world.pt --ppo runs/ppo/ppo.zip --scenario "$scenario" --split test --episodes 30 --seed 0 --horizon 10 --output "$r/blocked/$scenario"
done
python experiment_report.py blocked "$r/blocked"
python diagnose_mpc.py "$e/blocked/blocked" "$r/fallback"
python adapt_world.py "$r/adapt"
python impact_replay.py "$e/adapt" "$r/impact"
python train_collision_head.py "$e/adapt" "$r/head"
python diagnose_mpc.py "$e/head" "$r/timeouts" --head-timeouts
python trace_rejections.py "$e/head" "$r/rejections"
python compare_blocked_h5.py "$e/head" "$r/h5"
```

Replay commands compare positions against the saved trajectories at an absolute tolerance of 0.00001 m. PyBullet or PyTorch platform differences can affect this check. Each stage can be inspected independently using its archived outputs.
