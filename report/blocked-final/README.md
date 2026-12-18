# DreamNav · Blocked navigation / 受阻航线导航

[IEEE preview / 两页预览](preview.pdf) · [LaTeX](dreamnav_sections.tex) · [Figure / 矢量图](ranges.pdf) · [Protocol / 预注册](data/p13-plan.md)

**Start here.** The early 0/30 result used sparse-only PPO. We trained a separate policy on both sparse and blocked layouts. Each controller flew once on each of 400 new blocked layouts. We recommend mixed PPO for this simulation and keep H5 with the second refitted collision readout as the model-based reference.

**最终对照请从这里开始。** 早期 0/30 来自只在 sparse 场景训练的旧 PPO。本次使用 sparse 与 blocked 混合训练的另一份 PPO 权重。每种控制器在同一批 400 张新 blocked 地图上各飞一次。当前仿真推荐混合训练 PPO，采用第二份重拟合碰撞头的 H5 作为模型式规划对照。

| Controller / 控制器 | Success / 成功 | Collision / 碰撞 | Timeout / 超时 | Median act time / 决策耗时中位数 |
|---|---:|---:|---:|---:|
| PPO 2 | 393 (98.25%) | 2 | 5 | 0.33 ms |
| H5 128 × 4 | 359 (89.75%) | 33 | 8 | 14.20 ms |
| H5 64 × 4 | 360 (90.00%) | 35 | 5 | 10.47 ms |
| H5 128 × 2 | 340 (85.00%) | 46 | 14 | 7.28 ms |
| H5 64 × 2 | 328 (82.00%) | 56 | 16 | 5.43 ms |

PPO alone succeeded on 40 layouts and full H5 alone on six (exact paired p = 3.10 × 10⁻⁷). With 256 proposals, 64 × 4 versus 128 × 2 did not clear the adjusted threshold (p = 0.035, α = 0.025). Times are medians of per-layout means on a single CPU thread. PPO used 503,808 training transitions and H5 used 220,494. Different budgets and training distributions limit generalization.

仅 PPO 成功 40 张，仅完整 H5 成功 6 张。等候选预算下，64 × 4 与 128 × 2 的差异未达到校正后的显著性标准。计时为各图单线程 CPU 平均决策时间的中位数。两者训练步数和场景分布不同，结论限于这组权重和仿真场景。

## Evidence / 证据索引

| Study | Question / 问题 | Evidence / 文件 |
|---|---|---|
| P7 | Late range rejection / 远期测距下限 | [Episodes](data/p7.csv) |
| P8 | Forecast error by step / 逐步预测误差 | [Summary](data/p8.json) |
| P9 | Feedback clipping / 递归输入裁剪 | [Episodes](data/p9.csv) |
| P10 | Identical action sequences / 同动作预测对照 | [Summary](data/p10.json) |
| P11 | Collision readout / 碰撞预测层 | [Episodes](data/p11.csv) |
| P12 | Reduced search / 搜索预算缩减 | [Episodes](data/p12.csv) |
| P13 | Matched search and PPO / 同图搜索与 PPO | [Episodes](data/p13.csv) · [Statistics](data/p13-results.json) |

Run **python report/blocked-final/verify.py** from the repository root with Python 3.10+. It checks 3,700 saved closed-loop episodes and recomputes seven paired tests without flying. P8 and P10 are aggregate diagnostics. The protocol records original script and checkpoint hashes. This compact release omits new training binaries, raw simulation traces and cluster logs.

在仓库根目录运行上述命令即可离线核对逐图记录和七项配对检验。P8、P10 只包含汇总数据。预注册保留原始实验脚本与权重哈希，本次精简提交不含新增权重、仿真轨迹和集群日志。

In P7 and P9, low relaxes only the range floor after step five and k5 truncates all physical checks except finiteness. In P11, short means H5 and clip means H10 with clipped feedback. Suffixes 0, 1 and 2 denote the original and refitted readouts. Budget labels give candidates per round × rounds, with one eighth retained as elites. Studies use separate layouts.

P7 和 P9 中 low 仅放宽后五步的测距下限，k5 在后五步只保留有限性检查。P11 的 short 表示 H5，clip 表示带反馈裁剪的 H10，后缀 0、1、2 表示原版与两份重拟合权重。预算写作每轮候选数 × 轮数，精英比例 1/8。各实验地图独立。

## Team report / 合并报告

Copy dreamnav_sections.tex and ranges.pdf into the Overleaf project root. Load graphicx, booktabs and amsmath, then use \input{dreamnav_sections}. Compile preview.tex separately with XeLaTeX for the standalone preview.

将上述正文和图片放到 Overleaf 根目录，加载三个宏包后在主文档中引入正文。合并时检查编号、浮动图表和总页数。preview.tex 仅供独立预览。
