# DreamNav parallel completion pack — start here

## Start or upgrade (one paste)

1. Open ONE CPU Jupyter session on the same NYU Cloud Bursting service and account where `$HOME/DreamNav_Run` is installed. Open Terminal.
2. Open `PASTE_IN_CPU_TERMINAL_PARALLEL.txt` on your computer. Copy its entire contents (first line through last line). Paste it into Terminal and press Enter.
3. Look for `PARALLEL AUTOMATION QUEUED OR ALREADY ACTIVE`. After acceptance, Jupyter may close; all remaining work runs as Slurm jobs. No upload, extraction, activation, project deletion, GPU Jupyter session or manually entered job number is needed.

Do not run the old `queue_dreamnav.py`, `dreamnav_finish.sh`, or individual `run.sh submit-*` commands while this replacement controller is active. They were designed for the serial workflow.

## Existing jobs and data

The upgrade reads the existing job journals and stops the old serial coordinator and its known train, evaluate, dynamic quantization, static quantization, check/export jobs if they are still active. It waits for their termination before starting overlapping workers. It preserves the original project, existing files, completed runs, frozen checkpoint selections, completed evaluation groups, and committed PTQ/QAT artifacts. Setup and GPU check jobs are adopted rather than cancelled. The old optional dynamic INT8 comparison is not required; its existing evidence remains, but unfinished dynamic work is not repeated. The cancellation scope is limited to the recorded DreamNav jobs whose names match the queue. Unrelated jobs are untouched. If scheduler receipts are ambiguous, the pack refuses to migrate rather than risk a duplicate.

A stopped training run resumes from the saved recovery checkpoint (normally every 250 updates); up to 249 unsaved updates may need to be recomputed. If it stopped before its first usable checkpoint, the incomplete directory is preserved and the run restarts from its original seed. Incomplete flight groups may be replayed, but verified completed groups are reused. An in-progress serial archive is retired and the new archive is produced at the end. An existing unrelated or previously generated archive is backed up if necessary.

## Requested parallelism

| Phase | Concurrent workers requested | Work |
|---|---:|---|
| Setup and GPU check | 1 each, only if required | Original prerequisites |
| Corrected critic training | Up to 5 GPU jobs, one A100 each | Remaining 12 variant/seed runs, balanced using remaining saved updates; each run retains its own directory |
| Development | 5 CPU jobs | 120 checkpoint groups, 50 courses per group, total 6,000 flights (24 groups per lane if all are needed) |
| Freeze | 1 CPU job | Verify development evidence and freeze original selections |
| Confirmation | 5 CPU jobs | 12 run groups; each has 150–300 flights depending on identical selected/final policy aliasing |
| PTQ and QAT preparation | 3 CPU jobs, one for each seed | Separate FP32, static PTQ and QAT policies and matched single-model latency tests |
| Quantization flights | 5 CPU jobs | 150 matched three-arm triplets, 450 flights total (90 flights per worker if all needed) |
| Merge and export | 1 CPU job each | Original validators/reports; verified data.zip |

Five GPU jobs request the original 8 CPUs, 48G RAM, 16h wall time and one A100 apiece. Evaluation and flight lanes request 4 CPUs, 12G, up to 16h. Model preparation jobs request 4 CPUs, 12G, up to 4h. Single shared-file preparation, merge, and archive jobs use CPU resources. The coordinator uses 1 CPU and 2G and exits after each scheduling action. Slurm starts jobs when allowed by resource and account limits; the pack cannot guarantee all five run simultaneously. If a group submission is rejected after some workers are accepted, the accepted subset runs first and the rest are queued later. Per-run training time is not the parallel experiment's overall wall time. Compare FP32/PTQ/QAT timings within the same seed benchmark or flight triplet; hardware/load variation across workers can affect timing.

The original source, 18,000-update training budget, three seeds, four critic variants, fixed GRU, checkpoint grid, selection rule, course ranges, calibration sample sizes and 2,000 QAT updates are unchanged. Only scheduling, disjoint work assignment, atomic file publication and final aggregation are new. Source code stays outside the scientific project. Existing runtime identity checks remain strict; a different GPU or software/runtime combination is not silently merged.

## Progress (in any new CPU terminal)

```bash
bash "$HOME/dreamnav_parallel.sh" status
```

This prints progress and returns to the prompt. It reports job IDs and scheduler states per worker, 12-run / 216,000-update training progress, development and confirmation groups, saved QAT updates, and completed quantization flights out of 450. `PENDING` usually means waiting for resources or a dependency, not an error. `RUNNING` means executing. Stage barriers automatically advance when all workers in the phase finish. You can also see the scheduler directly:

```bash
squeue -u "$USER" -o "%.10i %.32j %.12T %.12M %R"
```

To inspect any displayed task's log (replace the stage name with the one you see):

```bash
bash "$HOME/dreamnav_parallel.sh" logs --stage train-0
bash "$HOME/dreamnav_parallel.sh" logs --stage dev-0
bash "$HOME/dreamnav_parallel.sh" logs --stage quant-model-0
bash "$HOME/dreamnav_parallel.sh" logs --stage quant-flight-0
```

There is no need to keep an idle CPU session open. Reopen one later and run `status` again. Bounded automatic retries are allowed for resource/host interruptions (training and evaluations up to eight retries per lane, quantization and other new workers up to three). For long-task timeouts, a retry requires saved progress; the actual saved state is validated in the worker before resuming. Software errors or invalid evidence do not cause blind retries. Ordinary worker failures produce a partial diagnostic archive after surviving workers finish. If the scheduler itself becomes unavailable or cannot accept the coordinator/export, archive creation may not be possible; the status, receipts and logs remain in the project. If the coordinator disappears without a terminal outcome, repeat the same paste to requeue it; known workers are adopted, not duplicated.

## Download and analyze

Only consider the experiment complete when status shows both:

```
Automation: complete
Archive: /home/kc5511/data.zip (complete; ... bytes)
```

The exact archive location is `$HOME/data.zip`. Refresh the home folder in Jupyter's file browser and download `data.zip`. Upload it to the analysis chat. The top-level `status.json` must have `"complete": true`. A partial archive contains useful diagnostic data but is not completed science. Keep all original HPC files until the archive has been downloaded and verified.

## Verification scope

This is a scheduling upgrade to the exact previously delivered pack. Its real static PTQ/QAT implementation is byte-for-byte unchanged. The included validation record describes tests executed locally, not live NYU GPU allocations or a completed full study. On HPC, the original scientific completion gates still run before final publication.
