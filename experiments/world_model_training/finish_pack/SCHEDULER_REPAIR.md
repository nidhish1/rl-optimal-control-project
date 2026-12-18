# Scheduler compatibility repair

The user observed a successful sbatch receipt for coordinator 77800 followed by
`Could not release the recorded held job: Unspecified error`. Slurm's reason
for the rejection is not established by this message alone.

The replacement parallel controller never requests --hold and never invokes
scontrol release or scontrol update. Workers depend on the current coordinator
via afterany. Before exiting, that coordinator submits its successor with the
complete afterany dependency list. The next coordinator checks all durable
completion records and actual scheduler outcomes before advancing the phase.
An unheld initial coordinator uses a one-minute start delay; the shared project
lock protects receipt publication. No scientific source or parameters change.

The recovery installer verifies the old immutable release and the embedded new
release, and preserves both. It only replaces the launch metadata if no new
parallel workers were ever submitted. It cancels only recorded coordinator jobs
whose exact names match the user's active queue; an administrative hold or an
ambiguous record causes a safe stop. Older serial scientific jobs are not
cancelled by the repair installer; the original parallel migration handles them.
The prior control file is backed up. Repeating the repair is idempotent.

If the scheduler rejects the next coordinator or a coordinator dies abruptly
before submitting its successor, accepted workers remain intact. Status shows
that no coordinator is active; run `bash "$HOME/dreamnav_parallel.sh" start`
to reconcile and resume. Ambiguous submission receipts stop rather than risking
duplicate jobs. This is not a guarantee of automatic recovery from scheduler
outages or arbitrary coordinator death. Local tests simulate rejection of every
scontrol mutation; live NYU execution remains unverified.
