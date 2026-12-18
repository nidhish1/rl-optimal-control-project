# Verification record

Release verification date: 2026-12-14. This document describes checks performed before delivery. It does not assert that the user's full HPC experiment has already completed.

## Observed results

| Check | Result |
|---|---|
| Full completion-pack suite | **93 passed**, zero failed, in 18.03 seconds |
| Original corrected-math regression suite | **23 passed**, zero failed |
| Original source contract | **38 source/setup files verified** against the supplied archive; no mismatch |
| Original training recordings/cache | **2,347 recordings**, **250,210 transitions**, **227,515 eligible starting states** verified by original cache preparation |
| Actual static PTQ conversion | Passed on real PyTorch operators; three static Linear layers with integer weights and activations |
| Actual QAT optimization/conversion | Passed, including save/reload and interrupted-versus-uninterrupted recovery |
| Real CLI simulator integration | Passed: original saved actor, actual training cache, PTQ, eight QAT updates, three matched eight-step PyBullet flights |
| Completed integration rerun | Reused output; all **20 committed artifact files byte-identical** |
| Test evidence isolation | Production validator rejected the explicitly marked integration-only output |

The pack suite contains 43 recovery/progress tests, 22 workflow/parser tests, 8 archive tests, 12 actual quantization tests and 8 installer tests. Its raw log and JUnit XML are included under `verification/`.

The local runtime used Python 3.12.16 and PyTorch 2.14.0+cpu on x86-64. The real simulator test used PyBullet 3.2.7 and the original pinned drone-simulator source. The reported HPC setup used PyTorch 2.14.0+cu126. The pack uses that existing HPC environment, and a required CPU batch self-test checks its actual static-quantization execution before the 450-flight comparison.

PyTorch emitted deprecation warnings for its installed eager quantization interfaces, and the local pytest plugin emitted an API warning. The exercised operators, optimizer steps, integer conversion and reload checks completed successfully. The pack does not upgrade the active training environment to silence these warnings.

## What the tests actually exercise

### Installation and entry points

Tests verify content checksums, repeated installation, identical release identity after ZIP recompression, paths containing spaces, preservation of unrelated helper files, rejection of modified releases and unsafe archive members, and preservation of original project files.

Real subprocess tests execute `finish.sh -> launch.py -> recovery --progress-only`, including deliberately conflicting `PYTHONHOME` and `PYTHONPATH`. Checkpoint iterations, rather than stale/malformed progress JSON, determine saved progress. Invalid and nonfinite checkpoints fail without changing project bytes. An unpacked test suite can be run from outside the pack directory because its test configuration supplies the pack import path.

The delivered paste block contains the complete ZIP, verifies its SHA-256, loads its verified installer, and invokes the installed absolute entry point. Packaging checks validate shell syntax, decode the embedded payload, compare it byte-for-byte with the delivered ZIP, verify every manifest entry, and exercise installation in an isolated fixture. Those fixture checks do not submit live jobs.

### Training recovery

Tests use real model/optimizer artifacts to check malformed CSV tails, missing/duplicate/nonfinite saved rows, actual checkpoint authority, checkpoint-grid completeness, final-alias identity, tensor/normalization metadata, optimizer moments and step counts, random state, read-only inspection, exact backup preservation, and validation of every run before a CSV edit.

Completed/frozen evidence is protected. Empty evaluation initialization can be preserved and retried; substantive evidence without a valid specification is not silently discarded. Mutating recovery requires the currently recorded Slurm worker identity.

### Scheduling

Simulations exercise the complete stage chain through archive creation and termination, existing active-job adoption, held-worker release, successor dependencies, accepted-receipt crash windows, missing receipt mappings, accounting delays, API rejections/outages, stale held flags, duplicate avoidance, resource retries with and without progress, software failures, and read-only status.

Accounting parser tests retain elapsed allocation time, allocated CPU time, memory/CPU/GPU/resource fields and timestamps. The actual tensor progress inspector is invoked through a bounded subprocess for training retry decisions. The quantization-check worker validates original checkpoints before the static conversion self-test.

### Quantization and simulator execution

Tests exercise real static quantized operators, exact save/reload, rejection of dynamic and fake-only models, unchanged teacher parameters, frozen-teacher/independent-student gradients, deterministic QAT continuation, disjoint sampling, train/test course separation, corrupted artifact rejection, and atomic three-arm course recovery.

The CLI integration additionally used the supplied short marked study and actual recordings through the original cache, and flew all three representations in PyBullet. Eight steps and eight QAT updates test execution only. They cannot establish the final study's success rates, latency gains or quantization quality. The production course/seed/update matrix must still run on HPC.

### Archive integrity

Tests verify CRC, byte counts and SHA-256; allowlisted collection; preservation of unrelated/earlier successful archives; exclusion of environments, caches, raw training corpora and unrelated home data; refusal to follow links; and partial status when files change while being copied. Temporary atomic writes are excluded while interrupted diagnostic evidence is retained.

## Practical boundaries

No live NYU scheduler or the user's current HPC filesystem was accessible during local verification. Queue/partition/account acceptance, current worker state, quota, cluster availability and actual full-run outcomes are checked at execution time. A simulated scheduler test is not a claim that a live job was submitted. No package can guarantee completion through an indefinite service outage or exhausted storage; explicit failures retain diagnostics and stop unsupported scientific claims.

The source contract intentionally targets the supplied corrected-math release. A different version is reported and preserved rather than automatically rewritten while training is active. Production protocol changes require a separate study decision, not editing this immutable installed release.

## Reproduce the focused tests (optional; not a launch step)

From an extracted code pack on a machine with the original project and its tested environment:

```bash
cd /absolute/path/to/extracted/pack
DREAMNAV_PROJECT="$HOME/DreamNav_Run" "$HOME/DreamNav_Run/.venv/bin/python" -m pytest tests -q
```

To run the original mathematical regression tests:

```bash
cd "$HOME/DreamNav_Run"
"$HOME/DreamNav_Run/.venv/bin/python" -m pytest tests/test_bptt_consistency.py -q
```

These are verification commands for review. The user-facing one-paste start automatically queues the necessary operational checks; manually running this test suite is not required.
