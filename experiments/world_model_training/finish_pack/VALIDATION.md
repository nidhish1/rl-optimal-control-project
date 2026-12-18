# Parallel upgrade validation

The starting point was the exact embedded ZIP in the supplied `PASTE_IN_CPU_TERMINAL.txt`, SHA-256 `cd296297635fbfc102f0e5a166834940028305c096adaa92e76bf7de76b62a8e`. The original DreamNav bundle was inspected directly. The prior serial pack's static PTQ/QAT implementation (`dreamnav_finish/quantization.py`) is byte-identical, SHA-256 `c1cee291e2610e29baf411392adc6351b9a5e928a0420782dcd72ea868da43ef`.

New parallel plan tests check exact disjoint 12-run, 120 development group, 12 confirmation run group, and 150 quantization triplet partitions; balanced workloads; completed-run skipping; original resource requests; five-worker barrier dependencies; migration of recorded jobs only; adoption of the active GPU check; non-duplication after a timeout; software failure; partial scheduler capacity; and phase sequencing. Original serial tests remain as regression coverage for the reused scheduler infrastructure. Static PTQ/QAT conversion and reload tests execute actual quantized operations on the local CPU. The original critic-return math tests use the supplied original code. The local atomic checkpoint serialization check confirmed exact byte equality between the original policy writer and its atomic wrapper.

Results of completed local runs (Python 3.13.5, PyTorch 2.10.0+cpu):

- Original scheduler/installer/archive tests: 38 passed.
- New parallel plan/scheduler tests: 11 passed.
- Original static PTQ/QAT tests: 12 passed (deprecation warnings from local PyTorch).
- Original critic consistency tests: 22 passed, 1 skipped (optional GPU-dependent case).
- Atomic policy writer byte equality: passed.
- The combined recovery/science test invocation was interrupted by the local tool time limit; it is not counted as a completed test suite.

The earlier pack's validation was performed in a different environment; its claims and logs are retained under `verification/` as prior evidence only. No new real A100 training, NYU Slurm submission, or full PyBullet flight integration has been performed in this upgrade environment; it lacks the project's simulator dependencies and the live HPC scheduler. The original source and quantization checks will run on HPC. Resource scheduling, migration and retry tests use a simulated scheduler. Account limits, node availability, filesystem behavior, scheduler accounting latency, and heterogeneous CPU/GPU nodes remain real deployment limitations. The final archive is not labeled complete until all original scientific checks and artifact verification have passed.
