# Assembly verification

- All 240 original team files are present. 238 are byte-identical to DreamNav-source.zip; only README.md and .gitignore were extended. The original README is archived in this directory.
- All source and evidence from the extended DreamNav_Run.zip are byte-identical, except the nested Git ignore and attributes configuration. The 7,484 original raw recorded-flight dataset files are intentionally omitted; their manifests and the original release identity are preserved.
- All 1,780 recovered scientific output files were checked against DreamNav_recovered_results.zip and are byte-identical.
- All 41 files in the compatibility parallel completion pack are byte-identical to the source archive. Its files shared with the recovered copy also match.
- Python syntax check: 257 files, zero errors. Shell syntax check: 103 files, zero errors.
- Critic-equation regression tests: 22 passed, one skipped. The full simulator/GPU/scheduler suite was not rerun for this assembly.
- Raw evaluation CSV check: 120 development groups (6,000 flights), 24 confirmation groups (3,600 flights); selected successes 326, 177, 312, and 107, and final successes zero in each group.
- Git ignore check in a disposable repository: none of the delivered files were ignored. The temporary .git directory and test caches were removed before packaging.
- Data restoration helper tested with the actual original release: all 7,484 recordings restored and verified; a second run verified all recordings without rewriting them.

No new research experiments or remote Git operations were performed. Historical source snapshots and scientific results were not rewritten to make different versions appear compatible.
