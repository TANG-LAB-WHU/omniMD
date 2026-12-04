# Path map of the 2026-12-04 reorganization

This reorganization moved six documents and nothing else: no crate, manifest,
lockfile, workflow, test, fixture, script or receipt moved. Git follows each
move (`git log --follow`), and every relative link in the repository's
Markdown was rewritten to the new paths in the same change.

## Moved documents

| Old path | New path | Why |
| --- | --- | --- |
| `mlmd/NATIVE_HANDOFF.md` | [`mlmd/archive/NATIVE_HANDOFF.md`](NATIVE_HANDOFF.md) | October task brief for the native line; the sibling worktrees and the parent dispatch it names no longer apply |
| `mlmd/DATA_CONTRACT_PROPOSAL.md` | [`mlmd/archive/DATA_CONTRACT_PROPOSAL.md`](DATA_CONTRACT_PROPOSAL.md) | superseded by [`mlmd/engine/DATA.md`](../engine/DATA.md), the exact dataset schema |
| `mlmd/RELEASE.md` | [`mlmd/archive/RELEASE.md`](RELEASE.md) | publication history through 2026-10-16; later work is in the root README, ROADMAP and the bench summary |
| `mlmd/VALIDATION.md` | [`mlmd/validation/VALIDATION.md`](../validation/VALIDATION.md) | validation records kept together |
| `mlmd/LINUX_CUDA_VALIDATION.md` | [`mlmd/validation/LINUX_CUDA_VALIDATION.md`](../validation/LINUX_CUDA_VALIDATION.md) | beside its evidence, `mlmd/validation/linux-cuda-06439f1/` |
| `mlmd/PHYSICAL_DATA_VALIDATION.md` | [`mlmd/validation/PHYSICAL_DATA_VALIDATION.md`](../validation/PHYSICAL_DATA_VALIDATION.md) | validation records kept together |

## Records that still name the old paths

Committed receipts are evidence of what was run and are not rewritten:

- `mlmd/native/fixtures/resident-state-report.json` and
  `mlmd/native/fixtures/transfer-batching-report.json` cite
  `../PHYSICAL_DATA_VALIDATION.md`, now `mlmd/validation/PHYSICAL_DATA_VALIDATION.md`.
- `mlmd/native/fixtures/learning-rate-report.json`,
  `tiled-training-report.json` and `indexed-startup-report.json` record blob
  hashes of documents in `mlmd/native/`. Where this change rewrote a link in
  one of those documents, its blob changed. The hashes were point-in-time
  already (they differ between receipts), and no tracked script checks them
  again.

## Paths that the timing records cite, unchanged

The large-frame rule and its records (kept outside the repository, and the
published `mlmd/bench/results/*.json`) cite source and result paths such as
`mlmd/gpu/src/nlist.rs`, `mlmd/native/src/gpu_model.rs`,
`mlmd/native/tests/gpu_parity.rs`, `mlmd/contract/src/lib.rs`,
`mlmd/engine/src/main.rs`, `omnimd-sim/src/md/mlip.rs`,
`mlmd/bench/results/SUMMARY.md` and `mlmd/Cargo.lock`. None of them moved.
