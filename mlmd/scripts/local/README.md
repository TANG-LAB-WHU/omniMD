# Building and testing on a Windows machine with a GPU

CI has no GPU, so the device tests run on a developer's machine. These are the
scripts that do it. They hold no paths of that machine: what they need comes in
as arguments and environment variables.

| File | What it does |
| --- | --- |
| `cargo-wt.ps1` | One cargo call in any checkout, with the toolchain and patch described below; writes the log, restores `mlmd/Cargo.lock`, exits with cargo's code |
| `wt_suites.sh` | The suites, in release and debug, and the format check, through `cargo-wt.ps1`; one record with what it was run with |
| `wt_fmt_check.ps1` | `cargo fmt --check` of the mlmd packages |
| `same_numbers.py` | Whether two builds of the evaluator give the same energies, virials and forces |
| `provenance.py` | What a run was made with (commit and changes, device, driver, NVRTC, cuBLAS, rustc, environment, sha256 of programs), as JSON; `wt_suites.sh` and `same_numbers.py` call it |
| `affine.py` | Runs a script or program held to some of the processors, for timings |
| `windows-link-gnu/` | The patched crate |

```sh
export OMNIMD_TOOLCHAIN_ROOT=C:/path/to/omnimd-toolchain   # as for ../windows-env.ps1
export OMNIMD_LOG_DIR=D:/path/to/records                   # default: logs/ in the target directory
mlmd/scripts/local/wt_suites.sh my-change D:/path/to/checkout D:/path/to/target
```

Run the shell script in Git Bash (`bash` started from PowerShell is WSL's), and
keep the target directory outside the repository. The Python scripts use the
standard library only (run with 3.12).

One build, here of the engine with the GPU runtime, from the root of the checkout
in PowerShell:

```powershell
$env:OMNIMD_TOOLCHAIN_ROOT = 'C:/path/to/omnimd-toolchain'
powershell -NoProfile -ExecutionPolicy Bypass -File mlmd/scripts/local/cargo-wt.ps1 engine . mlmd/Cargo.toml D:/path/to/target "build --release -p omnimd-mlmd --features native-gpu --bin omnimd-mlmd"
```

## The toolchain and the patch

The scripts use a Rust `stable-x86_64-pc-windows-gnu` toolchain in a directory of
its own (`rustup/` and `cargo/` below `OMNIMD_TOOLCHAIN_ROOT`), activated by
[`windows-env.ps1`](../windows-env.ps1) for the one process. With the MSVC
toolchain, as in CI, plain cargo works and none of this is needed.

That toolchain's own linker directory has no assembler, which rustc needs for the
`raw-dylib` imports of the `windows-link` crate. Without the patch a build that
needs the crate stops with `dlltool could not create import library`, in which
`dlltool.exe: CreateProcess` stands, and ``could not compile `libloading` (lib)``.
`windows-link-gnu/` is
`windows-link` 0.2.1 with that one `#[link]` attribute replaced by a link to
`kernel32`, the only library the crates of this workspace import through it; a
dependency that imports from another library would fail to link. `cargo-wt.ps1`
passes it as `patch.crates-io` on the command line, so nothing else sees it.
Cargo then rewrites `mlmd/Cargo.lock` and refuses `--locked`: the script puts the
file back, and the change must not be committed.

`windows-link` is by Microsoft, under MIT or Apache-2.0; both texts are in the
directory, and [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) names it.
