#!/bin/bash
# wt_suites.sh TAG REPO TARGET: the test suites of the mlmd workspace in checkout REPO, built into TARGET, one cargo
# call at a time through cargo-wt.ps1 (Git Bash on Windows, with a GPU: OMNIMD_REQUIRE_GPU=1 is set, so a missing
# device fails). In release: the workspace, the engine with the GPU runtime, the GPU crates, and those again with the
# neighbor search always packed on the device (OMNIMD_DEVICE_PACK_ATOMS=0). In debug: the GPU crates and the engine.
# Then the format check. Logs are LOGS/wt-TAG-*.log; the record is LOGS/wt-suites-TAG.txt: what it was run with
# (provenance.py), a line per suite, and what `git status` says at the end. An existing record is not overwritten.
# Exits non-zero when a suite does.
#
#   OMNIMD_TOOLCHAIN_ROOT  the isolated toolchain (required, see README.md)
#   OMNIMD_LOG_DIR         LOGS (default TARGET/logs; better a place `cargo clean` does not empty)
#   OMNIMD_BUILD_PREFIX    a command put before each build and before each run on the GPU, for a machine where
#   OMNIMD_GPU_PREFIX      others build and compute too (a script that waits for its turn, then runs its arguments)
[ $# -eq 3 ] || { sed -n '2,16s/^# \{0,1\}//p' "$0"; exit 2; }
TAG=$1; REPO=$2; TARGET=$3
HERE=$(cd "$(dirname "$0")" && { pwd -W 2> /dev/null || pwd; })
LOGS=${OMNIMD_LOG_DIR:-$TARGET/logs}
export OMNIMD_LOG_DIR=$LOGS OMNIMD_REQUIRE_GPU=1
export PATH="$(cygpath -u "$CUDA_PATH")/bin:$PATH"
unset OMNIMD_DEVICE_PACK_ATOMS
mkdir -p "$LOGS"
OUT=$LOGS/wt-suites-$TAG.txt
[ ! -e "$OUT" ] || { echo "$OUT exists; take another tag"; exit 2; }
bad=0
cargo_wt() { # prefix, log name, cargo arguments
  $1 powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$HERE/cargo-wt.ps1" "$TAG-$2" "$REPO" mlmd/Cargo.toml \
    "$TARGET" "$3" > /dev/null 2>&1
}
run() { # name, cargo arguments, what to put before the run if not OMNIMD_GPU_PREFIX
  cargo_wt "$OMNIMD_BUILD_PREFIX" "$1-build" "$2 --no-run"; code=$?
  log=$LOGS/wt-$TAG-$1-build.log
  if [ $code -eq 0 ]; then
    cargo_wt "${3-$OMNIMD_GPU_PREFIX}" "$1" "$2 --no-fail-fast"; code=$?
    log=$LOGS/wt-$TAG-$1.log
  fi
  [ $code -eq 0 ] || bad=1
  counts=$(grep '^test result: ' "$log" | awk '{p += $4; f += $6; i += $8}
    END {printf "passed %d failed %d ignored %d", p, f, i}')
  echo "$1 [$2]: exit=$code $counts skipped $(grep -c 'SKIPPED DEVICE TEST' "$log")" >> "$OUT"
}
{
  echo "suites of $TAG, started $(date '+%Y-%m-%d %H:%M:%S %z')"
  python "$HERE/provenance.py" --repo "$REPO" || echo "provenance.py failed"
} > "$OUT" 2>&1
run t1 "test --release --workspace" "" # the default features: no device
run t2 "test --release -p omnimd-mlmd --features native-gpu"
run t3 "test --release -p omnimd-gpu -p omnimd-native --features omnimd-native/gpu"
export OMNIMD_DEVICE_PACK_ATOMS=0
run t3var0 "test --release -p omnimd-gpu -p omnimd-native --features omnimd-native/gpu"
unset OMNIMD_DEVICE_PACK_ATOMS
run t4 "test -p omnimd-gpu -p omnimd-native --features omnimd-native/gpu"
run t5 "test -p omnimd-mlmd --features native-gpu"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$HERE/wt_fmt_check.ps1" "$REPO" \
  > "$LOGS/wt-$TAG-fmt.log" 2>&1 || bad=1
{
  head -1 "$LOGS/wt-$TAG-fmt.log" | tr -d '\r'
  echo "ended $(date '+%Y-%m-%d %H:%M:%S %z') at $(git -C "$REPO" rev-parse HEAD); git status:"
  git -C "$REPO" status --short
  [ $bad -eq 0 ] && echo "all suites passed" || echo "SOMETHING FAILED"
} >> "$OUT"
cat "$OUT"
exit $bad
