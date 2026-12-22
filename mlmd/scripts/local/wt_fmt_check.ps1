# wt_fmt_check.ps1 <repo>: cargo fmt --check of the mlmd workspace's own packages in a checkout. Prints the exit code
# and the first lines of the difference, and exits with that code. (`cargo fmt --all` would take in omnimd-core and
# omnimd-sim, path dependencies that the root workspace's own check covers in root-tests.yml.) Reads OMNIMD_TOOLCHAIN_ROOT.
param([Parameter(Mandatory = $true)][string]$Repo, [string]$ToolchainRoot = $env:OMNIMD_TOOLCHAIN_ROOT)
if (-not $ToolchainRoot) { [Console]::Error.WriteLine('set OMNIMD_TOOLCHAIN_ROOT to the isolated toolchain'); exit 2 }
. (Join-Path $PSScriptRoot '..\windows-env.ps1') -ToolchainRoot $ToolchainRoot *> $null
# Still under Stop: without it a path that does not exist would leave the check to the caller's own directory.
Set-Location -LiteralPath $Repo
$ErrorActionPreference = 'Continue'
$check = & cargo fmt --manifest-path mlmd/Cargo.toml -p omnimd-mlmd -p omnimd-native -p omnimd-deepmd -p omnimd-ml-contract -p omnimd-gpu -- --check 2>&1
$code = $LASTEXITCODE
"fmt check: exit $code, $(@($check).Count) lines"
$check | Select-Object -First 40
exit $code
