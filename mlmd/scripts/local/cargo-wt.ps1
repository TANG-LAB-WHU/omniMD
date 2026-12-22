# cargo-wt.ps1: one cargo call in a checkout of this repository, with an isolated windows-gnu toolchain and the
# windows-link patch beside this script (README.md says why both are needed).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File cargo-wt.ps1 <log> <repo> <manifest, relative to repo>
#       <target dir> "<cargo args>" ["<test binary args>"]
#
# Reads OMNIMD_TOOLCHAIN_ROOT (the toolchain, as windows-env.ps1 takes it) and OMNIMD_LOG_DIR (default: logs/ in the
# target directory). Writes the whole output to <log dir>/wt-<log>.log (UTF-8), prints its last lines and exits with
# cargo's exit code. The patch makes cargo rewrite mlmd/Cargo.lock; the file is put back byte for byte afterwards,
# so two calls on one checkout must not overlap: the second is refused.
# <test binary args> must not start with "--": -File binding drops such an argument. Put the test filter first.
param(
    [Parameter(Mandatory = $true)][string]$Log,
    [Parameter(Mandatory = $true)][string]$Repo,
    [Parameter(Mandatory = $true)][string]$Manifest,
    [Parameter(Mandatory = $true)][string]$Target,
    [Parameter(Mandatory = $true)][string]$Command,
    [string]$TestArgs = '',
    [string]$ToolchainRoot = $env:OMNIMD_TOOLCHAIN_ROOT,
    [string]$LogDir = $env:OMNIMD_LOG_DIR
)
if (-not $ToolchainRoot) { [Console]::Error.WriteLine('set OMNIMD_TOOLCHAIN_ROOT to the isolated toolchain'); exit 2 }
. (Join-Path $PSScriptRoot '..\windows-env.ps1') -ToolchainRoot $ToolchainRoot *> $null
$Repo = (Resolve-Path -LiteralPath $Repo).Path
$env:CARGO_TARGET_DIR = $Target
if (-not $LogDir) { $LogDir = Join-Path $Target 'logs' }
[void](New-Item -ItemType Directory -Force -Path $LogDir)
$logPath = Join-Path $LogDir "wt-$Log.log"
$patch = (Join-Path $PSScriptRoot 'windows-link-gnu').Replace('\', '/')

$line = "$Command --manifest-path `"$Manifest`""
if ($Command -notmatch '^fmt') { $line += " --config `"patch.crates-io.windows-link.path='$patch'`"" }
if ($TestArgs) { $line += " -- $TestArgs" }

$name = 'omnimd-cargo-wt-' + ($Repo.ToLowerInvariant() -replace '[^a-z0-9]', '-')
$mutex = New-Object System.Threading.Mutex($false, $name)
try { $free = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $free = $true }
if (-not $free) { [Console]::Error.WriteLine("another cargo-wt.ps1 is working in $Repo"); exit 2 }
$lock = Join-Path $Repo 'mlmd\Cargo.lock'
$saved = [IO.File]::ReadAllBytes($lock)
$code = 1
try {
    Set-Location $Repo
    # Through cmd, so that the log holds cargo's bytes: PowerShell 5.1's own redirection writes UTF-16 and wraps
    # what a program prints on stderr in error records.
    $env:OMNIMD_CARGO_LINE = $line
    $env:OMNIMD_CARGO_LOG = $logPath
    & cmd.exe /d /c 'cargo %OMNIMD_CARGO_LINE% > "%OMNIMD_CARGO_LOG%" 2>&1'
    $code = $LASTEXITCODE
} finally {
    [IO.File]::WriteAllBytes($lock, $saved)
    $mutex.ReleaseMutex()
}
"exit=$code"
[IO.File]::ReadAllLines($logPath) |
    Where-Object { $_ -notmatch '^\s+(Compiling|Downloaded|Downloading|Locking|Adding|Updating|Running|Fresh|Blocking)' } |
    Where-Object { $_ -notmatch 'deprecated|^\s*(\||-->|= note|\d+ \||\^)' } |
    Select-Object -Last 80
exit $code
