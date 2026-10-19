# remote.ps1 — connect to the Ascend A3 / CANNLab host and run the E2E there.
#
# Usage (from this folder):
#   Copy-Item remote.env.example remote.env   # then edit it
#   .\remote.ps1 env                 # run the read-only environment check
#   .\remote.ps1 run "npu-smi info"  # run an arbitrary command remotely
#   .\remote.ps1 push <local> <remote>
#   .\remote.ps1 pull <remote> <local>
#   .\remote.ps1 ssh                 # interactive shell
#
# Windows packaging note: `bash -s` over ssh works because the remote runs bash;
# avoid PowerShell-only path separators in the remote command strings.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('env', 'run', 'push', 'pull', 'ssh')]
    [string]$Action,
    [string]$Arg1,
    [string]$Arg2
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$envFile = Join-Path $here 'remote.env'
if (-not (Test-Path $envFile)) {
    throw "missing $envFile; copy remote.env.example to remote.env and fill it in"
}

# Load key=value pairs into global variables.
Get-Content $envFile | ForEach-Object {
    if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
    $parts = $_ -split '=', 2
    if ($parts.Count -eq 2) {
        Set-Variable -Name $parts[0].Trim() -Value $parts[1].Trim() -Scope Global
    }
}
if (-not $REMOTE_HOST -or -not $REMOTE_USER) {
    throw "remote.env must set REMOTE_HOST and REMOTE_USER"
}
if (-not $REMOTE_PORT) { $REMOTE_PORT = '22' }

$sshCommon = @()
if ($REMOTE_PORT) { $sshCommon += @('-p', "$REMOTE_PORT") }
if ($REMOTE_IDENTITY) { $sshCommon += @('-i', "$REMOTE_IDENTITY") }
if ($REMOTE_JUMP) { $sshCommon += @('-J', "$REMOTE_JUMP") }
$scpCommon = @()
if ($REMOTE_PORT) { $scpCommon += @('-P', "$REMOTE_PORT") }
if ($REMOTE_IDENTITY) { $scpCommon += @('-i', "$REMOTE_IDENTITY") }
if ($REMOTE_JUMP) { $scpCommon += @('-J', "$REMOTE_JUMP") }
$target = "$REMOTE_USER@$REMOTE_HOST"

switch ($Action) {
    'ssh' {
        & ssh @sshCommon $target
    }
    'env' {
        Get-Content (Join-Path $here 'remote_env_check.sh') -Raw | & ssh @sshCommon $target 'bash -s'
    }
    'run' {
        if (-not $Arg1) { throw "run needs a command, e.g. .\remote.ps1 run `"npu-smi info`"" }
        & ssh @sshCommon $target $Arg1
    }
    'push' {
        if (-not $Arg1 -or -not $Arg2) { throw "push <local> <remote>" }
        & scp @scpCommon -r $Arg1 "${target}:$Arg2"
    }
    'pull' {
        if (-not $Arg1 -or -not $Arg2) { throw "pull <remote> <local>" }
        & scp @scpCommon -r "${target}:$Arg1" $Arg2
    }
}
