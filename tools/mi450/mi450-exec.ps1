# Run a bash payload on an MI450 (gfx1250) node: optional repo sync, idle-GPU selection, gpu-lock on node2, hard timeouts, hang watchdog.
# ASCII only (Windows PowerShell 5.1 and pwsh).
#
#   mi450-exec.ps1 -Node node1|node2|node3|node4 -Payload '<bash>' [-PayloadFile file.sh] [-Sync] [-TimeoutSec 600] [-GpuIdx N] [-NoGpu]
#
# What the payload sees (exported by the bootstrap):
#   $W          work dir on the node   (node1: /data/user/amdrustdsl, node2: ~/amdrustdsl);  $SRC = $W/src (the synced repo), $CARGO_TARGET_DIR = $W/target
#   $IDLE_GPU   index of an idle GPU picked by the bootstrap (amd-smi: no process, GFX activity low, VRAM nearly empty), or empty when none is idle / -NoGpu
#   gpurun CMD  runs CMD on that GPU with HIP_VISIBLE_DEVICES=$IDLE_GPU and a hard `timeout -s KILL $GPU_TIMEOUT`; on node2 it goes through /usr/local/bin/gpu-lock
#               (the lock is taken exactly once, at this leaf: never nest gpurun, never lock builds). On a hang (exit 137 / 124) it prints a HANG line and exits: do NOT retry blindly.
# Docker (node3 default, -NoDocker to opt out): gpurun runs its command inside the pinned ROCm container (lock + GPU selection on the host).
# Hard limits: the whole payload runs under `timeout -s KILL <TimeoutSec>` (its own process group, so children die too); gpurun has its own limit (-GpuTimeoutSec, default 120).
# Output: only what the payload prints (the node's login banner is filtered); the exit code of the payload is the exit code of this script (250 = ssh / sync failure, 251 = no idle GPU).
param(
    [Parameter(Mandatory = $true)][ValidateSet('node1', 'node2', 'node3', 'node4')][string]$Node,
    [string]$Payload = '',
    [string]$PayloadFile = '',
    [switch]$Sync,
    [string[]]$Env = @(),   # extra environment of the payload: 'K=V' (single quotes in V are not allowed)
    [switch]$Bundle,   # with -Sync: also ship the git history (a bundle of HEAD and origin/Main, about 8 MB) so $SRC is a git repo: perf_ab-style A/B runs can add worktrees of other commits
    [int]$TimeoutSec = 600,
    [int]$GpuTimeoutSec = 120,
    [int]$GpuIdx = -1,
    [switch]$NoGpu,
    [switch]$DryRun,   # print the node-side bootstrap instead of running it (no connection)
    [string]$Repo = '',
    [int]$MemGiB = 64,     # address-space limit of -NoGpu payloads / memory cgroup of GPU payloads (GiB)
    [int]$CargoJobs = 32,  # CARGO_BUILD_JOBS of the payload (the payload may override it)
    [switch]$NoDocker,   # node3: run gpurun's command on the host instead of inside the pinned container (the default there is docker: user rule 2026-11-24)
    [string]$DockerImage = '',   # default: the node's pinned image (cfg.image)
    [string]$Tag = 'sched'   # session name: the work dir (src, target, logs) is $BASE/ws/<Tag>; the toolchain (cargo, rustup) is shared at $BASE. Two sessions must use two tags (one account on the node).
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Repo) { $Repo = (Get-Location).Path }
$cfg = @{
    node1 = @{ host = '192.0.2.1'; work = '/data/user/amdrustdsl'; lock = $false }
    # node2: docker (user rule 2026-11-24); the only image present with ROCm 10.2 + amdclang++ + rocprofv3 (none pulled); the work dir is under $HOME
    node2 = @{ host = 'gpu-node.example.invalid'; work = '$HOME/amdrustdsl'; lock = $true; pergpu = $true; nosmi = $true; docker = $true; image = '<node-image>'; mount = '$HOME/amdrustdsl' }   # the per-GPU gpu-lock (-g) since 2026-11-22
    # node4 (gpu-node.example.invalid): key login as user; shared node (other users): the node's gpu-lock is the old whole-node one (no -g)
    # node4: docker (2026-11-24); the only present image with ROCm >= 10.2 + amdclang++ is the Triton CI one (ROCm 10.3.0 as python wheels,
    # no /opt/rocm: the container links /opt/rocm to the wheel's devel tree before running, `rocm`); whole-node gpu-lock
    node4 = @{ host = 'gpu-node.example.invalid'; work = '/data/user/amdrustdsl'; lock = $true; nosmi = $true; docker = $true; image = '<node-image>'; mount = '/data/user'; rocm = '/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel' }
    node3 = @{ host = '192.0.2.3'; user = 'amd'; work = '/data/user/amdrustdsl'; lock = $true; pergpu = $true; password = $true; docker = $true; image = '<node-image>'; mount = '/data/user'; extra = 'export HIPCC_COMPILE_FLAGS_APPEND=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 CCC_OVERRIDE_OPTIONS=+--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15' }   # Ubuntu 26.04: gcc 16 has no libstdc++ headers; clang must use gcc 15
}[$Node]
$user = if ($cfg.user) { $cfg.user } else { 'user' }
$key = Join-Path $env:USERPROFILE '.ssh\id_ed25519'
$kh = Join-Path $env:USERPROFILE '.ssh\mi450_known_hosts'
$wsdir = "$($cfg.work)/ws/$Tag"
$sshBase = @('-i', $key, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new', '-o', "UserKnownHostsFile=$kh", "$user@$($cfg.host)")
$scpAuth = @('-i', $key, '-o', 'BatchMode=yes')
# a dead node fails fast: no answer to the connect in 20 s, or 3 missed keep-alives (45 s) on an open connection

# node3: key login is NOT allowed (policy): password login only, through a local credential-helper helper (%USERPROFILE%\.ssh\<node>-credential-helper.cmd,
# outside the repo: the password never enters the repository). No key is ever installed on the node.
if ($cfg.password) {
    $credential-helper = Join-Path $env:USERPROFILE ".ssh\$Node-credential-helper.cmd"
    if (-not (Test-Path $credential-helper)) { Write-Error "missing $credential-helper (echoes the node password)"; exit 250 }
    $env:SSH_credential-helper = $credential-helper; $env:SSH_credential-helper_REQUIRE = 'force'; if (-not $env:DISPLAY) { $env:DISPLAY = 'x' }
    $pw = @('-o', 'PubkeyAuthentication=no', '-o', 'PreferredAuthentications=password,keyboard-interactive', '-o', 'NumberOfPasswordPrompts=1')
    $sshBase = $pw + @('-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new', '-o', "UserKnownHostsFile=$kh", "$user@$($cfg.host)")
    $scpAuth = $pw
}

function Invoke-Remote([string]$bash, [switch]$Wrap) {
    if ($Wrap) { $bash = "echo @@MI450-BEGIN@@`n" + $bash + "`n" + 'echo "@@MI450-END rc=$?@@"' }
    # base64 transport: no quoting problems, no ';' on the ssh command line
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($bash -replace "`r`n", "`n")))
    $remote = "echo $b64 | base64 -d | bash -l"
    $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $lines = & ssh @sshBase $remote 2>&1
    $ErrorActionPreference = $eap
    $rc = $LASTEXITCODE
    if ($env:MI450_RAW) { $lines | ForEach-Object { Write-Host "RAW| $_" } }
    $inside = $false
    $exit = $null
    foreach ($l in $lines) {
        $s = "$l"
        if ($s -match '^@@MI450-END rc=(\d+)@@') { $exit = [int]$Matches[1]; $inside = $false; continue }
        if ($s -eq '@@MI450-BEGIN@@') { $inside = $true; continue }
        if ($inside) { Write-Host $s }
    }
    if ($null -eq $exit -and $Wrap -and $script:retry -lt 2) { $script:retry++; Start-Sleep 5; return (Invoke-Remote $bash.Substring($bash.IndexOf("`n") + 1, $bash.LastIndexOf("`n") - $bash.IndexOf("`n") - 1) -Wrap) }   # the sync steps are idempotent: a dropped connection is retried (never the payload: no blind retry of a GPU run)
    $script:retry = 0
    if ($null -eq $exit) { Write-Error "no end marker (ssh rc=$rc): the connection or the node failed" -ErrorAction Continue; return 250 }
    return $exit
}

if ($Sync) {
    # tracked + untracked-not-ignored files of the working tree (uncommitted edits included), streamed as one tar to $W/src
    Push-Location $Repo
    $list = Join-Path $env:TEMP ("mi450-files-" + [guid]::NewGuid().ToString('N') + '.txt')
    $tgz = Join-Path $env:TEMP ("mi450-src-" + [guid]::NewGuid().ToString('N') + '.tgz')
    (git ls-files --cached --others --exclude-standard) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Set-Content -Encoding ASCII $list
    & tar -czf $tgz -T $list
    Pop-Location
    $sz = [math]::Round((Get-Item $tgz).Length / 1MB, 1)
    Write-Host "[mi450] syncing $sz MB to $Node"
    $rcMk = Invoke-Remote ("timeout -s KILL 60 mkdir -p " + $wsdir.Replace('$HOME', '~')) -Wrap
    if ($rcMk -ne 0) { Write-Error "the node does not answer (mkdir rc=$rcMk): not syncing"; Remove-Item $list, $tgz -ErrorAction SilentlyContinue; exit 250 }
    $scpArgs = $scpAuth + @('-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new', '-o', "UserKnownHostsFile=$kh")
    $eap2 = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $scprc = 1; for ($try = 0; $try -lt 3 -and $scprc -ne 0; $try++) { if ($try -gt 0) { Start-Sleep 5 }; & scp @scpArgs $tgz ($user + "@" + $cfg.host + ":" + $wsdir.Replace('$HOME', '~') + "/src.tgz") 2>&1 | Out-Null; $scprc = $LASTEXITCODE }
    $ErrorActionPreference = $eap2
    if ($Bundle) {
        Push-Location $Repo; $bun = Join-Path $env:TEMP ("mi450-" + [guid]::NewGuid().ToString('N') + '.bundle'); $headSha = (git rev-parse HEAD).Trim(); & git bundle create $bun HEAD origin/Main 2>&1 | Out-Null; Pop-Location
        $ErrorActionPreference = 'Continue'; & scp @scpArgs $bun ($user + "@" + $cfg.host + ":" + $wsdir.Replace('$HOME', '~') + "/src.bundle") 2>&1 | Out-Null; $ErrorActionPreference = $eap2; Remove-Item $bun -ErrorAction SilentlyContinue
    }
    if ($scprc -ne 0) { Write-Error "scp failed ($scprc)"; exit 250 }
    $ok = Invoke-Remote ("W=$wsdir; cd `$W && rm -rf src.new src.old && mkdir src.new && timeout -s KILL 300 tar -xzf src.tgz -C src.new && { find src.new -type f \( -name '*.sh' -o -name '*.py' -o -name '*.rs' -o -name '*.toml' -o -name '*.md' -o -name '*.txt' -o -name '*.lock' -o -name '*.hip' -o -name '*.cpp' -o -name '*.h' -o -name '*.asm' -o -name '*.tbl' -o -name '*.json' -o -name '*.yml' -o -name '*.tsv' -o -name '.gitignore' -o -name '.gitattributes' -o -name '*.ps1' -o -name '*.irv1' -o -name '*.s' \) -print0 | xargs -0 -r sed -i 's/\r$//'; [ -d src ] && mv src src.old; mv src.new src; rm -rf src.old src.tgz; echo SYNCED; }") -Wrap
    if ($Bundle) {
        $okb = Invoke-Remote ("W=$wsdir; cd `$W/src && rm -rf .git && git init -q && git fetch -q ../src.bundle '+refs/remotes/origin/*:refs/remotes/origin/*' HEAD:refs/b/head && git update-ref --no-deref HEAD `$(git rev-parse refs/b/head) && git reset -q && rm -f ../src.bundle && echo BUNDLED `$(git rev-parse --short HEAD)") -Wrap
        if ($okb -ne 0) { Write-Error 'bundle step failed'; exit 250 }
    }
    Remove-Item $list, $tgz -ErrorAction SilentlyContinue
    if ($ok -ne 0) { Write-Error 'sync failed'; exit 250 }
}

if ($PayloadFile) { $Payload = Get-Content -Raw -LiteralPath $PayloadFile }
# node2 / node4 (2026-11-24: both nodes were lost within minutes of an amd-smi / rocm-smi query after GPU work): no smi METRIC queries in a
# payload - only `timeout <s> amd-smi list` - and a GPU payload names its GPU (-GpuIdx: no amd-smi idle-GPU probe). The bootstrap also
# shadows amd-smi / rocm-smi with refusing functions, so scripts the payload calls are covered too.
$smiShadow = ''
if ($cfg.nosmi) {
    # (a timed `amd-smi list` may sit anywhere on a line and feed pipes / redirects: it is removed before the test)
    $bad = ($Payload -split "`n") | Where-Object { $_ -notmatch '^\s*#' -and $_ -notmatch '^sampler\(\) \{' -and (($_ -replace 'timeout\s+(-s\s+\w+\s+)?\d+\s+amd-smi\s+list\b', '') -match '\b(amd-smi|rocm-smi|amdsmi)\b') }
    if ($bad) { Write-Error "$Node`: REFUSED - smi metric queries are forbidden in payloads on this node (only 'timeout N amd-smi list'): $($bad | Select-Object -First 1)"; exit 3 }
    if (-not $NoGpu -and $GpuIdx -lt 0) { Write-Error "$Node`: a GPU payload must name its GPU (-GpuIdx N): the amd-smi idle-GPU probe is not used on this node"; exit 3 }
    $smiShadow = @"

# (node2 / node4) smi queries are forbidden after GPU work: amd-smi only as 'amd-smi list' under a 20 s timeout, rocm-smi never
amd-smi() { if [ "`${1:-}" = list ]; then timeout -s KILL 20 /usr/bin/env amd-smi list; else echo "REFUSED: amd-smi `$* (smi metric queries are forbidden on this node)" >&2; return 3; fi; }
rocm-smi() { echo "REFUSED: rocm-smi `$* (forbidden on this node)" >&2; return 3; }
export -f amd-smi rocm-smi
export MX_NOSMI=1
"@
}
if (-not $Payload.Trim()) { if ($Sync) { exit 0 } else { Write-Error 'no payload'; exit 2 } }

$lockCmd = if ($cfg.pergpu) { '/usr/local/bin/gpu-lock -g $IDLE_GPU ' } elseif ($cfg.lock) { '/usr/local/bin/gpu-lock ' } else { '' }
# docker mode (node3 by default): builds stay on the host; every gpurun leaf runs its command INSIDE the pinned container. The GPU lock and
# HIP_VISIBLE_DEVICES are taken on the HOST, then `docker run` (one named container per leaf, listed in $W/.mx_containers so the deadline's
# tree kill also kills it; a leaf timeout `docker kill`s its own). The container sees /data/user at the same path (host-built binaries and
# their inputs), runs as the host user (files stay writable on the host) with the video / render groups, and gets the leaf's environment
# except the host's PATH / HOME / library paths. The image's ROCm lives under /root (root-only), so the container runs as root with the image's
# entrypoint; every file it leaves under the session's work dir is handed back to the host user afterwards.
$useDocker = if ($cfg.docker -and -not $NoDocker) { 1 } else { 0 }
if (-not $DockerImage) { $DockerImage = $cfg.image }
$dockerMount = if ($cfg.mount) { $cfg.mount } else { '/data/user' }
$noGpuFlag = if ($NoGpu) { 1 } else { 0 }
$envLines = ($Env | ForEach-Object { $kv = $_ -split '=', 2; "export $($kv[0])='$($kv[1])'" }) -join "`n"
$boot = @"
export BASE=$($cfg.work)
export W=`$BASE/ws/$Tag
mkdir -p `$W
: > `$W/.mx_containers
export SRC=`$W/src CARGO_TARGET_DIR=`$W/target
export CARGO_HOME=`$BASE/cargo RUSTUP_HOME=`$BASE/rustup
export PATH=`$CARGO_HOME/bin:/opt/rocm/bin:`$PATH
export GPU_TIMEOUT=$GpuTimeoutSec
$($cfg.extra)
IDLE_GPU=''
if [ $noGpuFlag = 0 ]; then
  if [ $GpuIdx -ge 0 ]; then IDLE_GPU=$GpuIdx; else
    # idle = no process on it, VRAM < 2 GB used, GFX activity < 5 % (amd-smi); the first such GPU
    IDLE_GPU=`$(amd-smi metric -g all --json 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
d = d.get("gpu_data", d) if isinstance(d, dict) else d
def num(x):
    if isinstance(x, dict): x = x.get("value", 0)
    try: return float(x)
    except Exception: return 0.0
for g in d:
    idx = g.get("gpu", None)
    act = num(g.get("usage", {}).get("gfx_activity", 0))
    used = num(g.get("mem_usage", {}).get("used_vram", 0))
    if idx is not None and act < 5 and used < 2048:
        print(idx); break
' 2>/dev/null)
  fi
fi
export IDLE_GPU
if [ -n "`$IDLE_GPU" ]; then export HIP_VISIBLE_DEVICES=`$IDLE_GPU; fi
export PERF_AB_GPU_WRAP="${lockCmd}timeout -s KILL `$GPU_TIMEOUT"
$envLines
export MX_DOCKER=$useDocker MX_IMAGE='$DockerImage' MX_MOUNT=$dockerMount MX_ROCM='$($cfg.rocm)'
$smiShadow
# the container leaf: a SCRIPT (not a shell function: a gpu-lock that runs its command with a clean environment - node4's - drops exported
# functions and variables), called inside gpu-lock + timeout on the host as `bash $W/.mx_docker.sh NAME ENVFILE GPU CMD..`; the
# environment file is written by gpurun BEFORE the lock (the payload's variables, minus the host's PATH / HOME / library paths)
cat > `$W/.mx_docker.sh <<'MX_DOCKER_EOF'
name=`$1; envf=`$2; gpu=`$3; shift 3
gv=`$(getent group video | cut -d: -f3); gr=`$(getent group render | cut -d: -f3)
docker run --rm --name "`$name" --device=/dev/kfd --device=/dev/dri --group-add `${gv:-video} `${gr:+--group-add `$gr} --ipc=host --security-opt seccomp=unconfined \
  -v "`$MX_MOUNT_C:`$MX_MOUNT_C" -w "`$MX_PWD" --env-file "`$envf" -e HIP_VISIBLE_DEVICES=`$gpu -e MX_UG="`$MX_UG_C" -e MX_W="`$MX_W_C" -e MX_ROCM="`$MX_ROCM_C" "`$MX_IMAGE_C" \
  bash -c '[ -n "`$MX_ROCM" ] && [ ! -e /opt/rocm ] && ln -s "`$MX_ROCM" /opt/rocm; "`$@"; rc=`$?; find "`$MX_W" -xdev -user 0 -exec chown -h "`$MX_UG" {} + 2>/dev/null; exit `$rc' mx "`$@"
MX_DOCKER_EOF
# the values the leaf script needs, baked into its first lines (they do not depend on the caller's environment)
sed -i "1i MX_MOUNT_C='`$MX_MOUNT'; MX_IMAGE_C='`$MX_IMAGE'; MX_ROCM_C='`$MX_ROCM'; MX_W_C='`$W'; MX_UG_C='`$(id -u):`$(id -g)'" `$W/.mx_docker.sh
# mxbuild CMD..: a BUILD step inside the container (no GPU device, no lock): host programs that link the HIP runtime must be built against the
# container's ROCm (the host's libamdhip64 is another version); e.g. `mxbuild /opt/rocm/bin/amdclang++ -x hip ... -o `$O/host`
mxbuild() {
  if [ "`$MX_DOCKER" != 1 ]; then "`$@"; return; fi
  timeout -s KILL 600 docker run --rm -v `$MX_MOUNT:`$MX_MOUNT -w "`$PWD" -e MX_UG=`$(id -u):`$(id -g) -e MX_W=`$W -e MX_ROCM=`$MX_ROCM "`$MX_IMAGE" \
    bash -c '[ -n "`$MX_ROCM" ] && [ ! -e /opt/rocm ] && ln -s "`$MX_ROCM" /opt/rocm; "`$@"; rc=`$?; find "`$MX_W" -xdev -user 0 -exec chown -h "`$MX_UG" {} + 2>/dev/null; exit `$rc' mx "`$@"
}
export -f mxbuild
gpurun() {
  if [ -z "`$IDLE_GPU" ]; then echo "NO-IDLE-GPU: refusing to run `$*" >&2; return 251; fi
  if [ "`$MX_DOCKER" = 1 ]; then
    local before=`$(cat `$W/.mx_containers 2>/dev/null)
    local name=mx-$Tag-`$`$-`$RANDOM
    local envf=`$(mktemp `$W/.mx_env.XXXXXXXX)
    env | grep -vE '^(PATH|HOME|HOSTNAME|PWD|OLDPWD|SHLVL|_|LD_LIBRARY_PATH|TERM|USER|LOGNAME|SHELL|MAIL|SSH_[A-Z_]*|XDG_[A-Z_]*|DBUS_[A-Z_]*|BASH_FUNC_[^=]*|LS_COLORS|LANG|LC_[A-Z_]*|CARGO_HOME|RUSTUP_HOME|MOTD_SHOWN|CCC_OVERRIDE_OPTIONS|HIPCC_COMPILE_FLAGS_APPEND)=' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' > `$envf
    echo `$name >> `$W/.mx_containers
    HIP_VISIBLE_DEVICES=`$IDLE_GPU ${lockCmd}timeout -s KILL `$GPU_TIMEOUT env MX_PWD="`$PWD" bash `$W/.mx_docker.sh "`$name" "`$envf" "`$IDLE_GPU" "`$@"
    local rc=`$?
    rm -f `$envf
    # a killed leaf leaves its container running: kill the containers it registered (not the ones another leaf had before)
    for n in `$(cat `$W/.mx_containers 2>/dev/null); do echo "`$before" | grep -qx "`$n" || { docker kill `$n >/dev/null 2>&1; sed -i "/^`$n`$/d" `$W/.mx_containers; }; done
  else
    HIP_VISIBLE_DEVICES=`$IDLE_GPU ${lockCmd}timeout -s KILL `$GPU_TIMEOUT "`$@"
    local rc=`$?
  fi
  if [ `$rc -eq 137 ] || [ `$rc -eq 124 ]; then echo "HANG: `$* exceeded `${GPU_TIMEOUT}s on GPU `$IDLE_GPU (killed). Stop, report, do not retry blindly." >&2; fi
  return `$rc
}
export -f gpurun
PF=`$(mktemp `$W/.payload.XXXXXXXX)
cat > `$PF <<'MI450_PAYLOAD_EOF'
$Payload
MI450_PAYLOAD_EOF
echo @@MI450-BEGIN@@
# resource bounds (shared nodes): the payload runs niced in its OWN process group (setsid), so the deadline kills the whole group (cargo,
# amdc, hosts), not only the shell; builds use at most `$CARGO_BUILD_JOBS jobs. Memory: -NoGpu payloads run under `ulimit -v` (`$MemGiB GiB of
# address space: a runaway compile dies with an allocation error); GPU payloads cannot (the HIP runtime reserves far more address space
# than it uses), so they get a memory cgroup through `systemd-run --user --scope -p MemoryMax` when the node offers one, else only the deadline.
export CARGO_BUILD_JOBS=`${CARGO_BUILD_JOBS:-$CargoJobs}
if [ $noGpuFlag = 1 ]; then RUNNER="bash -c 'ulimit -v $(($MemGiB * 1048576)); exec nice -n 10 bash `$PF'"
elif systemd-run --user --scope -q -p MemoryMax=1G true >/dev/null 2>&1; then RUNNER="systemd-run --user --scope -q -p MemoryMax=${MemGiB}G nice -n 10 bash `$PF"
else RUNNER="nice -n 10 bash `$PF"; fi
setsid bash -c "`$RUNNER" &
pg=`$!
# the kill covers the payload's whole process TREE, not only its group: `timeout` (inside gpurun / gpu-lock) makes itself a process group
# leader, so a group kill alone missed the GPU host processes of an aborted payload (node3, 2026-11-23)
cat > `$W/.mx_tree.sh <<'MX_TREE_EOF'
# kill_tree ROOT: every descendant of ROOT (collected before any kill, so none is reparented first), then ROOT's group
r=`$1
# the payload's containers first (their processes are not in the payload's tree)
for n in `$(cat `$W/.mx_containers 2>/dev/null); do docker kill `$n >/dev/null 2>&1; done
: > `$W/.mx_containers
pids=`$(ps -e -o pid=,ppid= | awk -v r="`$r" '{p[`$1]=`$2} END {a[r]=1; ch=1; while (ch) {ch=0; for (x in p) if (!(x in a) && (p[x] in a)) {a[x]=1; ch=1}} for (x in a) print x}')
kill -KILL `$pids 2>/dev/null
kill -KILL -- -"`$r" 2>/dev/null
exit 0
MX_TREE_EOF
# the watchdog is a process group of its own too: killing it must also kill its `sleep` (an orphaned sleep keeps the ssh session's
# output open, so the session would only end at the deadline)
setsid bash -c "sleep $TimeoutSec; if kill -0 `$pg 2>/dev/null; then echo '@@MI450-DEADLINE: payload exceeded $TimeoutSec s; killing its process tree@@' >&2; bash `$W/.mx_tree.sh `$pg; fi" &
wd=`$!
wait `$pg
rc=`$?
kill -KILL -- -`$wd 2>/dev/null
# stragglers of the group never outlive it (the tree kill above runs only while the payload is alive: its pid cannot be reused yet)
kill -KILL -- -`$pg 2>/dev/null
rm -f `$PF
echo "@@MI450-END rc=`$rc@@"
"@
if ($DryRun) { $boot; exit 0 }
$rc = Invoke-Remote $boot
exit $rc
