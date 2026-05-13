param(
    [string]$Distribution = "Ubuntu-24.04",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 8000,
    [string]$Model = "BAAI/bge-m3",
    [string]$ServedModelName = "bge-m3",
    [string]$CondaEnv = "python3",
    [string]$GpuMemoryUtilization = "0.60",
    [int]$MaxModelLen = 8192
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).ProviderPath
$Drive = $RepoRoot.Substring(0, 1).ToLowerInvariant()
$PathWithoutDrive = $RepoRoot.Substring(2).Replace("\", "/")
$LinuxRepoRoot = "/mnt/$Drive$PathWithoutDrive"
$LogDir = Join-Path $RepoRoot "data\vllm"
$LogFile = Join-Path $LogDir "bge-m3-vllm.log"
$CommandFile = Join-Path $LogDir "start-bge-m3-vllm.sh"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LinuxLogFile = "$LinuxRepoRoot/data/vllm/bge-m3-vllm.log"
$LinuxCommandFile = "$LinuxRepoRoot/data/vllm/start-bge-m3-vllm.sh"

$bashCommand = @"
export VLLM_HOST='$HostName'
export VLLM_PORT='$Port'
export VLLM_MODEL='$Model'
export VLLM_SERVED_MODEL_NAME='$ServedModelName'
export VLLM_CONDA_ENV='$CondaEnv'
export VLLM_GPU_MEMORY_UTILIZATION='$GpuMemoryUtilization'
export VLLM_MAX_MODEL_LEN='$MaxModelLen'
chmod +x '$LinuxRepoRoot/scripts/vllm/start_bge_m3_wsl.sh'
exec '$LinuxRepoRoot/scripts/vllm/start_bge_m3_wsl.sh' > '$LinuxLogFile' 2>&1
"@

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($CommandFile, $bashCommand.Replace("`r`n", "`n"), $Utf8NoBom)
Start-Process -WindowStyle Hidden -FilePath "wsl.exe" -ArgumentList @("-d", $Distribution, "--", "bash", "-lc", "bash '$LinuxCommandFile'")

Write-Output "Started BGE-M3 vLLM service in WSL distribution '$Distribution'."
Write-Output "Endpoint: http://127.0.0.1:$Port/v1/embeddings"
Write-Output "Log: $LogFile"
