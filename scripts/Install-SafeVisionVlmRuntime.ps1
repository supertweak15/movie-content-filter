<#
.SYNOPSIS
    Installs the isolated local llama.cpp CUDA runtime (llama-server.exe) and
    Qwen2.5-VL-3B-Instruct Q4_K_M GGUF weights for SafeVision v2.8's VLM FP Gate.
.DESCRIPTION
    100% local, zero PyTorch/CUDA dependency conflicts. Installs into:
      - tools/llama-cpp/llama-server.exe (+ CUDA DLLs)
      - models/vlm/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
      - models/vlm/mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$ModelUrl = 'https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf',
    [string]$MmprojUrl = 'https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf',
    [string]$CudaTag = '12.4',
    [switch]$SkipBinary,
    [switch]$SkipWeights,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$toolsDir = Join-Path $RepoRoot 'tools\llama-cpp'
$vlmDir = Join-Path $RepoRoot 'models\vlm'
New-Item -ItemType Directory -Force -Path $toolsDir, $vlmDir | Out-Null

function Invoke-SafeDownload {
    param([string]$Url, [string]$Dest)
    if ((Test-Path -LiteralPath $Dest) -and -not $Force) {
        Write-Host "[VLM Setup] Already present: $Dest"
        return
    }
    $tmp = "$Dest.download.tmp"
    Write-Host "[VLM Setup] Downloading $Url -> $Dest"
    Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
    if (-not (Test-Path -LiteralPath $tmp) -or (Get-Item -LiteralPath $tmp).Length -eq 0) {
        throw "Downloaded file is empty: $Url"
    }
    Move-Item -LiteralPath $tmp -Destination $Dest -Force
}

if (-not $SkipBinary) {
    $serverExe = Join-Path $toolsDir 'llama-server.exe'
    if ((Test-Path -LiteralPath $serverExe) -and -not $Force) {
        Write-Host "[VLM Setup] llama-server.exe already installed at $serverExe"
    } else {
        Write-Host "[VLM Setup] Querying latest ggml-org/llama.cpp Windows CUDA ($CudaTag) release..."
        $rels = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15' -Headers @{ 'User-Agent' = 'SafeVision-VLM-Installer/2.8' }
        $rel = $null
        $binAsset = $null
        foreach ($cand in $rels) {
            $match = $cand.assets | Where-Object { $_.name -like "llama-*-bin-win-cuda-$CudaTag-x64.zip" } | Select-Object -First 1
            if (-not $match) {
                $match = $cand.assets | Where-Object { $_.name -like "llama-*-bin-win-cuda*-x64.zip" } | Select-Object -First 1
            }
            if ($match) {
                $rel = $cand
                $binAsset = $match
                break
            }
        }
        if (-not $binAsset) {
            throw "Could not find a Windows CUDA x64 release asset in recent ggml-org/llama.cpp releases."
        }
        $cudaRtAsset = $rel.assets | Where-Object { $_.name -like "cudart-llama-bin-win-cuda-$CudaTag-x64.zip" } | Select-Object -First 1
        $zipPath = Join-Path $toolsDir $binAsset.name
        Invoke-SafeDownload -Url $binAsset.browser_download_url -Dest $zipPath
        Expand-Archive -LiteralPath $zipPath -DestinationPath $toolsDir -Force
        Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue

        if ($cudaRtAsset) {
            $rtZip = Join-Path $toolsDir $cudaRtAsset.name
            Invoke-SafeDownload -Url $cudaRtAsset.browser_download_url -Dest $rtZip
            Expand-Archive -LiteralPath $rtZip -DestinationPath $toolsDir -Force
            Remove-Item -LiteralPath $rtZip -Force -ErrorAction SilentlyContinue
        }

        if (-not (Test-Path -LiteralPath $serverExe)) {
            $nested = Get-ChildItem -Path $toolsDir -Filter 'llama-server.exe' -Recurse | Select-Object -First 1
            if ($nested) {
                Get-ChildItem -Path $nested.DirectoryName -File | Move-Item -Destination $toolsDir -Force
            }
        }
        if (-not (Test-Path -LiteralPath $serverExe)) {
            throw "llama-server.exe not found after extracting $($binAsset.name)"
        }
        Write-Host "[VLM Setup] Installed llama-server.exe ($($rel.tag_name)) to $serverExe"
    }
}

if (-not $SkipWeights) {
    $modelDest = Join-Path $vlmDir ([System.IO.Path]::GetFileName($ModelUrl))
    $mmprojDest = Join-Path $vlmDir ([System.IO.Path]::GetFileName($MmprojUrl))
    Invoke-SafeDownload -Url $ModelUrl -Dest $modelDest
    Invoke-SafeDownload -Url $MmprojUrl -Dest $mmprojDest
}

Write-Host "[VLM Setup] Complete. Set enable_vlm_fp_gate=true in config/fp_filter_tuned.json after zero-TP-loss benchmark validation."
