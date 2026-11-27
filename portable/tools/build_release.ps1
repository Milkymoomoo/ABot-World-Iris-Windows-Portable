<#
  Build a clean, GitHub-Release-ready ZIP of this folder (Docker version, no models).
  Output: portable\release\ABot-World-Iris-<date>.zip and SHA256SUMS.txt
  The ZIP is small (code + web UI + examples, ~80 MB): users unzip it, run SETUP.bat
  (which downloads the Docker image and the models), then PLAY.bat.
  Only uses Windows built-ins: tar.exe (bsdtar) and PowerShell.
#>
param([string]$Name = '', [string]$OutDir = '')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Portable = Split-Path -Parent $PSScriptRoot
$Repo     = Split-Path -Parent $Portable
if (-not $OutDir) { $OutDir = Join-Path $Portable 'release' }
if (-not $Name) { $Name = 'ABot-World-Iris-' + (Get-Date -Format 'yyyyMMdd') }

function Say($m) { Write-Host "[release] $m" -ForegroundColor Cyan }
function Die($m) { Write-Host "[release] ERROR: $m" -ForegroundColor Red; exit 1 }

$tar = Join-Path $env:SystemRoot 'System32\tar.exe'
if (-not (Test-Path $tar)) { Die 'tar.exe not found (needs Windows 10 1803 or newer).' }

# What goes in (relative to the repo root). Missing optional items are skipped.
# Never included: checkpoints/ (SETUP downloads them) and outputs/ (your recordings).
$items = @('SETUP.bat', 'PLAY.bat', 'STOP.bat', 'abot_world', 'web_client', 'configs', 'examples', 'assets',
           'scripts', 'docker', 'portable', 'tests', 'README.md', 'README-v0.md', 'FAQ.md', 'LICENSE', 'NOTICE',
           'THIRD_PARTY_NOTICES.md', 'requirements.txt', '.gitignore', '.gitattributes')
$items = @($items | Where-Object { Test-Path (Join-Path $Repo $_) })

# What stays out: caches, build output, this PC's settings, personal data, VCS.
$excludes = @(
  '*/__pycache__/*', '*/__pycache__', '*.pyc',
  'portable/release', 'portable/release/*',
  'portable/hf_cache', 'portable/hf_cache/*',
  'portable/instance.json',
  'web_client/custom_presets/*', 'web_client/custom_refs/*',
  'web_client/.bak_*', 'web_client/.bak_*/*',
  'web_client/world_saves', 'web_client/world_saves/*',
  '.git', '.git/*', '*.log'
)

New-Item -ItemType Directory -Force $OutDir | Out-Null
$zip = Join-Path $OutDir "$Name.zip"
Get-ChildItem $OutDir -Filter "$Name.zip*" -ErrorAction SilentlyContinue | Remove-Item -Force

$tarArgs = @('-a', '-c', '-f', $zip)
foreach ($e in $excludes) { $tarArgs += "--exclude=$e" }
$tarArgs += @('-C', $Repo) + $items
Say "packing: $($items -join ', ')"
Say "into   : $zip"
& $tar @tarArgs
if ($LASTEXITCODE -ne 0) { Die "tar failed ($LASTEXITCODE)" }
$size = (Get-Item $zip).Length
Say ("zip size: {0:N1} MB" -f ($size / 1MB))
if ($size -ge 2GB) { Die 'zip is 2 GB or larger - GitHub Releases cannot host it. Something large slipped in.' }

# Integrity check: key files present, nothing private or machine-specific inside.
$listing = @(& $tar -tf $zip)
foreach ($must in 'SETUP.bat', 'PLAY.bat', 'STOP.bat', 'web_client/app.py', 'portable/docker/docker-compose.yml',
                  'portable/tools/play.ps1', 'portable/tools/setup_wizard.ps1') {
  if (-not ($listing -contains $must)) { Die "archive check failed: $must missing" }
}
$private = @($listing | Where-Object { $_ -match '^web_client/(world_saves(/|$)|\.bak_[^/]*(/|$)|custom_presets/.+|custom_refs/.+)' })
if ($private.Count -gt 0) { Die "archive check failed: personal data would be packed: $($private[0..([Math]::Min(2, $private.Count - 1))] -join ', ')" }
$machine = @($listing | Where-Object { $_ -match '^(checkpoints|outputs)(/|$)|^portable/(instance\.json|hf_cache(/|$)|release(/|$))' })
if ($machine.Count -gt 0) { Die "archive check failed: models, recordings or this PC's settings would be packed: $($machine[0..([Math]::Min(2, $machine.Count - 1))] -join ', ')" }
Say "archive check OK ($($listing.Count) entries, no personal data, no models)"

$sum = '{0}  {1}' -f (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower(), "$Name.zip"
$sum | Set-Content -Path (Join-Path $OutDir 'SHA256SUMS.txt') -Encoding ASCII
Say 'release files (upload both to one GitHub Release):'
Write-Host "   $zip"
Write-Host "   $(Join-Path $OutDir 'SHA256SUMS.txt')"
Say 'Users: unzip, double-click SETUP.bat, then PLAY.bat.'
exit 0
