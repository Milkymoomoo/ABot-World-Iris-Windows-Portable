<#
  Optional: tune %USERPROFILE%\.wslconfig for Docker Desktop (WSL2 backend) so
  Windows gets RAM back as soon as Iris stops:
    [experimental] autoMemoryReclaim=dropcache
  and (only if you have no limit yet) a memory cap of ~60% of physical RAM.
  A backup .wslconfig.bak-<date> is written first. Nothing changes without a "Y".
  Takes effect after `wsl --shutdown` (closes Docker Desktop) or a reboot.
#>
param([switch]$Yes)
$ErrorActionPreference = 'Stop'
$cfg = Join-Path $env:USERPROFILE '.wslconfig'
function Say($m) { Write-Host "  $m" }

$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
$text = if (Test-Path $cfg) { Get-Content $cfg -Raw } else { '' }
$hasReclaim = $text -match '(?im)^\s*autoMemoryReclaim\s*=\s*dropcache\s*$'
$hasMem = $text -match '(?im)^\s*memory\s*='
if ($hasReclaim -and $hasMem) { Say ".wslconfig already has autoMemoryReclaim=dropcache and a memory limit - nothing to do."; exit 0 }

Say "Your PC has about $ramGB GB of RAM."
Say "Recommended .wslconfig changes:"
if (-not $hasReclaim) { Say "  [experimental] autoMemoryReclaim=dropcache   (RAM goes back to Windows when Iris idles/stops)" }
$capGB = [math]::Max(8, [math]::Floor($ramGB * 0.6))
if (-not $hasMem) { Say "  [wsl2] memory=${capGB}GB                       (keeps Windows responsive while the model loads)" }
if (-not $Yes) {
  $a = Read-Host "  Apply these changes now? (Y/N)"
  if ($a -notmatch '^[Yy]') { Say 'Skipped. You can run portable\docker\configure_wsl.ps1 later.'; exit 0 }
}
if (Test-Path $cfg) { Copy-Item $cfg ("$cfg.bak-" + (Get-Date -Format 'yyyyMMdd-HHmmss')) }

$lines = [System.Collections.Generic.List[string]]::new()
if ($text) { $text -split "`r?`n" | ForEach-Object { $lines.Add($_) } }
function Ensure-Key([string]$section, [string]$key, [string]$value) {
  $secIdx = -1
  for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i].Trim() -ieq "[$section]") { $secIdx = $i; break } }
  if ($secIdx -lt 0) { $lines.Add(''); $lines.Add("[$section]"); $lines.Add("$key=$value"); return }
  for ($j = $secIdx + 1; $j -lt $lines.Count -and -not $lines[$j].Trim().StartsWith('['); $j++) {
    if ($lines[$j] -match "^\s*$key\s*=") { $lines[$j] = "$key=$value"; return }
  }
  $lines.Insert($secIdx + 1, "$key=$value")
}
if (-not $hasReclaim) { Ensure-Key 'experimental' 'autoMemoryReclaim' 'dropcache' }
if (-not $hasMem) { Ensure-Key 'wsl2' 'memory' "${capGB}GB" }
Set-Content -Path $cfg -Value ($lines -join "`r`n").Trim() -Encoding ASCII
Say "Updated $cfg (backup saved next to it)."
Say "It takes effect after Docker Desktop restarts: run  wsl --shutdown  (or reboot) when convenient."
exit 0
