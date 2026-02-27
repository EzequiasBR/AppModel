param(
  [string]$SourceAdvancedDir = "..\TII_IAmania\lotomania_fusion\models\advanced",
  [string]$TargetAdvancedDir = ".\api\models\advanced"
)

$ErrorActionPreference = "Stop"

if (!(Test-Path $SourceAdvancedDir)) {
  throw "Source models directory not found: $SourceAdvancedDir"
}

New-Item -ItemType Directory -Path $TargetAdvancedDir -Force | Out-Null

$files = @(
  "fusion_advanced_rank1.pkl",
  "fusion_advanced_rank2.pkl",
  "fusion_advanced_rank3.pkl",
  "fusion_advanced_leaderboard.json"
)

foreach ($name in $files) {
  $src = Join-Path $SourceAdvancedDir $name
  if (!(Test-Path $src)) {
    throw "Missing required file: $src"
  }
  Copy-Item -Path $src -Destination $TargetAdvancedDir -Force
}

Write-Host "Models synced to $TargetAdvancedDir"

