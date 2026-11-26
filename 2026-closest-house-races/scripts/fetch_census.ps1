# Downloads the U.S. Census Bureau boundary files used by the story.
# Each archive goes into its own folder under data/raw/ and is unzipped there.
# Existing downloads are skipped unless -Force is passed.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_census.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_census.ps1 -Force
#
# Sources
#   TIGER/Line 2026, 120th Congressional Districts (the districts used in the
#   November 2026 election, including the 2025-2026 mid-decade redraws):
#     https://www2.census.gov/geo/tiger/TIGER2026/CD/
#   Cartographic boundary files 2024 (shoreline-clipped states and counties):
#     https://www2.census.gov/geo/tiger/GENZ2024/shp/

param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$raw = Join-Path $root 'data\raw'

$files = @(
    'https://www2.census.gov/geo/tiger/TIGER2026/CD/tl_2026_12_cd120.zip',  # Florida
    'https://www2.census.gov/geo/tiger/TIGER2026/CD/tl_2026_27_cd120.zip',  # Minnesota
    'https://www2.census.gov/geo/tiger/TIGER2026/CD/tl_2026_37_cd120.zip',  # North Carolina
    'https://www2.census.gov/geo/tiger/TIGER2026/CD/tl_2026_47_cd120.zip',  # Tennessee
    'https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_500k.zip',
    'https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_20m.zip',
    'https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip',
    'https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_cd119_500k.zip'
)

foreach ($url in $files) {
    $name = [IO.Path]::GetFileNameWithoutExtension($url)
    $dir = Join-Path $raw $name
    $zip = Join-Path $dir "$name.zip"
    $shp = Join-Path $dir "$name.shp"
    if (-not $Force -and (Test-Path $zip) -and (Test-Path $shp)) {
        Write-Host "Skipping $name (already present; pass -Force to re-download)"
        continue
    }
    New-Item -ItemType Directory -Force $dir | Out-Null
    $tmp = "$zip.tmp"
    Write-Host "Downloading $url"
    try {
        curl.exe -sSfL -o $tmp $url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
        Move-Item -Force $tmp $zip
    } finally {
        if (Test-Path $tmp) { Remove-Item -Force $tmp }
    }
    Expand-Archive -Path $zip -DestinationPath $dir -Force
}
Write-Host 'Done.'
