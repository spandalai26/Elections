# Downloads official Minnesota and North Carolina voting precinct shapefiles into data/raw/.
# Existing downloads are skipped unless -Force is passed.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_precincts.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_precincts.ps1 -Force

param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$raw = Join-Path $root 'data\raw'

function Get-ZipArchive {
    param([string]$Name, [string]$Url)
    $dir = Join-Path $raw $Name
    $zip = Join-Path $dir "$Name.zip"
    if (-not $Force -and (Test-Path $zip) -and (Get-ChildItem -Path $dir -Filter '*.shp' -ErrorAction SilentlyContinue)) {
        Write-Host "Skipping $Name (already present; pass -Force to re-download)"
        return
    }
    New-Item -ItemType Directory -Force $dir | Out-Null
    $tmp = "$zip.tmp"
    Write-Host "Downloading $Url"
    try {
        curl.exe -sSfL -o $tmp $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
        Move-Item -Force $tmp $zip
    } finally {
        if (Test-Path $tmp) { Remove-Item -Force $tmp }
    }
    Expand-Archive -Path $zip -DestinationPath $dir -Force
}

# Minnesota Legislative Coordinating Commission GIS voting districts (2024 general precincts)
Get-ZipArchive -Name 'mn_precincts' -Url 'https://gis.lcc.mn.gov/data/shape/vtd2024general.zip'

# North Carolina State Board of Elections (latest SBE_PRECINCTS_*.zip in PrecinctMaps/)
$ncDir = Join-Path $raw 'nc_precincts'
if (-not $Force -and (Get-ChildItem -Path $ncDir -Filter '*.shp' -ErrorAction SilentlyContinue)) {
    Write-Host 'Skipping nc_precincts (already present; pass -Force to re-download)'
} else {
    Write-Host 'Checking NCSBE PrecinctMaps listing for latest SBE_PRECINCTS archive...'
    [xml]$listing = curl.exe -sSfL 'https://s3.amazonaws.com/dl.ncsbe.gov/?list-type=2&prefix=PrecinctMaps/'
    if ($LASTEXITCODE -ne 0) { throw 'Failed to list NCSBE PrecinctMaps' }
    $latestKey = $listing.ListBucketResult.Contents.Key |
        Where-Object { $_ -match '^PrecinctMaps/SBE_PRECINCTS_\d{8}\.zip$' } |
        Sort-Object |
        Select-Object -Last 1
    if (-not $latestKey) { throw 'No SBE_PRECINCTS_*.zip found in NCSBE PrecinctMaps/' }
    Get-ZipArchive -Name 'nc_precincts' -Url "https://s3.amazonaws.com/dl.ncsbe.gov/$latestKey"
}

Write-Host 'Done.'
