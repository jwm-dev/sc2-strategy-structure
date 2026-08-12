param(
    [string]$Sc2Path = 'C:\Program Files (x86)\StarCraft II',
    [switch]$AcceptBlizzardAILicense
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BotPython = Join-Path $RepoRoot '.venv-bot\Scripts\python.exe'
$VendorRoot = Join-Path $RepoRoot 'tools\vendor'
$RuntimeData = Join-Path $RepoRoot 'data\raw\sc2-runtime'
$MapArchive = Join-Path $RuntimeData 'Ladder2019Season1.zip'
$ExpectedMapHash = '1BF1598780B2296328328578E27365DDEB5974278449276B84A6A06BFB3C4069'

if (-not (Test-Path (Join-Path $Sc2Path 'Versions'))) {
    throw "StarCraft II was not found at '$Sc2Path'. Install it with the official Battle.net client, then rerun."
}
if (-not $AcceptBlizzardAILicense) {
    throw 'Read https://github.com/Blizzard/s2client-proto#downloads and rerun with -AcceptBlizzardAILicense to download/extract Blizzard maps.'
}

New-Item -ItemType Directory -Force -Path $VendorRoot, $RuntimeData | Out-Null
if (-not (Test-Path $BotPython)) {
    & py -3.11 -m venv (Join-Path $RepoRoot '.venv-bot')
}
& $BotPython -m pip install --upgrade pip
& $BotPython -m pip install 'burnysc2==7.3.0' 'numpy==2.4.6' 'scipy==1.17.1' 'scikit-learn==1.9.0' pytest
& $BotPython -m pip install 'torch==2.12.0+cu130' --index-url https://download.pytorch.org/whl/cu130
& $BotPython -m pip install -e $RepoRoot --no-deps

function Install-PinnedRepository {
    param([string]$Url, [string]$Commit, [string]$Destination)
    if (-not (Test-Path (Join-Path $Destination '.git'))) {
        & git clone --recursive $Url $Destination
    }
    & git -C $Destination fetch origin $Commit
    & git -C $Destination checkout --detach $Commit
    $Actual = (& git -C $Destination rev-parse HEAD).Trim()
    if ($Actual -ne $Commit) {
        throw "Pinned checkout failed for ${Destination}: expected $Commit, got $Actual"
    }
}

Install-PinnedRepository `
    'https://github.com/DrInfy/sharpy-sc2.git' `
    'd9577a00ee47634b56ff7ee0740c6ed3043659a2' `
    (Join-Path $VendorRoot 'sharpy-sc2')
Install-PinnedRepository `
    'https://github.com/DrInfy/sharpy-starter-bot.git' `
    '57235e02ee1b48c65299648dc4f74d0e58d0b268' `
    (Join-Path $VendorRoot 'sharpy-starter-bot')

if (-not (Test-Path $MapArchive)) {
    Invoke-WebRequest `
        -Uri 'https://blzdistsc2-a.akamaihd.net/MapPacks/Ladder2019Season1.zip' `
        -OutFile $MapArchive
}
$ActualMapHash = (Get-FileHash $MapArchive -Algorithm SHA256).Hash
if ($ActualMapHash -ne $ExpectedMapHash) {
    throw "Map archive hash mismatch: expected $ExpectedMapHash, got $ActualMapHash"
}
$MapRoot = Join-Path $Sc2Path 'Maps'
$ExtractCode = @'
import pathlib, sys, zipfile
archive, destination = map(pathlib.Path, sys.argv[1:])
destination.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(archive) as handle:
    root = destination.resolve()
    for member in handle.infolist():
        target = (root / member.filename).resolve()
        if not target.is_relative_to(root):
            raise RuntimeError(f'Unsafe map archive member: {member.filename}')
    handle.extractall(root, pwd=b'iagreetotheeula')
'@
& $BotPython -c $ExtractCode $MapArchive $MapRoot

$env:SC2PATH = $Sc2Path
& $BotPython (Join-Path $RepoRoot 'scripts\smoke_test_sc2_api.py')
& $BotPython (Join-Path $RepoRoot 'scripts\smoke_test_sharpy.py')
Write-Host "SC2 bot runtime is ready at $RepoRoot"
