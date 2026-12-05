param(
    [string] $Dataset = "",
    [string] $Python = "",
    [string] $Output = "",
    [ValidateSet("All", "Prepare", "Dataset", "Reconstruction", "Video", "WorldReference", "World", "Verify", "Gallery")]
    [string] $Stage = "All",
    [ValidateRange(1, 16)] [int] $ReplayWorkers = 2
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$sourceRepo = [IO.Path]::GetFullPath((Join-Path $root '../GeoPolicy-Bench'))
if (!$Dataset) { $Dataset = Join-Path $sourceRepo 'artifacts/dataset' }
if (!$Python) { $Python = Join-Path $sourceRepo '.venv/Scripts/python.exe' }
if (!$Output) { $Output = Join-Path $root 'artifacts/a1027' }
$Dataset = [IO.Path]::GetFullPath($Dataset)
$Python = (Get-Command $Python -CommandType Application).Source
$Output = [IO.Path]::GetFullPath($Output)

$src = Join-Path $root 'src'
$reconstructionDeps = Join-Path $Output 'reconstruction-deps'
$sam2 = Join-Path $Output 'sam2'
$sam2Source = Join-Path $sam2 'source'
$sam2Deps = Join-Path $sam2 'deps'
$checkpoint = Join-Path $sam2 'sam2.1_hiera_tiny.pt'
$revision = '2b90b9f5ceec907a1c18123530e92e794ad901a4'
$checkpointHash = '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
$worldReference = Join-Path $Output 'world_reference'

function Invoke-Checked([string] $Program, [string[]] $ArgList) {
    & $Program @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Exit code $LASTEXITCODE from $Program $($ArgList -join ' ')"
    }
}

function Prepare {
    New-Item -ItemType Directory -Force -Path $Output, $sam2 | Out-Null
    if (!(Test-Path -LiteralPath (Join-Path $reconstructionDeps 'open3d/__init__.py'))) {
        Invoke-Checked 'uv' @('pip', 'install', '--python', $Python, '--target', $reconstructionDeps,
            'open3d==0.19.0', 'numpy==1.26.4', 'scipy==1.15.3')
    }
    if (!(Test-Path -LiteralPath (Join-Path $sam2Deps 'hydra/__init__.py')) -or
        !(Test-Path -LiteralPath (Join-Path $sam2Deps 'iopath/__init__.py'))) {
        Invoke-Checked 'uv' @('pip', 'install', '--python', $Python, '--target', $sam2Deps,
            'hydra-core==1.3.2', 'iopath==0.1.10')
    }
    if (!(Test-Path -LiteralPath (Join-Path $sam2Source '.git'))) {
        Invoke-Checked 'git' @('clone', '--filter=blob:none', '--no-checkout',
            'https://github.com/facebookresearch/sam2.git', $sam2Source)
    }
    Invoke-Checked 'git' @('-C', $sam2Source, 'checkout', '--detach', $revision)
    if ((Invoke-Checked 'git' @('-C', $sam2Source, 'rev-parse', 'HEAD')) -ne $revision) {
        throw 'SAM 2 source revision mismatch.'
    }
    Invoke-Checked 'git' @('-C', $sam2Source, 'diff', '--quiet', 'HEAD')
    if (!(Test-Path -LiteralPath $checkpoint)) {
        $download = "$checkpoint.download"
        Invoke-WebRequest -UseBasicParsing -Uri 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt' -OutFile $download
        if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $checkpointHash) {
            throw "SAM 2 checkpoint checksum mismatch in $download"
        }
        Move-Item -LiteralPath $download -Destination $checkpoint
    }
    if ((Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash -ne $checkpointHash) {
        throw "SAM 2 checkpoint checksum mismatch in $checkpoint"
    }
}

$previousPath = $env:PYTHONPATH
$previousOmp = $env:OMP_NUM_THREADS
$previousNumba = $env:NUMBA_NUM_THREADS
try {
    $env:PYTHONPATH = $src
    $env:OMP_NUM_THREADS = '2'
    $env:NUMBA_NUM_THREADS = '1'
    if ($Stage -in @('All', 'Dataset')) {
        Invoke-Checked $Python @('-m', 'geopolicy_a1027.verify', '--dataset', $Dataset,
            '--output', $Output, '--dataset-only')
    }
    if ($Stage -in @('All', 'Prepare')) { Prepare }
    if ($Stage -in @('All', 'Reconstruction')) {
        $env:PYTHONPATH = "$reconstructionDeps;$src"
        Invoke-Checked $Python @('-u', '-m', 'geopolicy_a1027.reconstruction', '--dataset', $Dataset,
            '--output', (Join-Path $Output 'reconstruction'))
        $env:PYTHONPATH = $src
    }
    if ($Stage -in @('All', 'Video')) {
        Invoke-Checked $Python @('-u', '-m', 'geopolicy_a1027.video', '--dataset', $Dataset,
            '--output', (Join-Path $Output 'video'), '--sam2-source', $sam2Source,
            '--sam2-deps', $sam2Deps, '--checkpoint', $checkpoint)
    }
    if ($Stage -in @('All', 'WorldReference')) {
        Invoke-Checked $Python @('-u', '-m', 'geopolicy_a1027.world_branches', '--dataset', $Dataset,
            '--out', $worldReference, '--workers', "$ReplayWorkers")
    }
    if ($Stage -in @('All', 'World')) {
        Invoke-Checked $Python @('-u', '-m', 'geopolicy_a1027.world', '--dataset-root', $Dataset,
            '--labels', (Join-Path $worldReference 'positions.npz'), '--branches', (Join-Path $worldReference 'branches.json'),
            '--output', (Join-Path $Output 'world'))
    }
    if ($Stage -in @('All', 'Verify')) {
        Invoke-Checked $Python @('-m', 'geopolicy_a1027.verify', '--dataset', $Dataset, '--output', $Output)
    }
    if ($Stage -in @('All', 'Gallery')) {
        Invoke-Checked $Python @('-m', 'geopolicy_a1027.gallery', '--output', $Output)
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:OMP_NUM_THREADS = $previousOmp
    $env:NUMBA_NUM_THREADS = $previousNumba
}
