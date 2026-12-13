$ErrorActionPreference = 'Stop'
$tools = Join-Path $PSScriptRoot 'build/toolchain'
$prefix = Join-Path $PSScriptRoot 'build/llvm'
$mamba = Join-Path $tools 'Library/bin/micromamba.exe'
New-Item -ItemType Directory -Force -Path $tools | Out-Null

if (!(Test-Path $mamba)) {
    $archive = Join-Path $tools 'mamba.tar.bz2'
    curl.exe -fsSL --retry 2 https://micro.mamba.pm/api/micromamba/win-64/latest -o $archive
    if ($LASTEXITCODE) { throw 'Micromamba download failed' }
    tar.exe -xf $archive -C $tools Library/bin/micromamba.exe
    if ($LASTEXITCODE) { throw 'Micromamba extraction failed' }
}

$action = if (Test-Path "$prefix/conda-meta/history") { 'install' } else { 'create' }
& $mamba $action --no-rc -y -r "$tools/cache" -p $prefix -c conda-forge mlir=19.1.7 llvmdev=19.1.7 llvm-tools=19.1.7 zlib libxml2-devel
if ($LASTEXITCODE) { throw 'LLVM/MLIR installation failed' }
& "$prefix/Library/bin/mlir-opt.exe" --version
if ($LASTEXITCODE) { throw 'mlir-opt failed to start' }
