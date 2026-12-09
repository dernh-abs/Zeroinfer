param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir
)

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project virtual environment not found: $python"
}
& $python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw 'PyInstaller is missing. Install it in .venv with: .\.venv\Scripts\python.exe -m pip install pyinstaller'
}

$workPath = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
& $python -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name ZeroInfer `
    --distpath $OutputDir `
    --workpath $workPath `
    --specpath $workPath `
    --paths $PSScriptRoot `
    --collect-all jieba `
    --collect-all sklearn `
    --collect-all numpy `
    (Join-Path $PSScriptRoot 'zeroinfer_app.py')

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Get-Item (Join-Path $OutputDir 'ZeroInfer.exe') | Select-Object FullName,Length,LastWriteTime
