# Run from ai/. Build a separate Python 3.11 environment from the verified Windows lock.
$ErrorActionPreference = 'Stop'
$uv = (Resolve-Path '.runtime/tools/uv/uv.exe').Path
$python = '.runtime/qlora-env/Scripts/python.exe'
if (!(Test-Path $python)) {
    & $uv venv --python '.venv311/Scripts/python.exe' '.runtime/qlora-env'
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $uv pip install --python $python --index 'https://download.pytorch.org/whl/cu128' --index-strategy unsafe-best-match -r 'finetuning/requirements-windows-py311.lock.txt'
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $uv pip check --python $python
exit $LASTEXITCODE
