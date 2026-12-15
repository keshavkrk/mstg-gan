param([ValidateSet("cpu","cuda")] [string] $Device = "cuda")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath ".venv/Scripts/python.exe")) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv .venv
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv --python 3.11 --seed .venv
    } elseif (Test-Path ".local/uv.exe") {
        $env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot/.local/python"
        .local/uv.exe venv --python 3.11 --seed .venv
    } else {
        python -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw "Install Python 3.11 x64 with the launcher and rerun setup." }
}
$python = ".venv/Scripts/python.exe"
function Invoke-ProjectPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Setup failed. Check the preceding error in this window." }
}
Invoke-ProjectPython -c "import sys; assert sys.version_info[:2]==(3,11), 'Create the environment with Python 3.11'"
$build = if ($Device -eq "cpu") { "cpu" } else { "cu126" }
Invoke-ProjectPython -m pip install "torch==2.7.1+$build" "torchvision==0.22.1+$build" --index-url "https://download.pytorch.org/whl/$build"
Invoke-ProjectPython -m pip install -r requirements.txt -c requirements-windows.lock
Invoke-ProjectPython -m pip check
$config = if ($Device -eq "cpu") { "configs/smoke.yaml" } else { "configs/a4000.yaml" }
Invoke-ProjectPython -m mstg env --config $config
Invoke-ProjectPython -m pytest -q
