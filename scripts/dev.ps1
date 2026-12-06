param(
    [ValidateSet("dev", "lint", "test", "cov", "audit", "benchmarks")]
    [string]$Task = "dev",
    [int]$Port = 5000
)

$ErrorActionPreference = "Stop"
$Py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

switch ($Task) {
    "dev" {
        $env:PORT = "$Port"
        $env:FLASK_DEBUG = "true"
        $env:LL_DEV = "1"
        & $Py app.py
    }
    "lint" {
        & $Py -m ruff check learnlift tests app.py train.py scripts
    }
    "test" {
        & $Py -m pytest -v -m "not e2e"
    }
    "cov" {
        & $Py -m pytest --cov=learnlift/web --cov-report=term-missing -m "not e2e"
    }
    "audit" {
        & $Py -m pip_audit
    }
    "benchmarks" {
        & $Py scripts/render_benchmarks.py --check
    }
}
