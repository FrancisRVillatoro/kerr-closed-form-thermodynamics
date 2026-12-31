"""Run the controls from any working directory, stopping on first failure."""
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
OUTPUT.mkdir(exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONUTF8="1")
env.pop("PYTHONOPTIMIZE", None)
modules = ["prescription", "transport", "parity", "ensembles", "hamiltonian"]
modules.extend(["thermo_bracket", "thermo_series"])

with (OUTPUT / "verification.txt").open("w", encoding="utf-8") as log:
    print("Python", platform.python_version(), file=log)
    for dependency in ["sympy", "numpy", "mpmath"]:
        print(dependency, version(dependency), file=log)
    for module in modules:
        path = f"checks/{module}.py"
        result = subprocess.run([sys.executable, "-B", path], cwd=ROOT, env=env,
                                text=True, capture_output=True, encoding="utf-8")
        (OUTPUT / f"{module}.txt").write_text(result.stdout + result.stderr,
                                             encoding="utf-8")
        status = f"{path} exit={result.returncode}"
        print(status, file=log, flush=True)
        print(status, flush=True)
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            raise SystemExit(result.returncode)
