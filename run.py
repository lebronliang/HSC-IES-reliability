"""Run the connected code/data package from any working directory."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    code = Path(__file__).resolve().parent / 'code'
    result = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(code / 'run_study.py'), *sys.argv[1:]], cwd=code)
    raise SystemExit(result.returncode)
