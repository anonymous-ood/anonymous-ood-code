import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "run_dual_knn_final.py", "--test-format"]
    result = subprocess.run(cmd, cwd=repo_root, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    print("smoke test passed")


if __name__ == "__main__":
    main()
