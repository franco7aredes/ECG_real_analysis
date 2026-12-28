"""
End-to-end pipeline runner: executes unit tests, data inspection, and
TV vs. L2 regularization sweeps across multiple MIT-BIH Noise Stress Test records.
"""

import subprocess
import sys


RECORDS = ["118e12", "118e06", "118e00"]


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    py = sys.executable

    print("=== 1. Running unit tests ===")
    _run([py, "-m", "pytest", "-v"])

    print("\n=== 2. Inspecting sample PhysioNet record ===")
    _run([
        py, "-m", "scripts.inspect_data",
        "--record", "118e06",
        "--duration", "5",
        "--lam", "0.15",
    ])

    print("\n=== 3. Running TV vs. L2 sweeps across SNR levels ===")
    for rec in RECORDS:
        print(f"\n--- Processing record: {rec} ---")
        _run([
            py, "-m", "scripts.run_experiments",
            "--record", rec,
            "--duration", "10",
            "--csv-out", f"data/processed/sweep_{rec}.csv",
        ])

    print("\n=== Pipeline completed successfully ===")


if __name__ == "__main__":
    main()

