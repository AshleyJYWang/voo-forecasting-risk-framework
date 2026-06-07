"""
Run the full reproducible project pipeline.

This script is intended for engineering reproducibility.
For the full research interpretation, see notebooks/01_research_walkthrough.ipynb.
"""

import subprocess
import sys


SCRIPTS = [
    "scripts/01_build_dataset.py",
    "scripts/02_run_validation.py",
    "scripts/03_run_simulation.py",
    "scripts/04_generate_policy_report.py",
]


def main():
    for script in SCRIPTS:
        print("=" * 80)
        print(f"Running {script}")
        print("=" * 80)

        subprocess.run(
            [sys.executable, script],
            check=True,
        )

    print("=" * 80)
    print("Pipeline completed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    main()