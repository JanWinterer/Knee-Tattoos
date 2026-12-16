"""Where the outputs go.

Trials are saved in output/calibrated_kabsch/trials/<trial>/ and run results in
output/calibrated_kabsch/runs/<trial>/<run>/. Both are git-ignored.
"""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
OUTPUT = REPO / 'output' / 'calibrated_kabsch'
TRIALS = OUTPUT / 'trials'
RUNS = OUTPUT / 'runs'


def run_dir(trial_name: str, run_name: str) -> Path:
    return RUNS / trial_name / run_name
