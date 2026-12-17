"""Where the outputs go.

Trials are saved in output/calibrated_kabsch/trials/<trial>/, run results in
output/calibrated_kabsch/runs/<trial>/<run>/, the artefact family figure data (and figures) in
output/calibrated_kabsch/artefacts/, and datasets in output/calibrated_kabsch/datasets/<name>/. All are
git-ignored.
"""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
OUTPUT = REPO / 'output' / 'calibrated_kabsch'
TRIALS = OUTPUT / 'trials'
RUNS = OUTPUT / 'runs'
ARTEFACTS = OUTPUT / 'artefacts'
CURVES_CSV, ARTEFACTS_JSON = 'curves.csv', 'artefacts.json'  # artefact figure data (sim/artefacts/curves.py)
DATASETS = OUTPUT / 'datasets'


def run_dir(trial_name: str, run_name: str) -> Path:
    return RUNS / trial_name / run_name
