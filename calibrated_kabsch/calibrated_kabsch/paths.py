"""Where the outputs go.

Trials are saved in output/calibrated_kabsch/trials/<trial>/, run results in
output/calibrated_kabsch/runs/<trial>/<run>/, the artefact family figure data (and figures) in
output/calibrated_kabsch/artefacts/, datasets in output/calibrated_kabsch/datasets/<name>/, and the learning
slice previews (M8b) in output/calibrated_kabsch/preview/<dataset>/<body>/, the population consistency results
(M8c) in output/calibrated_kabsch/consistency/. All are git-ignored.
"""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
OUTPUT = REPO / 'output' / 'calibrated_kabsch'
DATASET_CONFIGS = REPO / 'configs' / 'datasets'
TRIALS = OUTPUT / 'trials'
RUNS = OUTPUT / 'runs'
ARTEFACTS = OUTPUT / 'artefacts'
CURVES_CSV, ARTEFACTS_JSON = 'curves.csv', 'artefacts.json'  # artefact figure data (sim/artefacts/curves.py)
DATASETS = OUTPUT / 'datasets'
MAIN_DATASET = DATASETS / 'skel_pop32_strict_c00'  # default of every result and preview (M13b); stand-in: tests
PREVIEW = OUTPUT / 'preview'
PREVIEW_JSON = 'preview.json'  # learning slice preview of one test body (experiments/studies/preview.py)
CONSISTENCY = OUTPUT / 'consistency'
LEARNING = OUTPUT / 'learning'  # predictions and meshes for the learning viewer (experiments/viewer_predictions.py)
MODELS = REPO / 'outputs' / 'models'  # fitted corrections (learning fit, M10); outputs/ is never committed
CONSISTENCY_JSON = 'consistency.json'  # population consistency results (experiments/studies/consistency/, M8c)
EXPERIMENT_CONFIGS = REPO / 'configs' / 'experiments'  # experiment configs (M12)
EXPERIMENTS = REPO / 'outputs' / 'experiments'  # runner outputs, <name>/<config_hash>/ (M12); never committed


def run_dir(trial_name: str, run_name: str) -> Path:
    return RUNS / trial_name / run_name
