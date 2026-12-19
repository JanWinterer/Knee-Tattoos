"""E0 (M8c ported): the saved runner table equals the M8c rows of the five registry methods exactly. Both outputs
live in output/ and outputs/ (never committed): the test skips without them. Run the config first:
python -m calibrated_kabsch.experiments run configs/experiments/e0_consistency.json"""

import pandas as pd
import pytest
from test_runner import m8c_rows, runner_rows

from calibrated_kabsch.experiments import config as cfg
from calibrated_kabsch.paths import EXPERIMENT_CONFIGS, EXPERIMENTS, OUTPUT

M8C_TABLE = OUTPUT / 'consistency_dof' / 'table.csv'
CONFIG = EXPERIMENT_CONFIGS / 'e0_consistency.json'


def test_e0_reproduces_the_m8c_table_of_skel_pop32_c00():
    config = cfg.load(CONFIG)
    table = EXPERIMENTS / config.name / config.config_hash / 'table.csv'
    if not (M8C_TABLE.exists() and table.exists()):
        pytest.skip(f'needs {M8C_TABLE} and {table} (run the e0 config)')
    want = m8c_rows(pd.read_csv(M8C_TABLE, float_precision='round_trip', keep_default_na=False, na_values=['']))
    have = runner_rows(pd.read_csv(table, float_precision='round_trip'))
    for name in config.datasets:
        w = want[want['dataset'] == name].reset_index(drop=True)
        h = have[have['dataset'] == name].reset_index(drop=True)
        assert len(w) == 4 * 2 * (1 + 6 + 6 + 6 + 1), name
        pd.testing.assert_frame_equal(h, w, check_exact=True)
