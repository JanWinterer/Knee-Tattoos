"""Every committed experiment config loads and passes the dry run; each dataset it names is present or has a
config under configs/datasets/ (M12 step 5: written and dry-run checked, not run)."""

import pytest

from calibrated_kabsch.experiments import config as cfg
from calibrated_kabsch.experiments import runner
from calibrated_kabsch.paths import DATASET_CONFIGS, EXPERIMENT_CONFIGS
from calibrated_kabsch.sim.dataset_config import load_dataset_config

CONFIGS = sorted(EXPERIMENT_CONFIGS.glob('*.json'))
E10_CONTROLS = ('skel_pop32_e10_bone_fixed', 'skel_pop32_e10_shared_slide')


def test_the_m12_configs_are_committed():
    names = {p.stem for p in CONFIGS}
    assert {
        'e0_consistency',
        'e7_leave_family_out_c09',
        'e7_leave_family_out_c05',
        'e7_standin_to_skel_c09',
        'e7_skel_to_standin_c09',
        'e7_amplitude_shift_x15',
    } <= names


@pytest.mark.parametrize('path', CONFIGS, ids=lambda p: p.stem)
def test_committed_config_passes_the_dry_run(path):
    check = runner.dry_run(cfg.load(path))
    assert check['ok'], check['problems']


@pytest.mark.parametrize('name', [*E10_CONTROLS, 'skel_pop32_amp15'])
def test_new_dataset_configs_load(name):
    config = load_dataset_config(DATASET_CONFIGS / f'{name}.json')
    record = config.to_dict()
    mixes = {f for mix in config.mixes for f in mix}
    if name in E10_CONTROLS:
        assert not mixes & {'nonuniform', 'press'} and {'depth_noise_d456', 'dropout'} <= mixes
        slides = {'linear_rigid', 'nonlinear_flexion', 'hip_driven', 'hysteresis'}
        assert all(record['params'][f]['shared_slide'] is True for f in slides)
        assert record.get('skin_source', 'skel') == ('bone_fixed' if 'bone_fixed' in name else 'skel')
    else:
        assert all('shared_slide' not in p for p in record['params'].values())
