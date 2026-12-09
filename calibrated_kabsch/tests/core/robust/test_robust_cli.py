"""Robust settings from the command line (part flags override a preset, test 8c), run names, and the report
with rejected counts."""
import pytest

from calibrated_kabsch import cli, pipeline
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.presets import PRESETS
from calibrated_kabsch.report.write import write_report
from calibrated_kabsch.sim import scenario


def test_no_flags_is_off():
    assert cli.robust_config_from_arguments() == RobustConfig()


def test_single_part_flags():
    assert cli.robust_config_from_arguments(pregate=True) == PRESETS['pregate_only']
    assert cli.robust_config_from_arguments(residual_gate=True) == PRESETS['residual_gate_only']
    assert cli.robust_config_from_arguments(weights='tukey') == PRESETS['tukey_only']
    assert cli.robust_config_from_arguments(pregate=True, pregate_factor=2.5).pregate_factor == 2.5


def test_part_flags_override_a_preset():
    config = cli.robust_config_from_arguments(preset='full_huber', pregate=False, weights='tukey',
                                              residual_gate_factor=4.0)
    assert not config.use_distance_pregate and config.use_residual_gate
    assert config.weight_function == 'tukey' and config.residual_gate_factor == 4.0
    assert cli.robust_config_from_arguments(preset='gates_only') == PRESETS['gates_only']


def test_part_flags_override_a_file(tmp_path):
    path = PRESETS['full_tukey'].to_json(tmp_path / 'robust.json')
    config = cli.robust_config_from_arguments(config_path=path, residual_gate=False)
    assert config.use_distance_pregate and not config.use_residual_gate and config.weight_function == 'tukey'


def test_preset_and_file_together_is_an_error(tmp_path):
    path = RobustConfig().to_json(tmp_path / 'robust.json')
    with pytest.raises(ValueError, match='not both'):
        cli.robust_config_from_arguments(preset='off', config_path=path)


def test_bad_flag_value_is_a_clear_error():
    with pytest.raises(ValueError, match='pregate_factor must be a number above 0'):
        cli.robust_config_from_arguments(pregate=True, pregate_factor=-1.0)


def test_run_names_differ_with_and_without_robust():
    def name(robust):
        return cli.default_run_name(pipeline.RunConfig(estimator=EstimatorConfig(robust=robust)))
    assert name(RobustConfig()) == 'oracle'
    assert name(PRESETS['full_huber']) == 'oracle_robust-full_huber'
    custom_a = RobustConfig(use_residual_gate=True, residual_gate_factor=2.5)
    custom_b = RobustConfig(use_residual_gate=True, residual_gate_factor=3.5)
    assert name(custom_a).startswith('oracle_robust-residual_gate-')
    assert name(custom_a) != name(custom_b)
    assert len({name(config) for config in PRESETS.values()}) == len(PRESETS)


def test_describe_robust():
    assert cli.describe_robust(RobustConfig()) == 'Robust fit: off (plain Kabsch)'
    assert cli.describe_robust(PRESETS['huber_only']).startswith('Robust fit: huber |')


def test_report_draws_with_rejected_counts(tmp_path):
    trial = scenario.to_trial(scenario.simulate(n_per_segment=8))
    config = pipeline.RunConfig(estimator=EstimatorConfig(robust=PRESETS['full_huber']))
    result = pipeline.run(trial, config)
    written = write_report(result, tmp_path)
    assert tmp_path / 'errors.png' in written
