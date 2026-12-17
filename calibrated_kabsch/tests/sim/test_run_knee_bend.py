"""run_knee_bend.py without Blender: the scene step is skipped with a message, the other steps run as before.

The steps are recorded, not run (no SKEL, no Blender needed).
"""

import importlib.util
import os

import pytest

from calibrated_kabsch.paths import REPO


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location('run_knee_bend', REPO / 'run_knee_bend.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def steps(script, monkeypatch):
    """The (step, command) pairs the script would run."""
    recorded = []
    monkeypatch.setattr(script, 'run', lambda step, cmd: recorded.append((step, cmd)))
    return recorded


def step_numbers(steps) -> list[str]:
    return [step.split()[0] for step, _ in steps]


def test_find_blender_returns_none_when_not_installed(script, monkeypatch):
    monkeypatch.delenv('BLENDER', raising=False)
    monkeypatch.setattr(script.shutil, 'which', lambda name: None)
    monkeypatch.setattr(script.sys, 'platform', 'linux')  # no install folder to look in
    assert script.find_blender() is None


def test_find_blender_takes_the_environment_variable(script, monkeypatch):
    monkeypatch.setenv('BLENDER', '/opt/blender/blender')
    assert script.find_blender() == '/opt/blender/blender'


def test_6dof_case_with_blender_builds_the_scene_as_before(script, steps):
    script.run_case_6dof('male', 'right', '/fake/blender', False, 'exam', 'configs/sta_default.json', None)
    assert step_numbers(steps) == ['0/5', '1/5', '2/5', '3/5', '4/5']
    npz = os.path.join('output', 'skel6dof', 'skel6dof_exam_male_right_seed0.npz')
    blend = os.path.join('output', 'skel6dof', 'skel6dof_exam_male_right_seed0.blend')
    script_path = os.path.join('viz', 'blender', 'blender_import_knee.py')
    assert steps[-1][1] == ['/fake/blender', '-b', '--python', script_path, '--', npz, blend]


def test_6dof_case_without_blender_skips_only_the_scene_step(script, steps, capsys):
    script.run_case_6dof('male', 'right', None, False, 'exam', 'configs/sta_default.json', None)
    assert step_numbers(steps) == ['0/5', '1/5', '2/5', '3/5']
    assert '4/5 build Blender scene: skipped, no Blender' in capsys.readouterr().out


def test_hinge_case_without_blender_ignores_an_existing_scene(script, steps, monkeypatch, tmp_path):
    monkeypatch.setattr(script, 'ROOT', str(tmp_path))
    blend = tmp_path / 'output' / 'knee_bend' / 'knee_bend_male_right.blend'
    blend.parent.mkdir(parents=True)
    blend.touch()
    script.run_case('male', 'right', None, False)
    assert step_numbers(steps) == ['1/3', '2/3']
    with pytest.raises(SystemExit, match='already exists'):  # with Blender, unchanged: the scene is protected
        script.run_case('male', 'right', '/fake/blender', False)


def test_no_blender_flag_never_looks_for_blender(script, steps, monkeypatch, capsys):
    def fail():
        raise AssertionError('find_blender called')

    monkeypatch.setattr(script, 'find_blender', fail)
    script.main(['male', 'right', '--motion', 'exam', '--no-blender'])
    out = capsys.readouterr().out
    assert '--no-blender: the Blender scene step is skipped.' in out
    assert '(no Blender scenes)' in out
    assert step_numbers(steps) == ['0/5', '1/5', '2/5', '3/5']


def test_missing_blender_is_logged_and_the_run_continues(script, steps, monkeypatch, capsys):
    monkeypatch.setattr(script, 'find_blender', lambda: None)
    script.main(['male', 'right'])
    out = capsys.readouterr().out
    assert 'Blender not found' in out and 'Set BLENDER' in out
    assert step_numbers(steps) == ['1/3', '2/3']


def test_betas_seed_names_the_files_and_reaches_the_export(script, steps, capsys):
    script.main(['female', 'right', '--betas-seed', '7', '--no-blender'])
    (_, export), (_, check) = steps
    assert export[export.index('--betas-seed') :] == ['--betas-seed', '7', '--body-id', 'b7']
    assert check[-1] == os.path.join('output', 'knee_bend', 'knee_bend_anim_b7_female_right.npz')


def test_6dof_case_with_a_body_puts_its_name_before_the_gender(script, steps):
    body = script.BodyOptions('skel_002', ['--betas', '2.5,2.5', '--body-id', 'skel_002'])
    script.run_case_6dof('male', 'right', None, False, 'exam', None, 0, body)
    export = steps[1][1]
    stem = 'exam_skel_002_male_right'
    assert export[export.index('--out') + 1] == os.path.join('output', 'skel6dof', f'skel_export_{stem}.npz')
    assert export[-4:] == body.export_args
    assert steps[2][1][-1] == os.path.join('output', 'skel6dof', f'skel6dof_{stem}_seed0.npz')  # --out of step 2
    assert steps[3][1][-1] == os.path.join('output', 'skel6dof', f'skel6dof_{stem}_seed0.npz')  # the check


def test_average_body_keeps_the_old_names_and_commands(script, steps):
    script.main(['male', 'right', '--no-blender'])
    assert steps[0][1][2:] == ['--gender', 'male', '--side', 'right']
    assert steps[1][1][-1] == os.path.join('output', 'knee_bend', 'knee_bend_anim_male_right.npz')


def test_other_body_options_go_to_the_export_as_given(script, steps):
    """The export checks the combinations and the clip (scripts/knee_bend_export.py), not run_knee_bend."""
    script.main(['male', 'right', '--no-blender', '--betas-seed', '1', '--betas-std', '0.5', '--betas', '1,2'])
    export = steps[0][1]
    assert export[export.index('--betas-seed') : -2] == ['--betas-seed', '1', '--betas-std', '0.5', '--betas', '1,2']
    assert export[-2:] == ['--body-id', 'b1']


@pytest.mark.parametrize(
    ('argv', 'message'),
    [
        (['--betas-std', '2'], 'Without --betas-seed, give --body-id'),
        (['--betas', '2.5'], 'Without --betas-seed, give --body-id'),
        (['--body-id', 'x'], '--body-id only works together'),
    ],
)
def test_body_names_are_checked(script, steps, argv, message):
    with pytest.raises(SystemExit, match=message):
        script.main(['male', 'right', '--no-blender', *argv])
    assert steps == []
