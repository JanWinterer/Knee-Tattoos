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
