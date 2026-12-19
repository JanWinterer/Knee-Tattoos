"""The 6-DOF scripts on the stand-in: make_standin_npz.py --motion -> make_skel6dof.py -> check_export.py.

Also the file-name helpers in data/skel.py for skel6dof files. No SKEL or Blender needed.
"""

import subprocess
import sys

import numpy as np
import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import gender_of, skin_note, source_name
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.skel6dof import save_npz


def run_script(*arguments) -> subprocess.CompletedProcess:
    """Run a script with this Python from the repo root and capture its output."""
    return subprocess.run([sys.executable, *map(str, arguments)], cwd=REPO, capture_output=True, text=True)


@pytest.fixture(scope='module')
def exam_6dof_file(tmp_path_factory):
    """Output of the full script chain on the stand-in, exam preset, default STA config (read only)."""
    tmp_path = tmp_path_factory.mktemp('exam_6dof')
    export = tmp_path / 'skel_export_exam_standin_right.npz'
    result = run_script('calibrated_kabsch/scripts/make_standin_npz.py', '--motion', 'exam', '--out', export)
    assert result.returncode == 0, result.stderr
    out = tmp_path / 'skel6dof_exam_standin_right_seed0.npz'
    result = run_script(
        'scripts/make_skel6dof.py',
        '--npz',
        export,
        '--motion',
        'exam',
        '--sta',
        'configs/sta_default.json',
        '--out',
        out,
    )
    assert result.returncode == 0, result.stderr
    assert 'truth check' in result.stdout
    return out


def test_check_export_passes_in_6dof_mode(exam_6dof_file):
    result = run_script('scripts/check_export.py', exam_6dof_file)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '6-DOF mode' in result.stdout and 'All checks passed.' in result.stdout
    assert '[PASS] true knee pose == dof_true (all 6 DOF)' in result.stdout


def test_check_export_catches_a_wrong_truth(exam_6dof_file, tmp_path):
    data = io.load_npz(exam_6dof_file)
    data['dof_true'] = data['dof_true'].copy()
    data['dof_true'][5, 1] += 0.01  # 0.01 deg of varus that the bones do not have
    broken = save_npz(data, tmp_path / 'skel6dof_broken_standin_right_seed0.npz')
    result = run_script('scripts/check_export.py', broken)
    assert result.returncode == 1
    assert '[FAIL] true knee pose == dof_true' in result.stdout


def test_output_metadata(exam_6dof_file):
    data = io.load_npz(exam_6dof_file)
    assert data['label'] == 'synthetic; assumed STA model; SKEL pose correctives not updated for non-flexion DOF'
    assert data['generator_version'].startswith('skel6dof')
    assert 'ASSUMED' in data['motion_note'] and 'ASSUMED' in data['sta_note'] and 'ASSUMED' in data['sta_config']
    assert int(data['sta_seed']) == 0 and data['motion_name'] == 'exam'
    assert np.abs(data['sta_displacement']).max() > 0  # the default config switches the STA on


def test_skel6dof_file_names_give_gender_and_labels():
    path = 'output/skel6dof/skel6dof_screw_home_standin_left_seed3.npz'
    assert gender_of(path) == 'standin'
    assert source_name(path, 'left').startswith('STAND-IN')
    assert 'assumed STA model' in skin_note(path)
    assert gender_of('output/skel6dof/skel6dof_exam_male_right_seed0.npz') == 'male'
    assert gender_of('output/knee_bend/knee_bend_anim_female_left.npz') == 'female'  # unchanged
    assert 'assumed STA' not in skin_note('output/knee_bend/knee_bend_anim_female_left.npz')
