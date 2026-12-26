import json

import pytest

from wand_calibration.procedure import Pose, ProcedureError, load, procedure_from_dict, with_setting


def test_nothing_given_is_a_whole_procedure():
    p = procedure_from_dict({})
    assert [h.knee for h in p.holds] == [0, 30, 90]
    assert [h.hip for h in p.holds] == [0, 15, 45]  # the heel slides
    assert p.wand.miss_mm == p.wand.tip_mm == 0
    assert p.source['kind'] == 'simulator'


def test_a_hold_is_any_pose():
    p = procedure_from_dict({'holds': [0, 45, {'knee': 90, 'hip': 10, 'varus': 2, 'rotation': -5, 'anterior_mm': 3}]})
    assert p.holds[1] == Pose(knee=45)
    assert p.holds[2].name == 'knee 90°, hip 10°, varus 2°, rotation -5°, anterior 3 mm'
    assert Pose(knee=140, varus=2).untested == ['knee']


def test_json_round_trip(tmp_path):
    p = procedure_from_dict(
        {'holds': [0, {'knee': 60, 'name': 'bent'}], 'points': {'femur': 6}, 'wand': {'tilt_deg': 20}}
    )
    assert procedure_from_dict(json.loads(json.dumps(p.to_dict()))) == p
    file = tmp_path / 'mine.json'
    file.write_text(json.dumps({'holds': [0, 50]}))
    assert load(file).name == 'mine'
    assert load(file).source['folder'] == str(tmp_path.resolve())


@pytest.mark.parametrize(
    'settings, message',
    [
        ({'hold': []}, "unknown setting 'hold'; known: .*holds"),
        ({'holds': []}, 'at least one hold'),
        ({'holds': [{'nee': 3}]}, "hold 1: unknown setting 'nee'; known: knee"),
        ({'holds': [{'knee': 'bent'}]}, 'expected a number'),
        ({'points': {'femur': 2}}, 'needs at least 3'),
        ({'points': {'hip': 4}}, "unknown bone 'hip'"),
        ({'wand': {'tilt_deg': 120}}, 'tilt_deg: expected a number from 0 to 85'),
        ({'wand': {'per_point': {'epicondyle': {}}}}, "expected 'femur/<point>'"),
        ({'correction': {'angles': ['ankle']}}, "expected 'auto' or some of"),
        ({'correction': {'method': 'magic'}}, "expected 'auto', 'through holds' or 'surface'"),
        ({'tracking': {'poses': []}}, 'at least one pose'),
        ({'frames': 'guessed'}, "expected 'scan' or 'landmarks'"),
    ],
)
def test_mistakes_say_what_to_change(settings, message):
    with pytest.raises(ProcedureError, match=message):
        procedure_from_dict(settings)


def test_with_setting():
    p = procedure_from_dict({})
    assert with_setting(p, 'wand.miss_mm', 1).wand.miss_mm == 1
    assert with_setting(p, 'points.femur', 7).points == {'femur': 7}
    changed = with_setting(p, 'holds.1.knee', 60).holds[1]
    assert (changed.knee, changed.hip, changed.name) == (60, 30, 'knee 60°')  # hip and name were defaults: they follow
    assert with_setting(p, 'source.body', 'skel_003').source['body'] == 'skel_003'
    with pytest.raises(ProcedureError):
        with_setting(p, 'holds.9.knee', 60)
    with pytest.raises(ProcedureError):
        with_setting(p, 'wand.colour', 'red')
