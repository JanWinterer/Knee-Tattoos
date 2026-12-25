"""The order in which a patient's holds are used (learning/holds.py)."""

import pytest

from calibrated_kabsch.learning.holds import HoldObservation, hip_hold_order, hold_order


def hold(index: int, true_flexion: float) -> HoldObservation:
    """A hold whose first-pass flexion is 2 deg off its true flexion (the order goes by the true one)."""
    return HoldObservation(index, [index], true_flexion + 2.0, true_flexion, {})


def test_hold_order_is_the_reference_then_the_fixed_order():
    """The reference hold first (free for every method), then 90, 30, 60, 110, 15 deg."""
    six = [hold(i, f) for i, f in enumerate((0.0, 15.0, 30.0, 60.0, 90.0, 110.0))]
    assert [h.index for h in hold_order(six)] == [0, 4, 2, 3, 5, 1]
    four = [hold(i, f) for i, f in enumerate((0.0, 30.0, 60.0, 90.0))]
    assert [h.index for h in hold_order(four[::-1])] == [0, 3, 1, 2]  # input order does not matter
    assert [h.index for h in hold_order([hold(0, 0.0), hold(1, 88.0), hold(2, 45.0)])] == [0, 1]  # 45: no angle
    assert [h.index for h in hold_order([hold(0, 0.0)])] == [0]
    with pytest.raises(ValueError, match='reference hold'):
        hold_order([hold(1, 30.0)])
    with pytest.raises(ValueError, match='within'):
        hold_order([hold(0, 0.0), hold(1, 29.0), hold(2, 31.0)])


def test_holds_with_the_hip_come_in_the_order_the_surface_needs():
    def at(index: int, knee: float, hip: float) -> HoldObservation:
        return HoldObservation(index, [index], knee, knee, {}, hip, hip)

    poses = ((0, 0), (90, 45), (30, 15), (0, 45), (45, 45), (90, 90), (91, 46))
    holds = [at(i, *pose) for i, pose in enumerate(poses)]
    assert [h.index for h in hip_hold_order(holds)] == [0, 1, 3, 5, 4]  # the first of two at the same pose
    assert [h.index for h in hip_hold_order(holds[:3] + holds[4:])] == [0, 1]  # later ones need the missing 0/45
