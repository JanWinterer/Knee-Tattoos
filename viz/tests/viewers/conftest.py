"""The golden inputs (golden_inputs.py), and the layout input, built once per test session: they take a few
seconds each."""

import golden_inputs as gi
import pytest


@pytest.fixture(scope='session')
def demo_inputs(tmp_path_factory) -> gi.DemoInputs:
    return gi.demo_inputs(tmp_path_factory.mktemp('demo'))


@pytest.fixture(scope='session')
def skel_inputs(tmp_path_factory) -> gi.SkelInputs:
    return gi.skel_inputs(tmp_path_factory.mktemp('skel'))


@pytest.fixture(scope='session')
def robust_inputs(tmp_path_factory) -> gi.RobustInputs:
    return gi.robust_inputs(tmp_path_factory.mktemp('robust'))


@pytest.fixture(scope='session')
def multi_pose_inputs(tmp_path_factory) -> gi.MultiPoseInputs:
    return gi.multi_pose_inputs(tmp_path_factory.mktemp('multi_pose'))


@pytest.fixture(scope='session')
def layout_inputs(tmp_path_factory) -> gi.LayoutInputs:
    return gi.layout_inputs(tmp_path_factory.mktemp('layout'))
