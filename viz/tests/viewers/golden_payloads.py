"""The four viewer payloads built by knee_viz from the golden inputs' run folders (golden_inputs.py)."""

from __future__ import annotations

import golden_inputs as gi

from calibrated_kabsch.sim import scenario
from knee_viz.viewers import demo, multi_pose, robust, skel


def demo_payload(inputs: gi.DemoInputs) -> dict:
    scene = demo.scene_from_simulation(inputs.sim, inputs.spans, scenario.FEMUR_LEN, scenario.TIBIA_LEN)
    return demo.build_payload(inputs.run_dir, scene, None)


def skel_payload(inputs: gi.SkelInputs) -> dict:
    return skel.build_payload(inputs.run_dir)


def robust_scenarios(inputs: gi.RobustInputs) -> list[robust.Scenario]:
    return [robust.Scenario(s.key, s.name, s.note, s.skin, s.run_dirs) for s in inputs.scenarios]


def robust_payload(inputs: gi.RobustInputs) -> dict:
    return robust.build_payload(robust_scenarios(inputs), inputs.phases, gi.LABEL, gi.NOTES)


def multi_pose_trials(inputs: gi.MultiPoseInputs) -> list[multi_pose.EvaluationTrial]:
    return [multi_pose.EvaluationTrial(t.key, t.name, t.note, t.run_dirs, t.phases) for t in inputs.trials]


def multi_pose_payload(inputs: gi.MultiPoseInputs) -> dict:
    return multi_pose.build_payload(multi_pose_trials(inputs), list(gi.MULTI_POSE_VARIANTS), gi.LABEL, gi.NOTES)


BUILDERS = {
    'demo': (gi.demo_inputs, demo_payload),
    'skel': (gi.skel_inputs, skel_payload),
    'robust': (gi.robust_inputs, robust_payload),
    'multi_pose': (gi.multi_pose_inputs, multi_pose_payload),
}
