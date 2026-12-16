"""Write a SKEL-shaped stand-in npz (sim/standin.py), to test the render chain without SKEL.

    python calibrated_kabsch/scripts/make_standin_npz.py [--side right] [--out output/standin/knee_bend_anim_standin_right.npz]

For the 6-DOF generator, pose it with a motion table (flexion and hip angles only, like SKEL):

    python calibrated_kabsch/scripts/make_standin_npz.py --motion exam [--side right] [--seed 0] [--rigid-beyond-mm 200]
        -> output/skel6dof/skel_export_exam_standin_right.npz
"""

import argparse
import logging

from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.motion_presets import load_motion
from calibrated_kabsch.sim.standin import make_standin_npz

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--side', choices=['right', 'left'], default='right')
    ap.add_argument('--out')
    ap.add_argument('--motion', help='motion preset name or motion CSV (sim/motion_presets.py)')
    ap.add_argument('--seed', type=int, default=0, help='seed of the random motion preset')
    ap.add_argument(
        '--rigid-beyond-mm', type=float, help='skin further than this from the knee gets skin weight exactly 0 or 1'
    )
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')  # library progress messages
    motion_table, out = None, a.out
    if a.motion:
        motion_table, motion_name = load_motion(a.motion, a.seed)
        out = out or REPO / f'output/skel6dof/skel_export_{motion_name}_standin_{a.side}.npz'
    rigid_beyond_m = a.rigid_beyond_mm / 1000.0 if a.rigid_beyond_mm is not None else None
    make_standin_npz(a.side, out, motion=motion_table, rigid_beyond_m=rigid_beyond_m)
