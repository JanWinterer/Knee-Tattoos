"""Write a SKEL-shaped stand-in npz (sim/standin.py), to test the render chain without SKEL.

    python calibrated_kabsch/scripts/make_standin_npz.py [--side right] [--out output/standin/knee_bend_anim_standin_right.npz]
"""
import argparse

from calibrated_kabsch.sim.standin import make_standin_npz

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--side', choices=['right', 'left'], default='right')
    ap.add_argument('--out')
    a = ap.parse_args()
    make_standin_npz(a.side, a.out)
