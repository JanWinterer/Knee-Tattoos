"""
Write a motion preset (calibrated_kabsch/sim/motion_presets.py) as a motion table CSV.

Run from the repo root:
    python scripts/write_motion_preset.py exam
    python scripts/write_motion_preset.py random --seed 3 --out my_motion.csv
    python scripts/write_motion_preset.py exam --hip-per-knee 0 --out output/skel6dof/motion/exam_fixed_hip.csv
    python scripts/write_motion_preset.py calibration_holds

Default output: output/skel6dof/motion/<preset>.csv. Preset amplitudes are ASSUMED test settings.
"""
import argparse
from pathlib import Path

from calibrated_kabsch.sim.motion_presets import PRESETS, calibration_holds, exam, make_preset
from calibrated_kabsch.sim.motion_table import write_motion_csv

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description='Write a motion preset as a CSV file.')
    parser.add_argument('preset', choices=sorted(PRESETS))
    parser.add_argument('--seed', type=int, default=0, help='seed of the random preset')
    parser.add_argument('--hip-per-knee', type=float,
                        help='exam and calibration_holds only: hip flexion per degree of knee flexion '
                             '(default 0.5, a heel slide)')
    parser.add_argument('--out', help='output CSV (default output/skel6dof/motion/<preset>.csv)')
    args = parser.parse_args()
    with_hip_setting = {'exam': exam, 'calibration_holds': calibration_holds}
    if args.hip_per_knee is not None and args.preset not in with_hip_setting:
        parser.error(f'--hip-per-knee only applies to the presets {sorted(with_hip_setting)}')
    out = Path(args.out) if args.out else REPO_ROOT / 'output' / 'skel6dof' / 'motion' / f'{args.preset}.csv'
    if args.hip_per_knee is not None:
        table = with_hip_setting[args.preset](hip_per_knee=args.hip_per_knee)
    else:
        table = make_preset(args.preset, seed=args.seed)
    write_motion_csv(table, out)
    print(f'Wrote {out}: {len(table)} frames (preset {args.preset}; amplitudes are ASSUMED test settings)')


if __name__ == '__main__':
    main()
