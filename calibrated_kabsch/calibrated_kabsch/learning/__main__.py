"""CLI of the training side: python -m calibrated_kabsch.learning fit --dataset <name> --out outputs/models/<name>.

fit: row A of M8c on one dataset (learning/fit_model.py), saved as model.npz and model.json
(core/correction/store.py). Models live under outputs/, never committed. Synthetic, TRACKING-ONLY.
"""

from __future__ import annotations

import argparse
import logging
import time

from calibrated_kabsch.core.correction import store
from calibrated_kabsch.learning.consistency import HOLDS, N_FOLDS
from calibrated_kabsch.learning.fit_model import fit_model, resolve_dataset
from calibrated_kabsch.paths import MODELS


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog='python -m calibrated_kabsch.learning', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fit = sub.add_parser('fit', help='fit row A on a dataset and save it (synthetic, TRACKING-ONLY)')
    fit.add_argument('--dataset', required=True, help='dataset folder, or its name under output/.../datasets')
    fit.add_argument('--out', help=f'model folder (default {MODELS}/<dataset name>)')
    fit.add_argument('--fold', type=int, help='train on the bodies outside this M8c test fold (default: every body)')
    fit.add_argument('--holds', type=int, nargs='+', default=list(HOLDS), help='K to fit (default %(default)s)')
    fit.add_argument('--n-folds', type=int, default=N_FOLDS, help='folds of the split (default %(default)s)')
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    try:
        folder = resolve_dataset(a.dataset)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    start = time.perf_counter()
    fitted = fit_model(folder, a.fold, tuple(a.holds), a.n_folds)
    out = store.save(fitted, a.out if a.out else MODELS / folder.name)
    print(f'{fitted.label}')
    print(f'labels: {", ".join(fitted.labels)}')
    print(f'K: {fitted.ks}; trained on {len(fitted.fit["train_bodies"])} bodies ({", ".join(fitted.families)})')
    for k in fitted.ks:
        tau, s = fitted.prior.per_k[k]
        print(f'  K = {k}: tau {tau}, noise scale {s}')
    print(f'config_hash {fitted.config_hash}; wrote {out} in {time.perf_counter() - start:.1f} s')


if __name__ == '__main__':
    main()
