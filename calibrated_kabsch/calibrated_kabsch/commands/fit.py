"""Fit the learned correction on a dataset and save it (learning/fit_model.py): model.npz and model.json, which the
estimate command loads. Models live under outputs/ and are never committed. Synthetic, TRACKING-ONLY."""

from __future__ import annotations

import argparse
import time

from calibrated_kabsch.core.correction import store
from calibrated_kabsch.data.dataset import resolve_dataset
from calibrated_kabsch.learning.fit_model import fit_model
from calibrated_kabsch.learning.folds import HOLDS, N_FOLDS
from calibrated_kabsch.paths import MODELS

HELP = 'fit the learned correction on a dataset and save it (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', required=True, help='dataset folder, or its name under output/.../datasets')
    parser.add_argument('--out', help=f'model folder (default {MODELS}/<dataset name>)')
    parser.add_argument('--fold', type=int, help='train on the bodies outside this test fold (default: every body)')
    parser.add_argument('--holds', type=int, nargs='+', default=list(HOLDS), help='K to fit (default %(default)s)')
    parser.add_argument('--n-folds', type=int, default=N_FOLDS, help='folds of the split (default %(default)s)')


def run(a: argparse.Namespace) -> None:
    folder = resolve_dataset(a.dataset)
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
