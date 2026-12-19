"""Save and load a fitted correction (M10): the residual prior of row A (residual.py) with everything the estimator
needs to rebuild one patient's correction from the patient's holds (M11, calibration.py).

A folder with two files, as the dataset shards (arrays in npz, the rest in JSON):

    model.npz    format_version ()
                 K<k>__<SEG>__mean (6p,), K<k>__<SEG>__cov (6p, 6p), K<k>__<SEG>__noise (6, 6)  per K and segment;
                 coefficients component-major (model.py), rad and m
    model.json   format_version, config_hash, fit (the hashed fit config: training datasets with their config hashes,
                 fold, train bodies, basis, ridge, K, hold order, tuning), families, labels, label, and per K the
                 model label, its flexion band (training range, deg), its tau and noise scale (one value or one per
                 twist component) and the fit summary; high_residual: the HIGH_RESIDUAL gate per segment (format 2)

config_hash is the sha1 of the fit config as JSON with sorted keys (the convention of the dataset configs). load
refuses a file whose format_version this code does not read, a config_hash that is not the hash of its fit config
(the JSON was edited by hand or written by other code) and, when the caller names one, a config_hash other than
the expected one. Floats round-trip exactly through both files, so a loaded model predicts bit for bit as saved.

HIGH_RESIDUAL gate (user, 2026-12-19; ASSUMED rule): per segment, the 99th percentile of the Kabsch fit rms residual
(mm) over every fitted frame of the training bodies (plain Kabsch fit, the default EstimatorConfig), stored at fit
time. Comparing it with the rms of another fitter or robust settings is not meaningful. A frame whose rms is above the gate in any
segment is flagged (calibration.py). Format 2 added it; format 1 files are refused (refit).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.core.correction.residual import ResidualPrior, Strength, as_strength

FORMAT_VERSION = 3  # 2: high_residual gate (M11); 3: predictive noise (M13b)
MODEL_NPZ = 'model.npz'
MODEL_JSON = 'model.json'
LABELS = ('SYNTHETIC', 'ASSUMED amplitudes', 'TRACKING-ONLY')  # every model fitted on simulated data says these
HIGH_RESIDUAL_PERCENTILE = 99.0
HIGH_RESIDUAL_RULE = (
    'ASSUMED rule: HIGH_RESIDUAL when a segment\'s Kabsch fit rms residual is above the 99th percentile of the '
    'training bodies\' rms residuals of that segment'
)


def fit_hash(fit: dict) -> str:
    """sha1 of the fit config as JSON with sorted keys."""
    return hashlib.sha1(json.dumps(fit, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def strength_json(value: Strength) -> float | list[float]:
    return value if isinstance(value, float) else list(value)


@dataclass(frozen=True)
class FittedCorrection:
    """A residual prior per K (each K with its tau and noise scale) and its provenance.

    prior: per_k strengths for every fitted K. hold_order_deg: the nominal flexion (deg) of the extra holds in the
    order they are added, K = 1 first; the reference hold (0 deg) is always used. fit: the hashed fit config.
    families, labels, label: what the model was trained on and what its results must say.
    residual_gate_mm: segment -> HIGH_RESIDUAL gate (mm, module docstring); empty: the flag is not computed.
    noise: frame-level noise per K, DOF and knee-angle band for the predictive sd (M13b); None: posterior sd only.
    """

    prior: ResidualPrior
    hold_order_deg: tuple[float, ...]
    fit: dict
    families: tuple[str, ...]
    labels: tuple[str, ...] = LABELS
    label: str = ''
    residual_gate_mm: dict[str, float] = field(default_factory=dict)
    extra: dict = field(default_factory=dict, compare=False)  # free JSON-ready notes (e.g. the tuning record)
    noise: PredictiveNoise | None = None

    def __post_init__(self):
        missing = sorted(set(self.prior.models) - set(self.prior.per_k))
        if missing:
            raise ValueError(f'a fitted correction needs a tau and noise scale for every K; none for K = {missing}')
        if self.fit.get('hold_order_deg') != list(self.hold_order_deg):
            raise ValueError(f'fit config hold order {self.fit.get("hold_order_deg")} != {list(self.hold_order_deg)}')

    @property
    def config_hash(self) -> str:
        return fit_hash(self.fit)

    @property
    def ks(self) -> list[int]:
        return sorted(self.prior.models)

    @property
    def basis(self) -> FlexionBasis:
        return self.prior.models[self.ks[0]].basis


def save(fitted: FittedCorrection, folder: str | Path) -> Path:
    """Write model.npz and model.json into folder (made if missing); returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {'format_version': np.array(FORMAT_VERSION)}
    models = {}
    for k in fitted.ks:
        m = fitted.prior.models[k]
        if m.basis != fitted.basis:
            raise ValueError(f'K = {k}: basis {m.basis} differs from K = {fitted.ks[0]}: {fitted.basis}')
        for seg in m.segments:
            arrays[f'K{k}__{seg}__mean'] = m.mean[seg]
            arrays[f'K{k}__{seg}__cov'] = m.cov[seg]
            arrays[f'K{k}__{seg}__noise'] = m.noise[seg]
        tau, noise_scale = fitted.prior.per_k[k]
        models[str(k)] = {
            'label': m.label,
            'segments': m.segments,
            'band': None if m.band is None else m.band.to_dict(),
            'tau': strength_json(tau),
            'noise_scale': strength_json(noise_scale),
            'info': fitted.prior.info.get(k, {}),
        }
    record = {
        'format_version': FORMAT_VERSION,
        'config_hash': fitted.config_hash,
        'fit': fitted.fit,
        'basis': fitted.basis.to_dict(),
        'hold_order_deg': list(fitted.hold_order_deg),
        'families': list(fitted.families),
        'labels': list(fitted.labels),
        'label': fitted.label,
        'prior_label': fitted.prior.label,
        'models': models,
        'high_residual': {
            'rule': HIGH_RESIDUAL_RULE,
            'percentile': HIGH_RESIDUAL_PERCENTILE,
            'rms_mm': {seg: float(v) for seg, v in fitted.residual_gate_mm.items()},
        },
        'extra': fitted.extra,
        'predictive_noise': None if fitted.noise is None else fitted.noise.to_dict(),
    }
    np.savez(folder / MODEL_NPZ, **arrays)
    (folder / MODEL_JSON).write_text(json.dumps(record, indent=1) + '\n')
    return folder


def basis_from_dict(d: dict) -> FlexionBasis:
    if d.get('kind') != 'flexion_bspline':
        raise ValueError(f'basis kind {d.get("kind")!r}, this code reads flexion_bspline')
    return FlexionBasis(tuple(float(x) for x in d['knots_deg']), int(d['degree']))


def band_from_dict(d: dict | None) -> FlexionBand | None:
    if d is None:
        return None
    if d.get('kind') != 'flexion_band':
        raise ValueError(f'band kind {d.get("kind")!r}, this code reads flexion_band')
    return FlexionBand(tuple((float(low), float(high)) for low, high in d['intervals_deg']))


def load(folder: str | Path, expected_config_hash: str | None = None) -> FittedCorrection:
    """Read a folder written by save. Refuses an unknown format_version, a config_hash that is not the hash of the
    stored fit config, and a config_hash other than expected_config_hash (when given)."""
    folder = Path(folder)
    record = json.loads((folder / MODEL_JSON).read_text())
    version = record.get('format_version')
    if version != FORMAT_VERSION:
        raise ValueError(
            f'{folder / MODEL_JSON}: model format_version {version!r}, this code reads format {FORMAT_VERSION}. '
            'Refit the model with this code (python -m calibrated_kabsch.learning fit).'
        )
    stored, actual = record.get('config_hash'), fit_hash(record.get('fit', {}))
    if stored != actual:
        raise ValueError(
            f'{folder / MODEL_JSON}: config_hash {stored!r} is not the hash of its fit config ({actual}): '
            'the file was edited or written by other code. Refit the model.'
        )
    if expected_config_hash is not None and stored != expected_config_hash:
        raise ValueError(
            f'{folder / MODEL_JSON}: config_hash {stored}, expected {expected_config_hash}: '
            'this model was fitted with another configuration.'
        )
    with np.load(folder / MODEL_NPZ) as npz:
        arrays = {name: npz[name] for name in npz.files}
    if int(arrays['format_version']) != FORMAT_VERSION:
        raise ValueError(
            f'{folder / MODEL_NPZ}: format_version {int(arrays["format_version"])}, this code reads {FORMAT_VERSION}'
        )
    basis = basis_from_dict(record['basis'])
    models, per_k, info = {}, {}, {}
    for key, m in record['models'].items():
        k = int(key)
        segs = m['segments']
        models[k] = CorrectionModel(
            basis,
            {seg: arrays[f'K{k}__{seg}__mean'] for seg in segs},
            {seg: arrays[f'K{k}__{seg}__cov'] for seg in segs},
            {seg: arrays[f'K{k}__{seg}__noise'] for seg in segs},
            m['label'],
            band_from_dict(m['band']),
        )
        per_k[k] = (as_strength(m['tau']), as_strength(m['noise_scale']))
        info[k] = m.get('info', {})
    prior = ResidualPrior(models, record['prior_label'], info=info, per_k=per_k)
    return FittedCorrection(
        prior,
        tuple(float(x) for x in record['hold_order_deg']),
        record['fit'],
        tuple(record['families']),
        tuple(record['labels']),
        record['label'],
        {seg: float(v) for seg, v in record['high_residual']['rms_mm'].items()},
        record.get('extra', {}),
        None if record.get('predictive_noise') is None else PredictiveNoise.from_dict(record['predictive_noise']),
    )
