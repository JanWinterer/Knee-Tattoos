"""Experiment config (M12): a JSON file under configs/experiments/, read into ExperimentConfig.

Keys: name, description, datasets (names under paths.DATASETS, or folders), split ({"type": one of SPLITS,
"n_folds": folds of the outer split and of every inner tuning split}), ks (extra holds besides the reference hold,
sorted, unique), methods (registry names), feature_set, seed (the outer body split; the inner tuning splits keep
the M8c seed, consistency.SPLIT_SEED). For cross_body_model and amplitude_shift, datasets is [train, test].
config_hash: sha1 of the config as JSON with sorted keys (data/dataset.json_hash, the dataset convention), over
every key with the defaults filled in, so two files that mean the same run share a hash.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from calibrated_kabsch.data.dataset import json_hash
from calibrated_kabsch.experiments.features import DEFAULT_FEATURE_SET, feature_set
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.learning.consistency import N_FOLDS

SPLITS = {
    'body_kfold': 'k folds by body, stratified by mix (consistency.fold_split); each dataset on its own',
    'leave_family_out': 'each skin family in turn: train on the other families, test on its bodies',
    'cross_body_model': 'train on every body of datasets[0], test on every body of datasets[1]',
    'amplitude_shift': 'k folds of datasets[0]; each test body read from datasets[1] (same body ids)',
}
TWO_DATASETS = ('cross_body_model', 'amplitude_shift')
KEYS = {'name', 'description', 'datasets', 'split', 'ks', 'methods', 'feature_set', 'seed'}


@dataclass(frozen=True)
class SplitConfig:
    type: str
    n_folds: int = N_FOLDS


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    datasets: list[str]
    split: SplitConfig
    ks: list[int]
    methods: list[str]
    feature_set: str = DEFAULT_FEATURE_SET
    seed: int = 0
    description: str = ''
    source: str = field(default='', compare=False)

    def to_dict(self) -> dict:
        """Every key of the file, defaults filled in (source left out)."""
        out = asdict(self)
        out.pop('source')
        return out

    @property
    def config_hash(self) -> str:
        return json_hash(self.to_dict())

    @property
    def train_dataset(self) -> str | None:
        return self.datasets[0] if self.split.type in TWO_DATASETS else None

    @property
    def test_dataset(self) -> str | None:
        return self.datasets[1] if self.split.type in TWO_DATASETS else None


def from_dict(raw: dict, source: str = '') -> ExperimentConfig:
    """Checked config; every refusal names the key."""
    unknown = set(raw) - KEYS
    if unknown:
        raise ValueError(f'unknown keys {sorted(unknown)}; known: {sorted(KEYS)}')
    missing = {'name', 'datasets', 'split', 'ks', 'methods'} - set(raw)
    if missing:
        raise ValueError(f'missing keys {sorted(missing)}')
    split_raw = raw['split']
    if not isinstance(split_raw, dict) or set(split_raw) - {'type', 'n_folds'} or 'type' not in split_raw:
        raise ValueError(f'split must be {{"type": ..., "n_folds": ...}}, got {split_raw!r}')
    split = SplitConfig(str(split_raw['type']), int(split_raw.get('n_folds', N_FOLDS)))
    config = ExperimentConfig(
        name=str(raw['name']),
        datasets=[str(d) for d in raw['datasets']],
        split=split,
        ks=[int(k) for k in raw['ks']],
        methods=[str(m) for m in raw['methods']],
        feature_set=str(raw.get('feature_set', DEFAULT_FEATURE_SET)),
        seed=int(raw.get('seed', 0)),
        description=str(raw.get('description', '')),
        source=source,
    )
    check(config)
    return config


def check(c: ExperimentConfig) -> None:
    if not c.name or '/' in c.name:
        raise ValueError(f'name {c.name!r}: a folder name is needed')
    if c.split.type not in SPLITS:
        raise ValueError(f'split type {c.split.type!r}; known: {sorted(SPLITS)}')
    if c.split.n_folds < 2:
        raise ValueError(f'split n_folds {c.split.n_folds}: at least 2')
    if not c.datasets:
        raise ValueError('datasets: at least one')
    if c.split.type in TWO_DATASETS and len(c.datasets) != 2:
        raise ValueError(f'{c.split.type}: datasets must be [train, test], got {c.datasets}')
    if len(set(c.datasets)) != len(c.datasets):
        raise ValueError(f'datasets: each once, got {c.datasets}')
    if not c.ks or any(k < 0 for k in c.ks) or c.ks != sorted(set(c.ks)):
        raise ValueError(f'ks {c.ks}: non-negative, sorted, each once')
    unknown = [m for m in c.methods if m not in METHODS]
    if unknown or not c.methods or len(set(c.methods)) != len(c.methods):
        raise ValueError(f'methods {c.methods}: each once, from {list(METHODS)}')
    if c.split.type == 'leave_family_out':
        same = [m for m in c.methods if METHODS[m].same_family]
        if same:
            raise ValueError(f'{same} need train bodies of the test family: none under leave_family_out')
    feature_set(c.feature_set)


def load(path: str | Path) -> ExperimentConfig:
    """Read and check a config file; its name must be the file's stem."""
    path = Path(path)
    config = from_dict(json.loads(path.read_text()), source=str(path))
    if config.name != path.stem:
        raise ValueError(f'{path}: name {config.name!r} differs from the file name {path.stem!r}')
    return config
