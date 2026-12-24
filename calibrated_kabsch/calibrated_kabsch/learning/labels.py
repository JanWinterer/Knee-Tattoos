"""The label of a synthetic result: which bodies and datasets it comes from, and what was assumed."""

from __future__ import annotations

import json

from calibrated_kabsch.data import dataset
from calibrated_kabsch.paths import DATASET_CONFIGS

BODIES = {'skel': 'SKEL bodies', 'standin': 'stand-in bodies (CI and no-licence fallback)'}
SLICE_LABEL = (
    'oracle reference-hold calibration and simulator holds (true bone poses): TRACKING-ONLY; '
    'learning slice M8b (feature: first-pass flexion only)'
)


def dataset_consistency(params: dict) -> float:
    """The population consistency of a dataset from its family params: the families that record it share one value;
    none records it at 0."""
    values = {float(p['population_consistency']) for p in params.values() if 'population_consistency' in p}
    if len(values) > 1:
        raise ValueError(f'the families record different population consistencies: {sorted(values)}')
    return values.pop() if values else 0.0


def explicit_consistency(name: str) -> float | None:
    """The population_consistency key of configs/datasets/<name>.json; None without the file or the key."""
    path = DATASET_CONFIGS / f'{name}.json'
    if not path.exists():
        return None
    value = json.loads(path.read_text()).get('population_consistency')
    return None if value is None else float(value)


def manifest_consistency(manifest: dataset.Manifest) -> float:
    """The dataset's population consistency; refused when its config file says another value."""
    consistency = dataset_consistency(manifest.config['params'])
    explicit = explicit_consistency(manifest.name)
    if explicit is not None and explicit != consistency:
        raise ValueError(f'{manifest.name}: its config says consistency {explicit}, the dataset records {consistency}')
    return consistency


def dataset_record(manifest: dataset.Manifest) -> dict:
    """name, generator and consistency of a dataset: what run_label needs."""
    return {
        'name': manifest.name,
        'generator': manifest.config['generator'],
        'consistency': manifest_consistency(manifest),
    }


def consistency_text(datasets: list[dict]) -> str:
    """'population consistency 0 (skel_pop32), 0.5 (skel_pop32_c05)', in the order of these dataset records."""
    return 'population consistency ' + ', '.join(f'{float(d["consistency"]):g} ({d["name"]})' for d in datasets)


def run_label(datasets: list[dict]) -> str:
    """The label of a run on these dataset records, SKEL bodies first."""
    order = [g for g in BODIES if any(d['generator'] == g for d in datasets)]
    order += sorted({d['generator'] for d in datasets} - set(order))
    parts = [
        f'{BODIES.get(g, f"{g} bodies")} ({", ".join(d["name"] for d in datasets if d["generator"] == g)})'
        for g in order
    ]
    return (
        f'synthetic: {" and ".join(parts)}; ASSUMED artefact amplitudes and ASSUMED {consistency_text(datasets)}, '
        f'not measured; {SLICE_LABEL}'
    )


def dataset_label(manifest: dataset.Manifest) -> str:
    """run_label of this one dataset, then the dataset's own label."""
    return f'{run_label([dataset_record(manifest)])}; {manifest.config["label"]}'
