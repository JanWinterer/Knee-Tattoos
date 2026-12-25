"""The splits of an experiment (config.SPLITS) as train / test assignments of body ids. Pure functions of the
manifest rows (one row per shard, columns body_id and family = the mix), so the dry run can list them without
reading any trial."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from calibrated_kabsch.learning.folds import fold_split, skin_family


@dataclass(frozen=True)
class Assignment:
    """One fold: its name, the train dataset and bodies, the test dataset and bodies."""

    name: str
    train_dataset: str
    train_bodies: list[str]
    test_dataset: str
    test_bodies: list[str]


def families(rows: pd.DataFrame) -> dict[str, str]:
    """body_id -> skin family (the first family of its mix)."""
    bodies = rows.drop_duplicates('body_id').set_index('body_id')['family']
    return {b: skin_family(m) for b, m in bodies.items()}


def body_kfold(name: str, rows: pd.DataFrame, n_folds: int, seed: int) -> list[Assignment]:
    """The k folds of learning.folds.fold_split; each body is tested once."""
    fold_of = fold_split(rows, n_folds, seed)
    bodies = sorted(fold_of)
    out = []
    for fold in sorted(set(fold_of.values())):
        test = [b for b in bodies if fold_of[b] == fold]
        out.append(Assignment(f'fold {fold}', name, [b for b in bodies if fold_of[b] != fold], name, test))
    return out


def leave_family_out(name: str, rows: pd.DataFrame) -> list[Assignment]:
    """Each skin family in turn is the test family."""
    family_of = families(rows)
    bodies = sorted(family_of)
    out = []
    for family in sorted(set(family_of.values())):
        test = [b for b in bodies if family_of[b] == family]
        train = [b for b in bodies if family_of[b] != family]
        out.append(Assignment(f'family {family} left out', name, train, name, test))
    return out


def cross_body_model(train: str, train_rows: pd.DataFrame, test: str, test_rows: pd.DataFrame) -> list[Assignment]:
    """One fold: every body of the train dataset, every body of the test dataset."""
    return [Assignment(f'{train} to {test}', train, sorted(families(train_rows)), test, sorted(families(test_rows)))]


def amplitude_shift(
    train: str, train_rows: pd.DataFrame, test: str, test_rows: pd.DataFrame, n_folds: int, seed: int
) -> list[Assignment]:
    """body_kfold of the train dataset; each test body is read from the test dataset, which must hold the same
    bodies with the same mixes (only the amplitudes differ)."""
    mine, theirs = families(train_rows), families(test_rows)
    mix = train_rows.drop_duplicates('body_id').set_index('body_id')['family'].to_dict()
    other = test_rows.drop_duplicates('body_id').set_index('body_id')['family'].to_dict()
    if set(mine) != set(theirs):
        raise ValueError(f'amplitude_shift: {train} and {test} hold different bodies')
    changed = sorted(b for b in mix if skin_family(mix[b]) != skin_family(other[b]))
    if changed:
        raise ValueError(f'amplitude_shift: bodies {changed[:5]} have another skin family in {test}')
    return [
        Assignment(a.name, train, a.train_bodies, test, a.test_bodies)
        for a in body_kfold(train, train_rows, n_folds, seed)
    ]


def placement_shift(names: list[str], rows: dict[str, pd.DataFrame], n_folds: int, seed: int) -> list[Assignment]:
    """amplitude_shift from the first dataset to each of the others: the same bodies with their tattoos elsewhere."""
    train = names[0]
    return [a for test in names[1:] for a in amplitude_shift(train, rows[train], test, rows[test], n_folds, seed)]
