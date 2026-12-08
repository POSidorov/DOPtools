# -*- coding: utf-8 -*-
#
#  Copyright 2022-2025 Pavel Sidorov <pavel.o.sidorov@gmail.com> This
#  file is part of DOPTools repository.
#
#  DOPtools is free software; you can redistribute it and/or modify
#  it under the terms of the GNU Lesser General Public License as published by
#  the Free Software Foundation; either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  GNU Lesser General Public License for more details.
#
#  You should have received a copy of the GNU Lesser General Public License
#  along with this program; if not, see <https://www.gnu.org/licenses/>.
"""
Validation strategies of the optimizer.

A strategy turns the property table into **splits**: one list of
``(train_indices, test_indices)`` folds per repeat. The splits are made once
per optimization run (from ``seed``), so every trial is evaluated on exactly
the same data partitions and trial scores are comparable.

* ``kfold``       – repeated K-fold;
* ``stratified``  – repeated stratified K-fold (classes, or quantile bins of
  the property for regression);
* ``holdout``     – repeated random train/test split (``test_fraction``);
* ``scaffold``    – repeated K-fold over Bemis–Murcko scaffold groups: all
  molecules sharing a scaffold are in the same fold. Needs the structures, read
  from the preparer's input file.

K-fold-type strategies predict every sample once per repeat
(``full_coverage``); the trial score is then the score of the consensus
(mean / majority vote) of repeats. Holdout predicts a different subset in each
repeat, so its score is the mean of the per-repeat test scores.

Every strategy takes ``y_randomization`` (y-scrambling): after the validation,
the property values are shuffled once and the folds of the first repeat are
run again on them. Its statistics (the ``y_randomization`` row of ``stats``)
should be far below the real ones; otherwise the model fits chance
correlations. They do not affect the trial score.
"""

import random
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

Fold = Tuple[np.ndarray, np.ndarray]
Splits = List[List[Fold]]  # repeats -> folds -> (train, test)


class ValidationError(ValueError):
    """Invalid validation settings or data."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _strata(y: np.ndarray, task: str, bins: int) -> np.ndarray:
    """Class labels, or quantile-bin numbers of a continuous property."""
    if task == "C":
        return y
    return pd.qcut(y, q=bins, labels=False, duplicates="drop")


@dataclass
class _Repeated:
    strategy: str = ""
    repeats: int = 1
    seed: Optional[int] = None  # null: drawn at the start of the run
    y_randomization: bool = False

    full_coverage = True  # every sample is predicted once per repeat

    def resolve_seed(self) -> int:
        if self.seed is None:
            self.seed = random.randrange(2**31)
        return self.seed

    def _check_repeats(self) -> None:
        _check(_is_int(self.repeats) and self.repeats >= 1,
               "validation.repeats must be an integer >= 1")
        _check(self.seed is None or _is_int(self.seed),
               "validation.seed must be an integer or null")
        _check(isinstance(self.y_randomization, bool),
               "validation.y_randomization must be true or false")

    def y_permutation(self, n: int) -> Optional[np.ndarray]:
        """
        With ``y_randomization``, the permutation of the ``n`` property values
        (from the run's seed, so the same for every trial); None otherwise.
        """
        if not self.y_randomization:
            return None
        return np.random.default_rng(self.resolve_seed()).permutation(n)

    def make_splits(self, y: pd.DataFrame, task: str) -> Splits:
        seed = self.resolve_seed()
        values = np.asarray(y.iloc[:, 0])
        return [self._repeat(values, task, seed + r) for r in range(self.repeats)]

    def _repeat(self, y: np.ndarray, task: str, seed: int) -> List[Fold]:
        raise NotImplementedError


@dataclass
class KFoldValidation(_Repeated):
    """Repeated K-fold cross-validation (shuffled)."""

    strategy: str = "kfold"
    splits: int = 5

    def check(self) -> None:
        _check(_is_int(self.splits) and self.splits >= 2,
               "validation.splits must be an integer >= 2")
        self._check_repeats()

    def _repeat(self, y: np.ndarray, task: str, seed: int) -> List[Fold]:
        _check(self.splits <= len(y), "validation.splits ({}) is larger than the "
               "number of samples ({})".format(self.splits, len(y)))
        return list(KFold(self.splits, shuffle=True, random_state=seed).split(y))


@dataclass
class StratifiedKFoldValidation(_Repeated):
    """
    Repeated stratified K-fold. Classification is stratified by class; for
    regression the property is cut into ``bins`` quantile bins.
    """

    strategy: str = "stratified"
    splits: int = 5
    bins: int = 5

    def check(self) -> None:
        _check(_is_int(self.splits) and self.splits >= 2,
               "validation.splits must be an integer >= 2")
        _check(_is_int(self.bins) and self.bins >= 2,
               "validation.bins must be an integer >= 2")
        self._check_repeats()

    def _repeat(self, y: np.ndarray, task: str, seed: int) -> List[Fold]:
        strata = _strata(y, task, self.bins)
        smallest = pd.Series(strata).value_counts().min()
        _check(smallest >= self.splits,
               "Stratified K-fold: the smallest {} has {} sample(s), fewer than "
               "validation.splits ({})".format(
                   "class" if task == "C" else "bin", smallest, self.splits))
        cv = StratifiedKFold(self.splits, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y)), strata))


@dataclass
class HoldoutValidation(_Repeated):
    """
    Repeated random holdout: in each repeat ``test_fraction`` of the samples is
    the test set. ``stratify`` keeps the class (or property-bin) proportions.
    """

    strategy: str = "holdout"
    test_fraction: float = 0.2
    repeats: int = 5
    stratify: bool = False
    bins: int = 5

    full_coverage = False

    def check(self) -> None:
        _check(isinstance(self.test_fraction, float) and 0 < self.test_fraction < 1,
               "validation.test_fraction must be a number between 0 and 1")
        _check(isinstance(self.stratify, bool), "validation.stratify must be true or false")
        _check(_is_int(self.bins) and self.bins >= 2,
               "validation.bins must be an integer >= 2")
        self._check_repeats()

    def _repeat(self, y: np.ndarray, task: str, seed: int) -> List[Fold]:
        n_test = int(round(self.test_fraction * len(y)))
        _check(1 <= n_test < len(y), "validation.test_fraction {} leaves an empty "
               "train or test set for {} samples".format(self.test_fraction, len(y)))
        if self.stratify:
            cv: Any = StratifiedShuffleSplit(1, test_size=n_test, random_state=seed)
            return list(cv.split(np.zeros(len(y)), _strata(y, task, self.bins)))
        cv = ShuffleSplit(1, test_size=n_test, random_state=seed)
        return list(cv.split(y))


def murcko_scaffolds(structures: Sequence[str]) -> List[str]:
    """Bemis–Murcko scaffold SMILES ("" for acyclic molecules)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    scaffolds = []
    for i, s in enumerate(structures):
        _check(isinstance(s, str) and ">" not in s,
               "Scaffold split: row {} is not a molecule SMILES ({!r}); reactions "
               "are not supported".format(i, s))
        mol = Chem.MolFromSmiles(s)
        _check(mol is not None,
               "Scaffold split: row {} SMILES could not be read: {}".format(i, s))
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
    return scaffolds


def group_kfold(groups: Sequence[Any], splits: int, seed: int) -> List[Fold]:
    """
    K-fold keeping each group in one fold: groups are taken in random order
    and each is put in the fold with the fewest samples so far.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    _check(len(unique) >= splits, "Scaffold split: {} scaffold(s), fewer than "
           "validation.splits ({})".format(len(unique), splits))
    values, counts = np.unique(groups, return_counts=True)
    if counts.max() > 1.5 * len(groups) / splits:
        warnings.warn(
            "Scaffold split: the largest scaffold group ({}: {} of {} samples) is "
            "bigger than a fold, so the folds are unbalanced".format(
                str(values[counts.argmax()]), counts.max(), len(groups)),
            stacklevel=2,
        )
    rng = np.random.default_rng(seed)
    sizes = np.zeros(splits, dtype=int)
    fold_of: Dict[Any, int] = {}
    for g in rng.permutation(unique):
        k = int(np.argmin(sizes))
        fold_of[g] = k
        sizes[k] += int((groups == g).sum())
    folds = np.array([fold_of[g] for g in groups])
    idx = np.arange(len(groups))
    return [(idx[folds != k], idx[folds == k]) for k in range(splits)]


@dataclass
class ScaffoldValidation(_Repeated):
    """
    Repeated K-fold over Bemis–Murcko scaffolds. The structures are read from
    ``structures_file`` (the preparer's input file); rows without the property
    (``property_column``, default: the property name) are dropped as the
    preparer does, and the remaining values must match the descriptor files'.
    """

    strategy: str = "scaffold"
    splits: int = 5
    structures_file: Optional[str] = None
    structure_column: str = "SMILES"
    property_column: Optional[str] = None

    def check(self) -> None:
        _check(_is_int(self.splits) and self.splits >= 2,
               "validation.splits must be an integer >= 2")
        _check(bool(self.structures_file),
               "validation.structures_file is required for the scaffold split")
        self._check_repeats()

    def load_structures(self, y: pd.DataFrame) -> List[str]:
        """The structures aligned with the rows of ``y``."""
        path = str(self.structures_file)
        table = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
        prop = self.property_column or y.columns[0]
        for col in (self.structure_column, prop):
            _check(col in table.columns, "Column '{}' is not in {}; set "
                   "validation.{} ".format(col, path, "structure_column"
                                           if col == self.structure_column
                                           else "property_column"))
        table = table[pd.notnull(table[prop])]
        observed = np.asarray(y.iloc[:, 0], dtype=float)
        _check(len(table) == len(observed),
               "{} has {} rows with '{}', the descriptor files {}; is it the "
               "preparer's input file?".format(path, len(table), prop, len(observed)))
        _check(np.allclose(table[prop].to_numpy(dtype=float), observed, rtol=1e-5),
               "The '{}' values in {} do not match the descriptor files (different "
               "file or row order?)".format(prop, path))
        return list(table[self.structure_column])

    def make_splits(self, y: pd.DataFrame, task: str) -> Splits:
        seed = self.resolve_seed()
        scaffolds = murcko_scaffolds(self.load_structures(y))
        return [group_kfold(scaffolds, self.splits, seed + r) for r in range(self.repeats)]


VALIDATION_STRATEGIES: Dict[str, Type[Any]] = {
    "kfold": KFoldValidation,
    "stratified": StratifiedKFoldValidation,
    "holdout": HoldoutValidation,
    "scaffold": ScaffoldValidation,
}


def split_table(splits: Splits) -> pd.DataFrame:
    """
    Per sample and repeat, the fold in which it is a test sample (1-based);
    0 means it is never in the test set of that repeat (holdout training set).
    """
    train, test = splits[0][0]
    n = len(train) + len(test)
    table = {"data_index": np.arange(1, n + 1)}
    for r, folds in enumerate(splits):
        col = np.zeros(n, dtype=int)
        for k, (_, test) in enumerate(folds):
            col[test] = k + 1
        table["repeat" + str(r + 1)] = col
    return pd.DataFrame(table)


__all__ = [
    "HoldoutValidation",
    "KFoldValidation",
    "ScaffoldValidation",
    "StratifiedKFoldValidation",
    "VALIDATION_STRATEGIES",
    "ValidationError",
    "group_kfold",
    "murcko_scaffolds",
    "split_table",
]
