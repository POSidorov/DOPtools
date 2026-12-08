"""Tests for the validation strategies and their use in the optimizer."""

import json

import numpy as np
import pandas as pd
import pytest

from doptools.optimizer import optimizer
from doptools.optimizer.validation import (
    HoldoutValidation,
    KFoldValidation,
    ScaffoldValidation,
    StratifiedKFoldValidation,
    ValidationError,
    group_kfold,
    murcko_scaffolds,
    split_table,
)

N = 40
Y_REG = pd.DataFrame({"p": np.linspace(0, 1, N)})
Y_CLS = pd.DataFrame({"p": [0] * 30 + [1] * 10})

# 4 scaffolds (benzene, pyridine, cyclohexane, naphthalene) + acyclic
SMILES = (["c1ccccc1C", "c1ccccc1CC", "c1ccccc1O"] * 2 + ["c1ccncc1C", "c1ccncc1N"] * 2
          + ["C1CCCCC1C", "C1CCCCC1O"] * 2 + ["c1ccc2ccccc2c1", "c1ccc2ccccc2c1C"] * 2
          + ["CCO", "CCCN"] * 2)


def _tested_once(splits, n):
    for folds in splits:
        counts = np.zeros(n, dtype=int)
        for train, test in folds:
            assert not set(train) & set(test)
            counts[test] += 1
        assert (counts == 1).all()


def test_kfold_covers_every_sample_and_is_reproducible() -> None:
    splits = KFoldValidation(splits=4, repeats=3, seed=1).make_splits(Y_REG, "R")
    assert len(splits) == 3 and all(len(f) == 4 for f in splits)
    _tested_once(splits, N)
    again = KFoldValidation(splits=4, repeats=3, seed=1).make_splits(Y_REG, "R")
    assert all((a[1] == b[1]).all() for a, b in zip(splits[0], again[0]))
    assert not (splits[0][0][1] == splits[1][0][1]).all()  # repeats differ


def test_seed_is_drawn_once() -> None:
    v = KFoldValidation(splits=4)
    v.make_splits(Y_REG, "R")
    assert isinstance(v.seed, int)


def test_stratified_classification_keeps_proportions() -> None:
    splits = StratifiedKFoldValidation(splits=5, repeats=2, seed=0).make_splits(Y_CLS, "C")
    _tested_once(splits, N)
    y = Y_CLS.p.to_numpy()
    for _, test in splits[0]:
        assert y[test].sum() == 2  # 10 positives over 5 folds


def test_stratified_regression_uses_bins() -> None:
    splits = StratifiedKFoldValidation(splits=4, bins=4, seed=0).make_splits(Y_REG, "R")
    y = Y_REG.p.to_numpy()
    for _, test in splits[0]:  # every fold has samples from each quarter
        assert set(np.digitize(y[test], [0.25, 0.5, 0.75])) == {0, 1, 2, 3}


def test_stratified_too_few_in_class() -> None:
    y = pd.DataFrame({"p": [0] * 20 + [1] * 2})
    with pytest.raises(ValidationError, match="smallest class"):
        StratifiedKFoldValidation(splits=5).make_splits(y, "C")


@pytest.mark.parametrize("stratify", [False, True])
def test_holdout(stratify) -> None:
    v = HoldoutValidation(test_fraction=0.25, repeats=4, stratify=stratify, seed=0)
    splits = v.make_splits(Y_CLS, "C")
    assert len(splits) == 4 and all(len(f) == 1 for f in splits)
    for (train, test), in splits:
        assert len(test) == 10 and len(train) == 30
        if stratify:
            assert Y_CLS.p.to_numpy()[test].sum() in (2, 3)  # 25 % of 10 positives
    table = split_table(splits)
    assert set(np.unique(table.drop(columns="data_index"))) == {0, 1}


def test_murcko_scaffolds() -> None:
    sc = murcko_scaffolds(["c1ccccc1CC", "c1ccccc1O", "CCO"])
    assert sc[0] == sc[1] == "c1ccccc1" and sc[2] == ""
    with pytest.raises(ValidationError, match="reactions"):
        murcko_scaffolds(["CC>>CO"])
    with pytest.raises(ValidationError, match="could not be read"):
        murcko_scaffolds(["C1CC"])


def test_group_kfold_keeps_groups_together() -> None:
    groups = murcko_scaffolds(SMILES)
    folds = group_kfold(groups, 3, seed=0)
    _tested_once([folds], len(SMILES))
    fold_of = {}
    for k, (_, test) in enumerate(folds):
        for i in test:
            assert fold_of.setdefault(groups[i], k) == k
    with pytest.raises(ValidationError, match="scaffold"):
        group_kfold(groups, 6, seed=0)


def test_group_kfold_warns_about_a_dominant_scaffold() -> None:
    with pytest.warns(UserWarning, match="unbalanced"):
        group_kfold(["a"] * 30 + ["b", "c", "d", "e"] * 2, 4, seed=0)


def _structures_file(tmp_path, y):
    # a row without the property: dropped like the preparer does
    table = pd.DataFrame({"SMILES": SMILES + ["CCCC"], "p": list(y) + [np.nan]})
    path = tmp_path / "data.csv"
    table.to_csv(path, index=False)
    return path


def test_scaffold_split_aligns_with_descriptor_rows(tmp_path) -> None:
    y = pd.DataFrame({"p": np.arange(len(SMILES), dtype=float)})
    v = ScaffoldValidation(splits=3, repeats=2, seed=0,
                           structures_file=str(_structures_file(tmp_path, y.p)))
    splits = v.make_splits(y, "R")
    _tested_once(splits, len(SMILES))
    scaffolds = np.array(murcko_scaffolds(SMILES))
    for _, test in splits[0]:
        assert not set(scaffolds[test]) & set(np.delete(scaffolds, test))


def test_scaffold_split_rejects_other_file(tmp_path) -> None:
    y = pd.DataFrame({"p": np.arange(len(SMILES), dtype=float)})
    path = _structures_file(tmp_path, y.p[::-1])
    with pytest.raises(ValidationError, match="do not match"):
        ScaffoldValidation(structures_file=str(path)).make_splits(y, "R")
    with pytest.raises(ValidationError, match="not in"):
        ScaffoldValidation(structures_file=str(path), structure_column="smi").make_splits(y, "R")


def test_holdout_trial_predicts_only_test_samples() -> None:
    rng = np.random.default_rng(0)
    X = rng.random((N, 5))
    y = pd.DataFrame({"p": X[:, 0] * 3 + rng.normal(0, 0.1, N)})
    splits = HoldoutValidation(test_fraction=0.25, repeats=3, seed=0).make_splits(y, "R")
    res = optimizer.evaluate_trial({"d": X}, y, "RFR", "d", "scaled",
                                   {"n_estimators": 20}, splits, full_coverage=False)
    preds = res["predictions"]
    for r, ((_, test),) in enumerate(splits):
        col = preds["p.predicted.repeat" + str(r + 1)]
        assert col.notna().sum() == 10 and col.iloc[test].notna().all()
    stats = res["stats"].set_index("stat")
    assert res["score"] == pytest.approx(stats.loc["p.mean", "R2"])
    assert stats.loc["p.mean", "R2"] == pytest.approx(
        stats.loc[["p.predicted.repeat1", "p.predicted.repeat2", "p.predicted.repeat3"],
                  "R2"].mean())


def test_holdout_classification_trial() -> None:
    rng = np.random.default_rng(1)
    X = rng.random((N, 4))
    y = pd.DataFrame({"p": (X[:, 0] > 0.5).astype(int)})
    splits = HoldoutValidation(stratify=True, repeats=2, seed=0).make_splits(y, "C")
    res = optimizer.evaluate_trial({"d": X}, y, "RFC", "d", "original",
                                   {"n_estimators": 20}, splits, full_coverage=False)
    stats = res["stats"].set_index("stat")
    assert stats["ROC_AUC"].between(0, 1).all()
    assert res["score"] == pytest.approx(stats.loc["p.mean", "BAC"])


def test_study_with_scaffold_split(tmp_path) -> None:
    rng = np.random.default_rng(0)
    y = pd.DataFrame({"p": np.arange(len(SMILES), dtype=float)})
    x_dict = {"a": rng.random((len(SMILES), 4)), "b": rng.random((len(SMILES), 3))}
    v = ScaffoldValidation(splits=3, seed=0,
                           structures_file=str(_structures_file(tmp_path, y.p)))
    out = tmp_path / "run"
    optimizer.launch_study(x_dict, y, str(out), "RFR", 3, None, None, 1, 60, (0, 1),
                           validation=v)
    table = pd.read_csv(out / optimizer.SPLITS_FILE)
    assert list(table.columns) == ["data_index", "repeat1"]
    params = json.loads((out / "trial.0" / "parameters.json").read_text())
    assert params["validation"]["strategy"] == "scaffold"
    assert params["validation"]["seed"] == 0


def test_all_trials_share_the_splits(tmp_path) -> None:
    """Same splits for every trial: same params -> same score."""
    rng = np.random.default_rng(0)
    X = rng.random((N, 5))
    y = pd.DataFrame({"p": X[:, 0]})
    splits = KFoldValidation(splits=4, seed=3).make_splits(y, "R")
    a, b = (optimizer.evaluate_trial({"d": X}, y, "SVR", "d", "original",
                                     {"C": 1.0, "kernel": "rbf"}, splits)
            for _ in range(2))
    assert a["score"] == b["score"]


def test_stats_per_fold_regression() -> None:
    rng = np.random.default_rng(0)
    X = rng.random((N, 5))
    y = pd.DataFrame({"p": X[:, 0] * 3})
    splits = KFoldValidation(splits=4, repeats=2, seed=0).make_splits(y, "R")
    res = optimizer.evaluate_trial({"d": X}, y, "RFR", "d", "original",
                                   {"n_estimators": 20}, splits)
    folds = res["fold_stats"]
    assert list(folds.columns) == ["repeat", "fold", "n_train", "n_test", "R2", "RMSE", "MAE"]
    assert list(zip(folds.repeat, folds.fold)) == [(r, k) for r in (1, 2) for k in (1, 2, 3, 4)]
    assert (folds.n_train + folds.n_test == N).all() and (folds.n_test == 10).all()
    # a fold's MAE is the MAE of its test samples in the predictions table
    preds, obs = res["predictions"], res["predictions"]["p.observed"]
    _, test = splits[1][2]
    expected = np.abs(preds["p.predicted.repeat2"].iloc[test] - obs.iloc[test]).mean()
    assert folds.MAE.iloc[6] == pytest.approx(expected)


def test_stats_per_fold_single_class_fold_is_nan_not_an_error() -> None:
    rng = np.random.default_rng(0)
    X = rng.random((N, 3))
    y = pd.DataFrame({"p": [0] * 36 + [1] * 4})
    # fold 1 tests only class 0 samples
    test = np.arange(10)
    splits = [[(np.setdiff1d(np.arange(N), test), test),
               (np.setdiff1d(np.arange(N), np.arange(10, 40)), np.arange(10, 40))]]
    res = optimizer.evaluate_trial({"d": X}, y, "RFC", "d", "original",
                                   {"n_estimators": 10}, splits)
    folds = res["fold_stats"].set_index("fold")
    assert np.isnan(folds.loc[1, "ROC_AUC"]) and folds.loc[1, "ACC"] >= 0
    assert not np.isnan(folds.loc[2, "ROC_AUC"])


@pytest.mark.parametrize("method", ["RFR", "RFC"])
def test_y_randomization_row_after_fit(method) -> None:
    rng = np.random.default_rng(0)
    X = rng.random((60, 4))
    values = X[:, 0] * 3 if method == "RFR" else (X[:, 0] > 0.5).astype(int)
    y = pd.DataFrame({"p": values})
    v = KFoldValidation(splits=3, repeats=2, seed=0, y_randomization=True)
    splits = v.make_splits(y, method[-1])
    args = ({"d": X}, y, method, "d", "original",
            {"n_estimators": 30, "random_state": 0}, splits)

    plain = optimizer.evaluate_trial(*args)
    scrambled = optimizer.evaluate_trial(*args, y_permutation=v.y_permutation(60))
    stats = scrambled["stats"]
    assert list(stats["stat"].iloc[-2:]) == ["fit", "y_randomization"]
    assert "y_randomization" not in set(plain["stats"]["stat"])
    assert "y_randomization" not in set(scrambled["fold_stats"].columns)
    assert scrambled["score"] == plain["score"]  # not part of the trial score
    metric = "R2" if method == "RFR" else "BAC"
    real = stats.set_index("stat").loc["p.consensus", metric]
    assert stats.set_index("stat").loc["y_randomization", metric] < real - 0.3


def test_y_permutation_is_fixed_by_the_seed() -> None:
    v = KFoldValidation(seed=5, y_randomization=True)
    assert (v.y_permutation(20) == v.y_permutation(20)).all()
    assert sorted(v.y_permutation(20)) == list(range(20))
    assert KFoldValidation(seed=5).y_permutation(20) is None


def test_study_writes_y_randomization(tmp_path) -> None:
    rng = np.random.default_rng(0)
    y = pd.DataFrame({"p": rng.random(30)})
    x_dict = {"a": rng.random((30, 4))}
    v = HoldoutValidation(repeats=2, seed=1, y_randomization=True)
    out = tmp_path / "run"
    optimizer.launch_study(x_dict, y, str(out), "RFR", 2, None, None, 1, 60, (0, 1),
                           validation=v)
    stats = pd.read_table(out / "trial.0" / "stats", sep=" ")
    assert stats["stat"].iloc[-1] == "y_randomization"
