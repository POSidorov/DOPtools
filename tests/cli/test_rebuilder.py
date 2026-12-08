"""Tests for the rebuilder: optimizer output -> rebuilt, trained models."""

import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import dump_svmlight_file
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from doptools.chem.chem_features import ChythonCircus
from doptools.cli import rebuilder as cli
from doptools.cli.rebuilder import Rebuilder, trial_parameters
from doptools.estimators.consensus import ConsensusModel
from doptools.optimizer.optimizer import launch_study
from tests.conftest import CHEM_SMILES_LIST

PROP = "p"
NO_THRESHOLD = -1e9  # tiny data: keep every trial whatever its score


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> Path:
    """
    Preparer-like descriptor folder (svm + pickled calculators), a train/test
    CSV, and two optimizer runs (SVR and RFR) on it.
    """
    root = tmp_path_factory.mktemp("rebuild")
    smiles = list(CHEM_SMILES_LIST) * 2
    y = np.arange(len(smiles), dtype=float)
    pd.DataFrame({"SMILES": smiles, PROP: y}).to_csv(root / "train.csv", index=False)
    pd.DataFrame({"SMILES": smiles[:4], PROP: y[:4]}).to_csv(
        root / "test.csv", index=False
    )

    desc = root / "desc"
    desc.mkdir()
    x_dict = {}
    for upper in (1, 2):
        name = "circus_0_" + str(upper)
        calc = ChythonCircus(0, upper, fmt="smiles")
        table = calc.fit_transform(smiles)
        dump_svmlight_file(table.astype(float), y, str(desc / f"{PROP}.{name}.svm"))
        with open(desc / f"{PROP}.{name}.pkl", "wb") as f:
            pickle.dump(calc, f)
        x_dict[name] = table.to_numpy(dtype=float)

    ydf = pd.DataFrame({PROP: y})
    for method in ("SVR", "RFR"):
        launch_study(x_dict, ydf, str(root / method), method, 4, 3, 1, 2, 60, (0, 1),
                     seed=0)
    return root


def _parameters(run: Path, trial: int) -> dict:
    with open(run / f"trial.{trial}" / "parameters.json") as f:
        return json.load(f)


def _best_trial(run: Path) -> int:
    return int(pd.read_table(run / "trials.all", sep=" ").sort_values("score").iloc[-1].trial)


@pytest.mark.parametrize("source", ["folder", "trials.all", "trials.best"])
def test_rebuild_uses_the_best_trial_parameters(workspace, source) -> None:
    run = workspace / "RFR"
    if source == "folder":
        reb = Rebuilder(folders=[str(run)], desc_folder=str(workspace / "desc"),
                        score_threshold=NO_THRESHOLD)
    else:
        reb = Rebuilder(file=str(run / source), desc_folder=str(workspace / "desc"),
                        score_threshold=NO_THRESHOLD)
    reb.rebuild()

    expected = _parameters(run, _best_trial(run))
    model = reb.model
    assert isinstance(model[-1], RandomForestRegressor)
    params = model[-1].get_params()
    for k, v in expected["method_parameters"].items():
        assert params[k] == v and type(params[k]) is type(v)
    assert model[0].short_name == ChythonCircus(
        0, int(expected["descriptors"][-1])
    ).short_name
    assert ("scaler" in model.named_steps) == (expected["scaling"] == "scaled")
    assert reb.prop == PROP


def test_ensemble_across_methods_train_and_apply(workspace) -> None:
    reb = Rebuilder(folders=[str(workspace / "SVR"), str(workspace / "RFR")],
                    desc_folder=str(workspace / "desc"), ensemble=8,
                    score_threshold=NO_THRESHOLD)
    reb.rebuild()  # all 4 + 4 trials, so both methods are in
    assert isinstance(reb.model, ConsensusModel)
    kinds = {type(p[-1]) for p in reb.model.pipelines}
    assert kinds == {SVR, RandomForestRegressor}

    reb.train(str(workspace / "train.csv"), PROP, smiles_column="SMILES")
    result = reb.apply(str(workspace / "test.csv"), smiles_column="SMILES")
    assert list(result.columns[-2:]) == ["Pred.Avg.", "Pred.StD."]
    assert len(result) == 4

    path = reb.save_model(str(workspace / "saved"))
    assert Path(path).name.startswith("consensus.trained.")
    with open(path, "rb") as f:
        restored = pickle.load(f)
    pd.testing.assert_frame_equal(
        restored.predict(pd.read_csv(workspace / "test.csv").SMILES), result
    )


def test_one_per_descriptor(workspace) -> None:
    reb = Rebuilder(folders=[str(workspace / "SVR")], desc_folder=str(workspace / "desc"),
                    ensemble=4, score_threshold=NO_THRESHOLD)
    reb.rebuild(one_per_descriptor=True)
    names = [p[0].short_name for p in reb.model.pipelines] if isinstance(
        reb.model, ConsensusModel) else [reb.model[0].short_name]
    assert len(names) == len(set(names))


def test_train_requires_smiles_column(workspace) -> None:
    reb = Rebuilder(folders=[str(workspace / "SVR")], desc_folder=str(workspace / "desc"),
                    score_threshold=NO_THRESHOLD)
    reb.rebuild()
    with pytest.raises(ValueError, match="smiles_column"):
        reb.train(str(workspace / "train.csv"), PROP)


def test_threshold_too_high_is_reported(workspace) -> None:
    reb = Rebuilder(folders=[str(workspace / "SVR")], desc_folder=str(workspace / "desc"),
                    score_threshold=1e9)
    with pytest.raises(ValueError, match="score threshold"):
        reb.rebuild()


def test_old_runs_parameters_from_table_row(workspace, tmp_path) -> None:
    """Without parameters.json, values are typed back from the table row."""
    row = pd.Series({
        "trial": 0, "score": 0.9, "fit_score": 0.95, "desc": "circus_0_1",
        "scaling": "original", "method": "RFR", "max_depth": 8,
        "max_features": "0.5", "max_samples": "1.0", "n_estimators": 150,
        "C": np.nan, "kernel": np.nan,  # columns of another method
    })
    p = trial_parameters(str(tmp_path / "missing"), row)
    assert p["method_parameters"] == {
        "max_depth": 8, "max_features": 0.5, "max_samples": 1.0, "n_estimators": 150,
    }
    assert type(p["method_parameters"]["max_features"]) is float
    RandomForestRegressor(**p["method_parameters"])  # valid parameters


def test_old_flat_parameters_json(tmp_path) -> None:
    trial = tmp_path / "trial.0"
    trial.mkdir()
    (trial / "parameters.json").write_text(json.dumps({
        "fit_score": 0.9, "desc": "circus_0_1", "scaling": "scaled", "method": "SVR",
        "C": 10.0, "kernel": "rbf", "coef0": 0.5, "ntrials": 100, "jobs": 4,
    }))
    p = trial_parameters(str(trial))
    assert p["descriptors"] == "circus_0_1"
    assert p["method_parameters"] == {"C": 10.0, "kernel": "rbf", "coef0": 0.5}


def test_cli_train_and_test(workspace, monkeypatch) -> None:
    out = workspace / "cli_out"
    shutil.rmtree(out, ignore_errors=True)
    monkeypatch.setattr(sys, "argv", [
        "rebuilder", "-d", str(workspace / "desc"), "-m", str(workspace / "SVR"),
        "-o", str(out), "-t", str(NO_THRESHOLD), "-e", "2",
        "--train_set", str(workspace / "train.csv"), "--train_prop", PROP,
        "--smiles_column", "SMILES", "--test_set", str(workspace / "test.csv"),
    ])
    cli.rebuilder()

    assert len(list(out.glob("consensus.trained.*.pkl"))) == 1
    preds = pd.read_csv(out / "test.predictions.csv")
    assert list(preds.columns[:2]) == ["SMILES", PROP]
    assert {"Pred.Avg.", "Pred.StD."} <= set(preds.columns)
    assert len(preds) == 4


def test_cli_file_input(workspace, monkeypatch) -> None:
    out = workspace / "cli_file"
    shutil.rmtree(out, ignore_errors=True)
    monkeypatch.setattr(sys, "argv", [
        "rebuilder", "-d", str(workspace / "desc"),
        "-f", str(workspace / "RFR" / "trials.best"), "-o", str(out),
        "-t", str(NO_THRESHOLD),
    ])
    cli.rebuilder()
    assert len(list(out.glob("*.RandomForestRegressor.untrained.*.pkl"))) == 1


def test_cli_test_set_requires_train_set(workspace, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [
        "rebuilder", "-d", str(workspace / "desc"), "-m", str(workspace / "SVR"),
        "-o", str(workspace / "x"), "--test_set", str(workspace / "test.csv"),
    ])
    with pytest.raises(SystemExit):
        cli.rebuilder()
