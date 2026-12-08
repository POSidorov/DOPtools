"""Tests for optimizer module."""

import json

import numpy as np
import optuna
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, issparse, save_npz
from sklearn.datasets import dump_svmlight_file

from doptools.optimizer import optimizer
from doptools.optimizer.validation import KFoldValidation


def test_collect_data_svmlight(tmp_path) -> None:
    """collect_data reads SVMlight descriptor files and target values."""
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([1.0, 2.0, 3.0])
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    filename = data_dir / "prop.desc.svm"
    dump_svmlight_file(X, y, str(filename), zero_based=False)

    desc_dict, targets = optimizer.collect_data(str(data_dir), "SVR", fmt="svm")

    assert list(desc_dict.keys()) == ["desc"]
    assert list(targets.columns) == ["prop"]
    assert targets.shape == (3, 1)


def test_calculate_scores_regression_exact() -> None:
    """calculate_scores returns perfect metrics for perfect predictions."""
    obs = pd.DataFrame({"prop": [1.0, 2.0, 3.0]})
    pred = pd.DataFrame(
        {
            "prop.observed": [1.0, 2.0, 3.0],
            "prop.predicted.repeat1": [1.0, 2.0, 3.0],
        }
    )

    scores = optimizer.calculate_scores("R", obs, pred)
    consensus = scores[scores["stat"] == "prop.consensus"].iloc[0]

    assert consensus["R2"] == pytest.approx(1.0)
    assert consensus["RMSE"] == pytest.approx(0.0)
    assert consensus["MAE"] == pytest.approx(0.0)


def _toy_regression(n: int = 40):
    rng = np.random.default_rng(0)
    X = rng.random((n, 5))
    y = pd.DataFrame({"prop": X @ np.arange(1, 6) + rng.normal(0, 0.1, n)})
    return {"descA": X, "descB": rng.random((n, 5))}, y


def _read_log(outdir) -> pd.DataFrame:
    return pd.read_json(outdir / optimizer.TRIALS_LOG, lines=True)


def test_parallel_study_sampler_sees_params_and_logs_everything(tmp_path) -> None:
    """Params reach the parent study (TPE learns) and each attempt is on disk."""
    x_dict, y = _toy_regression()
    runner = optimizer.ParallelStudy(
        x_dict, y, str(tmp_path), "RFR", 6, 3, 1, 2, 60, (0, 1), seed=0
    ).run()

    trials = runner.study.trials
    assert len(trials) == 6
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    assert all({"desc_type", "scaling", "max_depth"} <= set(t.params) for t in trials)

    log = _read_log(tmp_path)
    assert sorted(log.trial) == list(range(6))
    assert set(log.status) == {"ok"}

    trials_all = pd.read_table(tmp_path / "trials.all", sep=" ")
    assert len(trials_all) == 6
    # rebuilder relies on: trial, score, fit_score, desc, scaling, method, params
    assert list(trials_all.columns[:6]) == [
        "trial", "score", "fit_score", "desc", "scaling", "method",
    ]
    for n in range(6):
        trial_dir = tmp_path / ("trial." + str(n))
        assert (trial_dir / "stats").exists()
        assert (trial_dir / "stats_per_fold").exists()
        assert (trial_dir / "predictions").exists()
        assert (trial_dir / "parameters.json").exists()

    params = json.loads((tmp_path / "trial.0" / "parameters.json").read_text())
    row = trials_all.set_index("trial").loc[0]
    assert set(params) == {
        "descriptors", "scaling", "method", "method_parameters",
        "optimization", "validation", "results",
    }
    assert params["descriptors"] == row["desc"]
    assert params["scaling"] == row["scaling"]
    assert params["method"] == "RFR"
    assert set(params["method_parameters"]) == {
        "max_depth", "max_features", "max_samples", "n_estimators",
    }
    assert params["optimization"] == {
        "ntrials": 6, "jobs": 2, "timeout": 60, "earlystop": [0, 1],
    }
    assert params["validation"]["strategy"] == "kfold"
    assert (params["validation"]["splits"], params["validation"]["repeats"]) == (3, 1)
    assert params["results"]["status"] == "ok"
    assert params["results"]["score"] == pytest.approx(row["score"])
    assert params["results"]["fit_score"] == pytest.approx(row["fit_score"])
    log_row = log.set_index("trial").loc[0]
    assert params["results"]["duration_s"] == pytest.approx(log_row["duration_s"])


def test_parallel_study_timeout_kills_and_records(tmp_path) -> None:
    """Trials exceeding the timeout are killed, logged and marked PRUNED."""
    x_dict, y = _toy_regression()
    with pytest.warns(UserWarning, match="No trial completed"):
        runner = optimizer.ParallelStudy(
            x_dict, y, str(tmp_path), "SVR", 3, 3, 1, 2, 0.01, (0, 1)
        ).run()

    assert all(t.state == optuna.trial.TrialState.PRUNED for t in runner.study.trials)
    log = _read_log(tmp_path)
    assert len(log) == 3
    assert set(log.status) == {"timeout"}
    assert (tmp_path / "trial.0" / "error.log").exists()
    params = json.loads((tmp_path / "trial.0" / "parameters.json").read_text())
    results = params["results"]
    assert {k: results[k] for k in ("status", "score", "fit_score")} == {
        "status": "timeout", "score": None, "fit_score": None,
    }
    assert results["duration_s"] >= 0.01
    assert set(params["method_parameters"]) == {"C", "kernel", "coef0"}


def test_parallel_study_survives_failing_trials(tmp_path) -> None:
    """An exception inside a trial is recorded as FAIL and the run goes on."""
    x_dict, y = _toy_regression()
    x_dict = {"broken": np.full((len(y), 3), np.nan)}  # NaNs make every fit fail
    with pytest.warns(UserWarning):
        runner = optimizer.ParallelStudy(
            x_dict, y, str(tmp_path), "SVR", 2, 3, 1, 1, 60, (0, 1)
        ).run()
    assert all(t.state == optuna.trial.TrialState.FAIL for t in runner.study.trials)
    log = _read_log(tmp_path)
    assert set(log.status) == {"error"}
    assert "Traceback" in (tmp_path / "trial.0" / "error.log").read_text()


def test_launch_study_in_memory_mode(tmp_path) -> None:
    """write_output=False returns tables and writes nothing."""
    x_dict, y = _toy_regression()
    out = tmp_path / "out"
    results, detailed = optimizer.launch_study(
        x_dict, y, str(out), "RFR", 3, 3, 1, 1, 60, (0, 1), write_output=False
    )
    assert len(results) == 3
    assert set(detailed) == set(results.trial)
    assert {"score", "fold_stats", "predictions"} == set(detailed[0])
    assert not out.exists()


@pytest.mark.parametrize("n_classes", [2, 3])
def test_evaluate_trial_classification(n_classes) -> None:
    """Classification trials run end to end (consensus vote, ROC from proba)."""
    rng = np.random.default_rng(0)
    X = rng.random((60, 6))
    y = pd.DataFrame({"prop": np.digitize(X[:, 0], np.linspace(0, 1, n_classes + 1)[1:-1])})

    splits = KFoldValidation(splits=3, repeats=2, seed=0).make_splits(y, "C")
    result = optimizer.evaluate_trial(
        {"d": X}, y, "RFC", "d", "original",
        {"max_depth": 3, "n_estimators": 20}, splits,
    )

    stats = result["stats"].set_index("stat")
    assert 0.5 < result["score"] <= 1.0
    assert stats.loc["prop.consensus", "BAC"] == pytest.approx(result["score"])
    assert stats["ROC_AUC"].between(0, 1).all()


def test_calculate_scores_roc_auc_uses_probabilities() -> None:
    """ROC AUC is ranked on probabilities, not on hard labels."""
    obs = pd.DataFrame({"p": [0, 0, 1, 1]})
    # From labels the AUC would be 0.5; the probabilities rank 3 of the 4
    # (negative, positive) pairs correctly, so the AUC must be 0.75.
    pred = pd.DataFrame(
        {
            "p.observed": obs.p,
            "p.predicted.class.repeat1": [0, 1, 0, 1],
            "p.predicted_prob.class_0.repeat1": [0.9, 0.45, 0.55, 0.1],
            "p.predicted_prob.class_1.repeat1": [0.1, 0.55, 0.45, 0.9],
        }
    )
    scores = optimizer.calculate_scores("C", obs, pred).set_index("stat")

    assert scores.loc["p.predicted.class.repeat1", "ROC_AUC"] == pytest.approx(0.75)
    assert scores.loc["p.consensus", "BAC"] == pytest.approx(0.5)
    assert scores.loc["p.consensus", "ROC_AUC"] == pytest.approx(0.75)


def test_calculate_scores_classification_without_probabilities() -> None:
    """Tables with labels only still score (label-based ROC AUC fallback)."""
    obs = pd.DataFrame({"p": [0, 1, 2, 0, 1, 2]})
    pred = pd.DataFrame(
        {
            "p.observed": obs.p,
            "p.predicted.class.repeat1": [0, 1, 2, 0, 1, 1],
            "p.predicted.class.repeat2": [0, 1, 2, 0, 2, 2],
            "p.predicted.class.repeat3": [0, 1, 1, 0, 1, 2],
        }
    )
    scores = optimizer.calculate_scores("C", obs, pred).set_index("stat")
    # majority vote over repeats: [0, 1, 2, 0, 1, 2] -> perfect
    assert scores.loc["p.consensus", "ACC"] == pytest.approx(1.0)


def test_top_n_patience_callback_stops_study() -> None:
    """TopNPatienceCallback stops study after patience is reached."""
    study = optuna.create_study(direction="maximize")
    study.add_trial(optuna.trial.create_trial(params={}, distributions={}, value=0.5))

    callback = optimizer.TopNPatienceCallback(patience=1, leaders=1)
    callback(study, study.trials[-1])

    study._thread_local.in_optimize_loop = True
    callback(study, study.trials[-1])

    assert study._stop_flag is True


def _npz_dataset(folder, rows: int = 4) -> np.ndarray:
    """A sparse descriptor file and the structures file beside it."""
    folder.mkdir(parents=True, exist_ok=True)
    X = np.eye(rows)
    save_npz(str(folder / "prop.desc.npz"), csr_matrix(X))
    y = np.arange(1.0, rows + 1)
    pd.DataFrame(
        {"prop": y, "SMILES": ["CCO", "CCN", "CCCl", "CCBr"][:rows]}
    ).to_csv(folder / "prop.structures.csv", index=False)
    return y


def test_collect_data_npz_reads_the_property_from_the_structures_file(
    tmp_path,
) -> None:
    """npz files hold the features alone, so the property comes from beside."""
    y = _npz_dataset(tmp_path / "data")

    desc_dict, targets = optimizer.collect_data(
        str(tmp_path / "data"), "SVR", fmt="npz"
    )

    assert list(desc_dict) == ["desc"]
    assert issparse(desc_dict["desc"]) and desc_dict["desc"].shape == (4, 4)
    assert targets["prop"].tolist() == y.tolist()


def test_collect_data_npz_without_the_structures_file_is_an_error(tmp_path) -> None:
    """Without it there is no property, which must be said clearly."""
    (tmp_path / "data").mkdir()
    save_npz(str(tmp_path / "data" / "prop.desc.npz"), csr_matrix(np.eye(3)))

    with pytest.raises(FileNotFoundError, match="prop.structures.csv"):
        optimizer.collect_data(str(tmp_path / "data"), "SVR", fmt="npz")


def test_structures_file_is_found_in_the_parent_folder(tmp_path) -> None:
    """The preparer writes it next to the per-descriptor-type subfolders."""
    _npz_dataset(tmp_path / "data")
    subfolder = tmp_path / "data" / "morgan"
    subfolder.mkdir()
    (tmp_path / "data" / "prop.desc.npz").rename(subfolder / "prop.desc.npz")

    desc_dict, targets = optimizer.collect_data(str(subfolder), "SVR", fmt="npz")

    assert targets["prop"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert desc_dict["desc"].shape == (4, 4)


def test_collect_data_csv_ignores_the_structures_file(tmp_path) -> None:
    """It sits next to csv descriptor files and is not one of them."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"prop": [1.0, 2.0], "f1": [0.0, 1.0]}).to_csv(
        data_dir / "prop.desc.csv", index=False
    )
    pd.DataFrame({"prop": [1.0, 2.0], "SMILES": ["CCO", "CCN"]}).to_csv(
        data_dir / "prop.structures.csv", index=False
    )

    desc_dict, targets = optimizer.collect_data(str(data_dir), "SVR", fmt="csv")

    assert list(desc_dict) == ["desc"]
    assert list(targets.columns) == ["prop"]


def test_collect_structures_drops_the_property_column(tmp_path) -> None:
    _npz_dataset(tmp_path / "data")

    structures = optimizer.collect_structures(str(tmp_path / "data"), "prop")

    assert list(structures.columns) == ["SMILES"]
    assert structures["SMILES"].tolist() == ["CCO", "CCN", "CCCl", "CCBr"]


def test_collect_structures_without_a_file_returns_none(tmp_path) -> None:
    assert optimizer.collect_structures(str(tmp_path), "prop") is None


def test_evaluate_trial_reports_the_structures(tmp_path) -> None:
    """The structures columns are copied into the predictions table."""
    x_dict, y = _toy_regression(12)
    structures = pd.DataFrame({"SMILES": ["C" * (i + 1) for i in range(12)]})
    validation = KFoldValidation(splits=3, repeats=1, seed=0)
    validation.check()

    result = optimizer.evaluate_trial(
        x_dict, y, "SVR", "descA", "scaled", {"C": 1.0},
        validation.make_splits(y, "R"), structures=structures,
    )

    predictions = result["predictions"]
    assert list(predictions.columns)[:3] == ["data_index", "SMILES", "prop.observed"]
    assert predictions["SMILES"].tolist() == structures["SMILES"].tolist()


def test_evaluate_trial_rejects_misaligned_structures(tmp_path) -> None:
    x_dict, y = _toy_regression(12)
    validation = KFoldValidation(splits=3, repeats=1, seed=0)
    validation.check()

    with pytest.raises(ValueError, match="structures for"):
        optimizer.evaluate_trial(
            x_dict, y, "SVR", "descA", "scaled", {"C": 1.0},
            validation.make_splits(y, "R"),
            structures=pd.DataFrame({"SMILES": ["CCO"]}),
        )


def test_collect_data_csv_ignores_the_feature_names_file(tmp_path) -> None:
    """The names file also sits next to csv files and is not a descriptor."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"prop": [1.0, 2.0], "f1": [0.0, 1.0]}).to_csv(
        data_dir / "prop.desc.csv", index=False
    )
    pd.DataFrame({"prop": [1.0, 2.0], "SMILES": ["CCO", "CCN"]}).to_csv(
        data_dir / "prop.structures.csv", index=False
    )
    pd.DataFrame({"column": [0], "feature": ["C"]}).to_csv(
        data_dir / "prop.desc.features.csv", index=False
    )

    desc_dict, targets = optimizer.collect_data(str(data_dir), "SVR", fmt="csv")

    assert list(desc_dict) == ["desc"]
    assert list(targets.columns) == ["prop"]
