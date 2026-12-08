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
Hyperparameter / descriptor-space optimization.

Architecture
------------
The optuna study (and its TPE sampler) lives only in the parent process and is
driven with the ask/tell interface:

1. the parent asks the study for a trial and samples *all* parameters there
   (descriptor space, scaling, ML hyperparameters), so the sampler always sees
   them;
2. the concrete parameter values are sent to one of ``jobs`` long-lived worker
   processes, which hold the descriptor data, run the cross-validation and write
   the per-trial files;
3. the parent waits for results and tells the study the score. A worker that
   exceeds the timeout is killed and replaced, and its trial is marked PRUNED
   (TPE treats pruned trials as bad observations, so it learns to avoid
   configurations that are too slow). Errors and crashed workers are marked
   FAIL.

Every attempt, whatever its outcome, is appended to ``trials.jsonl`` as soon as
it finishes, and ``trials.all`` / ``trials.best`` are rewritten after every
completed trial, so an interrupted run leaves its results on disk.
"""

import copy
import glob
import json
import math
import multiprocessing as mp
import os
import time
import traceback
import warnings
from dataclasses import dataclass
from multiprocessing.connection import wait
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import optuna
import pandas as pd
from optuna.study import StudyDirection
from optuna.trial import TrialState
from pandas import DataFrame
from scipy.sparse import issparse, load_npz
from scipy.stats import mode
from sklearn.datasets import load_svmlight_file
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, LabelEncoder, MinMaxScaler
from threadpoolctl import threadpool_limits

from doptools.optimizer.config import get_raw_model, suggest_params
from doptools.optimizer.preparer import FEATURES_SUFFIX, STRUCTURES_SUFFIX
from doptools.optimizer.utils import r2, rmse
from doptools.optimizer.validation import KFoldValidation, Splits, split_table

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=DeprecationWarning)

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRIALS_LOG = "trials.jsonl"
SPLITS_FILE = "validation_splits.csv"


class TopNPatienceCallback:
    """
    Early stopping: signals a stop once the set of the ``leaders`` best trials
    has not changed for ``patience`` consecutive completed trials.

    Works both as an ``optuna.Study.optimize`` callback (calls ``study.stop()``)
    and in the ask/tell loop of :func:`launch_study`, which checks ``triggered``.
    """

    def __init__(self, patience: int, leaders: int = 1) -> None:
        self.patience: int = patience
        self.leaders: int = leaders
        self.triggered: bool = False
        self._leaders_unchanged_steps: int = 0
        self._previous_leaders: Tuple[int, ...] = ()

    def __call__(
        self, study: optuna.study.Study, trial: optuna.trial.FrozenTrial
    ) -> None:
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if len(completed) < self.leaders:
            return

        maximize = study.direction == StudyDirection.MAXIMIZE
        ranked = sorted(completed, key=lambda t: t.value, reverse=maximize)
        new_leaders = tuple(t.number for t in ranked[: self.leaders])

        if new_leaders == self._previous_leaders:
            self._leaders_unchanged_steps += 1
        else:
            self._leaders_unchanged_steps = 0
            self._previous_leaders = new_leaders

        if self._leaders_unchanged_steps >= self.patience:
            self.triggered = True
            try:
                study.stop()
            except RuntimeError:
                # study.stop() is only allowed inside study.optimize(); the
                # ask/tell loop reads self.triggered instead.
                pass


def structures_file(datadir: str, propname: str) -> Optional[str]:
    """
    Path of the preparer's ``<propname>.structures.csv``, looked up in
    ``datadir`` and in its parent folder (where it is written when the
    descriptors go into one subfolder per type). None if there is none.
    """
    name = ".".join([propname, STRUCTURES_SUFFIX])
    folder = os.path.abspath(datadir)
    for candidate in (os.path.join(folder, name),
                      os.path.join(os.path.dirname(folder), name)):
        if os.path.isfile(candidate):
            return candidate
    return None


def collect_structures(datadir: str, propname: str) -> Optional[DataFrame]:
    """
    The structure column(s) of the property's structures file (everything
    but the property itself), or None if the preparer wrote no such file.
    Passed to :func:`launch_study` to report the structures next to the
    predictions.
    """
    path = structures_file(datadir, propname)
    if path is None:
        return None
    table = pd.read_csv(path)
    return table.drop(columns=[propname], errors="ignore")


def collect_data(
    datadir: str, task: str, fmt: str = "svm"
) -> Tuple[Dict[str, Any], DataFrame]:
    """
    Reads the descriptor files of ``datadir`` written by the preparer, as
    ``({descriptor name: feature table}, properties)``.

    ``svm`` and ``csv`` files contain the property; ``npz`` files are sparse
    matrices of the features alone and the property is read from the
    companion ``<property>.structures.csv`` (see :func:`structures_file`).
    """
    desc_dict: Dict[str, Any] = {}
    y: Dict[str, Any] = {}
    for f in sorted(glob.glob(os.path.join(datadir, "*." + fmt))):
        filename = f.split(os.sep)[-1]
        if filename.endswith("." + STRUCTURES_SUFFIX) or filename.endswith(
            "." + FEATURES_SUFFIX
        ):
            continue  # neither companion file is a descriptor table
        propname = filename.split(".")[0]
        name = filename[len(propname) + 1 : -4]
        if fmt == "svm":
            desc_dict[name], y[propname] = load_svmlight_file(f)
        elif fmt == "csv":
            data = pd.read_table(f, sep=",")
            y[propname] = data[propname]
            col_idx = list(data.columns).index(propname)
            desc_dict[name] = data.iloc[:, col_idx + 1 :]
        elif fmt == "npz":
            desc_dict[name] = load_npz(f)
            path = structures_file(datadir, propname)
            if path is None:
                raise FileNotFoundError(
                    "{} holds the features alone; the property is expected in "
                    "{}, which was not found in {} or its parent folder. It is "
                    "written by the preparer next to the descriptor "
                    "folders.".format(
                        f, ".".join([propname, STRUCTURES_SUFFIX]), datadir
                    )
                )
            values = pd.read_csv(path)[propname]
            if len(values) != desc_dict[name].shape[0]:
                raise ValueError(
                    "{} has {} rows but {} has {} property values".format(
                        f, desc_dict[name].shape[0], path, len(values)
                    )
                )
            y[propname] = values
        else:
            raise ValueError("Unknown descriptor file format: " + fmt)
    if task.endswith("C"):
        return desc_dict, pd.DataFrame(y, dtype=int)
    else:
        return desc_dict, pd.DataFrame(y)


def _class_probabilities(
    pred: DataFrame, prop: str, repeat: Optional[str] = None
) -> Optional[np.ndarray]:
    """
    Collects the ``<prop>.predicted_prob.class_<J>.repeat<R>`` columns into an
    (n_samples, n_classes) array, columns ordered by class index J (the
    LabelEncoder order, i.e. sorted labels). With ``repeat=None`` the
    probabilities are averaged over all repeats. Returns None if the table has
    no probability columns.
    """
    prefix = prop + ".predicted_prob.class_"
    by_class: Dict[int, List[pd.Series]] = {}
    for col in pred.columns:
        if not col.startswith(prefix):
            continue
        cls, rep = col[len(prefix) :].split(".repeat")
        if repeat is None or rep == repeat:
            by_class.setdefault(int(cls), []).append(pred[col])
    if not by_class:
        return None
    with warnings.catch_warnings():
        # holdout: samples never in a test set have no probabilities (NaN rows)
        warnings.simplefilter("ignore", RuntimeWarning)
        proba = np.column_stack(
            [np.nanmean(np.array(by_class[k], dtype=float), axis=0)
             for k in sorted(by_class)]
        )
    # Renormalize: roc_auc_score (multiclass) requires rows summing to 1, which
    # rounded values re-read from a predictions file may not do exactly.
    return proba / proba.sum(axis=1, keepdims=True)


def _roc_auc(
    x: Any, y_pred: Any, proba: Optional[np.ndarray], n_classes: int
) -> float:
    """ROC AUC from class probabilities; falls back to class labels if absent."""
    if proba is not None:
        if n_classes == 2:
            return roc_auc_score(x, proba[:, 1])
        return roc_auc_score(x, proba, multi_class="ovr")
    if n_classes == 2:
        return roc_auc_score(x, y_pred)
    return roc_auc_score(
        LabelBinarizer().fit_transform(x),
        LabelBinarizer().fit_transform(y_pred),
        multi_class="ovr",
    )


def _metrics(
    task: str, x: np.ndarray, y: np.ndarray, proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    if task == "R":
        return {"R2": r2(x, y), "RMSE": rmse(x, y), "MAE": mae(x, y)}
    if task != "C":
        raise ValueError("Unknown task type")
    n_classes = len(set(x))
    if n_classes < 2:
        raise ValueError("Only one class among the predicted samples")
    y = np.asarray(y).astype(np.asarray(x).dtype)
    return {
        "ROC_AUC": _roc_auc(x, y, proba, n_classes),
        "ACC": accuracy_score(x, y),
        "BAC": balanced_accuracy_score(x, y),
        "F1": f1_score(x, y, average="binary" if n_classes == 2 else "macro"),
        "MCC": matthews_corrcoef(x, y),
    }


def _fold_metrics(
    task: str, x: np.ndarray, y: np.ndarray, proba: Optional[np.ndarray],
    n_classes: int,
) -> Dict[str, float]:
    """
    Statistics of one fold. A metric that is undefined for the fold (e.g. ROC
    AUC when its test set holds a single class) is NaN instead of an error.
    """
    if task == "R":
        funcs: Dict[str, Any] = {"R2": r2, "RMSE": rmse, "MAE": mae}
    else:
        average = "binary" if n_classes == 2 else "macro"
        funcs = {
            "ROC_AUC": lambda a, b: _roc_auc(a, b, proba, n_classes),
            "ACC": accuracy_score,
            "BAC": balanced_accuracy_score,
            "F1": lambda a, b: f1_score(a, b, average=average),
            "MCC": matthews_corrcoef,
        }
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, func in funcs.items():
            try:
                out[name] = float(func(x, y))
            except ValueError:
                out[name] = np.nan
    return out


def _majority_vote(preds: np.ndarray) -> np.ndarray:
    """Row-wise most frequent label ignoring NaN; ties go to the smallest."""
    labels = np.unique(preds[~np.isnan(preds)])
    if len(labels) == 0:
        return np.full(len(preds), np.nan)
    counts = np.stack([(preds == lab).sum(axis=1) for lab in labels], axis=1)
    vote = labels[counts.argmax(axis=1)].astype(float)
    vote[counts.sum(axis=1) == 0] = np.nan
    return vote


def calculate_scores(task: str, obs: DataFrame, pred: DataFrame) -> DataFrame:
    """
    Statistics per repeat, their mean (``<prop>.mean``) and the statistics of
    the consensus of repeats (``<prop>.consensus``: mean prediction, or the
    majority vote for classification).

    Samples without a prediction in a repeat (NaN: holdout training samples)
    are left out of that repeat's statistics; the consensus is computed over
    the samples predicted at least once. For classification, ROC AUC uses the
    ``.predicted_prob.`` columns of ``pred`` when present (consensus:
    probabilities averaged over repeats), and the predicted labels otherwise.
    """
    if task == "R":
        columns = ["stat", "R2", "RMSE", "MAE"]
    elif task == "C":
        columns = ["stat", "ROC_AUC", "ACC", "BAC", "F1", "MCC"]
    else:
        raise ValueError("Unknown task type")

    rows: List[Dict[str, Any]] = []
    for c in obs.columns:
        x = obs[c].to_numpy()
        pred_cols = [d for d in pred.columns if d.startswith(c + ".predicted.")]
        per_repeat = []
        for p in pred_cols:
            values = pred[p].to_numpy(dtype=float)
            mask = ~np.isnan(values)
            proba = None
            if task == "C":
                proba = _class_probabilities(pred, c, p.rsplit(".repeat", 1)[-1])
                proba = None if proba is None else proba[mask]
            per_repeat.append(_metrics(task, x[mask], values[mask], proba))
            rows.append({"stat": p, **per_repeat[-1]})

        rows.append({
            "stat": c + ".mean",
            **{k: float(np.mean([m[k] for m in per_repeat])) for k in per_repeat[0]},
        })

        preds = pred[pred_cols].to_numpy(dtype=float)
        if task == "R":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                consensus = np.nanmean(preds, axis=1)
            proba = None
        else:
            consensus = _majority_vote(preds)
            proba = _class_probabilities(pred, c)
        mask = ~np.isnan(consensus)
        rows.append({
            "stat": c + ".consensus",
            **_metrics(task, x[mask], consensus[mask],
                       None if proba is None else proba[mask]),
        })
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------- #
# Single trial evaluation (runs inside a worker process)
# --------------------------------------------------------------------------- #


def suggest_trial(
    trial: optuna.trial.Trial, method: str, desc_names: List[str]
) -> Tuple[str, str, Dict[str, Any]]:
    """Samples the descriptor space, the scaling and the ML hyperparameters."""
    desc = trial.suggest_categorical("desc_type", desc_names)
    scaling = trial.suggest_categorical("scaling", ["scaled", "original"])
    params = suggest_params(trial, method)
    return desc, scaling, params


def build_pipeline(method: str, scaling: str, params: Dict[str, Any]) -> Pipeline:
    """Scaling (optional) -> removal of constant descriptors -> model."""
    steps: List[Tuple[str, Any]] = []
    if scaling == "scaled":
        steps.append(("scaler", MinMaxScaler()))
    steps.append(("variance", VarianceThreshold()))
    steps.append(("model", get_raw_model(method, params)))
    return Pipeline(steps)


def evaluate_trial(
    x_dict: Dict[str, Any],
    y: DataFrame,
    method: str,
    desc: str,
    scaling: str,
    params: Dict[str, Any],
    splits: Splits,
    full_coverage: bool = True,
    y_permutation: Optional[np.ndarray] = None,
    structures: Optional[DataFrame] = None,
) -> Dict[str, Any]:
    """
    Validates one set of parameters on the given ``splits`` (repeats -> folds
    of ``(train, test)`` indices, see :mod:`doptools.optimizer.validation`)
    and fits it on all data. Scaling and the constant-descriptor filter are
    fitted on the training part of each fold.

    Returns a dictionary with the optimization ``score``, the ``fit_score``,
    the statistics table (``stats``), the statistics of every fold of every
    repeat (``fold_stats``: repeat, fold, n_train, n_test, metrics) and the
    ``predictions`` table (NaN where a sample is not in the test set of a
    repeat). The columns of ``structures`` (the structures of the samples, in
    the same order as ``y``) are copied into the predictions table, so that
    the predictions can be read without the input file. With
    ``y_permutation``, the folds of the first repeat are run once
    more on the permuted property and their statistics are added to ``stats``
    after the fit (``y_randomization`` row). The score is R2 for
    regression and BAC for classification, of the consensus of repeats if
    every sample is predicted in every repeat (``full_coverage``, K-fold
    types), otherwise the mean over repeats (holdout).
    """
    X = x_dict[desc]
    if issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    y = y.iloc[:, [0]]
    prop = y.columns[0]
    classification = method.endswith("C")

    Y = np.asarray(y[prop])
    if classification:
        LE = LabelEncoder()
        Y = LE.fit_transform(Y)
        n_classes = len(LE.classes_)

    res: Dict[str, Any] = {"data_index": np.arange(1, len(Y) + 1)}
    if structures is not None:
        if len(structures) != len(Y):
            raise ValueError(
                "{} structures for {} property values".format(len(structures), len(Y))
            )
        for col in structures.columns:
            res[col] = structures[col].to_numpy()
    res[prop + ".observed"] = y[prop].to_numpy()
    fold_rows: List[Dict[str, Any]] = []
    for r, folds in enumerate(splits):
        rep = ".repeat" + str(r + 1)
        pred = np.full(len(Y), np.nan)
        proba = np.full((len(Y), n_classes), np.nan) if classification else None
        for k, (train, test) in enumerate(folds):
            model = build_pipeline(method, scaling, params).fit(X[train], Y[train])
            pred[test] = model.predict(X[test])
            fold_proba = None
            if classification:
                # a training fold may miss a class: its probability is 0
                fold_proba = np.zeros((len(test), n_classes))
                fold_proba[:, model.classes_] = model.predict_proba(X[test])
                proba[test] = fold_proba
            fold_rows.append({
                "repeat": r + 1,
                "fold": k + 1,
                "n_train": len(train),
                "n_test": len(test),
                **_fold_metrics(method[-1], Y[test], pred[test], fold_proba,
                                n_classes if classification else 0),
            })
        if classification:
            labels = np.full(len(Y), np.nan)
            known = ~np.isnan(pred)
            labels[known] = LE.classes_[pred[known].astype(int)]
            res[prop + ".predicted.class" + rep] = (
                labels.astype(LE.classes_.dtype) if known.all() else labels
            )
            for j in range(n_classes):
                res[prop + ".predicted_prob.class_" + str(j) + rep] = proba[:, j]
        else:
            res[prop + ".predicted" + rep] = pred
    res_pd = pd.DataFrame(res)

    score_df = calculate_scores(method[-1], y, res_pd)

    model = build_pipeline(method, scaling, params).fit(X, Y)
    fit_preds = model.predict(X)
    if classification:
        fit_scores = _metrics("C", Y, fit_preds, model.predict_proba(X))
        fscore = fit_scores["BAC"]
    else:
        fit_scores = _metrics("R", Y, fit_preds)
        fscore = fit_scores["R2"]
    extra_rows = [{"stat": "fit", **fit_scores}]

    if y_permutation is not None:
        Y_rand = Y[y_permutation]
        pred = np.full(len(Y), np.nan)
        proba = np.full((len(Y), n_classes), np.nan) if classification else None
        for train, test in splits[0]:
            model = build_pipeline(method, scaling, params).fit(X[train], Y_rand[train])
            pred[test] = model.predict(X[test])
            if classification:
                proba[test] = 0.0
                proba[np.ix_(test, model.classes_)] = model.predict_proba(X[test])
        known = ~np.isnan(pred)
        extra_rows.append({
            "stat": "y_randomization",
            **_fold_metrics(method[-1], Y_rand[known], pred[known],
                            None if proba is None else proba[known],
                            n_classes if classification else 0),
        })

    score_df = pd.concat([score_df, pd.DataFrame(extra_rows)], ignore_index=True)

    row = prop + (".consensus" if full_coverage else ".mean")
    selected = score_df.loc[score_df["stat"] == row].iloc[0]
    score = selected["BAC"] if classification else selected["R2"]

    return {
        "score": float(score),
        "fit_score": float(fscore),
        "stats": score_df,
        "fold_stats": pd.DataFrame(fold_rows),
        "predictions": res_pd,
    }


def _trial_dir(outdir: str, number: int) -> str:
    return os.path.join(outdir, "trial." + str(number))


def _write_trial_tables(outdir: str, number: int, result: Dict[str, Any]) -> None:
    result["stats"].to_csv(
        os.path.join(_trial_dir(outdir, number), "stats"),
        sep=" ",
        float_format="%.3f",
        index=False,
    )
    result["fold_stats"].to_csv(
        os.path.join(_trial_dir(outdir, number), "stats_per_fold"),
        sep=" ",
        float_format="%.3f",
        index=False,
    )
    result["predictions"].to_csv(
        os.path.join(_trial_dir(outdir, number), "predictions"),
        sep=" ",
        float_format="%.3f",
        index=False,
    )


def _worker_main(
    conn: Any,
    x_dict: Dict[str, Any],
    y: DataFrame,
    method: str,
    splits: Splits,
    full_coverage: bool,
    y_permutation: Optional[np.ndarray],
    structures: Optional[DataFrame],
    outdir: str,
    write_output: bool,
    threads_per_job: int,
) -> None:
    """
    Worker process loop: receives ``(number, desc, scaling, params)`` tasks,
    evaluates them and sends back ``(number, status, payload)``. ``None`` stops
    the worker.
    """
    warnings.simplefilter(action="ignore", category=FutureWarning)
    warnings.simplefilter(action="ignore", category=DeprecationWarning)
    # Limit BLAS/OpenMP threads so that `jobs` workers use ~`jobs` cores.
    with threadpool_limits(limits=threads_per_job):
        while True:
            try:
                task = conn.recv()
            except (EOFError, OSError):
                break
            if task is None:
                break
            number, desc, scaling, params = task
            try:
                result = evaluate_trial(
                    x_dict, y, method, desc, scaling, params, splits, full_coverage,
                    y_permutation, structures,
                )
                if write_output:
                    _write_trial_tables(outdir, number, result)
                    # Tables are on disk, no need to send them through the pipe
                    payload = {
                        "score": result["score"],
                        "fit_score": result["fit_score"],
                    }
                else:
                    payload = result
                conn.send((number, "ok", payload))
            except Exception:
                conn.send((number, "error", traceback.format_exc()))


# --------------------------------------------------------------------------- #
# Parent-side orchestration
# --------------------------------------------------------------------------- #


@dataclass
class _Task:
    trial: optuna.trial.Trial
    record: Dict[str, Any]  # flat row: desc, scaling, method, *method params
    params: Dict[str, Any]  # method hyperparameters only
    start: float


class _Worker:
    def __init__(self, ctx: Any, worker_args: Tuple[Any, ...]) -> None:
        self.conn, child_conn = ctx.Pipe()
        # Not daemonic: estimators with n_jobs > 1 may need to spawn children.
        self.process = ctx.Process(
            target=_worker_main, args=(child_conn, *worker_args), daemon=False
        )
        self.process.start()
        child_conn.close()  # so that recv() raises EOFError if the worker dies
        self.task: Optional[_Task] = None

    def kill(self) -> None:
        if self.process.is_alive():
            self.process.kill()
        self.process.join()
        self.conn.close()

    def shutdown(self, grace: float = 5.0) -> None:
        try:
            self.conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.process.join(grace)
        self.kill()


class ParallelStudy:
    """
    Runs an optuna study with ``jobs`` worker processes, a per-trial timeout and
    incremental on-disk logging. Use :func:`launch_study` for the usual entry
    point; this class is exposed to give access to the optuna ``study``.
    """

    def __init__(
        self,
        x_dict: Dict[str, Any],
        y: DataFrame,
        outdir: str,
        method: str,
        ntrials: int,
        cv_splits: int,
        cv_repeats: int,
        jobs: int,
        tmout: float,
        earlystop: Tuple[int, int],
        write_output: bool = True,
        threads_per_job: int = 1,
        seed: Optional[int] = None,
        validation: Optional[Any] = None,
        structures: Optional[DataFrame] = None,
    ) -> None:
        if validation is None:
            validation = KFoldValidation(
                splits=cv_splits, repeats=cv_repeats, seed=seed
            )
            validation.check()
        self.validation = validation
        self.splits = validation.make_splits(y, method[-1])
        self.x_dict = x_dict
        self.y = y
        self.outdir = outdir
        self.method = method
        self.ntrials = ntrials
        self.jobs = max(1, min(jobs, ntrials))
        self.tmout = tmout
        self.write_output = write_output
        self.desc_names = list(x_dict.keys())
        self.optimization_settings = {
            "ntrials": ntrials,
            "jobs": jobs,
            "timeout": tmout,
            "earlystop": list(earlystop),
        }
        self.worker_args = (
            x_dict,
            y,
            method,
            self.splits,
            validation.full_coverage,
            validation.y_permutation(len(y)),
            structures,
            outdir,
            write_output,
            threads_per_job,
        )

        with warnings.catch_warnings():
            # constant_liar is flagged experimental; it makes parallel TPE
            # avoid proposing the same point to several idle workers.
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(
                seed=seed, constant_liar=self.jobs > 1
            )
        self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self.callback = (
            TopNPatienceCallback(earlystop[0], earlystop[1])
            if earlystop[0] > 0
            else None
        )

        self.completed: Dict[int, Dict[str, Any]] = {}
        self.results_detailed: Dict[int, Dict[str, Any]] = {}

    # ---- disk output ------------------------------------------------------ #

    def _write_parameters(
        self,
        task: _Task,
        status: str,
        score: Optional[float] = None,
        fit_score: Optional[float] = None,
        duration: Optional[float] = None,
    ) -> None:
        """
        Writes ``trial.N/parameters.json``::

            {
                "descriptors": "morgan_1024_2",
                "scaling": "scaled",
                "method": "SVR",
                "method_parameters": {"C": ..., "kernel": ..., "coef0": ...},
                "optimization": {"ntrials": ..., "jobs": ..., "timeout": ...,
                                 "earlystop": [..., ...]},
                "validation": {"strategy": "kfold", "splits": 5, "repeats": 1,
                               "seed": 12345},
                "results": {"status": "ok", "score": 0.85, "fit_score": 0.97,
                            "duration_s": 1.234}
            }

        ``results.status`` is "running" while the trial runs, then one of "ok",
        "error", "timeout", "crashed", "interrupted". ``score`` (the CV score
        the optimizer ranks by) and ``fit_score`` are null unless the trial
        completed; ``duration_s`` is null while the trial is running.
        """
        if not self.write_output:
            return
        param_output = {
            "descriptors": task.record["desc"],
            "scaling": task.record["scaling"],
            "method": task.record["method"],
            "method_parameters": copy.deepcopy(task.params),
            "optimization": copy.deepcopy(self.optimization_settings),
            "validation": asdict(self.validation),
            "results": {
                "status": status,
                "score": score,
                "fit_score": fit_score,
                "duration_s": None if duration is None else round(duration, 3),
            },
        }
        with open(
            os.path.join(_trial_dir(self.outdir, task.trial.number), "parameters.json"),
            "w",
        ) as f:
            json.dump(param_output, f, indent=4)

    def _log_attempt(self, entry: Dict[str, Any]) -> None:
        if not self.write_output:
            return
        with open(os.path.join(self.outdir, TRIALS_LOG), "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def results_table(self) -> DataFrame:
        rows = [self.completed[n] for n in sorted(self.completed)]
        if not rows:
            return pd.DataFrame(columns=["trial", "score", "fit_score"])
        return pd.DataFrame(rows)

    def _write_tables(self) -> None:
        if not self.write_output:
            return
        results_pd = self.results_table()
        best = results_pd.sort_values(by="score", ascending=False).head(50)
        for name, table in (("trials.all", results_pd), ("trials.best", best)):
            path = os.path.join(self.outdir, name)
            table.to_csv(path + ".tmp", sep=" ", index=False)
            os.replace(path + ".tmp", path)  # atomic: never a half-written file

    # ---- trial lifecycle -------------------------------------------------- #

    def _dispatch(self, worker: _Worker) -> None:
        trial = self.study.ask()
        desc, scaling, params = suggest_trial(trial, self.method, self.desc_names)
        record = {
            "desc": desc,
            "scaling": scaling,
            "method": self.method,
            **params,
        }
        task = _Task(trial=trial, record=record, params=params, start=time.monotonic())
        if self.write_output:
            os.makedirs(_trial_dir(self.outdir, trial.number), exist_ok=True)
        self._write_parameters(task, "running")
        worker.conn.send((trial.number, desc, scaling, params))
        task.start = time.monotonic()  # timeout counts from dispatch
        worker.task = task

    def _finish(
        self,
        task: _Task,
        status: str,
        payload: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        trial = task.trial
        number = trial.number
        duration = time.monotonic() - task.start

        score = payload["score"] if payload else None
        if status == "ok" and (score is None or not math.isfinite(score)):
            status, error = "error", "Non-finite score: {}".format(score)

        trial.set_user_attr("status", status)
        trial.set_user_attr("duration_s", round(duration, 3))
        if status == "ok":
            self.study.tell(trial, score)
            fit_score = payload["fit_score"]
            self.completed[number] = {
                "trial": number,
                "score": score,
                "fit_score": fit_score,
                **task.record,
            }
            self._write_parameters(task, status, score, fit_score, duration)
            if not self.write_output:
                self.results_detailed[number] = {
                    "score": payload["stats"],
                    "fold_stats": payload["fold_stats"],
                    "predictions": payload["predictions"],
                }
            self._write_tables()
        else:
            # Timeouts are PRUNED: TPE counts them as bad observations and
            # steers away from slow regions. Errors/crashes are FAIL (ignored).
            state = TrialState.PRUNED if status == "timeout" else TrialState.FAIL
            self.study.tell(trial, state=state)
            self._write_parameters(task, status, duration=duration)
            if self.write_output and error:
                with open(
                    os.path.join(_trial_dir(self.outdir, number), "error.log"), "w"
                ) as f:
                    f.write(error)

        self._log_attempt(
            {
                "trial": number,
                "status": status,
                "duration_s": round(duration, 3),
                "score": score if status == "ok" else None,
                "fit_score": payload["fit_score"] if status == "ok" else None,
                **task.record,
                "error": error.strip().splitlines()[-1] if error else None,
            }
        )

        if self.callback is not None and status == "ok":
            self.callback(self.study, self.study.trials[number])

    # ---- main loop -------------------------------------------------------- #

    def run(self) -> "ParallelStudy":
        if self.write_output:
            os.makedirs(self.outdir, exist_ok=True)
            split_table(self.splits).to_csv(
                os.path.join(self.outdir, SPLITS_FILE), index=False
            )
        ctx = mp.get_context()
        workers = [_Worker(ctx, self.worker_args) for _ in range(self.jobs)]
        launched = 0
        try:
            while True:
                stopping = self.callback is not None and self.callback.triggered
                for w in workers:
                    if w.task is None and launched < self.ntrials and not stopping:
                        self._dispatch(w)
                        launched += 1

                busy = [i for i, w in enumerate(workers) if w.task is not None]
                if not busy:
                    break

                if self.tmout and self.tmout > 0:
                    nearest = min(workers[i].task.start for i in busy) + self.tmout
                    wait_for: Optional[float] = max(0.0, nearest - time.monotonic())
                else:
                    wait_for = None
                ready = wait([workers[i].conn for i in busy], timeout=wait_for)

                for i in busy:
                    w = workers[i]
                    task = w.task
                    if w.conn in ready:
                        try:
                            number, status, payload = w.conn.recv()
                        except (EOFError, OSError):
                            w.kill()
                            self._finish(
                                task,
                                "crashed",
                                error="Worker process died (exit code {})".format(
                                    w.process.exitcode
                                ),
                            )
                            workers[i] = _Worker(ctx, self.worker_args)
                            continue
                        w.task = None
                        if status == "ok":
                            self._finish(task, "ok", payload=payload)
                        else:
                            self._finish(task, "error", error=payload)
                    elif (
                        self.tmout
                        and self.tmout > 0
                        and time.monotonic() - task.start >= self.tmout
                    ):
                        w.kill()
                        self._finish(
                            task,
                            "timeout",
                            error="Killed after {} s timeout".format(self.tmout),
                        )
                        workers[i] = _Worker(ctx, self.worker_args)
        finally:
            for w in workers:
                if w.task is not None:  # interrupted (e.g. Ctrl+C or an error)
                    w.kill()
                    self._finish(w.task, "interrupted", error="Run interrupted")
                    w.task = None
                else:
                    w.shutdown()
            self._write_tables()

        if not self.completed:
            warnings.warn(
                "No trial completed successfully; see {} and the trial folders' "
                "error.log files".format(TRIALS_LOG)
            )
        return self


def launch_study(
    x_dict: Dict[str, Any],
    y: DataFrame,
    outdir: str,
    method: str,
    ntrials: int,
    cv_splits: int,
    cv_repeats: int,
    jobs: int,
    tmout: float,
    earlystop: Tuple[int, int],
    write_output: bool = True,
    threads_per_job: int = 1,
    seed: Optional[int] = None,
    validation: Optional[Any] = None,
    structures: Optional[DataFrame] = None,
) -> Optional[Tuple[DataFrame, Dict[int, Any]]]:
    """
    Optimizes the descriptor space, scaling and ML hyperparameters.

    :param jobs: number of worker processes evaluating trials in parallel.
    :param tmout: per-trial timeout in seconds; the worker running a trial that
        exceeds it is killed and replaced. ``0`` or ``None`` disables it.
    :param earlystop: ``(patience, leaders)``; patience ``0`` disables it.
    :param write_output: if True, results are written to ``outdir`` as they come
        (``trials.jsonl`` for every attempt, ``trials.all``/``trials.best`` and
        ``trial.N`` folders). If False nothing is written and
        ``(results_table, {trial: {"score": stats, "fold_stats": ...,
        "predictions": preds}})`` is
        returned.
    :param threads_per_job: BLAS/OpenMP thread limit inside each worker.
    :param seed: seed of the TPE sampler (and of the K-fold splits when
        ``validation`` is not given).
    :param structures: the structures of the samples, in the same order as
        ``y`` (:func:`collect_structures` reads them from the preparer's
        structures file); their columns are copied into the predictions
        tables.
    :param validation: a validation strategy from
        :mod:`doptools.optimizer.validation`; if given, ``cv_splits`` and
        ``cv_repeats`` are ignored. Its splits are made once, so all trials are
        validated on the same partitions (written to ``validation_splits.csv``).
    """
    runner = ParallelStudy(
        x_dict,
        y,
        outdir,
        method,
        ntrials,
        cv_splits,
        cv_repeats,
        jobs,
        tmout,
        earlystop,
        write_output=write_output,
        threads_per_job=threads_per_job,
        seed=seed,
        validation=validation,
        structures=structures,
    ).run()
    if write_output:
        return None
    return runner.results_table(), runner.results_detailed


__all__ = [
    "ParallelStudy",
    "build_pipeline",
    "calculate_scores",
    "collect_data",
    "collect_structures",
    "evaluate_trial",
    "launch_study",
    "structures_file",
]
