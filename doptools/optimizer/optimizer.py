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
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import optuna
import pandas as pd
from optuna.study import StudyDirection
from optuna.trial import TrialState
from pandas import DataFrame
from scipy.sparse import issparse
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
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import LabelBinarizer, LabelEncoder, MinMaxScaler
from sklearn.utils import shuffle
from threadpoolctl import threadpool_limits

from doptools.optimizer.config import get_raw_model, suggest_params
from doptools.optimizer.utils import r2, rmse

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=DeprecationWarning)

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRIALS_LOG = "trials.jsonl"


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


def collect_data(
    datadir: str, task: str, fmt: str = "svm"
) -> Tuple[Dict[str, Any], DataFrame]:
    desc_dict: Dict[str, Any] = {}
    y: Dict[str, Any] = {}
    for f in glob.glob(os.path.join(datadir, "*." + fmt)):
        propname = f.split(os.sep)[-1].split(".")[0]
        name = f.split(os.sep)[-1][len(propname) + 1 : -4]
        if fmt == "svm":
            desc_dict[name], y[propname] = load_svmlight_file(f)
        elif fmt == "csv":
            data = pd.read_table(f, sep=",")
            y[propname] = data[propname]
            col_idx = list(data.columns).index(propname)
            desc_dict[name] = data.iloc[:, col_idx + 1 :]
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
    proba = np.column_stack(
        [np.mean(np.array(by_class[k], dtype=float), axis=0) for k in sorted(by_class)]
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


def calculate_scores(task: str, obs: DataFrame, pred: DataFrame) -> DataFrame:
    """
    Calculates CV statistics for every repeat and for the consensus of repeats.

    For classification, ROC AUC uses the ``.predicted_prob.`` columns of
    ``pred`` when present (consensus: probabilities averaged over repeats), and
    the predicted labels otherwise. The consensus label is the majority vote.
    """

    def create_row(
        task: str,
        stat_name: str,
        x: pd.Series,
        y: Any,
        proba: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[str, float]]:
        if task == "R":
            return {
                "stat": stat_name,
                "R2": r2(x, y),
                "RMSE": rmse(x, y),
                "MAE": mae(x, y),
            }
        elif task == "C" and len(set(x)) >= 2:
            n_classes = len(set(x))
            average = "binary" if n_classes == 2 else "macro"
            return {
                "stat": stat_name,
                "ROC_AUC": _roc_auc(x, y, proba, n_classes),
                "ACC": accuracy_score(x, y),
                "BAC": balanced_accuracy_score(x, y),
                "F1": f1_score(x, y, average=average),
                "MCC": matthews_corrcoef(x, y),
            }
        raise ValueError("Unknown task type")

    if task == "R":
        score_df = pd.DataFrame(columns=["stat", "R2", "RMSE", "MAE"])
    elif task == "C":
        score_df = pd.DataFrame(columns=["stat", "ROC_AUC", "ACC", "BAC", "F1", "MCC"])
    else:
        raise ValueError("Unknown task type")

    for c in obs.columns:
        preds_partial = pred[[d for d in pred.columns if c + ".predicted." in d]]
        for p in preds_partial.columns:
            proba = None
            if task == "C":
                proba = _class_probabilities(pred, c, p.rsplit(".repeat", 1)[-1])
            added_row = create_row(task, p, obs[c], preds_partial[p], proba)
            score_df = pd.concat(
                [pd.DataFrame(added_row, index=[0]), score_df.loc[:]]
            ).reset_index(drop=True)
        if task == "R":
            added_row = create_row(
                task, c + ".consensus", obs[c], preds_partial.mean(axis=1)
            )
        elif task == "C":
            majority = mode(preds_partial.to_numpy(), axis=1, keepdims=False).mode
            added_row = create_row(
                task,
                c + ".consensus",
                obs[c],
                majority,
                _class_probabilities(pred, c),
            )
        score_df = pd.concat(
            [pd.DataFrame(added_row, index=[0]), score_df.loc[:]]
        ).reset_index(drop=True)
    return score_df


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


def evaluate_trial(
    x_dict: Dict[str, Any],
    y: DataFrame,
    method: str,
    desc: str,
    scaling: str,
    params: Dict[str, Any],
    cv_splits: int,
    cv_repeats: int,
) -> Dict[str, Any]:
    """
    Runs the repeated cross-validation and the fit for one set of parameters.

    Returns a dictionary with the optimization ``score`` (mean consensus R2 for
    regression, BAC for classification), the ``fit_score``, the statistics
    table (``stats``) and the CV ``predictions`` table.
    """
    res_pd = pd.DataFrame(columns=["data_index"])
    res_pd["data_index"] = np.arange(1, len(y) + 1, step=1).astype(int)

    X = x_dict[desc]
    if issparse(X):
        X = X.toarray()

    if scaling == "scaled":
        X = MinMaxScaler().fit_transform(X)

    X = VarianceThreshold().fit_transform(X)

    model = get_raw_model(method, params)

    Y = np.array(y[y.columns[0]])
    if method.endswith("C"):
        LE = LabelEncoder()
        Y = LE.fit_transform(Y)

    for r in range(cv_repeats):
        Y = pd.Series(Y)
        X, Y = shuffle(X, Y)
        shuffle_indices = Y.index

        preds = cross_val_predict(model, X, Y, cv=KFold(cv_splits))
        if method.endswith("C"):
            preds = LE.inverse_transform(preds)
            preds_proba = cross_val_predict(
                model, X, Y, cv=KFold(cv_splits), method="predict_proba"
            )
            for c in y.columns:
                res_pd[c + ".observed"] = y[c]
                res_pd[c + ".predicted.class.repeat" + str(r + 1)] = pd.Series(
                    preds, index=shuffle_indices
                ).sort_index()
                for j in range(preds_proba.shape[1]):
                    res_pd[
                        c + ".predicted_prob.class_" + str(j) + ".repeat" + str(r + 1)
                    ] = pd.Series(preds_proba[:, j], index=shuffle_indices).sort_index()
        else:
            for c in y.columns:
                res_pd[c + ".observed"] = y[c]
                res_pd[c + ".predicted.repeat" + str(r + 1)] = pd.Series(
                    preds, index=shuffle_indices
                ).sort_index()

    score_df = calculate_scores(method[-1], y, res_pd)

    model.fit(X, Y)
    fit_preds = model.predict(X)
    if method.endswith("R"):
        fit_scores: Dict[str, Union[str, float]] = {
            "stat": "fit",
            "R2": r2(Y, fit_preds),
            "RMSE": rmse(Y, fit_preds),
            "MAE": mae(Y, fit_preds),
        }
        fscore = fit_scores["R2"]
    else:
        n_classes = len(set(Y))
        fit_scores = {
            "stat": "fit",
            "ROC_AUC": _roc_auc(Y, fit_preds, model.predict_proba(X), n_classes),
            "ACC": accuracy_score(Y, fit_preds),
            "BAC": balanced_accuracy_score(Y, fit_preds),
            "F1": f1_score(
                Y, fit_preds, average="binary" if n_classes == 2 else "macro"
            ),
            "MCC": matthews_corrcoef(Y, fit_preds),
        }
        fscore = fit_scores["BAC"]

    score_df = pd.concat([score_df, pd.DataFrame([fit_scores])], ignore_index=True)

    consensus = score_df[score_df["stat"].str.contains("consensus")]
    score = np.mean(consensus.R2 if method.endswith("R") else consensus.BAC)

    return {
        "score": float(score),
        "fit_score": float(fscore),
        "stats": score_df,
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
    cv_splits: int,
    cv_repeats: int,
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
                    x_dict, y, method, desc, scaling, params, cv_splits, cv_repeats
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
    ) -> None:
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
            "cv_splits": cv_splits,
            "cv_repeats": cv_repeats,
            "jobs": jobs,
            "timeout": tmout,
            "earlystop": list(earlystop),
        }
        self.worker_args = (
            x_dict,
            y,
            method,
            cv_splits,
            cv_repeats,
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
                "optimization": {"ntrials": ..., "cv_splits": ..., "cv_repeats": ...,
                                 "jobs": ..., "timeout": ..., "earlystop": [..., ...]},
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
        ``(results_table, {trial: {"score": stats, "predictions": preds}})`` is
        returned.
    :param threads_per_job: BLAS/OpenMP thread limit inside each worker.
    :param seed: seed of the TPE sampler.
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
    ).run()
    if write_output:
        return None
    return runner.results_table(), runner.results_detailed


__all__ = [
    "ParallelStudy",
    "calculate_scores",
    "collect_data",
    "evaluate_trial",
    "launch_study",
]
