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
Rebuilds models from the trials of the optimizer (``launch_optimizer``).

Each selected trial's parameters are read from its ``trial.N/parameters.json``
(typed values, ``method_parameters`` kept apart from the run settings). For
older runs, the flat ``parameters.json`` layout and, failing that, the row of
``trials.all``/``trials.best`` are used.
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from doptools.chem.chem_features import ComplexFragmentor
from doptools.estimators.consensus import ConsensusModel
from doptools.optimizer.config import get_raw_model

TRIAL_COLUMNS = ("trial", "score", "fit_score", "desc", "scaling", "method")


def read_table(path: str) -> DataFrame:
    """Reads a CSV (comma-separated, as written by the preparer) or Excel file."""
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError("Unsupported file format (use .csv, .xls or .xlsx): " + path)


def _python_value(value: Any) -> Any:
    """Converts a value from a trials table to the type the model expects."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):
        # Mixed columns (e.g. max_features: "sqrt", 0.5, 1.0) are read as text
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                pass
    return value


def _model_parameter_names(method: str) -> set:
    return set(get_raw_model(method).get_params())


def trial_parameters(trial_dir: str, row: Optional[pd.Series] = None) -> Dict[str, Any]:
    """
    Returns ``{"descriptors", "scaling", "method", "method_parameters"}`` of a
    trial, from ``trial_dir/parameters.json`` (current or old flat layout) or,
    for runs without that file, from its row of the trials table.
    """
    path = os.path.join(trial_dir, "parameters.json")
    if os.path.exists(path):
        with open(path) as f:
            p = json.load(f)
        if "method_parameters" in p:
            return {
                "descriptors": p["descriptors"],
                "scaling": p["scaling"],
                "method": p["method"],
                "method_parameters": p["method_parameters"],
            }
        # Old flat layout: model parameters mixed with run settings
        valid = _model_parameter_names(p["method"])
        return {
            "descriptors": p["desc"],
            "scaling": p["scaling"],
            "method": p["method"],
            "method_parameters": {k: v for k, v in p.items() if k in valid},
        }
    if row is None:
        raise FileNotFoundError(path)
    method = row["method"]
    valid = _model_parameter_names(method)
    params = {}
    for k, v in row.items():
        if k in TRIAL_COLUMNS or k not in valid:
            continue
        v = _python_value(v)
        if v is not None or k == "max_features":  # None is valid for RF
            params[k] = v
    return {
        "descriptors": row["desc"],
        "scaling": row["scaling"],
        "method": method,
        "method_parameters": params,
    }


class Rebuilder:
    def __init__(
        self,
        file: Optional[str] = None,
        folders: Optional[List[str]] = None,
        desc_folder: Optional[str] = None,
        ensemble: int = 1,
        score_threshold: float = 0.5,
        exclude_descriptors: bool = False,
    ):
        """
        :param file: a ``trials.all`` or ``trials.best`` file of one optimization.
        :param folders: optimization output folder(s); their ``trials.all``
            files are used. Ignored if ``file`` is given.
        :param desc_folder: the preparer output folder with the pickled
            descriptor calculators (``<property>.<descriptors>.pkl``).
        :param ensemble: number of best trials to combine (1 = single model).
        :param score_threshold: minimal CV score of a trial to be used.
        :param exclude_descriptors: build the pipelines without the descriptor
            calculator (they then expect a descriptor matrix as input).
        """
        if not file and not folders:
            raise ValueError(
                "At least one file or folder should be given to rebuild models"
            )
        self.file = file
        self.folders = folders
        self.desc_folder = desc_folder
        self.ensemble = ensemble
        self.score_threshold = score_threshold
        self.prop = ""
        self.model: Any = None
        self.trained = False
        self.exclude_descriptors = exclude_descriptors

    # ---- trial selection ------------------------------------------------- #

    def gather_trials(self, trials: str = "all") -> DataFrame:
        """
        Collects the trials scoring at least ``score_threshold``. The column
        ``trial_dir`` holds each trial's folder.
        """
        if self.file:
            sources = [(self.file, os.path.dirname(os.path.abspath(self.file)))]
        else:
            sources = [
                (os.path.join(f, "trials." + trials), os.path.abspath(f))
                for f in self.folders
            ]
        tables = []
        for path, folder in sources:
            table = pd.read_table(path, sep=" ")
            table["trial_dir"] = [
                os.path.join(folder, "trial." + str(int(n))) for n in table["trial"]
            ]
            tables.append(table)
        full_df = pd.concat(tables, ignore_index=True)
        selected = full_df[full_df["score"] >= self.score_threshold]
        if selected.empty:
            raise ValueError(
                "No trial reaches the score threshold {} (best score: {:.3f})".format(
                    self.score_threshold, full_df["score"].max()
                )
            )
        self.prop = self._property_name(selected.iloc[0]["trial_dir"])
        return selected

    @staticmethod
    def _property_name(trial_dir: str) -> str:
        """Property name, from the ``<prop>.observed`` column of predictions."""
        header = pd.read_table(os.path.join(trial_dir, "predictions"), sep=" ", nrows=0)
        for c in header.columns:
            if c.endswith(".observed"):
                return c[: -len(".observed")]
        raise ValueError("No '.observed' column in {}/predictions".format(trial_dir))

    def _descriptor_calculator(self, desc_name: str) -> Any:
        sub = os.path.join(self.desc_folder, desc_name.split("_")[0])
        folder = sub if os.path.isdir(sub) else self.desc_folder
        desc_file = os.path.join(folder, self.prop + "." + desc_name + ".pkl")
        if not os.path.exists(desc_file):
            raise FileNotFoundError(
                "Descriptor calculator {} not found. Run the preparer with -s/--save "
                "to pickle the calculators.".format(desc_file)
            )
        with open(desc_file, "rb") as f:
            calculator = pickle.load(f)
        # The rebuilt models are trained/applied on SMILES read from files
        if isinstance(calculator, ComplexFragmentor):
            for _, c in calculator.associator:
                if hasattr(c, "fmt"):
                    c.fmt = "smiles"
        elif hasattr(calculator, "fmt"):
            calculator.fmt = "smiles"
        return calculator

    # ---- building -------------------------------------------------------- #

    def rebuild(self, one_per_descriptor: bool = False) -> None:
        trials = self.gather_trials().sort_values(by="score", ascending=False)
        models: List[Pipeline] = []
        selected_descs: List[str] = []

        for _, row in trials.iterrows():
            if len(models) >= self.ensemble:
                break
            params = trial_parameters(row["trial_dir"], row)
            desc_name = params["descriptors"]
            if one_per_descriptor and desc_name in selected_descs:
                continue
            steps = []
            if not self.exclude_descriptors:
                steps.append(
                    ("descriptor_calculator", self._descriptor_calculator(desc_name))
                )
            selected_descs.append(desc_name)
            if params["scaling"] == "scaled":
                steps.append(("scaler", MinMaxScaler()))
            steps.append(("variance", VarianceThreshold()))
            steps.append(
                ("model", get_raw_model(params["method"], params["method_parameters"]))
            )
            models.append(Pipeline(steps))

        self.model = models[0] if len(models) == 1 else ConsensusModel(models)
        self.trained = False

    # ---- training / applying --------------------------------------------- #

    def _pipelines(self) -> List[Pipeline]:
        if isinstance(self.model, ConsensusModel):
            return list(self.model.pipelines)
        return [self.model]

    def _needs_dataframe(self) -> bool:
        """True if a descriptor calculator takes several columns (complex)."""
        return any(
            isinstance(p.steps[0][1], ComplexFragmentor) for p in self._pipelines()
        )

    def _inputs(self, data: Any, smiles_column: Optional[str]) -> Any:
        if self.exclude_descriptors or self._needs_dataframe():
            return data
        if smiles_column is None:
            raise ValueError(
                "smiles_column is required: name of the column with the structures"
            )
        return data[smiles_column]

    def train(
        self,
        train_set: Union[str, DataFrame, Iterable[Any]],
        train_prop: Union[str, Iterable[Any]],
        smiles_column: Optional[str] = None,
    ) -> None:
        """
        Trains the rebuilt model. ``train_set`` is a file (CSV/Excel) or a
        DataFrame, with ``train_prop`` a column name, or an array of structures
        with ``train_prop`` an array of values. Rows without the property are
        discarded, as the preparer does.
        """
        if self.model is None:
            raise AttributeError(
                "The model has not been created yet. Use rebuild function first."
            )
        if isinstance(train_set, str):
            train_set = read_table(train_set)
        if isinstance(train_set, DataFrame):
            if isinstance(train_prop, str):
                train_set = train_set[pd.notnull(train_set[train_prop])]
                y = train_set[train_prop]
            else:
                y = train_prop
            x = self._inputs(train_set, smiles_column)
        else:
            x, y = train_set, train_prop
        self.model.fit(x, y)
        self.trained = True

    def apply(
        self,
        test_set: Union[str, DataFrame, Iterable[Any]],
        smiles_column: Optional[str] = None,
    ) -> Any:
        if not self.trained:
            raise AttributeError("The model is not trained. Use train function first.")
        if isinstance(test_set, str):
            test_set = read_table(test_set)
        if isinstance(test_set, DataFrame):
            test_set = self._inputs(test_set, smiles_column)
        return self.model.predict(test_set)

    # ---- saving ------------------------------------------------------------ #

    def save_model(self, save_dest: str) -> str:
        """Pickles the model into ``save_dest``; returns the file path."""
        if self.model is None:
            raise AttributeError(
                "The model has not been created yet. Use rebuild function first."
            )
        os.makedirs(save_dest, exist_ok=True)
        state = ("" if self.trained else "un") + "trained"
        stamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
        if isinstance(self.model, ConsensusModel):
            filename = ".".join(["consensus", state, stamp, "pkl"])
        else:
            prefix = "" if self.exclude_descriptors else self.model[0].short_name + "."
            filename = ".".join(
                [prefix + self.model[-1].__class__.__name__, state, stamp, "pkl"]
            )
        path = os.path.join(save_dest, filename)
        with open(path, "wb") as f:
            pickle.dump(self.model, f, pickle.HIGHEST_PROTOCOL)
        return path

    def rebuild_save(self, save_dest: str, one_per_descriptor: bool = False) -> str:
        self.rebuild(one_per_descriptor)
        return self.save_model(save_dest)

    def rebuild_train_save(
        self,
        save_dest: str,
        train_set: Any,
        train_prop: Any,
        smiles_column: Optional[str] = None,
        one_per_descriptor: bool = False,
    ) -> str:
        self.rebuild(one_per_descriptor)
        self.train(train_set, train_prop, smiles_column)
        return self.save_model(save_dest)

    def rebuild_train_apply(
        self,
        train_set: Any,
        train_prop: Any,
        test_set: Any,
        smiles_column: Optional[str] = None,
        one_per_descriptor: bool = False,
    ) -> Any:
        self.rebuild(one_per_descriptor)
        self.train(train_set, train_prop, smiles_column)
        return self.apply(test_set, smiles_column)

    def save_self(self, save_dest: str) -> None:
        with open(save_dest, "wb") as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)


def _predictions_table(
    test_data: DataFrame,
    predictions: Any,
    smiles_column: Optional[str],
    prop: Optional[str],
) -> DataFrame:
    """Test set structures (and observed values) next to the predictions."""
    if isinstance(predictions, DataFrame):
        preds = predictions.reset_index(drop=True)
    else:
        preds = pd.DataFrame({"predicted": np.asarray(predictions)})
    columns = [c for c in (smiles_column, prop) if c and c in test_data.columns]
    return pd.concat([test_data[columns].reset_index(drop=True), preds], axis=1)


def rebuilder() -> None:
    parser = argparse.ArgumentParser(
        prog="Optimized model rebuilder",
        description="Rebuilds the model from the optimized trial parameters, "
        "saving it in pickle (untrained unless a training set is given)",
    )
    parser.add_argument(
        "-d",
        "--descdir",
        required=True,
        help="the folder containing descriptor files and calculators. Can contain "
        "folders separated by descriptor type",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "-f", "--fileinput", help='the "trials.all" or "trials.best" file.'
    )
    source.add_argument(
        "-m",
        "--modeldir",
        action="extend",
        nargs="+",
        help='the folder(s) containing model output files. Should contain "trials.all" '
        "file.",
    )
    parser.add_argument(
        "-o", "--outdir", required=True, help="the output folder for the models."
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.5,
        help="the score threshold for the selection of models. Default 0.5.",
    )
    parser.add_argument(
        "-e",
        "--ensemble",
        type=int,
        default=1,
        help="the number of models that would be taken for an ensemble. Default 1 "
        "(non-ensemble).",
    )
    parser.add_argument(
        "--opd",
        "--one_per_descriptor",
        action="store_true",
        help="toggle to indicate that only one model per descriptor type is taken "
        "into ensemble.",
    )
    parser.add_argument(
        "--exd",
        "--exclude_descriptors",
        action="store_true",
        help="toggle to exclude descriptor calculators when rebuilding the model. "
        "Cannot be combined with training and applying.",
    )

    # Arguments for saving
    parser.add_argument(
        "--save_rebuilder",
        action="store_true",
        help="toggle to only save the rebuilder itself. The script will stop after "
        "that.",
    )
    parser.add_argument(
        "--save_model",
        action="store_true",
        help="kept for compatibility: the model is always saved (untrained if no "
        "training set is given).",
    )
    parser.add_argument(
        "--train_set",
        type=str,
        default=None,
        help="file with the training set (Excel or CSV).",
    )
    parser.add_argument(
        "--train_prop",
        type=str,
        default=None,
        help="the column name from the train set file that contains the property "
        "values.",
    )
    parser.add_argument(
        "--smiles_column",
        type=str,
        default=None,
        help="the column name from the train set file that contains the molecule "
        "SMILES.",
    )
    parser.add_argument(
        "--test_set",
        type=str,
        default=None,
        help="file with the test set (Excel or CSV). The structure (and property, if "
        "available) column names should be the same as the training set.",
    )

    args = parser.parse_args()
    if args.train_set and not args.train_prop:
        parser.error("--train_set requires --train_prop")
    if args.test_set and not args.train_set:
        parser.error("--test_set requires --train_set (the model must be trained)")
    if args.exd and args.train_set:
        parser.error("--exd cannot be combined with --train_set/--test_set")

    if os.path.exists(args.outdir):
        print(
            "The output directory {} already exists. The data may be "
            "overwritten".format(args.outdir)
        )
    else:
        os.makedirs(args.outdir)
        print("The output directory {} created".format(args.outdir))

    reb = Rebuilder(
        file=args.fileinput,
        folders=args.modeldir,
        desc_folder=args.descdir,
        ensemble=args.ensemble,
        score_threshold=args.threshold,
        exclude_descriptors=args.exd,
    )

    if args.save_rebuilder:
        reb.save_self(os.path.join(args.outdir, "rebuilder.pkl"))
        sys.exit(0)

    reb.rebuild(args.opd)
    if args.train_set:
        reb.train(args.train_set, args.train_prop, args.smiles_column)
    print("Model saved to", reb.save_model(args.outdir))

    if args.test_set:
        test_data = read_table(args.test_set)
        results = reb.apply(test_data, args.smiles_column)
        table = _predictions_table(
            test_data, results, args.smiles_column, args.train_prop
        )
        path = os.path.join(args.outdir, "test.predictions.csv")
        table.to_csv(path, index=False)
        print("Test set predictions saved to", path)


__all__ = ["Rebuilder", "read_table", "trial_parameters"]
