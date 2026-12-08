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


import os
import pickle
import warnings
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from chython import smiles
from pandas import DataFrame
from scipy.sparse import csr_matrix, issparse, save_npz
from sklearn.datasets import dump_svmlight_file

from doptools.chem.chem_features import (
    ComplexFragmentor,
    PassThrough,
    fit_to_csr,
)
from doptools.chem.solvents import SolventVectorizer
from doptools.optimizer.config import get_raw_calculator

#: Formats the descriptor tables can be written in. ``npz`` is a sparse
#: SciPy matrix of the features alone; the property then comes from the
#: companion structures file (see :func:`write_structures`).
DESCRIPTOR_FORMATS = ("svm", "csv", "npz")

#: Suffix of the per-property file with the structures and the property,
#: written as ``<property>.structures.csv`` next to the descriptor folders.
STRUCTURES_SUFFIX = "structures.csv"
#: Suffix of the file that names the columns of a descriptor file that has no
#: room for them: see :func:`write_feature_names`.
FEATURES_SUFFIX = "features.csv"
#: The formats whose descriptor files do not carry the feature names, and for
#: which they are written next to the file instead. A csv file has them in
#: its header.
FORMATS_WITHOUT_NAMES = ("svm", "npz")

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=DeprecationWarning)


def _set_default(argument: List[Any], default_values: List[Any]) -> List[Any]:
    if len(argument) > 0:
        return list(set(argument))
    else:
        return default_values


def _enumerate_parameters(args: Any) -> Dict[str, Dict[str, Any]]:
    def _make_name(iterable: Iterable[Any]) -> str:
        return "_".join([str(i) for i in iterable])

    param_dict: Dict[str, Dict[str, Any]] = {}
    if args.morgan:
        for nb in _set_default(args.morgan_nBits, [1024]):
            for mr in _set_default(args.morgan_radius, [2]):
                param_dict[_make_name(("morgan", nb, mr))] = {"nBits": nb, "radius": mr}
    if args.morganfeatures:
        for nb in _set_default(args.morganfeatures_nBits, [1024]):
            for mr in _set_default(args.morganfeatures_radius, [2]):
                param_dict[_make_name(("morganfeatures", nb, mr))] = {
                    "nBits": nb,
                    "radius": mr,
                }
    if args.rdkfp:
        for nb in _set_default(args.rdkfp_nBits, [1024]):
            for rl in _set_default(args.rdkfp_length, [3]):
                param_dict[_make_name(("rdkfp", nb, rl))] = {"nBits": nb, "radius": rl}
    if args.rdkfplinear:
        for nb in _set_default(args.rdkfplinear_nBits, [1024]):
            for rl in _set_default(args.rdkfplinear_length, [3]):
                param_dict[_make_name(("rdkfplinear", nb, rl))] = {
                    "nBits": nb,
                    "radius": rl,
                }
    if args.layered:
        for nb in _set_default(args.layered_nBits, [1024]):
            for rl in _set_default(args.layered_length, [3]):
                param_dict[_make_name(("layered", nb, rl))] = {
                    "nBits": nb,
                    "radius": rl,
                }
    if args.avalon:
        for nb in _set_default(args.avalon_nBits, [1024]):
            param_dict[_make_name(("avalon", nb))] = {"nBits": nb}
    if args.torsion:
        for nb in _set_default(args.torsion_nBits, [1024]):
            param_dict[_make_name(("torsion", nb))] = {"nBits": nb}
    if args.atompairs:
        for nb in _set_default(args.atompairs_nBits, [1024]):
            param_dict[_make_name(("atompairs", nb))] = {"nBits": nb}
    if args.circus:
        # --cache_fragment_names is opt-in; see ChythonCircus.cache_names
        extra: Dict[str, Any] = (
            {"cache_names": True}
            if getattr(args, "cache_fragment_names", False)
            else {}
        )
        for lower in _set_default(args.circus_min, [1]):
            for upper in _set_default(args.circus_max, [2]):
                if int(lower) <= int(upper):
                    if args.onbond:
                        param_dict[_make_name(("circus_b", lower, upper))] = {
                            "lower": lower,
                            "upper": upper,
                            "on_bond": True,
                            **extra,
                        }
                    else:
                        param_dict[_make_name(("circus", lower, upper))] = {
                            "lower": lower,
                            "upper": upper,
                            **extra,
                        }
    if args.linear:
        for lower in _set_default(args.linear_min, [2]):
            for upper in _set_default(args.linear_max, [5]):
                if int(lower) <= int(upper):
                    param_dict[_make_name(("chyline", lower, upper))] = {
                        "lower": lower,
                        "upper": upper,
                    }
    # if args.mordred2d:
    #    param_dict[_make_name(('mordred2d',))] = {}
    return param_dict


def _pickle_descriptors(
    output_dir: str, fragmentor: Any, prop_name: str, desc_name: str
) -> None:
    fragmentor_name = os.path.join(output_dir, ".".join([prop_name, desc_name, "pkl"]))
    with open(fragmentor_name, "wb") as f:
        pickle.dump(fragmentor, f, pickle.HIGHEST_PROTOCOL)


def check_parameters(params: Any) -> None:
    if not params.input:
        raise ValueError("No input file.")
    if params.input.split(".")[-1] not in ("csv", "xls", "xlsx"):
        raise ValueError("The input file should be of CSV or Excel format.")
    for i, p in enumerate(params.property_col):
        if " " in p and len(params.property_names) < (i + 1):
            raise ValueError(
                f"Column name {p} contains spaces in the name.\n"
                "Please provide alternative names with --property_names option."
            )
    if params.property_names:
        if len(params.property_col) != len(params.property_names):
            raise ValueError(
                "The number of alternative names is not equal to the number of "
                "properties."
            )


def create_input(input_params: Dict[str, Any]) -> Dict[str, Any]:
    input_dict: Dict[str, Any] = {}
    structures: List[Any] = []

    if input_params["input_file"].endswith("csv"):
        data_table = pd.read_table(input_params["input_file"], sep=",")
    elif input_params["input_file"].endswith("xls") or input_params[
        "input_file"
    ].endswith("xlsx"):
        data_table = pd.read_excel(input_params["input_file"])
    else:
        raise ValueError(
            "Input file format not supported. Please use csv, xls or xlsx."
        )

    input_dict["structures"] = pd.DataFrame(
        columns=[input_params["structure_col"]] + input_params["concatenate"]
    )
    for col in [input_params["structure_col"]] + input_params["concatenate"]:
        structures = [smiles(m) for m in data_table[col]]
        if input_params["standardize"]:
            # this is magic, gives an error if done otherwise...
            for m in structures:
                try:
                    m.canonicalize(fix_tautomers=False)
                except Exception:
                    m.canonicalize(fix_tautomers=False)
        input_dict["structures"][col] = structures
    # input_dict['structures'] = structures

    # What the structures file reports: the standardized structures if they
    # were standardized, otherwise the input strings exactly as given, so
    # that the file can be matched against the input.
    input_dict["structure_smiles"] = pd.DataFrame(
        {
            col: (
                [str(m) for m in input_dict["structures"][col]]
                if input_params["standardize"]
                else data_table[col].astype(str).to_numpy()
            )
            for col in input_dict["structures"].columns
        }
    )

    if input_params["solvent"]:
        input_dict["solvents"] = data_table[input_params["solvent"]]

    if "passthrough" in input_params.keys() and input_params["passthrough"]:
        input_dict["passthrough"] = data_table[list(input_params["passthrough"])]

    for i, p in enumerate(input_params["property_col"]):
        y = data_table[p]
        # positions, not index labels: every consumer slices with .iloc
        indices = [int(i) for i in np.flatnonzero(pd.notnull(y).to_numpy())]
        if len(indices) < len(structures):
            print(
                f"'{p}' column warning: only {len(indices)} out of "
                f"{len(structures)} instances have the property."
            )
            print(
                "Molecules that don't have the property will be discarded from the "
                "set."
            )
            y = y.iloc[indices]
        y = np.array(y)

        if input_params["property_names"]:
            name = input_params["property_names"][i]
        else:
            name = p

        input_dict["prop" + str(i + 1)] = {
            "indices": indices,
            "property": y,
            "property_name": name,
        }
    return input_dict


def write_structures(
    folder: str,
    property_name: str,
    property_values: Any,
    structures: DataFrame,
) -> str:
    """
    Writes ``<property_name>.structures.csv`` into ``folder``: the property
    in the first column, followed by the structure column(s), one row per
    descriptor row and in the same order.

    The descriptor files hold features (and, for svm and csv, the property)
    but never the structures. This file is what lets the optimizer report the
    structures next to the predictions, and it is the only source of the
    property for the ``npz`` format, which stores the features alone.
    """
    os.makedirs(folder, exist_ok=True)
    table = DataFrame({property_name: np.asarray(property_values)})
    for col in structures.columns:
        table[col] = [str(m) for m in structures[col]]
    path = os.path.join(folder, ".".join([property_name, STRUCTURES_SUFFIX]))
    table.to_csv(path, index=False)
    return path


def write_feature_names(
    folder: str,
    property_name: str,
    desc_name: str,
    names: Iterable[Any],
    first_column: int = 0,
) -> str:
    """
    Writes ``<property_name>.<desc_name>.features.csv`` into ``folder``: the
    column number and the name of every feature, in column order.

    The ``npz`` and ``svm`` descriptor files hold numbers alone, so without
    this the names of the features exist only in the pickled calculator and a
    descriptor file cannot be read on its own. A ``csv`` file has them in its
    header already.

    ``first_column`` is where the numbering starts, so that the numbers match
    the file they describe: 0 for the columns of an ``npz`` matrix, 1 for the
    feature indices of an ``svm`` file, which are written one-based.
    """
    os.makedirs(folder, exist_ok=True)
    names = list(names)
    table = DataFrame(
        {
            "column": range(first_column, first_column + len(names)),
            "feature": [str(n) for n in names],
        }
    )
    path = os.path.join(
        folder, ".".join([property_name, desc_name, FEATURES_SUFFIX])
    )
    table.to_csv(path, index=False)
    return path


def output_structures(
    input_dict: Dict[str, Any], output_params: Dict[str, Any]
) -> List[str]:
    """
    Writes one structures file per property of ``input_dict`` (see
    :func:`write_structures`) into the output folder, and returns their paths.
    Only the molecules that have the property are written, in the order the
    descriptor rows are calculated in.
    """
    written: List[str] = []
    for k, d in input_dict.items():
        if k.startswith("prop"):
            written.append(
                write_structures(
                    output_params["output"],
                    d["property_name"],
                    d["property"],
                    input_dict["structure_smiles"].iloc[d["indices"]],
                )
            )
    return written


def calculate_descriptor_table(
    input_dict: Dict[str, Any],
    desc_name: str,
    descriptor_params: Dict[str, Any],
    out: str = "all",
    sparse: bool = False,
) -> Any:
    """
    Calculates the descriptor table of every property in ``input_dict``.

    With ``sparse``, the tables are SciPy CSR matrices built without ever
    materializing the dense table, which is what makes large sets of
    molecules fit in memory; the feature names are then in the calculator.
    """
    desc_type = desc_name.split("_")[0]
    result: Dict[str, Any] = {"name": desc_name, "type": desc_type}
    for k, d in input_dict.items():
        if k.startswith("prop"):
            base_column = list(input_dict["structures"].columns)[0]
            if (
                len(input_dict["structures"].columns) == 1
                and "solvents" not in input_dict.keys()
                and "passthrough" not in input_dict.keys()
            ):
                calculator = get_raw_calculator(desc_type, descriptor_params)
                # Slice before fitting: molecules without the property are
                # not part of the training set and must not contribute
                # features.
                data = input_dict["structures"][base_column].iloc[d["indices"]]
            else:
                calculators_dict = {}
                for c in input_dict["structures"].columns:
                    calculators_dict[c] = get_raw_calculator(
                        desc_type, descriptor_params
                    )
                input_table = input_dict["structures"]
                if "solvents" in input_dict.keys():
                    calculators_dict[input_dict["solvents"].name] = SolventVectorizer()
                    input_table = pd.concat(
                        [input_dict["structures"], input_dict["solvents"]], axis=1
                    )
                if "passthrough" in input_dict.keys():
                    if type(input_dict["passthrough"]) is not pd.DataFrame:
                        input_dict["passthrough"] = pd.DataFrame(
                            input_dict["passthrough"]
                        )
                    input_table = pd.concat(
                        [input_table, input_dict["passthrough"]], axis=1
                    )
                    calculators_dict["numerical"] = PassThrough(
                        column_names=list(input_dict["passthrough"])
                    )

                calculator = ComplexFragmentor(
                    associator=list((x, y) for x, y in calculators_dict.items()),
                    structure_columns=[base_column],
                )
                data = input_table.iloc[d["indices"]]

            # One pass over the molecules: fitting and transforming
            # separately makes the fragment calculators enumerate every
            # fragment twice.
            desc = (
                fit_to_csr(calculator, data)
                if sparse
                else calculator.fit_transform(data)
            )

            result[k] = {
                "calculator": calculator,
                "table": desc,
                "name": d["property_name"],
                "property": d["property"],
            }

    if out == "all":
        return result
    elif out in list(result.keys()):
        return result[out]
    else:
        raise ValueError("The return value is not in the result dictionary")


def output_descriptors(
    calculated_result: Dict[str, Any], output_params: Dict[str, Any]
) -> None:
    desc_name = calculated_result["name"]
    desc_type = calculated_result["type"]

    output_folder = output_params["output"]
    if output_params["separate"]:
        output_folder = os.path.join(output_folder, desc_type)
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
        # exist_ok helps when several processes try to create the folder at once
        print("The output directory {} created".format(output_folder))
    for k, d in calculated_result.items():
        if k.startswith("prop"):
            if output_params["pickle"]:
                _pickle_descriptors(
                    output_folder, d["calculator"], d["name"], desc_name
                )

            output_name = os.path.join(
                output_folder, ".".join([d["name"], desc_name, output_params["format"]])
            )

            table = d["table"]
            n_rows = table.shape[0] if issparse(table) else len(table)
            if n_rows != len(d["property"]):
                raise ValueError(
                    "{}: {} descriptor rows for {} property values".format(
                        d["name"], n_rows, len(d["property"])
                    )
                )

            if output_params["format"] in FORMATS_WITHOUT_NAMES:
                # The file itself has no header; the names go next to it.
                write_feature_names(
                    output_folder,
                    d["name"],
                    desc_name,
                    d["calculator"].get_feature_names(),
                    first_column=1 if output_params["format"] == "svm" else 0,
                )

            if output_params["format"] == "npz":
                # Features only, as a sparse matrix; the property is in the
                # companion <property>.structures.csv file.
                save_npz(
                    output_name,
                    table
                    if issparse(table)
                    else csr_matrix(np.asarray(table, dtype=float)),
                )
            elif output_params["format"] == "csv":
                # Both parts are concatenated by position: the property is a
                # plain array, so any other index on the table would align
                # against it and silently pair values with the wrong molecules.
                desc = pd.concat(
                    [
                        pd.Series(d["property"], name=d["name"]),
                        table.reset_index(drop=True),
                    ],
                    axis=1,
                    sort=False,
                )
                desc.to_csv(output_name, index=False)
            else:
                dump_svmlight_file(
                    table.astype(float),
                    d["property"],
                    output_name,
                    zero_based=False,
                )


def calculate_and_output(
    input_args: Tuple[Dict[str, Any], str, Dict[str, Any], Dict[str, Any]]
) -> None:
    inpt, desc, descriptor_params, output_params = input_args
    result = calculate_descriptor_table(
        inpt, desc, descriptor_params, sparse=output_params["format"] == "npz"
    )
    output_descriptors(result, output_params)


def create_output_dir(outdir: str) -> None:
    if os.path.exists(outdir):
        print(
            "The output directory {} already exists. The data may be "
            "overwritten".format(outdir)
        )
    else:
        os.makedirs(outdir)
        print("The output directory {} created".format(outdir))


__all__ = [
    "DESCRIPTOR_FORMATS",
    "STRUCTURES_SUFFIX",
    "FEATURES_SUFFIX",
    "FORMATS_WITHOUT_NAMES",
    "write_feature_names",
    "calculate_and_output",
    "calculate_descriptor_table",
    "check_parameters",
    "create_input",
    "create_output_dir",
    "output_descriptors",
    "output_structures",
    "write_structures",
]
