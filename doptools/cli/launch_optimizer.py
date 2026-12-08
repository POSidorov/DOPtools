#!/usr/bin/env python3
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

import argparse
import contextlib
import os
import warnings
from typing import Any, Dict, List, Optional

import optuna

from doptools.optimizer.config import methods
from doptools.optimizer.optimizer import (
    collect_data,
    collect_structures,
    launch_study,
)
from doptools.optimizer.settings import (
    DESCRIPTOR_FORMATS,
    SETTINGS_FILE,
    OptimizerSettings,
    set_value,
)
from doptools.optimizer.validation import VALIDATION_STRATEGIES, ValidationError

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=DeprecationWarning)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# command-line option -> settings key; an option given on the command line
# overrides the value from the --config file
OVERRIDES = {
    "datadir": "data.folder",
    "format": "data.format",
    "outdir": "output.folder",
    "method": "method",
    "ntrials": "optimization.ntrials",
    "jobs": "optimization.jobs",
    "timeout": "optimization.timeout",
    "threads_per_job": "optimization.threads_per_job",
    "seed": "optimization.seed",
    "earlystop_patience": "optimization.earlystop.patience",
    "earlystop_leaders": "optimization.earlystop.leaders",
    "validation": "validation.strategy",
    "cv_splits": "validation.splits",
    "cv_repeats": "validation.repeats",
    "validation_seed": "validation.seed",
    "y_randomization": "validation.y_randomization",
    "test_fraction": "validation.test_fraction",
    "stratify": "validation.stratify",
    "structures_file": "validation.structures_file",
    "structure_column": "validation.structure_column",
    "property_column": "validation.property_column",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Optuna optimizer",
        description=(
            "Optimizes the hyperparameters of ML method on given data, as well as "
            'selects the "best" descriptor space. Settings come from a JSON file '
            "(--config) and/or the options below; options given on the command "
            "line override the file. The settings used are saved as {} in the "
            "output directory.".format(SETTINGS_FILE)
        ),
    )
    parser.add_argument(
        "-c", "--config",
        help="JSON settings file (sections data, output, method, optimization, "
        "validation). See doptools/optimizer/settings.py or --dump_config.",
    )
    parser.add_argument(
        "--dump_config", metavar="FILE",
        help="Write the resulting settings (defaults + --config + options) to "
        "FILE and exit; a starting point for a settings file.",
    )

    data = parser.add_argument_group("data and output")
    data.add_argument("-d", "--datadir",
                      help="Directory with the descriptor files (data.folder).")
    data.add_argument("-f", "--format", choices=DESCRIPTOR_FORMATS,
                      help="Format of the descriptor files (data.format). "
                      "Default = svm.")
    data.add_argument("-o", "--outdir",
                      help="Output directory for the results (output.folder).")
    data.add_argument("-m", "--method", choices=list(methods),
                      help="ML algorithm to optimize (method). Default = SVR.")

    opt = parser.add_argument_group("optimization")
    opt.add_argument("--ntrials", type=int,
                     help="Number of hyperparameter sets to explore. Default = 100.")
    opt.add_argument("-j", "--jobs", type=int,
                     help="Worker processes evaluating trials in parallel. Each "
                     "attempt is logged to trials.jsonl as soon as it finishes. "
                     "Default = 1.")
    opt.add_argument("--timeout", type=float,
                     help="Per-trial timeout in sec; the worker of a trial that "
                     "exceeds it is killed and the trial recorded as pruned. "
                     "0 disables it. Default = 60.")
    opt.add_argument("--threads_per_job", type=int,
                     help="BLAS/OpenMP thread limit in each worker. Default = 1.")
    opt.add_argument("--seed", type=int, help="Seed of the TPE sampler.")
    opt.add_argument("--earlystop_patience", type=int,
                     help="Number of trials the best N solutions must not change "
                     "for early stopping. 0 (default) disables it.")
    opt.add_argument("--earlystop_leaders", type=int,
                     help="Number N of best solutions checked for early "
                     "stopping. Default = 1.")

    val = parser.add_argument_group(
        "validation",
        "kfold: repeated K-fold; stratified: repeated stratified K-fold (property "
        "bins for regression); holdout: repeated random train/test split; "
        "scaffold: repeated K-fold over Bemis-Murcko scaffolds. The splits are "
        "made once and shared by all trials (validation_splits.csv).",
    )
    val.add_argument("--validation", choices=list(VALIDATION_STRATEGIES),
                     help="Validation strategy (validation.strategy). "
                     "Default = kfold.")
    val.add_argument("--cv_splits", type=int,
                     help="Number of folds for kfold, stratified and scaffold "
                     "(validation.splits). Default = 5.")
    val.add_argument("--cv_repeats", type=int,
                     help="Number of repeats with different random splits "
                     "(validation.repeats). Default = 1 (5 for holdout).")
    val.add_argument("--validation_seed", type=int,
                     help="Seed of the splits (validation.seed). Default: drawn "
                     "at random and saved in " + SETTINGS_FILE + ".")
    val.add_argument("--y_randomization", action="store_const", const=True,
                     help="After the validation, run the folds of the first "
                     "repeat once more on shuffled property values; reported as "
                     "the y_randomization row of each trial's stats "
                     "(validation.y_randomization).")
    val.add_argument("--test_fraction", type=float,
                     help="Holdout: fraction of samples in the test set "
                     "(validation.test_fraction). Default = 0.2.")
    val.add_argument("--stratify", action="store_const", const=True,
                     help="Holdout: keep the class / property-bin proportions "
                     "(validation.stratify).")
    val.add_argument("--structures_file",
                     help="Scaffold: the preparer's input file with the "
                     "structures (validation.structures_file).")
    val.add_argument("--structure_column",
                     help="Scaffold: column with the SMILES "
                     "(validation.structure_column). Default = SMILES.")
    val.add_argument("--property_column",
                     help="Scaffold: property column in the structures file, if "
                     "named differently from the descriptor files "
                     "(validation.property_column).")
    return parser


def resolve_settings(args: argparse.Namespace) -> OptimizerSettings:
    """Defaults, then the --config file, then the command-line options."""
    values: Dict[str, Any] = {}
    if args.config:
        values = OptimizerSettings.from_file(args.config).to_dict()
        strategy = values["validation"]["strategy"]
        if args.validation is not None and args.validation != strategy:
            # another strategy has other keys: start its section afresh
            values["validation"] = {}
    for option, key in OVERRIDES.items():
        value = getattr(args, option)
        if value is not None:
            set_value(values, key, value)
    return OptimizerSettings.from_dict(values)


def launch_optimizer(argv: Optional[List[str]] = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        settings = resolve_settings(args)
        if args.dump_config:
            settings.save(args.dump_config)
            print("Settings written to {}".format(args.dump_config))
            return
        settings.check()
    except (ValidationError, OSError) as e:  # includes SettingsError
        parser.error(str(e))

    outdir = settings.output.folder
    if os.path.exists(outdir):
        print(
            "The output directory {} already exists. The data may be "
            "overwritten".format(outdir)
        )
    else:
        os.makedirs(outdir)
        print("The output directory {} created".format(outdir))
    settings.validation.resolve_seed()  # saved settings reproduce the splits
    settings.save(os.path.join(outdir, SETTINGS_FILE))

    x_dict, y = collect_data(settings.data.folder, settings.method, settings.data.format)
    # The structures, if the preparer wrote them, go next to the predictions
    structures = (
        collect_structures(settings.data.folder, y.columns[0])
        if len(y.columns)
        else None
    )

    opt = settings.optimization
    try:
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            launch_study(
                x_dict,
                y,
                outdir,
                settings.method,
                ntrials=opt.ntrials,
                cv_splits=None,
                cv_repeats=None,
                jobs=opt.jobs,
                tmout=opt.timeout,
                earlystop=(opt.earlystop.patience, opt.earlystop.leaders),
                threads_per_job=opt.threads_per_job,
                seed=opt.seed,
                validation=settings.validation,
                structures=structures,
            )
    except ValidationError as e:  # the splits do not fit the data
        parser.error(str(e))
