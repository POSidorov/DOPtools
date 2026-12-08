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
Settings of an optimization run, read from a sectioned JSON file::

    {
      "data":         {"folder": "descriptors", "format": "svm"},
      "output":       {"folder": "results"},
      "method":       "SVR",
      "optimization": {"ntrials": 100, "jobs": 4, "timeout": 60,
                       "threads_per_job": 1, "seed": null,
                       "earlystop": {"patience": 0, "leaders": 1}},
      "validation":   {"strategy": "kfold", "splits": 5, "repeats": 1,
                       "seed": null, "y_randomization": false}
    }

Validation strategies and their keys (see :mod:`doptools.optimizer.validation`);
every strategy also takes ``y_randomization`` (true/false):

* ``kfold``      – splits, repeats, seed
* ``stratified`` – splits, repeats, seed, bins (regression)
* ``holdout``    – test_fraction, repeats, stratify, bins, seed
* ``scaffold``   – splits, repeats, seed, structures_file, structure_column,
  property_column

``data.format`` is the format the preparer wrote the descriptor files in:
``svm``, ``csv`` or ``npz`` (sparse features, with the property read from the
preparer's ``<property>.structures.csv``).

Every key is optional except ``data.folder`` and ``output.folder``; missing
keys take the defaults below, unknown keys are an error (typos are not
silently ignored). New sections are added as dataclasses in
:class:`OptimizerSettings`; new validation strategies as dataclasses
registered in :data:`VALIDATION_STRATEGIES`.
"""

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional, Type

from doptools.optimizer.config import methods
from doptools.optimizer.preparer import DESCRIPTOR_FORMATS
from doptools.optimizer.validation import (
    VALIDATION_STRATEGIES,
    KFoldValidation,
    ValidationError,
)

SETTINGS_FILE = "optimizer_settings.json"


class SettingsError(ValidationError):
    """Invalid optimizer settings."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SettingsError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _from_dict(cls: Type[Any], values: Any, section: str) -> Any:
    """Builds the dataclass ``cls`` from ``values``, rejecting unknown keys."""
    _check(isinstance(values, dict), "'{}' must be a JSON object".format(section))
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    _check(
        not unknown,
        "Unknown key(s) in '{}': {}; allowed: {}".format(
            section, ", ".join(unknown), ", ".join(sorted(known))
        ),
    )
    return cls(**values)


def validation_from_dict(values: Any) -> Any:
    _check(isinstance(values, dict), "'validation' must be a JSON object")
    strategy = values.get("strategy", "kfold")
    _check(
        strategy in VALIDATION_STRATEGIES,
        "Unknown validation strategy '{}'; available: {}".format(
            strategy, ", ".join(VALIDATION_STRATEGIES)
        ),
    )
    return _from_dict(
        VALIDATION_STRATEGIES[strategy], dict(values, strategy=strategy), "validation"
    )


# ------------------------------------------------------------------- sections


@dataclass
class DataSettings:
    folder: Optional[str] = None
    format: str = "svm"

    def check(self) -> None:
        _check(bool(self.folder), "data.folder (descriptor folder) is required")
        _check(self.format in DESCRIPTOR_FORMATS,
               "data.format must be one of " + ", ".join(DESCRIPTOR_FORMATS))


@dataclass
class OutputSettings:
    folder: Optional[str] = None

    def check(self) -> None:
        _check(bool(self.folder), "output.folder is required")


@dataclass
class EarlyStopSettings:
    patience: int = 0  # 0 disables early stopping
    leaders: int = 1

    def check(self) -> None:
        _check(_is_int(self.patience) and self.patience >= 0,
               "optimization.earlystop.patience must be an integer >= 0")
        _check(_is_int(self.leaders) and self.leaders >= 1,
               "optimization.earlystop.leaders must be an integer >= 1")


@dataclass
class OptimizationSettings:
    ntrials: int = 100
    jobs: int = 1
    timeout: float = 60  # seconds; 0 disables it
    threads_per_job: int = 1
    seed: Optional[int] = None
    earlystop: EarlyStopSettings = field(default_factory=EarlyStopSettings)

    @classmethod
    def from_dict(cls, values: Any) -> "OptimizationSettings":
        _check(isinstance(values, dict), "'optimization' must be a JSON object")
        values = dict(values)
        earlystop = _from_dict(
            EarlyStopSettings, values.pop("earlystop", {}), "optimization.earlystop"
        )
        return _from_dict(cls, dict(values, earlystop=earlystop), "optimization")

    def check(self) -> None:
        _check(_is_int(self.ntrials) and self.ntrials >= 1,
               "optimization.ntrials must be an integer >= 1")
        _check(_is_int(self.jobs) and self.jobs >= 1,
               "optimization.jobs must be an integer >= 1")
        _check(isinstance(self.timeout, (int, float)) and not isinstance(
            self.timeout, bool) and self.timeout >= 0,
            "optimization.timeout must be a number >= 0")
        _check(_is_int(self.threads_per_job) and self.threads_per_job >= 1,
               "optimization.threads_per_job must be an integer >= 1")
        _check(self.seed is None or _is_int(self.seed),
               "optimization.seed must be an integer or null")
        self.earlystop.check()


@dataclass
class OptimizerSettings:
    data: DataSettings = field(default_factory=DataSettings)
    output: OutputSettings = field(default_factory=OutputSettings)
    method: str = "SVR"
    optimization: OptimizationSettings = field(default_factory=OptimizationSettings)
    validation: Any = field(default_factory=KFoldValidation)

    @classmethod
    def from_dict(cls, values: Any) -> "OptimizerSettings":
        _check(isinstance(values, dict), "The settings must be a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        _check(not unknown, "Unknown section(s): {}; allowed: {}".format(
            ", ".join(unknown), ", ".join(sorted(known))))
        return cls(
            data=_from_dict(DataSettings, values.get("data", {}), "data"),
            output=_from_dict(OutputSettings, values.get("output", {}), "output"),
            method=values.get("method", "SVR"),
            optimization=OptimizationSettings.from_dict(values.get("optimization", {})),
            validation=validation_from_dict(values.get("validation", {})),
        )

    @classmethod
    def from_file(cls, path: str) -> "OptimizerSettings":
        try:
            with open(path) as f:
                values = json.load(f)
        except json.JSONDecodeError as e:
            raise SettingsError("{} is not valid JSON: {}".format(path, e)) from None
        return cls.from_dict(values)

    def check(self) -> "OptimizerSettings":
        """Raises :class:`SettingsError` on the first invalid value."""
        self.data.check()
        self.output.check()
        _check(self.method in methods, "method must be one of " + ", ".join(methods))
        self.optimization.check()
        self.validation.check()
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")


def set_value(values: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """``set_value(d, "optimization.earlystop.patience", 5)`` on a nested dict."""
    *path, last = dotted_key.split(".")
    for key in path:
        values = values.setdefault(key, {})
    values[last] = value


__all__ = [
    "DataSettings",
    "EarlyStopSettings",
    "OptimizationSettings",
    "OptimizerSettings",
    "OutputSettings",
    "SETTINGS_FILE",
    "SettingsError",
    "set_value",
]
