"""Tests for launch_optimizer CLI."""

import importlib
import json

import pandas as pd
import pytest

cli = importlib.import_module("doptools.cli.launch_optimizer")
SETTINGS_FILE = "optimizer_settings.json"


@pytest.fixture
def calls(monkeypatch):
    called = {}

    def fake_collect_data(datadir, method, fmt):
        called["collect"] = (datadir, method, fmt)
        return {"desc": [[1], [2]]}, pd.DataFrame({"y": [1.0, 2.0]})

    def fake_launch_study(x_dict, y, outdir, method, **kwargs):
        called["launch"] = dict(outdir=outdir, method=method, **kwargs)

    monkeypatch.setattr(cli, "collect_data", fake_collect_data)
    monkeypatch.setattr(cli, "launch_study", fake_launch_study)
    return called


def test_defaults_from_command_line(tmp_path, calls) -> None:
    out = tmp_path / "out"
    cli.launch_optimizer(["-d", str(tmp_path), "-o", str(out)])

    assert calls["collect"] == (str(tmp_path), "SVR", "svm")
    launch = dict(calls["launch"])
    validation = launch.pop("validation")
    assert launch == dict(
        outdir=str(out), method="SVR", ntrials=100, cv_splits=None, cv_repeats=None,
        jobs=1, tmout=60, earlystop=(0, 1), threads_per_job=1, seed=None,
        structures=None,
    )
    assert (validation.strategy, validation.splits, validation.repeats) == ("kfold", 5, 1)
    saved = json.loads((out / SETTINGS_FILE).read_text())
    # the drawn seed is saved, so the run's splits can be reproduced
    assert saved["validation"] == {
        "strategy": "kfold", "repeats": 1, "seed": validation.seed,
        "y_randomization": False, "splits": 5,
    }
    assert isinstance(validation.seed, int)
    assert saved["data"]["folder"] == str(tmp_path)


def test_config_file_with_command_line_override(tmp_path, calls) -> None:
    out = tmp_path / "out"
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({
        "data": {"folder": str(tmp_path), "format": "csv"},
        "output": {"folder": str(out)},
        "method": "RFR",
        "optimization": {"ntrials": 7, "jobs": 3, "seed": 1,
                         "earlystop": {"patience": 4}},
        "validation": {"strategy": "kfold", "splits": 3, "repeats": 2},
    }))
    cli.launch_optimizer(["-c", str(config), "--ntrials", "11", "--cv_splits", "4"])

    assert calls["collect"] == (str(tmp_path), "RFR", "csv")
    launch = calls["launch"]
    assert (launch["ntrials"], launch["jobs"], launch["seed"]) == (11, 3, 1)
    assert (launch["validation"].splits, launch["validation"].repeats) == (4, 2)
    assert launch["earlystop"] == (4, 1)
    saved = json.loads((out / SETTINGS_FILE).read_text())
    assert saved["optimization"]["ntrials"] == 11


def test_dump_config_is_a_valid_config(tmp_path, calls) -> None:
    dump = tmp_path / "dump.json"
    cli.launch_optimizer(["-d", "desc", "--jobs", "2", "--dump_config", str(dump)])
    assert "launch" not in calls
    values = json.loads(dump.read_text())
    assert values["optimization"]["jobs"] == 2
    assert values["data"]["folder"] == "desc" and values["output"]["folder"] is None

    cli.launch_optimizer(["-c", str(dump), "-o", str(tmp_path / "out")])
    assert calls["launch"]["jobs"] == 2


@pytest.mark.parametrize("settings, message", [
    ({"output": {"folder": "o"}}, "data.folder"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"}, "metod": "SVR"},
     "Unknown section"),
    ({"data": {"folder": "d", "fromat": "svm"}, "output": {"folder": "o"}},
     "Unknown key"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"},
      "validation": {"strategy": "bootstrap"}}, "Unknown validation strategy"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"},
      "validation": {"strategy": "holdout", "splits": 5}}, "Unknown key"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"},
      "validation": {"strategy": "holdout", "test_fraction": 1.5}}, "test_fraction"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"},
      "validation": {"strategy": "scaffold"}}, "structures_file"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"},
      "validation": {"splits": 1}}, "validation.splits"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"}, "method": "LGBM"},
     "method must be"),
    ({"data": {"folder": "d"}, "output": {"folder": "o"},
      "optimization": {"jobs": 0}}, "optimization.jobs"),
])
def test_invalid_settings_are_reported(tmp_path, calls, capsys, settings, message) -> None:
    config = tmp_path / "settings.json"
    config.write_text(json.dumps(settings))
    with pytest.raises(SystemExit):
        cli.launch_optimizer(["-c", str(config)])
    assert message in capsys.readouterr().err
    assert "launch" not in calls


def test_strategy_from_command_line_replaces_file_section(tmp_path, calls) -> None:
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({
        "data": {"folder": str(tmp_path)}, "output": {"folder": str(tmp_path / "o")},
        "validation": {"strategy": "kfold", "splits": 3},
    }))
    cli.launch_optimizer(["-c", str(config), "--validation", "holdout",
                          "--test_fraction", "0.25", "--cv_repeats", "7",
                          "--y_randomization"])
    v = calls["launch"]["validation"]
    assert (v.strategy, v.test_fraction, v.repeats) == ("holdout", 0.25, 7)
    assert v.y_randomization is True
