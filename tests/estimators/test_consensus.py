"""Tests for consensus module."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from doptools.estimators import consensus


def test_consensus_model_regression_outputs() -> None:
    """ConsensusModel aggregates predictions for regression pipelines."""
    X = pd.DataFrame({"x": [1, 2, 3, 4]})
    y = [1.0, 2.0, 3.0, 4.0]

    p1 = Pipeline([("model", DummyRegressor(strategy="mean"))])
    p2 = Pipeline([("model", DummyRegressor(strategy="median"))])
    p1.fit(X, y)
    p2.fit(X, y)

    model = consensus.ConsensusModel([p1, p2])
    result = model.predict(X)

    assert list(result.columns) == ["model1", "model2", "Pred.Avg.", "Pred.StD."]
    assert (result["Pred.Avg."] == 2.5).all()
    assert (result["Pred.StD."] == 0.0).all()


def test_consensus_model_avg_output() -> None:
    """ConsensusModel returns average-only output when requested."""
    X = pd.DataFrame({"x": [1, 2]})
    y = [1.0, 2.0]

    pipeline = Pipeline([("model", DummyRegressor(strategy="mean"))])
    pipeline.fit(X, y)

    model = consensus.ConsensusModel([pipeline])
    result = model.predict(X, output="avg")

    assert list(result.columns) == ["Pred.Avg.", "Pred.StD."]
    assert (result["Pred.StD."] == 0.0).all()


class _Constant(RegressorMixin, BaseEstimator):
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


class _ConstantClass(ClassifierMixin, BaseEstimator):
    def __init__(self, value: int = 0) -> None:
        self.value = value

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1, 2])
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


def test_consensus_std_is_over_model_predictions_only() -> None:
    """Predictions 1 and 3: mean 2, sample std sqrt(2) (not including the mean)."""
    X = pd.DataFrame({"x": [1, 2]})
    model = consensus.ConsensusModel(
        [Pipeline([("m", _Constant(1.0))]), Pipeline([("m", _Constant(3.0))])]
    ).fit(X, [0.0, 0.0])

    result = model.predict(X)
    assert (result["Pred.Avg."] == 2.0).all()
    assert np.allclose(result["Pred.StD."], np.sqrt(2))


@pytest.mark.parametrize("votes, expected", [((0, 0, 2), 0), ((2, 2, 0), 2), ((0, 2), 0)])
def test_consensus_classification_majority_vote(votes, expected) -> None:
    """Majority vote; a tie goes to the smallest label."""
    X = pd.DataFrame({"x": [1, 2]})
    model = consensus.ConsensusModel(
        [Pipeline([("m", _ConstantClass(v))]) for v in votes]
    ).fit(X, [0, 1])

    assert model.model_type == "C"
    assert model.predict(X)["Pred.Avg."].tolist() == [expected, expected]


def test_consensus_unknown_output_raises() -> None:
    X = pd.DataFrame({"x": [1, 2]})
    model = consensus.ConsensusModel([Pipeline([("m", _Constant(1.0))])]).fit(X, [0, 0])
    with pytest.raises(ValueError, match="Unknown output"):
        model.predict(X, output="foo")
