"""Tests for ad_estimators module."""

import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from doptools.chem.chem_features import ChythonCircus
from doptools.estimators import ad_estimators


def test_fragment_control_flags_new_fragments(smiles_list: list[str]) -> None:
    """FragmentControl flags molecules with unseen fragments."""
    pipeline = Pipeline(
        [
            ("frag", ChythonCircus(lower=0, upper=0, fmt="smiles")),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    train_smiles = smiles_list[:2]
    train_y = [1.0, 2.0]
    pipeline.fit(train_smiles, train_y)

    ad = ad_estimators.FragmentControl(pipeline)

    assert ad.predict([smiles_list[1]]) == [1]
    assert ad.predict([smiles_list[3]]) == [-1]


def test_bounding_box_predicts_on_training_set(smiles_list: list[str]) -> None:
    """BoundingBox returns 1 for samples within fitted bounds."""
    pipeline = Pipeline(
        [
            ("frag", ChythonCircus(lower=0, upper=0, fmt="smiles")),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    train_smiles = smiles_list[:3]
    train_y = [1.0, 2.0, 3.0]

    pipeline.fit(train_smiles, train_y)
    bbox = ad_estimators.BoundingBox(pipeline).fit(train_smiles, train_y)

    assert bbox.predict(smiles_list[:2]) == [1, 1]


def test_pipeline_with_ad_fragment_control_prediction(
    smiles_list: list[str],
) -> None:
    """PipelineWithAD returns predictions and AD flags."""
    pipeline = Pipeline(
        [
            ("frag", ChythonCircus(lower=0, upper=0, fmt="smiles")),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    train_smiles = smiles_list[:2]
    train_y = [1.0, 2.0]

    wrapper = ad_estimators.PipelineWithAD(pipeline, "FragmentControl")
    wrapper.fit(train_smiles, train_y)

    result = wrapper.predict([smiles_list[0]])

    assert list(result.columns) == ["Predicted", "AD"]
    assert result.iloc[0]["AD"] == 1


def test_pipeline_with_ad_bounding_box(smiles_list: list[str]) -> None:
    """PipelineWithAD works with BoundingBox (training samples are inside)."""
    pipeline = Pipeline(
        [
            ("frag", ChythonCircus(lower=0, upper=0, fmt="smiles")),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    wrapper = ad_estimators.PipelineWithAD(pipeline, "BoundingBox")
    wrapper.fit(smiles_list[:3], [1.0, 2.0, 3.0])

    result = wrapper.predict(smiles_list[:3])
    assert result["AD"].tolist() == [1, 1, 1]
    assert result["Predicted"].tolist() == [2.0, 2.0, 2.0]


def test_pipeline_with_ad_unknown_type_raises(smiles_list: list[str]) -> None:
    pipeline = Pipeline([("model", DummyRegressor())])
    with pytest.raises(ValueError, match="Unknown ad_type"):
        ad_estimators.PipelineWithAD(pipeline, "Foo")


def test_fragment_control_uses_positions_not_labels(smiles_list: list[str]) -> None:
    """A Series with a non-default index (e.g. a test subset) works."""
    import pandas as pd

    pipeline = Pipeline(
        [
            ("frag", ChythonCircus(lower=0, upper=0, fmt="smiles")),
            ("model", DummyRegressor(strategy="mean")),
        ]
    ).fit(smiles_list[:2], [1.0, 2.0])
    ad = ad_estimators.FragmentControl(pipeline)
    subset = pd.Series([smiles_list[1], smiles_list[3]], index=[10, 20])

    assert ad.predict(subset) == [1, -1]


def test_bounding_box_out_of_range(smiles_list: list[str]) -> None:
    """A sample with more atoms of a kind than any training one is outside."""
    pipeline = Pipeline(
        [
            ("frag", ChythonCircus(lower=0, upper=0, fmt="smiles")),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    bbox = ad_estimators.BoundingBox(pipeline).fit(["CCO", "CO"])

    assert bbox.predict(["CO", "CCCCCCO"]) == [1, -1]
