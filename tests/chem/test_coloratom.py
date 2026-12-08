"""Tests for coloratom helpers."""

import numpy as np
import pandas as pd
import pytest
from chython import smiles
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from doptools.chem.chem_features import ChythonCircus
from doptools.chem.coloratom import ColorAtom


def test_aromatize_replaces_star() -> None:
    """_aromatize lowercases neighbors around '*' and removes the star."""
    helper = ColorAtom()

    assert helper._aromatize("C*C") == "cc"


def test_only_atoms_strips_bond_symbols() -> None:
    """_only_atoms strips bond markers and wildcard symbols."""
    helper = ColorAtom()

    assert helper._only_atoms("C*-=#N") == "CN"


def test_isida2cgrtools_rewrites_symbols() -> None:
    """_isida2cgrtools performs replacements for CGR tools syntax."""
    helper = ColorAtom()

    assert helper._isida2cgrtools("1+2>3") == "1#[=>#]"


def test_frag2cgr_from_simple_fragment() -> None:
    """_frag2cgr returns a CGRContainer for simple fragments."""
    helper = ColorAtom()

    fragment = helper._frag2cgr("C")

    assert fragment.__class__.__name__ == "CGRContainer"
    assert str(fragment) == "C"


class _LinearModel:
    """Regression stand-in: prediction = 2 * a + 5 * b."""

    def predict(self, X):
        return 2 * X["a"].to_numpy() + 5 * X["b"].to_numpy()


class _ThresholdClassifier:
    """Classifier stand-in: class 1 if a >= 2, else 0 (b is irrelevant)."""

    def predict(self, X):
        return (X["a"].to_numpy() >= 2).astype(int)


def _helper(model, model_type: str) -> ColorAtom:
    helper = ColorAtom()
    helper.model = model
    helper.model_type = model_type
    helper.descriptors = np.array(["a", "b", "c"])
    return helper


def test_descriptor_weights_regression() -> None:
    """Weight = drop of the prediction when one occurrence is removed."""
    helper = _helper(_LinearModel(), "R")
    vector = pd.DataFrame([[3, 1, 0]], columns=["a", "b", "c"])
    assert helper._descriptor_weights(vector).tolist() == [2.0, 5.0, 0.0]


def test_descriptor_weights_classification() -> None:
    """Weight = 1 / smallest count change that flips the class."""
    helper = _helper(_ThresholdClassifier(), "C")
    vector = pd.DataFrame([[3, 1, 0]], columns=["a", "b", "c"])
    # a: 3 -> 1 flips the class (change of 2); b and c never flip it
    assert helper._descriptor_weights(vector).tolist() == [0.5, 0.0, 0.0]


def test_descriptor_weights_skip_non_structural_columns() -> None:
    helper = _helper(_LinearModel(), "R")
    helper.complex = True
    helper.structure_cols = ["mol"]
    helper.descriptors = np.array(["mol::a", "solvent::b"])
    vector = pd.DataFrame([[3, 1]], columns=["a", "b"])
    assert helper._descriptor_weights(vector).tolist() == [2.0, 0.0]


def test_atom_contributions_map_fragments_to_atoms() -> None:
    """Every atom of a matched fragment receives the fragment's weight."""
    mol = smiles("CCO")
    pipe = Pipeline(
        [("frag", ChythonCircus(0, 1)), ("model", LinearRegression())]
    ).fit([mol, smiles("CC"), smiles("CO"), smiles("OCCO")], [1.0, 0.5, 0.7, 1.5])
    helper = ColorAtom()
    helper.set_pipeline(pipe)

    weights = helper.calculate_atom_contributions(mol)[mol]
    assert set(weights) == {1, 2, 3}

    # Reference: sum of fragment weights over the atoms each fragment covers
    vector = helper.fragmentor.transform([mol])
    expected = {1: 0.0, 2: 0.0, 3: 0.0}
    for d, w in zip(helper.descriptors, helper._descriptor_weights(vector)):
        for mapping in smiles(d).get_mapping(mol):
            for a in set(mapping.values()):
                expected[a] += w
    assert weights == pytest.approx(expected)
