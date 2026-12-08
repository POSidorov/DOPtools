"""Tests for preparer module."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse, load_npz

from doptools.optimizer import preparer


def test_set_default_returns_defaults() -> None:
    """_set_default returns defaults when no argument values are provided."""
    assert preparer._set_default([], [1, 2]) == [1, 2]


def test_enumerate_parameters_rdkfp_linear() -> None:
    """_enumerate_parameters includes selected descriptor settings."""
    args_dict = {
        "rdkfp": True,
        "rdkfp_nBits": [16],
        "rdkfp_length": [2],
        "rdkfplinear": False,
        "rdkfplinear_nBits": [],
        "rdkfplinear_length": [],
        "layered": False,
        "layered_nBits": [],
        "layered_length": [],
        "avalon": False,
        "avalon_nBits": [],
        "torsion": False,
        "torsion_nBits": [],
        "atompairs": False,
        "atompairs_nBits": [],
        "circus": False,
        "circus_min": [],
        "circus_max": [],
        "onbond": False,
        "linear": True,
        "linear_min": [2],
        "linear_max": [2],
    }
    for key, value in {
        "m" + "organ": False,
        "m" + "organ_nBits": [],
        "m" + "organ_radius": [],
        "m" + "organfeatures": False,
        "m" + "organfeatures_nBits": [],
        "m" + "organfeatures_radius": [],
    }.items():
        args_dict[key] = value
    args = SimpleNamespace(**args_dict)

    params = preparer._enumerate_parameters(args)

    assert "rdkfp_16_2" in params
    assert "chyline_2_2" in params


def test_check_parameters_errors() -> None:
    """check_parameters validates input arguments."""
    args = SimpleNamespace(input="", property_col=[], property_names=[])
    with pytest.raises(ValueError, match="No input file"):
        preparer.check_parameters(args)

    args = SimpleNamespace(input="data.txt", property_col=[], property_names=[])
    with pytest.raises(ValueError, match="input file should be of CSV or Excel format"):
        preparer.check_parameters(args)

    args = SimpleNamespace(
        input="data.csv",
        property_col=["Bad Name"],
        property_names=[],
    )
    with pytest.raises(ValueError, match="contains spaces"):
        preparer.check_parameters(args)

    args = SimpleNamespace(
        input="data.csv",
        property_col=["p1", "p2"],
        property_names=["p1"],
    )
    with pytest.raises(ValueError, match="number of alternative names"):
        preparer.check_parameters(args)


def test_create_input_from_csv(
    tmp_path,
    smiles_list: list[str],
) -> None:
    """create_input loads structures and properties from CSV."""
    data = pd.DataFrame(
        {
            "SMILES": smiles_list[:3],
            "prop": [1.0, np.nan, 3.0],
        }
    )
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)

    input_dict = preparer.create_input(
        {
            "input_file": str(path),
            "structure_col": "SMILES",
            "concatenate": [],
            "standardize": False,
            "property_col": ["prop"],
            "property_names": [],
            "solvent": "",
        }
    )

    prop_info = input_dict["prop1"]

    assert prop_info["property_name"] == "prop"
    assert prop_info["indices"] == [0, 2]
    assert prop_info["property"].tolist() == [1.0, 3.0]


def test_calculate_descriptor_table_rdkfp(
    tmp_path,
    smiles_list: list[str],
) -> None:
    """calculate_descriptor_table returns a descriptor table for each property."""
    data = pd.DataFrame(
        {
            "SMILES": smiles_list[:3],
            "prop": [1.0, 2.0, 3.0],
        }
    )
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)

    input_dict = preparer.create_input(
        {
            "input_file": str(path),
            "structure_col": "SMILES",
            "concatenate": [],
            "standardize": False,
            "property_col": ["prop"],
            "property_names": [],
            "solvent": "",
        }
    )

    result = preparer.calculate_descriptor_table(
        input_dict,
        "rdkfp_16_2",
        {"nBits": 16, "radius": 2},
    )

    table = result["prop1"]["table"]
    assert table.shape == (3, 16)
    assert list(table.columns) == [str(i) for i in range(16)]


def test_output_descriptors_csv(tmp_path, smiles_list: list[str]) -> None:
    """output_descriptors writes descriptor CSV files."""
    data = pd.DataFrame(
        {
            "SMILES": smiles_list[:2],
            "prop": [1.0, 2.0],
        }
    )
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)

    input_dict = preparer.create_input(
        {
            "input_file": str(path),
            "structure_col": "SMILES",
            "concatenate": [],
            "standardize": False,
            "property_col": ["prop"],
            "property_names": [],
            "solvent": "",
        }
    )
    result = preparer.calculate_descriptor_table(
        input_dict,
        "rdkfp_8_2",
        {"nBits": 8, "radius": 2},
    )

    output_params = {
        "output": str(tmp_path / "out"),
        "separate": False,
        "format": "csv",
        "pickle": False,
    }

    preparer.output_descriptors(result, output_params)

    output_file = tmp_path / "out" / "prop.rdkfp_8_2.csv"
    assert output_file.exists()
    written = pd.read_csv(output_file)
    assert written.columns[0] == "prop"


def _complex_input(tmp_path, data: pd.DataFrame) -> dict:
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    return preparer.create_input(
        {
            "input_file": str(path),
            "structure_col": "SMILES",
            "concatenate": [],
            "standardize": False,
            "property_col": ["prop"],
            "property_names": ["p"],
            "solvent": "",
            "passthrough": ["num"],
        }
    )


def test_create_input_indices_are_positions(tmp_path) -> None:
    """The indices are used with .iloc, so they must be positions."""
    data = pd.DataFrame(
        {"SMILES": ["CCO", "CCN", "c1ccccc1O"], "prop": [1.0, np.nan, 3.0],
         "num": [1.0, 2.0, 3.0]}
    )
    assert _complex_input(tmp_path, data)["prop1"]["indices"] == [0, 2]


def test_complex_descriptors_stay_aligned_with_the_property(tmp_path) -> None:
    """
    With a numerical column and molecules missing the property, every written
    row must carry its own property and its own numerical value.
    """
    data = pd.DataFrame(
        {
            "SMILES": ["CCO", "CCN", "c1ccccc1O", "CC(=O)O", "CCCl"],
            "prop": [1.0, np.nan, 3.0, np.nan, 5.0],
            "num": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    input_dict = _complex_input(tmp_path, data)
    result = preparer.calculate_descriptor_table(
        input_dict, "morgan_16_2", {"nBits": 16, "radius": 2}
    )
    assert len(result["prop1"]["table"]) == 3  # fitted on the kept rows only

    out = tmp_path / "out"
    preparer.output_descriptors(
        result,
        {"output": str(out), "separate": False, "format": "csv", "pickle": False},
    )
    table = pd.read_csv(out / "p.morgan_16_2.csv")

    kept = data.dropna(subset=["prop"]).reset_index(drop=True)
    assert len(table) == len(kept)
    assert not table.isna().any().any()
    assert table["p"].tolist() == kept["prop"].tolist()
    numerical = [c for c in table.columns if c.endswith("::num")][0]
    assert table[numerical].tolist() == kept["num"].tolist()


def test_output_descriptors_rejects_a_row_count_mismatch(tmp_path) -> None:
    """A mismatch is an error, not a silently misaligned file."""
    result = {
        "name": "morgan_16_2",
        "type": "morgan",
        "prop1": {
            "calculator": None,
            "table": pd.DataFrame(np.zeros((3, 2))),
            "name": "p",
            "property": np.array([1.0, 2.0]),
        },
    }
    with pytest.raises(ValueError, match="2 property values"):
        preparer.output_descriptors(
            result,
            {"output": str(tmp_path), "separate": False, "format": "csv",
             "pickle": False},
        )


def test_npz_output_writes_the_features_alone(tmp_path) -> None:
    """The npz file is the sparse feature matrix, without the property."""
    data = pd.DataFrame(
        {"SMILES": ["CCO", "CCN", "c1ccccc1O"], "prop": [1.0, 2.0, 3.0],
         "num": [10.0, 20.0, 30.0]}
    )
    input_dict = _complex_input(tmp_path, data)
    result = preparer.calculate_descriptor_table(
        input_dict, "morgan_16_2", {"nBits": 16, "radius": 2}, sparse=True
    )
    table = result["prop1"]["table"]
    assert issparse(table) and table.shape[0] == 3

    out = tmp_path / "out"
    preparer.output_descriptors(
        result,
        {"output": str(out), "separate": False, "format": "npz", "pickle": False},
    )
    written = load_npz(out / "p.morgan_16_2.npz")

    assert written.shape == table.shape
    assert (written.toarray() == table.toarray()).all()


def test_sparse_and_dense_descriptor_tables_are_equal(tmp_path) -> None:
    """sparse=True changes how the table is built, not what is in it."""
    data = pd.DataFrame(
        {"SMILES": ["CCO", "CCN", "c1ccccc1O"], "prop": [1.0, np.nan, 3.0],
         "num": [10.0, 20.0, 30.0]}
    )
    input_dict = _complex_input(tmp_path, data)
    params = (input_dict, "circus_0_2", {"lower": 0, "upper": 2})

    dense = preparer.calculate_descriptor_table(*params)["prop1"]["table"]
    sparse = preparer.calculate_descriptor_table(*params, sparse=True)["prop1"]["table"]

    assert (sparse.toarray() == dense.to_numpy()).all()


def test_output_structures_holds_the_property_and_the_structures(tmp_path) -> None:
    """
    One row per descriptor row, in the same order, with the input SMILES as
    they were given.
    """
    data = pd.DataFrame(
        {"SMILES": ["CCCO", "CCN", "c1ccccc1O"], "prop": [1.0, np.nan, 3.0],
         "num": [10.0, 20.0, 30.0]}
    )
    input_dict = _complex_input(tmp_path, data)

    written = preparer.output_structures(input_dict, {"output": str(tmp_path)})

    assert written == [str(tmp_path / "p.structures.csv")]
    table = pd.read_csv(written[0])
    assert list(table.columns) == ["p", "SMILES"]
    # the molecules without the property are left out, as in the descriptors
    assert table["p"].tolist() == [1.0, 3.0]
    assert table["SMILES"].tolist() == ["CCCO", "c1ccccc1O"]


def test_output_structures_reports_standardized_structures(tmp_path) -> None:
    """With --standardize the file holds the structures as calculated."""
    path = tmp_path / "data.csv"
    pd.DataFrame({"SMILES": ["CCCO"], "prop": [1.0]}).to_csv(path, index=False)
    input_dict = preparer.create_input(
        {
            "input_file": str(path),
            "structure_col": "SMILES",
            "concatenate": [],
            "standardize": True,
            "property_col": ["prop"],
            "property_names": ["p"],
            "solvent": "",
        }
    )

    written = preparer.output_structures(input_dict, {"output": str(tmp_path)})

    smiles = pd.read_csv(written[0])["SMILES"].tolist()
    assert smiles == [str(m) for m in input_dict["structures"]["SMILES"]]


def _descriptors(tmp_path, fmt: str):
    data = pd.DataFrame(
        {"SMILES": ["CCO", "CCN", "c1ccccc1O"], "prop": [1.0, 2.0, 3.0],
         "num": [10.0, 20.0, 30.0]}
    )
    input_dict = _complex_input(tmp_path, data)
    result = preparer.calculate_descriptor_table(
        input_dict, "morgan_16_2", {"nBits": 16, "radius": 2}, sparse=fmt == "npz"
    )
    out = tmp_path / "out"
    preparer.output_descriptors(
        result,
        {"output": str(out), "separate": False, "format": fmt, "pickle": False},
    )
    return out, result["prop1"]["calculator"].get_feature_names()


@pytest.mark.parametrize(
    "fmt,first", [("npz", 0), ("svm", 1)], ids=["npz", "svm"]
)
def test_feature_names_are_written_next_to_a_headerless_file(
    tmp_path, fmt: str, first: int
) -> None:
    """npz and svm hold numbers alone, so the names go in their own file."""
    out, names = _descriptors(tmp_path, fmt)

    written = out / ("p.morgan_16_2." + preparer.FEATURES_SUFFIX)
    assert written.exists()
    table = pd.read_csv(written)
    assert list(table.columns) == ["column", "feature"]
    assert table["feature"].tolist() == [str(n) for n in names]
    # the numbering matches the file it describes: svm indices are one-based
    assert table["column"].tolist() == list(range(first, first + len(names)))


def test_no_feature_names_file_for_csv(tmp_path) -> None:
    """A csv descriptor file has the names in its header already."""
    out, _ = _descriptors(tmp_path, "csv")

    assert not (out / ("p.morgan_16_2." + preparer.FEATURES_SUFFIX)).exists()


def test_feature_names_file_keeps_the_column_order(tmp_path) -> None:
    """The order in the file is the column order of the matrix."""
    out, names = _descriptors(tmp_path, "npz")
    written = out / ("p.morgan_16_2." + preparer.FEATURES_SUFFIX)

    table = pd.read_csv(written)
    assert table["column"].is_monotonic_increasing
    assert len(table) == load_npz(out / "p.morgan_16_2.npz").shape[1]


def test_write_feature_names_quotes_awkward_names(tmp_path) -> None:
    """A passthrough column name may contain a comma; csv must survive it."""
    path = preparer.write_feature_names(
        str(tmp_path), "p", "circus_0_1", ["C", "a,b", 'say "hi"']
    )

    assert pd.read_csv(path)["feature"].tolist() == ["C", "a,b", 'say "hi"']
