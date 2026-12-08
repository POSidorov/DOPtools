"""Tests for chem_features module."""

import pandas as pd
import pandas.testing as pdt
import pytest
from chython import smiles as chython_smiles

from doptools.chem.chem_features import (
    ChythonCircus,
    ChythonLinear,
    ComplexFragmentor,
    Fingerprinter,
    PassThrough,
    fit_to_csr,
    to_csr,
    verify_name_cache,
)
from tests.conftest import (
    CHEM_CHYLINE_UPPER,
    CHEM_CIRCUS_UPPER,
    CHEM_EXPECTED_DIR,
    CHEM_LAYERED_RADIUS,
    CHEM_NBITS,
    CHEM_RDKFP_RADIUS,
)


@pytest.mark.parametrize("upper", CHEM_CIRCUS_UPPER)
def test_chython_circus_counts_basic(
    smiles_list: list[str],
    upper: int,
) -> None:
    """ChythonCircus produces non-empty feature tables for radius ranges."""
    smiles = smiles_list
    calculator = ChythonCircus(lower=0, upper=upper, fmt="smiles")

    result = calculator.fit_transform(smiles)

    expected = pd.read_csv(CHEM_EXPECTED_DIR / f"circus_lower0_upper{upper}.csv")

    pdt.assert_frame_equal(result.reset_index(drop=True), expected)


@pytest.mark.parametrize("upper", CHEM_CHYLINE_UPPER)
def test_chython_linear_counts_basic(
    smiles_list: list[str],
    upper: int,
) -> None:
    """ChythonLinear produces feature tables across fragment lengths."""
    smiles = smiles_list
    calculator = ChythonLinear(lower=0, upper=upper, fmt="smiles")

    result = calculator.fit_transform(smiles)

    expected = pd.read_csv(CHEM_EXPECTED_DIR / f"chyline_lower0_upper{upper}.csv")

    pdt.assert_frame_equal(result.reset_index(drop=True), expected, check_dtype=False)


@pytest.mark.parametrize("n_bits", CHEM_NBITS)
@pytest.mark.parametrize("radius", CHEM_RDKFP_RADIUS)
def test_fingerprinter_transform_rdkfp(
    smiles_list: list[str],
    n_bits: int,
    radius: int,
) -> None:
    """Fingerprinter returns a feature table with the expected shape."""
    calculator = Fingerprinter(fp_type="rdkfp", nBits=n_bits, radius=radius)
    result = calculator.transform(smiles_list)

    expected = pd.read_csv(
        CHEM_EXPECTED_DIR / f"rdkfp_nbits{n_bits}_radius{radius}.csv"
    )

    pdt.assert_frame_equal(result.reset_index(drop=True), expected, check_dtype=False)


@pytest.mark.parametrize("n_bits", CHEM_NBITS)
@pytest.mark.parametrize("radius", CHEM_LAYERED_RADIUS)
def test_fingerprinter_transform_layered(
    smiles_list: list[str],
    n_bits: int,
    radius: int,
) -> None:
    """Layered fingerprints accept radius parameters and nBits."""
    calculator = Fingerprinter(fp_type="layered", nBits=n_bits, radius=radius)
    result = calculator.transform(smiles_list)

    expected = pd.read_csv(
        CHEM_EXPECTED_DIR / f"layered_nbits{n_bits}_radius{radius}.csv"
    )

    pdt.assert_frame_equal(result.reset_index(drop=True), expected, check_dtype=False)


@pytest.mark.parametrize("fp_type", ["unknown", "invalid", "badfp"])
def test_fingerprinter_unknown_type_raises(fp_type: str) -> None:
    """Fingerprinter rejects unknown fingerprint types."""
    with pytest.raises(KeyError):
        Fingerprinter(fp_type=fp_type, nBits=128, radius=2)


def test_pass_through_numeric_dataframe() -> None:
    """PassThrough returns numeric columns unchanged."""
    data = pd.DataFrame({"a": [1.0, 2.0], "b": [3.5, 4.5]})
    calculator = PassThrough(["a", "b"])

    result = calculator.transform(data)

    assert result.equals(data[["a", "b"]])


def test_pass_through_rejects_non_numeric() -> None:
    """PassThrough raises for non-numeric values when check is enabled."""
    data = pd.DataFrame({"a": [1.0, "bad"], "b": [3.5, 4.5]})
    calculator = PassThrough(["a", "b"])

    with pytest.raises(ValueError, match=r"Non numerical value\(s\) provided"):
        calculator.transform(data)


@pytest.mark.parametrize("n_bits", CHEM_NBITS)
@pytest.mark.parametrize("radius", CHEM_RDKFP_RADIUS)
def test_complex_fragmentor_combines_structure_and_numeric(
    smiles_list: list[str],
    numeric_values: list[int],
    n_bits: int,
    radius: int,
) -> None:
    """ComplexFragmentor concatenates structural and numeric features."""
    data = pd.DataFrame(
        {"mol": smiles_list, "num": numeric_values},
    )
    fragmentor = ComplexFragmentor(
        associator=[
            ("mol", Fingerprinter(fp_type="rdkfp", nBits=n_bits, radius=radius)),
            ("numerical", PassThrough(["num"])),
        ],
        structure_columns=["mol"],
    )

    fragmentor.fit(data)
    result = fragmentor.transform(data)

    expected = pd.read_csv(
        CHEM_EXPECTED_DIR / f"complex_rdkfp_nbits{n_bits}_radius{radius}.csv"
    )

    pdt.assert_frame_equal(result.reset_index(drop=True), expected, check_dtype=False)


def test_circus_counts_each_atom_set_once() -> None:
    """The same atoms reached from different centers/radii count once."""
    # Propane: "CC" comes from two different atom pairs -> 2 occurrences.
    # Atom 2 at radius 1 and atoms 1/3 at radius 2 all cover {1, 2, 3} -> 1.
    calc = ChythonCircus(0, 2, fmt="smiles").fit(["CCC"])
    counts = calc.transform(["CCC"]).iloc[0]
    assert counts["C"] == 3
    assert counts["CC"] == 2
    assert counts["CCC"] == 1


def test_circus_counts_each_atom_set_once_on_bonds() -> None:
    # Ethane on bonds: radius 0 and radius 1 of the only bond are both {1, 2}.
    calc = ChythonCircus(0, 1, on_bond=True, fmt="smiles").fit(["CC"])
    assert calc.transform(["CC"]).iloc[0].to_dict() == {"CC": 1}


def test_circus_transform_unknown_and_empty() -> None:
    calc = ChythonCircus(0, 1, fmt="smiles").fit(["CCO"])
    result = calc.transform(["N#N"])  # no known fragment
    assert list(result.columns) == calc.feature_names
    assert (result.to_numpy() == 0).all()
    assert calc.transform([]).shape == (0, len(calc.feature_names))


def test_chython_circus_nonhash_is_deprecated() -> None:
    from doptools.chem.chem_features import ChythonCircusNonhash

    with pytest.warns(FutureWarning, match="deprecated"):
        ChythonCircusNonhash(0, 1)


def test_complex_fragmentor_transform_of_a_subset() -> None:
    """
    A slice of the input gives exactly its own rows: the sub-calculators index
    their blocks differently, which used to make concat invent rows.
    """
    data = pd.DataFrame(
        {
            "mol": ["CCO", "CCN", "c1ccccc1O", "CC(=O)O"],
            "num": [300.0, 310.0, 320.0, 330.0],
        }
    )
    fragmentor = ComplexFragmentor(
        associator=[
            ("mol", ChythonCircus(0, 1, fmt="smiles")),
            ("numerical", PassThrough(["num"])),
        ],
        structure_columns=["mol"],
    ).fit(data)
    full = fragmentor.transform(data)

    for rows in ([1, 3], [2], [3, 0], [0, 1, 2, 3]):
        result = fragmentor.transform(data.iloc[rows])
        assert len(result) == len(rows)
        assert list(result.index) == list(range(len(rows)))
        assert not result.isna().any().any()
        # every row equals the same row of the full table
        pdt.assert_frame_equal(
            result.reset_index(drop=True),
            full.iloc[rows].reset_index(drop=True),
            check_dtype=False,
        )


SPARSE_CALCULATORS = [
    ChythonCircus(lower=0, upper=2, fmt="smiles"),
    ChythonLinear(lower=2, upper=4, fmt="smiles"),
    Fingerprinter(fp_type="morgan", nBits=64, radius=2),
    Fingerprinter(fp_type="avalon", nBits=64),
    Fingerprinter(fp_type="layered", nBits=64, radius=3),
]


@pytest.mark.parametrize(
    "calculator", SPARSE_CALCULATORS, ids=lambda c: c.short_name
)
def test_transform_csr_matches_transform(smiles_list: list[str], calculator) -> None:
    """The sparse table holds exactly the values of the dense one."""
    calculator.fit(smiles_list)

    dense = calculator.transform(smiles_list)
    sparse = calculator.transform_csr(smiles_list)

    assert sparse.shape == dense.shape
    assert (sparse.toarray() == dense.to_numpy()).all()


def test_complex_fragmentor_transform_csr_matches_transform(
    smiles_list: list[str],
) -> None:
    """Sparse blocks, including the numerical ones, stack in feature order."""
    data = pd.DataFrame(
        {
            "SMILES": smiles_list,
            "num": [float(i) for i in range(len(smiles_list))],
        }
    )
    fragmentor = ComplexFragmentor(
        associator=[
            ("SMILES", ChythonCircus(lower=0, upper=2, fmt="smiles")),
            ("numerical", PassThrough(["num"])),
        ],
        structure_columns=["SMILES"],
    ).fit(data)

    for rows in ([0, 2], [1], list(range(len(smiles_list)))):
        subset = data.iloc[rows]
        dense = fragmentor.transform(subset)
        sparse = fragmentor.transform_csr(subset)
        assert sparse.shape == dense.shape
        assert (sparse.toarray() == dense.to_numpy()).all()


def test_to_csr_falls_back_to_the_dense_transform() -> None:
    """A transformer without transform_csr is converted, not rejected."""

    class Plain:
        def transform(self, x):
            return pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 2.0]})

    assert to_csr(Plain(), None).toarray().tolist() == [[1.0, 0.0], [0.0, 2.0]]


def test_pass_through_transform_csr() -> None:
    """The numerical columns go through the inherited sparse conversion."""
    frame = pd.DataFrame({"num": [1.0, 0.0, 3.0]})

    sparse = PassThrough(["num"]).fit(frame).transform_csr(frame)

    assert sparse.toarray().ravel().tolist() == [1.0, 0.0, 3.0]


@pytest.mark.parametrize("upper", [0, 2, 3])
@pytest.mark.parametrize("on_bond", [False, True])
def test_circus_spheres_match_the_library(
    smiles_list: list[str], upper: int, on_bond: bool
) -> None:
    """
    The atom sets are walked here instead of by chython, once per center
    rather than once per center and radius; they must stay the same sets.
    """
    calc = ChythonCircus(0, upper, on_bond=on_bond, fmt="smiles")
    for text in smiles_list:
        mol = chython_smiles(text)
        for center, shells in calc._spheres(mol):
            for radius in range(upper + 1):
                expected = mol.augmented_substructure(center, deep=radius)
                assert shells[radius] == frozenset(n for n, _ in expected.atoms())


@pytest.mark.parametrize("upper", [1, 3])
def test_circus_fragments_are_deduplicated(smiles_list: list[str], upper: int) -> None:
    """Every distinct set of atoms is cut out exactly once per molecule."""
    calc = ChythonCircus(0, upper, fmt="smiles")
    for text in smiles_list:
        atom_sets = [atoms for atoms, _ in calc._fragments(chython_smiles(text))]
        assert len(atom_sets) == len(set(atom_sets))


@pytest.mark.parametrize(
    "calculator",
    [
        ChythonCircus(lower=0, upper=2, fmt="smiles"),
        ChythonCircus(lower=1, upper=3, fmt="smiles"),
        ChythonCircus(lower=0, upper=1, on_bond=True, fmt="smiles"),
    ],
    ids=lambda c: c.short_name,
)
def test_circus_fit_transform_matches_fit_then_transform(
    smiles_list: list[str], calculator
) -> None:
    """One pass must give exactly what two passes gave."""
    one = calculator.fit_transform(smiles_list)
    sparse = calculator.fit_transform_csr(smiles_list)

    two = calculator.fit(smiles_list).transform(smiles_list)

    pdt.assert_frame_equal(one, two)
    assert list(one.columns) == calculator.feature_names
    assert (sparse.toarray() == two.to_numpy()).all()


def test_complex_fragmentor_fit_transform_matches_fit_then_transform(
    smiles_list: list[str],
) -> None:
    """The same for the blocks of a ComplexFragmentor, dense and sparse."""
    data = pd.DataFrame(
        {"SMILES": smiles_list, "num": [float(i) for i in range(len(smiles_list))]}
    )

    def fragmentor() -> ComplexFragmentor:
        return ComplexFragmentor(
            associator=[
                ("SMILES", ChythonCircus(lower=0, upper=2, fmt="smiles")),
                ("numerical", PassThrough(["num"])),
            ],
            structure_columns=["SMILES"],
        )

    two = fragmentor().fit(data).transform(data)
    one_calc = fragmentor()
    one = one_calc.fit_transform(data)
    sparse_calc = fragmentor()
    sparse = sparse_calc.fit_transform_csr(data)

    pdt.assert_frame_equal(one, two, check_dtype=False)
    assert one_calc.feature_names == sparse_calc.feature_names == list(two.columns)
    assert (sparse.toarray() == two.to_numpy()).all()


def test_fit_to_csr_fits_transformers_without_a_sparse_fit() -> None:
    """A transformer with only fit/transform is fitted and converted."""

    class Plain:
        def __init__(self) -> None:
            self.fitted = False

        def fit(self, x, y=None):
            self.fitted = True
            return self

        def transform(self, x):
            assert self.fitted
            return pd.DataFrame({"a": [0.0, 2.0]})

    calculator = Plain()
    assert fit_to_csr(calculator, None).toarray().ravel().tolist() == [0.0, 2.0]
    assert calculator.fitted


CACHE_CASES = [
    ChythonCircus(lower=0, upper=2, fmt="smiles", cache_names=True),
    ChythonCircus(lower=1, upper=3, fmt="smiles", cache_names=True),
    ChythonCircus(lower=0, upper=1, on_bond=True, fmt="smiles", cache_names=True),
]


def _standardized(smiles_list: list[str]) -> list:
    mols = []
    for text in smiles_list:
        mol = chython_smiles(text)
        mol.canonicalize()
        mols.append(mol)
    return mols


@pytest.mark.parametrize("calculator", CACHE_CASES, ids=lambda c: c.short_name)
def test_name_cache_gives_the_same_table(smiles_list: list[str], calculator) -> None:
    """
    With standardized structures the cache must change nothing at all: same
    features, in the same order, with the same counts.
    """
    mols = _standardized(smiles_list)
    plain = ChythonCircus(
        lower=calculator.lower,
        upper=calculator.upper,
        on_bond=calculator.on_bond,
        fmt="mol",
    )
    calculator.fmt = "mol"

    expected = plain.fit_transform(mols)
    got = calculator.fit_transform(mols)
    sparse = calculator.fit_transform_csr(mols)
    transformed = calculator.fit(mols).transform(mols)

    pdt.assert_frame_equal(got, expected)
    pdt.assert_frame_equal(transformed, expected)
    assert (sparse.toarray() == expected.to_numpy()).all()


def test_name_cache_is_off_by_default(smiles_list: list[str]) -> None:
    assert ChythonCircus(0, 2).cache_names is False


def test_verify_name_cache_is_clean_for_standardized_structures(
    smiles_list: list[str],
) -> None:
    calculator = ChythonCircus(0, 3, fmt="mol", cache_names=True)

    assert verify_name_cache(calculator, _standardized(smiles_list)) == []


def test_verify_name_cache_needs_the_cache_to_be_on() -> None:
    with pytest.raises(ValueError, match="nothing to verify"):
        verify_name_cache(ChythonCircus(0, 2, fmt="smiles"), [])


def test_verify_name_cache_reports_unstandardized_names() -> None:
    """
    The canonical SMILES of a fragment of an unstandardized molecule depends
    on how its atoms are numbered, so the same benzene ring reached in two
    molecules can be written two ways. The cache names it once; the verifier
    reports the difference and says the structure is the same.
    """
    pair = [
        "C1(N=NC2=CC=CC=C2)=NN(N=N1)C",
        "N(\\C=1C=CC=CC=1)=N/C=1C(C)=C(C)N(C=1C)C",
    ]
    calculator = ChythonCircus(0, 4, fmt="smiles", cache_names=True)
    clashes = verify_name_cache(calculator, pair)

    assert clashes, "expected the unstandardized names to disagree"
    assert all(c.same_structure for c in clashes)
    assert all(c.cached != c.plain for c in clashes)
    # and standardizing removes them
    assert verify_name_cache(
        ChythonCircus(0, 4, fmt="mol", cache_names=True), _standardized(pair)
    ) == []


def test_name_cache_leaves_cgr_fragments_alone() -> None:
    """
    The key does not describe the dynamic state of a CGR, so those molecules
    are named as they always were, cache or no cache.
    """
    from chython import smiles as parse

    reaction = parse("CC=O.[H][H]>>CCO")
    plain = ChythonCircus(0, 2, fmt="mol")
    cached = ChythonCircus(0, 2, fmt="mol", cache_names=True)
    cgr = reaction.compose()

    assert cached._can_cache(cgr, None) is False
    pdt.assert_frame_equal(cached.fit_transform([cgr]), plain.fit_transform([cgr]))
