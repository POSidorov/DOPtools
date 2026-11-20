"""Tests for chem utils module (stereo annotation of CGR fragments)."""

import pytest
from chython import smiles

from doptools.chem.chem_features import ChythonCircus
from doptools.chem.utils import ReactionStereo, strip_stereo

# SN2 with inversion at C2 (mapped)
SN2 = (
    "[CH3:1][C@H:2]([Br:3])[CH2:4][CH3:5].[OH-:6]>>"
    "[CH3:1][C@@H:2]([OH:6])[CH2:4][CH3:5].[Br-:3]"
)
# Same reaction with different atom numbers
SN2_RENUMBERED = (
    "[CH3:11][C@H:12]([Br:13])[CH2:14][CH3:15].[OH-:16]>>"
    "[CH3:11][C@@H:12]([OH:16])[CH2:14][CH3:15].[Br-:13]"
)
# Same reaction without stereo
SN2_FLAT = (
    "[CH3:1][CH:2]([Br:3])[CH2:4][CH3:5].[OH-:6]>>"
    "[CH3:1][CH:2]([OH:6])[CH2:4][CH3:5].[Br-:3]"
)
# trans -> cis isomerization: no dynamic bond in the CGR, only stereo changes
ISOMERIZATION = "[CH3:1]/[CH:2]=[CH:3]/[CH3:4]>>[CH3:1]/[CH:2]=[CH:3]\\[CH3:4]"


def _fragment_name(reaction_smiles: str, center: list, deep: int) -> str:
    reaction = smiles(reaction_smiles)
    fragment = reaction.compose().augmented_substructure(center, deep=deep)
    return ReactionStereo(reaction).annotate(fragment)


def test_fragment_with_stereocenter_is_annotated() -> None:
    name = _fragment_name(SN2, [2], 2)
    cgr, sides = name.split("|")
    reactants, products = sides.split(">>")
    assert ">" in cgr  # the CGR part is the plain dynamic fragment
    assert "[C@H]" in reactants and "[C@@H]" in products
    assert "[Br-]" in products and "[OH-]" in reactants


def test_annotation_is_canonical() -> None:
    """Atom numbering does not change the fragment name."""
    assert _fragment_name(SN2, [2], 2) == _fragment_name(SN2_RENUMBERED, [12], 2)


def test_fragment_where_center_is_not_stereogenic_stays_plain() -> None:
    """At radius 1 the CH2 becomes a second methyl: C2 is not chiral there."""
    reaction = smiles(SN2)
    fragment = reaction.compose().augmented_substructure([2], deep=1)
    assert ReactionStereo(reaction).annotate(fragment) == str(fragment)


def test_reaction_without_stereo_stays_plain() -> None:
    reaction = smiles(SN2_FLAT)
    fragment = reaction.compose().augmented_substructure([2], deep=2)
    assert ReactionStereo(reaction).annotate(fragment) == str(fragment)


def test_cis_trans_change_is_annotated() -> None:
    name = _fragment_name(ISOMERIZATION, [2], 2)
    cgr, sides = name.split("|")
    reactants, products = sides.split(">>")
    assert ">" not in cgr  # nothing changes in the CGR itself, only stereo
    assert reactants != products
    assert "/" in reactants and "\\" in products


def test_strip_stereo() -> None:
    name = _fragment_name(SN2, [2], 2)
    assert strip_stereo(name) == str(
        smiles(SN2).compose().augmented_substructure([2], deep=2)
    )
    assert strip_stereo("CCO") == "CCO"


@pytest.mark.parametrize(
    "keep_stereo, n_plain, n_stereo", [("no", 9, 0), ("yes", 8, 1), ("both", 9, 1)]
)
def test_circus_keep_stereo_modes(keep_stereo, n_plain, n_stereo) -> None:
    calc = ChythonCircus(0, 2, keep_stereo=keep_stereo, fmt="smiles").fit([SN2])
    stereo = [f for f in calc.feature_names if "|" in f]
    assert len(stereo) == n_stereo
    assert len(calc.feature_names) - n_stereo == n_plain
    counts = calc.transform([SN2]).iloc[0]
    assert (counts[stereo] == 1).all()


def test_circus_keep_stereo_on_molecules_is_noop() -> None:
    """For molecules (no reaction) the option changes nothing."""
    mols = ["C[C@@H](O)CC", "CC=CC"]
    plain = ChythonCircus(0, 2, fmt="smiles").fit_transform(mols)
    both = ChythonCircus(0, 2, keep_stereo="both", fmt="smiles").fit_transform(mols)
    assert plain.equals(both)
