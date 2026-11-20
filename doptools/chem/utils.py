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
Stereo annotation of CGR fragments (chython >= 2).

A CGR built by ``ReactionContainer.compose()`` carries no stereo. To keep the
stereo information of a reaction in a CGR fragment, the fragment's atoms are
cut out of each reactant and product molecule, and those sub-molecules are
written with chython's canonical SMILES writer, which keeps a stereo mark only
if the atom or bond is still stereogenic inside the fragment. The annotated
fragment name is::

    <CGR fragment SMILES>|<reactant-side SMILES>>><product-side SMILES>

e.g. ``CC(C)([.>-][O->0])[->.][Br0>-]|CC[C@H](C)Br.[OH-]>>CC[C@@H](C)O.[Br-]``.
Several molecules on one side are joined by "." in sorted order. Fragments
without stereo on either side keep their plain CGR SMILES.
"""

from typing import Any, Set

STEREO_SEPARATOR = "|"
_STEREO_MARKS = ("@", "/", "\\")


class ReactionStereo:
    """Annotates CGR fragments of one reaction with its stereo information."""

    def __init__(self, reaction: Any) -> None:
        self.sides = (list(reaction.reactants), list(reaction.products))
        # Atoms taking part in any stereo element, on either side: fragments
        # not touching them cannot carry stereo, so they are skipped quickly.
        self.stereo_atoms: Set[int] = set()
        for mols in self.sides:
            for mol in mols:
                for n, atom in mol.atoms():
                    if atom.stereo is not None:
                        self.stereo_atoms.add(n)
                for n, m, bond in mol.bonds():
                    if bond.stereo is not None:
                        self.stereo_atoms.update((n, m))

    def annotate(self, substructure: Any) -> str:
        """Returns the fragment name, with the stereo suffix if any."""
        plain = str(substructure)
        atoms = [n for n, _ in substructure.atoms()]
        if self.stereo_atoms.isdisjoint(atoms):
            return plain
        sides = []
        for mols in self.sides:
            parts = []
            for mol in mols:
                keep = [n for n in atoms if mol.has_atom(n)]
                if keep:
                    parts.append(str(mol.substructure(keep)))
            sides.append(".".join(sorted(parts)))
        if not any(mark in side for side in sides for mark in _STEREO_MARKS):
            return plain
        return plain + STEREO_SEPARATOR + ">>".join(sides)


def _add_stereo_substructure(substructure: Any, reaction: Any) -> str:
    """Stereo-annotated name of a CGR fragment of ``reaction``."""
    if reaction is None:
        return str(substructure)
    return ReactionStereo(reaction).annotate(substructure)


def strip_stereo(fragment: str) -> str:
    """Plain CGR SMILES of a (possibly stereo-annotated) fragment name."""
    return fragment.split(STEREO_SEPARATOR, 1)[0]


__all__ = ["ReactionStereo", "strip_stereo"]
