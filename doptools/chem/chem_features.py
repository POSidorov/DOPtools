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

from functools import partialmethod
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    cast,
)
from warnings import warn

import numpy as np
import pandas as pd
from chython import CGRContainer, MoleculeContainer, ReactionContainer, smiles
from pandas import DataFrame
from rdkit import Chem, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import AllChem
from scipy.sparse import csr_matrix, hstack as sparse_hstack
from sklearn.base import BaseEstimator, TransformerMixin
from tqdm import tqdm

# from mordred import Calculator, descriptors
from doptools.chem.utils import ReactionStereo

RDLogger.DisableLog("rdApp.*")

# disabling the mordred tqdm log

tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)


#: One row of a feature table as ``{column index: value}``; absent columns
#: are zero. The calculators build their tables row by row in this form, so
#: that the same code can produce either a dense data frame or a sparse
#: matrix without ever holding the dense table in memory.
SparseRow = Dict[int, Any]


def rows_to_array(
    rows: Iterable[SparseRow], n_features: int, dtype: Any = np.int64
) -> np.ndarray:
    """Collects sparse rows into a dense ``(n_rows, n_features)`` array."""
    out: List[np.ndarray] = []
    for row in rows:
        dense = np.zeros(n_features, dtype=dtype)
        for j, value in row.items():
            dense[j] = value
        out.append(dense)
    return np.vstack(out) if out else np.zeros((0, n_features), dtype=dtype)


def rows_to_csr(
    rows: Iterable[SparseRow], n_features: int, dtype: Any = np.float64
) -> csr_matrix:
    """
    Collects sparse rows into a CSR matrix. The memory used is proportional
    to the number of non-zero values, not to ``n_rows * n_features``, which
    is what makes large fragment or fingerprint tables manageable.
    """
    data: List[Any] = []
    indices: List[int] = []
    indptr: List[int] = [0]
    for row in rows:
        for j in sorted(row):
            value = row[j]
            if value:
                indices.append(j)
                data.append(value)
        indptr.append(len(indices))
    return csr_matrix(
        (
            np.array(data, dtype=dtype),
            np.array(indices, dtype=np.int32),
            np.array(indptr, dtype=np.int64),
        ),
        shape=(len(indptr) - 1, n_features),
    )


def to_csr(calculator: Any, x: Any) -> csr_matrix:
    """
    Sparse feature table of a fitted ``calculator``. Calculators that build
    their table row by row (all of the ones in this module) never materialize
    the dense table; for any other transformer the dense table is converted.
    """
    if hasattr(calculator, "transform_csr"):
        return calculator.transform_csr(x)
    return csr_matrix(np.asarray(calculator.transform(x), dtype=np.float64))


def fit_to_csr(calculator: Any, x: Any) -> csr_matrix:
    """
    Fits ``calculator`` on ``x`` and returns its sparse feature table, in a
    single pass where the calculator supports one. Fitting and transforming
    separately makes the fragment calculators enumerate and canonicalize
    every fragment twice, which is the bulk of their run time.
    """
    if hasattr(calculator, "fit_transform_csr"):
        return calculator.fit_transform_csr(x)
    calculator.fit(x)
    return to_csr(calculator, x)


class DescriptorCalculator:
    """
    An abstract class for the descriptor calculatiors in this library.
    Made for utility functions, such as retrieveing the name, size, or
    features of the calculator.
    """

    def __init__(self, name: str, size: Tuple[int, ...]) -> None:
        self._name: str = name
        self._size: Tuple[int, ...] = size
        self._short_name: str = name
        self.feature_names: Union[List[str], Dict[int, List[Any]]] = []

    @property
    def size(self) -> Tuple[int, ...]:
        """
        Returns the size of the calculator as a tuple of integers.
        """

        return self._size

    @property
    def name(self) -> str:
        """
        Returns the name of the calculator as string.
        """
        return self._name

    @property
    def short_name(self) -> str:
        return self._short_name

    def get_feature_names(self) -> List[str] | Dict[int, List[Any]]:
        """
        Returns the list of features as strings.
        """
        return self.feature_names

    def transform_csr(self, x: Any, y: Optional[List[Any]] = None) -> csr_matrix:
        """
        Sparse (CSR) version of :meth:`transform`, with the same rows and
        columns. The base implementation converts the dense table;
        calculators that can build the rows sparsely override it.
        """
        return csr_matrix(np.asarray(self.transform(x), dtype=np.float64))

    def fit_transform_csr(self, x: Any, y: Optional[List[Any]] = None) -> csr_matrix:
        """
        Sparse (CSR) counterpart of ``fit_transform``. The base implementation
        fits and transforms separately; calculators that can do both in one
        pass over the molecules override it.
        """
        self.fit(x)  # type: ignore[attr-defined]
        return self.transform_csr(x)


def _as_int(value: Any) -> int:
    """A bond or atom property as a sortable integer; absent becomes ``-1``."""
    return -1 if value is None else int(value)


class ChythonCircus(DescriptorCalculator, BaseEstimator, TransformerMixin):
    """
    ChythonCircus class is a scikit-learn compatible transformer that
    calculates the fragment features from molecules and Condensed
    Graphs of Reaction (CGR). The features are augmented
    substructures - atom-centered fragments that take into account atom
    and its environment. Implementation-wise, this takes all atoms in
    the molecule/CGR, and builds topological neighborhood spheres
    around them. All atoms and bonds that are in a sphere of certain
    radius (1 bond, 2 bonds, etc) are taken into the substructure. The
    features are stored as hashes of these substructures for faster
    search. When the transform is called, the similar procedure will
    occur for the test set molecules, and the hashes that were found
    within the features of the calcualtor, will be updated. No new
    features will be added in transform!

    The implementation is similar to Morgan counts, although some
    differences (specifically, the representation of rings) are present
    due to different library requirements.

    The parameters of the calcualtor are the lower and the upper limits
    of the radius. By default, both are set to 0, which means only the
    count of atoms. Additionally, only_dynamic flag indicates of only
    fragments that contain a dynamic bond or atom will be considered
    (only works in case of CGRs). fmt parameter defines the format in
    which the molecules are given to the calculator. "mol" if they are
    in a chython MoleculeContainer or CGRContainer, "smiles" if they are
    in SMILES.
    """

    def __init__(
        self,
        lower: int = 0,
        upper: int = 0,
        only_dynamic: bool = False,
        on_bond: bool = False,
        fmt: str = "mol",
        keep_stereo: str = "no",
        cache_names: bool = False,
    ) -> None:
        """
        Circus descriptor calculator constructor.

        :param lower: lower limit of the radius.
        :type lower: int

        :param upper: upper limit of the radius.
        :type upper: int

        :param only_dynamic: toggle for calculating only fragments with dynamic items.
        :type only_dynamic: bool

        :param on_bond: toggle for calculating fragments centering on bonds.
        :type on_bond: bool

        param fmt: format of the molecules for input ('mol' for MoleculeContainers,
        'smiles' for strings).
        :type fmt: str

        param keep_stereo: ("yes", "no", or "both") applicable for reactions to
        generate stereo-keeping CGR fragments.
        :type keep_stereo: str

        :param cache_names: name each distinct fragment once per pass instead
            of once per occurrence, which is several times faster. The
            fragments are matched by a hash of their structure rather than by
            their canonical SMILES, so two different fragments can in
            principle be given the same name; :func:`verify_name_cache`
            checks a data set for that. Off by default.
        :type cache_names: bool
        """
        self.feature_names: List[str] = []
        self.lower: int = lower
        self.upper: int = upper
        self.only_dynamic: bool = only_dynamic
        self.fmt: str = fmt
        self.on_bond: bool = on_bond
        self._name: str = "circus"
        self._size: Tuple[int, ...] = (lower, upper)
        self.keep_stereo: str = keep_stereo
        self.cache_names: bool = cache_names
        all_params = ["C", str(lower), str(upper)]
        if on_bond:
            all_params += ["B"]
        if only_dynamic:
            all_params += ["D"]
        if keep_stereo == "yes":
            all_params += ["KS"]
        elif keep_stereo == "both":
            all_params += ["BS"]
        self._short_name = "-".join(all_params)

    def _prepare(
        self, x: Union[MoleculeContainer, CGRContainer, ReactionContainer, str]
    ) -> Tuple[Union[MoleculeContainer, CGRContainer], Optional[ReactionContainer]]:
        """Parses SMILES if needed; composes reactions into CGRs."""
        if self.fmt == "smiles":
            x = smiles(x)
        if isinstance(x, ReactionContainer):
            return x.compose(), x
        return x, None

    def _adjacency(
        self, mol: Union[MoleculeContainer, CGRContainer]
    ) -> Dict[int, List[Tuple[int, Tuple[int, ...]]]]:
        """
        ``{atom: [(neighbor, bond label)]}``. The label carries everything
        about the bond that can show up in a fragment's SMILES, as integers
        so that it can be sorted.
        """
        adjacency: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {
            n: [] for n, _ in mol.atoms()
        }
        for n, m, bond in mol.bonds():
            # A CGR bond that exists on one side only has no order, so every
            # part of the label is allowed to be absent.
            label = (
                _as_int(bond.order),
                _as_int(getattr(bond, "stereo", None)),
                _as_int(getattr(bond, "in_ring", None)),
                _as_int(getattr(bond, "p_order", None)),
            )
            adjacency[n].append((m, label))
            adjacency[m].append((n, label))
        return adjacency

    def _centers(
        self,
        mol: Union[MoleculeContainer, CGRContainer],
        adjacency: Dict[int, List[Tuple[int, Tuple[int, ...]]]],
    ) -> List[Tuple[int, ...]]:
        """The atoms, or the pairs of bonded atoms if ``on_bond``."""
        if not self.on_bond:
            return [(n,) for n in adjacency]
        return [(n, m) for n, m, _ in mol.bonds()]

    def _spheres(
        self,
        mol: Union[MoleculeContainer, CGRContainer],
        adjacency: Optional[Dict[int, List[Tuple[int, Tuple[int, ...]]]]] = None,
    ) -> List[Tuple[Tuple[int, ...], List[frozenset]]]:
        """
        ``(center, spheres)`` for every center (atom, or bond if ``on_bond``),
        from a single graph walk per center. Element ``r`` of a center's list
        is the atoms within ``r`` bonds of it; once a sphere stops growing the
        last one is repeated, so the list always has ``upper + 1`` elements.
        """
        if adjacency is None:
            adjacency = self._adjacency(mol)
        neighbors = {n: [m for m, _ in nb] for n, nb in adjacency.items()}
        out: List[Tuple[Tuple[int, ...], List[frozenset]]] = []
        for center in self._centers(mol, adjacency):
            atoms = set(center)
            shells = [frozenset(atoms)]
            for _ in range(self.upper):
                grown = atoms.union(*(neighbors[n] for n in atoms))
                if len(grown) == len(atoms):
                    shells.append(shells[-1])  # the sphere is saturated
                else:
                    atoms = grown
                    shells.append(frozenset(atoms))
            out.append((center, shells))
        return out

    def _identifiers(
        self,
        mol: Union[MoleculeContainer, CGRContainer],
        adjacency: Dict[int, List[Tuple[int, Tuple[int, ...]]]],
    ) -> List[Dict[int, int]]:
        """
        ``ids[r][n]`` identifies the sphere of radius ``r`` around atom ``n``:
        the Morgan/ECFP recursion over the atom and bond properties, so that
        it depends on that sphere and on nothing outside it. Computing all of
        them costs one sweep per radius over the molecule and builds nothing.

        Two different spheres can share an identifier (the Weisfeiler-Lehman
        limitation), which is why it is only ever used together with the size
        of the sphere, and only as a cache key - never as a feature identity.
        """
        labels: Dict[int, int] = {}
        for n, atom in mol.atoms():
            labels[n] = hash(
                (
                    atom.atomic_number,
                    atom.charge,
                    atom.isotope or 0,
                    atom.is_radical,
                    atom.implicit_hydrogens,
                    atom.explicit_hydrogens,
                    atom.stereo,
                    atom.extended_stereo,
                )
            )
        out = [labels]
        for _ in range(self.upper):
            previous = out[-1]
            out.append(
                {
                    n: hash(
                        (
                            previous[n],
                            tuple(sorted((label, previous[m]) for m, label in nb)),
                        )
                    )
                    for n, nb in adjacency.items()
                }
            )
        return out

    def _fragment_key(
        self,
        adjacency: Dict[int, List[Tuple[int, Tuple[int, ...]]]],
        invariants: Dict[int, int],
        identifiers: Dict[int, int],
        center: Tuple[int, ...],
        atoms: frozenset,
    ) -> Tuple[Any, ...]:
        """
        The cache key of one fragment: the identifiers of its center at this
        radius, together with the labels of the fragment itself - how many
        atoms and bonds it has, and what every atom looks like inside it.

        The identifiers alone are not enough. They are a Weisfeiler-Lehman
        hash, which cannot always tell two different spheres apart (a ring
        and the chain with the same labels is the classic case), and the atom
        labels they are built from come from the parent molecule, where
        hydrogen counts are not filled in unless the structures were
        standardized. The second part describes the cut subgraph itself and
        costs one pass over its atoms.

        The description of the subgraph is folded into a hash so that the key
        stays a handful of numbers however large the fragment is; the cache
        holds one key per distinct fragment, and the fragments of a large data
        set are many. :func:`verify_name_cache` compares the subgraphs
        themselves, so what the key does not separate it reports.
        """
        labels = []
        bonds = 0
        for n in atoms:
            inside = sorted(label for m, label in adjacency[n] if m in atoms)
            bonds += len(inside)
            labels.append((invariants[n], tuple(inside)))
        return (
            tuple(sorted(identifiers[n] for n in center)),
            len(atoms),
            bonds // 2,
            hash(tuple(sorted(labels))),
        )

    def _can_cache(
        self, mol: Union[MoleculeContainer, CGRContainer], stereo: Any
    ) -> bool:
        """
        Whether a fragment's name is a function of the fragment alone, so that
        it may be memoized. It is not when the name comes from a reaction's
        stereo annotation, and the key does not describe the dynamic state of
        CGR atoms and bonds, so both are calculated as before.
        """
        return (
            self.cache_names
            and stereo is None
            and not isinstance(mol, CGRContainer)
        )

    def _fragments(
        self,
        mol: Union[MoleculeContainer, CGRContainer],
        stereo: Optional[ReactionStereo] = None,
        cache: Optional[Dict[Any, List[str]]] = None,
    ) -> Iterator[Tuple[frozenset, List[str]]]:
        """
        Yields ``(atom numbers, feature names)`` for every center (atom, or
        bond if ``on_bond``) and every radius from ``lower`` to ``upper``, in
        a fixed order (radius first) that defines the feature order.

        The same set of atoms reached from another center or radius is yielded
        once only. Cutting the substructure out and canonicalizing it is the
        most expensive step by a wide margin, so the duplicates are dropped
        before it rather than after.

        With ``cache`` (and ``cache_names``), a fragment that another molecule
        of the same pass already named is not cut out again. The cache is
        keyed on the sphere's identifier and size, which is cheap but is a
        hash: see :func:`verify_name_cache`.
        """
        adjacency = self._adjacency(mol)
        spheres = self._spheres(mol, adjacency)
        identifiers: List[Dict[int, int]] = []
        if cache is not None and self._can_cache(mol, stereo):
            identifiers = self._identifiers(mol, adjacency)
        else:
            cache = None
        seen: set = set()
        for length in range(self.lower, self.upper + 1):
            for center, shells in spheres:
                atoms = shells[length]
                if atoms in seen:
                    continue
                seen.add(atoms)
                if cache is None:
                    yield atoms, self._names(mol.substructure(atoms), stereo)
                    continue
                key = self._fragment_key(
                    adjacency, identifiers[0], identifiers[length], center, atoms
                )
                names = cache.get(key)
                if names is None:
                    names = cache[key] = self._names(
                        mol.substructure(atoms), stereo
                    )
                yield atoms, names

    def _names(self, sub: Any, stereo: Optional[ReactionStereo]) -> List[str]:
        """Feature name(s) of one substructure, depending on ``keep_stereo``."""
        if stereo is None or self.keep_stereo == "no":
            return [str(sub)]
        annotated = stereo.annotate(sub)
        if self.keep_stereo == "yes":
            return [annotated]
        plain = str(sub)  # "both"
        return [plain] if annotated == plain else [plain, annotated]

    def _stereo(self, reaction: Optional[ReactionContainer]) -> Optional[ReactionStereo]:
        if reaction is None or self.keep_stereo == "no":
            return None
        return ReactionStereo(reaction)

    def fit(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> "ChythonCircus":
        """
        Fits the calculator - finds all possible substructures in the
        given array of molecules/CGRs.

        :param X: the array/list/... of molecules/CGRs to train the augmentor.
            Collects all possible substructures.
        :type X: array-like, [MoleculeContainers, CGRContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        self._fit(X)
        return self

    def _fit(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        collect: bool = False,
        dtype: Any = np.int64,
    ) -> Optional[csr_matrix]:
        """
        Collects the feature names from ``X``, and with ``collect`` the feature
        values as well, as a CSR matrix. Fitting and transforming the same
        molecules separately means enumerating and canonicalizing every
        fragment twice, so ``fit_transform`` keeps what this pass already found.
        """
        index: Dict[str, int] = {}  # name -> column, in insertion order
        data: List[int] = []
        indices: List[int] = []
        indptr: List[int] = [0]
        cache: Optional[Dict[Any, List[str]]] = {} if self.cache_names else None
        for x in X:
            mol, reaction = self._prepare(x)
            stereo = self._stereo(reaction)
            row: Dict[int, int] = {}
            for _, names in self._fragments(mol, stereo, cache):
                for name in names:
                    # if only_dynamic is on, skip all non-dynamic fragments
                    if self.only_dynamic and ">" not in name:
                        continue
                    j = index.get(name)
                    if j is None:
                        j = index[name] = len(index)
                    if collect:
                        row[j] = row.get(j, 0) + 1
            if collect:
                for j in sorted(row):
                    indices.append(j)
                    data.append(row[j])
                indptr.append(len(indices))
        self.feature_names = list(index)
        if not collect:
            return None
        return csr_matrix(
            (
                np.array(data, dtype=dtype),
                np.array(indices, dtype=np.int32),
                np.array(indptr, dtype=np.int64),
            ),
            shape=(len(indptr) - 1, len(index)),
        )

    def fit_transform(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
        **fit_params: Any,
    ) -> DataFrame:
        """
        Fits the calculator and returns its feature table, in one pass over
        the molecules instead of the two that ``fit`` then ``transform`` need.
        """
        table = cast(csr_matrix, self._fit(X, collect=True))
        return pd.DataFrame(table.toarray(), columns=self.feature_names)

    def fit_transform_csr(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> csr_matrix:
        """Sparse (CSR) version of :meth:`fit_transform`."""
        return cast(csr_matrix, self._fit(X, collect=True, dtype=np.float64))

    def transform(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> DataFrame:
        """
        Transforms the given array of molecules/CGRs to a data frame
        with features and their values.

        A substructure is counted once per distinct set of atoms: the same
        atoms reached from different centers or radii are one occurrence, not
        several. Two different groups of atoms forming the same fragment are
        two occurrences.

        :param X: the array/list/... of molecules/CGRs to transform to feature table
            using trained feature list.
        :type X: array-like, [MoleculeContainers, CGRContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        table = rows_to_array(self._rows(X), len(self.feature_names))
        return pd.DataFrame(table, columns=self.feature_names)

    def transform_csr(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> csr_matrix:
        """Sparse (CSR) version of :meth:`transform`."""
        return rows_to_csr(self._rows(X), len(self.feature_names))

    def _rows(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
    ) -> Iterator[SparseRow]:
        """Yields the fragment counts of every molecule as a sparse row."""
        index = {name: j for j, name in enumerate(self.feature_names)}
        cache: Optional[Dict[Any, List[str]]] = {} if self.cache_names else None
        for x in X:
            mol, reaction = self._prepare(x)
            stereo = self._stereo(reaction)
            counts: SparseRow = {}
            for _, names in self._fragments(mol, stereo, cache):
                for name in names:
                    j = index.get(name)
                    if j is not None:
                        counts[j] = counts.get(j, 0) + 1
            yield counts


class NameClash(NamedTuple):
    """
    One fragment that the name cache and a plain calculation disagree about,
    as reported by :func:`verify_name_cache`.

    ``same_structure`` tells the two kinds of disagreement apart, by
    comparing the two fragments as labelled graphs rather than as strings.

    ``False`` is the one to worry about: two genuinely different fragments
    share a cache key, so the cache merges them into one feature and the
    table it produces is wrong.

    ``True`` means the two fragments are the same labelled subgraph that
    chython wrote as two different SMILES. This happens when the molecules
    were not standardized, because the canonical SMILES of a cut fragment is
    then not independent of how the atoms happen to be numbered. A plain
    calculation gives that one structure two feature names and two columns,
    while the cache gives it one; the cache is the consistent one here.
    Standardizing the input (``canonicalize()``, or the preparer's
    ``--standardize``) removes these.
    """

    molecule: str
    first_molecule: str
    cached: str
    plain: str
    same_structure: bool


def _subgraph_signature(
    mol: Union[MoleculeContainer, CGRContainer], atoms: frozenset
) -> Tuple[Any, ...]:
    """
    The subgraph induced by ``atoms``, as a label multiset: enough to say
    whether two fragments are the same structure, independently of atom
    numbering and of how chython chose to write them.
    """
    labels = sorted(
        (
            a.atomic_number,
            a.charge,
            a.isotope or 0,
            a.is_radical,
            a.implicit_hydrogens,
            a.explicit_hydrogens,
            sorted(
                int(b.order) for m, b in mol._bonds[n].items() if m in atoms
            ),
        )
        for n, a in mol.atoms()
        if n in atoms
    )
    return (tuple(map(str, labels)),)


def verify_name_cache(
    calculator: "ChythonCircus",
    X: Iterable[Any],
) -> List[NameClash]:
    """
    Checks the fragment name cache of ``ChythonCircus(cache_names=True)``
    against the canonical name of every fragment of ``X``.

    The cache matches fragments by a hash of their structure, which is cheap
    but, like any hash, can in principle give two different fragments the
    same key and so merge them into one feature. This names every fragment
    both ways and returns one :class:`NameClash` per disagreement. An empty
    list means the key told every fragment of this data set apart, and a
    memoized run produces exactly the table a plain run does.

    Read the ``same_structure`` field of anything it returns before
    concluding that the cache is at fault; see :class:`NameClash`.

    It is roughly twice the work of a plain calculation, so it belongs in a
    one-off check of a data set, not in a run.
    """
    if not calculator.cache_names:
        raise ValueError(
            "The calculator does not cache the fragment names; there is "
            "nothing to verify. Build it with cache_names=True."
        )
    first: Dict[Any, Tuple[Any, frozenset, List[str]]] = {}
    clashes: List[NameClash] = []
    for x in X:
        mol, reaction = calculator._prepare(x)
        stereo = calculator._stereo(reaction)
        if not calculator._can_cache(mol, stereo):
            continue  # these fragments are named as they always were
        adjacency = calculator._adjacency(mol)
        identifiers = calculator._identifiers(mol, adjacency)
        seen: set = set()
        for radius in range(calculator.lower, calculator.upper + 1):
            for center, shells in calculator._spheres(mol, adjacency):
                atoms = shells[radius]
                if atoms in seen:
                    continue
                seen.add(atoms)
                key = calculator._fragment_key(
                    adjacency, identifiers[0], identifiers[radius], center, atoms
                )
                names = calculator._names(mol.substructure(atoms), stereo)
                if key not in first:
                    first[key] = (mol, atoms, names)
                    continue
                first_mol, first_atoms, first_names = first[key]
                if first_names == names:
                    continue
                clashes.append(
                    NameClash(
                        str(mol),
                        str(first_mol),
                        ",".join(first_names),
                        ",".join(names),
                        _subgraph_signature(first_mol, first_atoms)
                        == _subgraph_signature(mol, atoms),
                    )
                )
    return clashes


class ChythonLinear(DescriptorCalculator, BaseEstimator, TransformerMixin):
    """
    ChythonLinear class is a scikit-learn compatible transformer that
    calculates the linear fragment features from molecules and
    Condensed Graphs of Reaction (CGR). Implementation-wise, this uses
    the linear fingeprints features from chython library. The features
    are stored as hashes of these substructures for faster search. When
    the transform is called, the similar procedure will occur for the
    test set molecules, and the hashes that were found within the
    features of the calcualtor, will be updated. No new features will
    be added in transform!

    The parameters of the calculator are the lower and the upper limits
    of the radius. By default, both are set to 0, which means only the
    count of atoms. Additionally, only_dynamic flag indicates of only
    fragments that contain a dynamic bond or atom will be considered
    (only works in case of CGRs). fmt parameter defines the format in
    which the molecules are given to the calculator. "mol" if they are
    in a chython MoleculeContainer or CGRContainer, "smiles" if they are
    in SMILES.
    """

    def __init__(
        self,
        lower: int = 0,
        upper: int = 0,
        only_dynamic: bool = False,
        fmt: str = "mol",
    ) -> None:
        self.feature_names: List[str] = []
        self.lower: int = lower
        self.upper: int = upper
        self.only_dynamic: bool = only_dynamic
        self.fmt: str = fmt
        self._name: str = "chyline"
        self._size: Tuple[int, ...] = (lower, upper)
        all_params = ["H", str(lower), str(upper)]
        if only_dynamic:
            all_params += ["D"]
        self._short_name = "-".join(all_params)

    def fit(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> "ChythonLinear":
        """
        Fits the calculator - finds all possible substructures in the
        given array of molecules/CGRs.

        :param X: the array/list/... of molecules/CGRs to train the augmentor.
            Collects all possible substructures.
        :type X: array-like, [MoleculeContainers, CGRContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        self.feature_names = []
        output: List[Dict[int, Any]] = []
        for i, mol in enumerate(X):
            if self.fmt == "smiles":
                mol = smiles(mol)
            mol = cast(Union[MoleculeContainer, CGRContainer, ReactionContainer], mol)
            if isinstance(mol, ReactionContainer):
                reac = mol
                mol = reac.compose()
            output.append(
                mol.linear_smiles_hash(self.lower, self.upper, number_bit_pairs=0)
            )
        self.feature_names = list(pd.DataFrame(output).columns)
        return self

    def transform(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> DataFrame:
        """
        Transforms the given array of molecules/CGRs to a data frame
        with features and their values.

        :param X: the array/list/... of molecules/CGRs to transform to feature table
            using trained feature list.
        :type X: array-like, [MoleculeContainers, CGRContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        table = rows_to_array(self._rows(X), len(self.feature_names))
        return pd.DataFrame(table, columns=self.feature_names)

    def transform_csr(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> csr_matrix:
        """Sparse (CSR) version of :meth:`transform`."""
        return rows_to_csr(self._rows(X), len(self.feature_names))

    def _rows(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
    ) -> Iterator[SparseRow]:
        """
        Yields the occurrence counts of the fitted fragment hashes of every
        molecule as a sparse row. Hashes that are not in the feature list are
        dropped, as no new features are added in transform.
        """
        index = {name: j for j, name in enumerate(self.feature_names)}
        for m in X:
            if self.fmt == "smiles":
                m = smiles(m)
            m = cast(Union[MoleculeContainer, CGRContainer, ReactionContainer], m)
            if isinstance(m, ReactionContainer):
                reac = m
                m = reac.compose()
            row: SparseRow = {}
            for name, found in m.linear_smiles_hash(
                self.lower, self.upper, number_bit_pairs=0
            ).items():
                j = index.get(name)
                if j is not None and isinstance(found, list):
                    row[j] = len(found)
            yield row


class Fingerprinter(DescriptorCalculator, BaseEstimator, TransformerMixin):
    """
    Fingeprinter class is a scikit-learn compatible transformer that
    calculates various fingerprints implemented in the RDkit library
    for molecules. The feature names are stored as indices. When the
    transform is called, the fingperints are calculated based on the
    the parameters used during training.

    The parameters of the calculator are the type of fingerprints, the
    length of the vector (nBits), radius (used for Morgan FP and RDkit
    FP), and any addiitonal parameters that the RDkit FP type can
    take.
    """

    def __init__(
        self,
        fp_type: str,
        nBits: int = 1024,
        radius: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
        fmt: str = "mol",
        chirality: bool = False,
    ) -> None:
        if params is None:
            params = {}
        self.fp_type: str = fp_type
        self.nBits: int = nBits
        self.fmt: str = fmt
        if radius is None:
            self._size: Tuple[int, ...] = (nBits,)
        else:
            self._size = (radius, nBits)
        self.radius: Optional[int] = radius
        self.params: Dict[str, Any] = params
        self.chirality: bool = chirality
        self.info: Dict[int, List[Any]] = dict([(i, []) for i in range(self.nBits)])
        self.feature_names: Dict[int, List[Any]] = dict(
            [(i, []) for i in range(self.nBits)]
        )
        self.feature_names_chython: Dict[int, List[Any]] = dict(
            [(i, []) for i in range(self.nBits)]
        )
        if (
            fp_type == "morgan"
            and "useFeatures" in params.keys()
            and params["useFeatures"] is True
        ):
            self._name = "morganfeatures"
            self._short_name = "-".join(["MF", str(nBits), str(radius)])
        elif (
            fp_type == "rdkfp"
            and "branchedPaths" in params.keys()
            and params["branchedPaths"] is False
        ):
            self._name = "rdkfplinear"
            self._short_name = "-".join(["RL", str(nBits), str(radius)])
        else:
            self._name = fp_type
            sh_name = {
                "atompairs": "AP",
                "avalon": "V",
                "morgan": "M",
                "layered": "L",
                "torsion": "T",
                "rdkfp": "R",
            }
            all_params = [sh_name[fp_type], str(nBits)]
            if radius is not None:
                all_params.append(str(radius))
            self._short_name = "-".join(all_params)

    def fit(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> "Fingerprinter":
        """
        Fits the fingerprint calculator.

        :param X: the array/list/... of molecules to train the calculator.
        :type X: array-like, [MoleculeContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """

        return self

    def get_features(self, x: Any, output: str = "smiles") -> Dict[int, Any]:
        features: Dict[int, Any] = dict([(i, []) for i in range(self.nBits)])
        m = Chem.MolFromSmiles(str(x))
        if self.fp_type == "avalon":
            pass
        elif self.fp_type == "layered":
            pass
        elif self.fp_type == "atompairs":
            pass
        elif self.fp_type == "torsion":
            pass

        elif self.fp_type == "morgan":
            if not hasattr(self, "chirality"):  # Back compatibility
                self.chirality = False
                warn(
                    "Compatibility mode: The pipeline was created with an older "
                    "version of DOPTools. Consider recreating it"
                )

            if "useFeatures" in self.params and self.params["useFeatures"]:
                feat_gen = Chem.rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
            else:
                feat_gen = None

            frg = Chem.rdFingerprintGenerator.GetMorganGenerator(
                radius=self.radius,
                includeChirality=self.chirality,
                fpSize=self.nBits,
                atomInvariantsGenerator=feat_gen,
            )
            ao = AllChem.AdditionalOutput()
            ao.CollectBitInfoMap()
            frg.GetFingerprintAsNumPy(m, additionalOutput=ao)
            bmap = ao.GetBitInfoMap()
            for k, v in bmap.items():
                for i in v:
                    if i[1] > 0:
                        env = Chem.FindAtomEnvironmentOfRadiusN(m, i[1], i[0])
                        amap: Dict[int, int] = {}
                        submol = Chem.PathToSubmol(m, env, atomMap=amap)
                        if output == "smiles":
                            features[k].append(Chem.MolToSmiles(submol, canonical=True))
                        elif output == "mapping":
                            features[k].append(tuple(amap.keys()))
                        else:
                            features[k] = bmap
                    else:
                        if output == "smiles":
                            features[k].append(m.GetAtomWithIdx(i[0]).GetSymbol())
                        elif output == "mapping":
                            features[k].append(tuple([i[0]]))
                        else:
                            features[k] = bmap
            for k, v in features.items():
                vt = [item for item in v if item != ""]
                features[k] = set(vt)

                features = bmap
        elif self.fp_type == "rdkfp":
            frg = Chem.rdFingerprintGenerator.GetRDKitFPGenerator(
                maxPath=self.radius, useHs=False, fpSize=self.nBits, **self.params
            )
            ao = AllChem.AdditionalOutput()
            ao.CollectBitPaths()
            frg.GetFingerprintAsNumPy(m, additionalOutput=ao)
            bmap = ao.GetBitPaths()
            for k, v in bmap.items():
                for i in v:
                    if output == "smiles":
                        features[k].append(
                            Chem.MolFragmentToSmiles(
                                m,
                                atomsToUse=set(
                                    sum(
                                        [
                                            [
                                                m.GetBondWithIdx(b).GetBeginAtomIdx(),
                                                m.GetBondWithIdx(b).GetEndAtomIdx(),
                                            ]
                                            for b in i
                                        ],
                                        [],
                                    )
                                ),
                                bondsToUse=i,
                            )
                        )
                    elif output == "mapping":
                        features[k].append(
                            tuple(
                                set(
                                    sum(
                                        [
                                            [
                                                m.GetBondWithIdx(b).GetBeginAtomIdx(),
                                                m.GetBondWithIdx(b).GetEndAtomIdx(),
                                            ]
                                            for b in i
                                        ],
                                        [],
                                    )
                                )
                            )
                        )
                    else:
                        features[k] = bmap
            for k, v in features.items():
                vt = [item for item in v if item != ""]
                features[k] = set(vt)
        return features

    def get_feature_names(self) -> List[str]:
        return [str(i) for i in range(self.nBits)]

    def transform(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> DataFrame:
        """
        Transforms the given array of molecules to a data frame
        with features and their values.

        :param X: the array/list/... of molecules to transform to feature table
            using trained feature list.
        :type X: array-like, [MoleculeContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        # These are bit fingerprints, so a byte per value is enough
        table = rows_to_array(self._rows(X), self.nBits, dtype=np.uint8)
        return pd.DataFrame(table, columns=self.get_feature_names())

    def transform_csr(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> csr_matrix:
        """Sparse (CSR) version of :meth:`transform`."""
        return rows_to_csr(self._rows(X), self.nBits)

    def _fingerprint(self) -> Any:
        """
        Returns a function that calculates the fingerprint of one RDKit
        molecule as a bit array. The RDKit generator is built once here
        instead of once per molecule.
        """
        if self.fp_type == "avalon":
            return lambda m: pyAvalonTools.GetAvalonFP(m, nBits=self.nBits)
        if self.fp_type == "layered":
            return lambda m: Chem.LayeredFingerprint(
                m, fpSize=self.nBits, maxPath=self.size[0], **self.params
            )

        if not hasattr(self, "chirality"):  # Back compatibility
            self.chirality = False
            warn(
                "Compatibility mode: The pipeline was created with an older "
                "version of DOPTools. Consider recreating it"
            )

        if self.fp_type == "atompairs":
            frg = Chem.rdFingerprintGenerator.GetAtomPairGenerator(
                includeChirality=self.chirality, fpSize=self.nBits
            )
        elif self.fp_type == "morgan":
            if "useFeatures" in self.params and self.params["useFeatures"]:
                feat_gen = Chem.rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
            else:
                feat_gen = None

            frg = Chem.rdFingerprintGenerator.GetMorganGenerator(
                radius=self.radius,
                includeChirality=self.chirality,
                fpSize=self.nBits,
                atomInvariantsGenerator=feat_gen,
            )
        elif self.fp_type == "torsion":
            frg = Chem.rdFingerprintGenerator.GetTopologicalTorsionGenerator(
                includeChirality=self.chirality, fpSize=self.nBits
            )
        elif self.fp_type == "rdkfp":
            frg = Chem.rdFingerprintGenerator.GetRDKitFPGenerator(
                maxPath=self.radius, useHs=False, fpSize=self.nBits, **self.params
            )
        else:
            raise ValueError("Unknown fingerprint type")
        return frg.GetFingerprintAsNumPy

    def _rows(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
    ) -> Iterator[SparseRow]:
        """Yields the set bits of the fingerprint of every molecule."""
        fingerprint = self._fingerprint()
        for x in X:
            bits = np.asarray(fingerprint(Chem.MolFromSmiles(str(x))))
            yield {int(j): int(bits[j]) for j in np.flatnonzero(bits)}


class DescriptorLike(Protocol):
    short_name: str

    def fit(
        self, X: Any, y: Optional[List[Any]] = None
    ) -> "DescriptorLike":  # pragma: no cover - typing protocol
        ...

    def transform(self, X: Any, y: Optional[List[Any]] = None) -> DataFrame: ...

    def get_feature_names(self) -> List[str]: ...


class ComplexFragmentor(DescriptorCalculator, BaseEstimator, TransformerMixin):
    """
    ComplexFragmentor class is a scikit-learn compatible transformer that concatenates
    the features according to specified associations. The most important argument is
    the "associator" - a list of tuples that establishes the correspondence between a
    column in a data frame X and the transformer that is trained on it (similarly to
    how sklearn Pipeline works).

    For example, say you have a data frame with molecules/CGRs in one column
    ("molecules"), and solvents in another ("solvent"). You want to generate a
    feature table that includes both structural and solvent descriptors. You would
    define a ComplexFragmentor class with associator as a list of tuples, where each
    tuple is a pair of column names and the corresponding feature generators. In this
    case, e.g.,

        associator = [("molecules", Augmentor(lower=a, upper=b)),
                      ("solvent":SolventVectorizer())]  # see CIMTools for features

    ComplexFragmentor assumes that one of the types of features will be structural,
    thus, "structure_column" parameter defines the column of the data frame where
    structures are found.
    """

    def __init__(
        self,
        associator: Sequence[Tuple[str, DescriptorLike]],
        structure_columns: Optional[List[str]] = None,
    ) -> None:
        self.structure_columns: List[str] = (
            [] if structure_columns is None else structure_columns
        )
        self.associator: List[Tuple[str, DescriptorLike]] = list(associator)
        # self.fragmentor = self.associator[self.structure_column]
        self.feature_names: List[str] = []
        self._name: str = "ComplexFragmentor"
        self._short_name: str = ".".join([c[1].short_name for c in associator])

    def fit(self, x: DataFrame, y: Optional[List[Any]] = None) -> "ComplexFragmentor":
        """
        Fits the calculator - finds all possible substructures in the
        given array of molecules/CGRs.

        :param x: the dataframe with the columns containing structures or solvents.
            Trains each calculator separately on the corresponding column.
        :type x: DataFrame

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        self.feature_names = []
        for k, v in self.associator:
            if k == "numerical":
                v.fit(x)
            else:
                v.fit(x[k])
            self.feature_names += [k + "::" + f for f in v.get_feature_names()]
        return self

    def transform(
        self,
        x: Union[DataFrame, Dict[str, Any], List[Any], pd.Series],
        y: Optional[List[Any]] = None,
    ) -> DataFrame:
        """
        Transforms the given data frame to a data frame of features
        with their values. Applies each feature generator
        separately, then concatenates them.

        :param x: the data frame to transform to feature table using
            trained feature list. Must contain columns indicated in the
            associator.
        :type x: DataFrame

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None

        The result has one row per row of ``x``, in the same order, and a fresh
        0-based index like the other calculators. ``x`` may therefore be any
        slice of a larger data frame.
        """
        x = self._as_frame(x)
        concat: List[DataFrame] = []
        for k, v in self.associator:
            block = v.transform(x) if k == "numerical" else v.transform(x[k])
            # Each calculator indexes its block differently (structural ones
            # restart from 0, PassThrough keeps the index of x). concat(axis=1)
            # would align on those labels and invent rows, so make every block
            # positional first.
            concat.append(block.reset_index(drop=True))
        res = pd.concat(concat, axis=1, sort=False)
        self._check_width(res.shape[1])
        res.columns = self.feature_names
        return res

    def transform_csr(
        self,
        x: Union[DataFrame, Dict[str, Any], List[Any], pd.Series],
        y: Optional[List[Any]] = None,
    ) -> csr_matrix:
        """
        Sparse (CSR) version of :meth:`transform`: every calculator produces
        its block sparsely (where it can) and the blocks are stacked
        horizontally, in the order of the feature names.
        """
        x = self._as_frame(x)
        blocks = [
            to_csr(v, x if k == "numerical" else x[k]) for k, v in self.associator
        ]
        res = sparse_hstack(blocks, format="csr")
        self._check_width(res.shape[1])
        return res

    def fit_transform(
        self,
        x: Union[DataFrame, Dict[str, Any], List[Any], pd.Series],
        y: Optional[List[Any]] = None,
        **fit_params: Any,
    ) -> DataFrame:
        """
        Fits every calculator and builds its block in the same pass, which
        for the fragment calculators halves the work of ``fit`` followed by
        ``transform``. The result is the same as that of ``transform``.
        """
        x = self._as_frame(x)
        self.feature_names = []
        concat: List[DataFrame] = []
        for k, v in self.associator:
            block = v.fit_transform(x if k == "numerical" else x[k])
            self.feature_names += [k + "::" + f for f in v.get_feature_names()]
            # Blocks are stacked by position, never by index label; see
            # :meth:`transform`.
            concat.append(block.reset_index(drop=True))
        res = pd.concat(concat, axis=1, sort=False)
        self._check_width(res.shape[1])
        res.columns = self.feature_names
        return res

    def fit_transform_csr(
        self,
        x: Union[DataFrame, Dict[str, Any], List[Any], pd.Series],
        y: Optional[List[Any]] = None,
    ) -> csr_matrix:
        """Sparse (CSR) version of :meth:`fit_transform`."""
        x = self._as_frame(x)
        self.feature_names = []
        blocks: List[csr_matrix] = []
        for k, v in self.associator:
            blocks.append(fit_to_csr(v, x if k == "numerical" else x[k]))
            self.feature_names += [k + "::" + f for f in v.get_feature_names()]
        res = sparse_hstack(blocks, format="csr")
        self._check_width(res.shape[1])
        return res

    @staticmethod
    def _as_frame(x: Any) -> DataFrame:
        """A single row given as a dict/list/Series becomes a one-row frame."""
        if not isinstance(x, DataFrame) and isinstance(x, (dict, list, pd.Series)):
            return pd.DataFrame(x if isinstance(x, list) else [x])
        return x

    def _check_width(self, columns: int) -> None:
        if columns != len(self.feature_names):
            raise ValueError(
                "The calculators produced {} columns, but the fitted "
                "ComplexFragmentor has {} features; was it fitted on data with "
                "the same columns?".format(columns, len(self.feature_names))
            )


# class Mordred2DCalculator(DescriptorCalculator, BaseEstimator, TransformerMixin):
#     """
#     Mordred2DCalculator class is a scikit-learn compatible transformer that
#     calculates Mordred 2D descriptors.
#     """
#     def __init__(self):
#         self._size = ()
#         self._name = "mordred2D"
#         self.calculator = None
#         self._short_name = "M2"

#     def fit(self, X, y=None):
#         """
#         Fits the Mordred calculator.

#         :param X: the array/list/... of molecules to train the calculator.
#         :type X: array-like, [MoleculeContainers]

#         :param y: required by default by scikit-learn standards, but
#             doesn't change the function at all.
#         :type y: None
#         """
#         mols = [Chem.MolFromSmiles(str(x)) for x in X]
#         self.calculator = Calculator(descriptors, ignore_3D=True)
#         matrix = self.calculator.pandas(mols).select_dtypes(include='number')
#         self.feature_names = list(matrix.columns)
#         return self

#     def transform(self, X, y=None):
#         """
#         Transforms the given array of molecules to a data frame
#         with features and their values.

#         :param X: the array/list/... of molecules to transform to feature table
#             using trained feature list.
#         :type X: array-like, [MoleculeContainers]

#         :param y: required by default by scikit-learn standards, but
#             doesn't change the function at all.
#         :type y: None
#         """
#         mols = [Chem.MolFromSmiles(str(x)) for x in X]
#         matrix = self.calculator.pandas(mols).select_dtypes(include='number')
#         return matrix[self.feature_names]


class PassThrough(DescriptorCalculator, BaseEstimator, TransformerMixin):
    """
    PassThrough is a sklearn-compatible transformer that passes a column
    from a Dataframe into the feature Dataframe without any changes. It
    is functionally identical to sklearn.compose ColumnTransformer's
    passthrough function. Needed to be compatible with
    ComplexFragmentor.
    """

    def __init__(self, column_names: List[str]) -> None:
        self.column_names: List[str] = column_names
        self.feature_names: List[str] = self.column_names
        self._name: str = "numerical"
        self._short_name: str = "N"
        self._size: Tuple[int, ...] = ()

    def fit(self, x: DataFrame, y: Optional[List[Any]] = None) -> "PassThrough":
        """
        Fits the calculator. Parameters are not necessary.
        """
        return self

    def transform(
        self, x: DataFrame, y: Optional[List[Any]] = None, check: bool = True
    ) -> DataFrame:
        """
        Returns the column without any transformation.

        :param x: dataframe from which the columns will be taken
        :type x: DataFrame

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None

        :param check: whenever to check all values are numerical.
        :type check: bool
        """
        df = pd.DataFrame(x[self.column_names], columns=self.column_names)
        if check and not df.map(lambda x: isinstance(x, (float, int))).all().all():
            raise ValueError("Non numerical value(s) provided to PassThrough")
        return df

    def get_feature_names(self) -> List[str]:
        return self.feature_names


class ChythonCircusNonhash(BaseEstimator, TransformerMixin):
    """
    ChythonCircus class is a scikit-learn compatible transformer that
    calculates the fragment features from molecules and Condensed
    Graphs of Reaction (CGR). The features are augmented
    substructures - atom-centered fragments that take into account atom
    and its environment. Implementation-wise, this takes all atoms in
    the molecule/CGR, and builds topological neighborhood spheres
    around them. All atoms and bonds that are in a sphere of certain
    radius (1 bond, 2 bonds, etc) are taken into the substructure. All
    such substructures are detected and stored as distinct features.
    The substructures will keep any rings found within them. The value
    of the feature is the number of occurrence of such substructure in
    the given molecule.

    .. deprecated::
        This is the old implementation and requires quite a long time to
        perform. It is kept for existing code and may be removed in a future
        version; use :class:`ChythonCircus` instead.

    The parameters of the augmentor are the lower and the upper limits
    of the radius. By default, both are set to 0, which means only the
    count of atoms. Additionally, only_dynamic flag indicates of only
    fragments that contain a dynamic bond or atom will be considered
    (only works in case of CGRs). fmt parameter defines the format in
    which the molecules are given to the calculator. "mol" if they are
    in Chython MoleculeContainer or CGRContainer, "smiles" if they are
    in SMILES.
    """

    def __init__(
        self,
        lower: int = 0,
        upper: int = 0,
        only_dynamic: bool = False,
        fmt: str = "mol",
    ) -> None:
        """
        Circus descriptor calculator constructor.

        :param lower: lower limit of the radius.
        :type lower: int

        :param upper: upper limit of the radius.
        :type upper: int

        :param only_dynamic: toggle for calculating only fragments with dynamic items.
        :type only_dynamic: bool

        param fmt: format of the molecules for input ('mol' for MoleculeContainers,
        'smiles' for strings).
        :type fmt: str
        """
        warn(
            "ChythonCircusNonhash is deprecated and may be removed in a future "
            "version of DOPTools; use ChythonCircus instead.",
            FutureWarning,
            stacklevel=2,
        )
        self.feature_names: List[str] = []
        self.features: List[Any] = []
        self.lower: int = lower
        self.upper: int = upper
        self.only_dynamic: bool = only_dynamic
        self.fmt: str = fmt
        self._name: str = "linear"
        self._size: Tuple[int, ...] = (lower, upper)

    def fit(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> "ChythonCircusNonhash":
        """
        Fits the calculator - finds all possible substructures in the
        given array of molecules/CGRs.

        :param X: the array/list/... of molecules/CGRs to train the augmentor.
            Collects all possible substructures.
        :type X: array-like, [MoleculeContainers, CGRContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        self.feature_names = []
        self.features = []
        for i, mol in enumerate(X):
            if self.fmt == "smiles":
                mol = smiles(mol)
            mol = cast(Union[MoleculeContainer, CGRContainer, ReactionContainer], mol)
            for length in range(self.lower, self.upper + 1):
                for atom in mol.atoms():
                    # deep is the radius of the neighborhood sphere in bonds
                    sub = mol.augmented_substructure([atom[0]], deep=length)
                    if sub not in self.features:
                        # if dynamic_only is on, skip all non-dynamic fragments
                        if self.only_dynamic and ">" not in str(sub):
                            continue
                        self.feature_names.append(str(sub))
                        self.features.append(sub)
        return self

    def transform(
        self,
        X: Iterable[Union[MoleculeContainer, CGRContainer, ReactionContainer, str]],
        y: Optional[List[Any]] = None,
    ) -> DataFrame:
        """
        Transforms the given array of molecules/CGRs to a data frame
        with features and their values.

        :param X: the array/list/... of molecules/CGRs to transform to feature table
            using trained feature list.
        :type X: array-like, [MoleculeContainers, CGRContainers]

        :param y: required by default by scikit-learn standards, but
            doesn't change the function at all.
        :type y: None
        """
        table = pd.DataFrame(columns=self.feature_names)
        for i, mol in enumerate(X):
            if self.fmt == "smiles":
                mol = smiles(mol)
            mol = cast(Union[MoleculeContainer, CGRContainer, ReactionContainer], mol)
            table.loc[len(table)] = 0
            for sub in self.features:
                # If CGRs are used, transformation of the substructure to the
                # CGR container is needed.
                mapping = list(sub.get_mapping(mol))
                # Mapping is the list of all possible substructure mappings into
                # the given molecule/CGR.
                table.loc[i, str(sub)] = len(mapping)
        return table

    def get_feature_names(self) -> List[str]:
        return self.feature_names


__all__ = [
    "ChythonCircus",
    "ChythonCircusNonhash",
    "ChythonLinear",
    "ComplexFragmentor",
    "DescriptorCalculator",
    "Fingerprinter",
    "PassThrough",
    "rows_to_array",
    "rows_to_csr",
    "to_csr",
    "fit_to_csr",
    "verify_name_cache",
    "NameClash",
]
