# -*- coding: utf-8 -*-
# mypy: ignore-errors
# flake8: noqa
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


import itertools
from io import StringIO
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chython import CGRContainer, MoleculeContainer, ReactionContainer, smiles
from chython.algorithms import depict as DEPICT
from IPython.display import HTML
from matplotlib.cm import Blues, PiYG, RdYlGn
from matplotlib.colors import rgb2hex
from pandas import DataFrame, Series
from sklearn import base
from sklearn.pipeline import Pipeline

from doptools.chem.chem_features import (
    ChythonCircus,
    ChythonCircusNonhash,
    ChythonLinear,
    ComplexFragmentor,
)
from doptools.chem.utils import strip_stereo

supported_fragmentors = (ChythonCircusNonhash, ChythonCircus, ChythonLinear)


class ColorAtom:
    """
    ColorAtom class implements the approach of calculating atomic contributions to the prediction
    by a model built using fragment descriptors. The approach is based on the approximation that the
    weight of a fragment can be calculated as a partial derivative of the model's prediction, and the
    atoms in the fragment contribute equally to this weight. The approach is developed and reported in

    G. Marcou, D. Horvath, V. Solov’ev, A. Arrault, P. Vayer and A. Varnek
    Interpretability of SAR/QSAR models of any complexity by atomic contributions
    Mol. Inf., 2012, 31(9), 639-642, 2012

    Current implementation is designed for regression tasks, for models built with Scikit-learn library and
    using CircuS fragments implemented in this library.
    """

    def __init__(
        self,
        fragmentor=None,
        model=None,
        is_complex: bool = False,
        structure_cols: List = None,
        colormap=None,
        reaction=None,
    ):
        DEPICT.depict_settings(monochrome=True, aam=False)
        self.model = model
        self.pipeline = None
        self.model_type = "R"
        self.fragmentor = fragmentor
        self.descriptors = []
        # self.isida_like = isida_like
        if isinstance(self.fragmentor, ComplexFragmentor):
            self.complex = True
        else:
            self.complex = is_complex
        self.reaction = reaction
        self.structure_cols = structure_cols
        self.colormap = colormap

    def set_pipeline(self, pipeline: Pipeline, fragmentor_pos_in_pipeline: int = 0):
        """Sets the fragmentor and model of the ColorAtom class via sklearn Pipeline. The fragmentor of
        the ColorAtom object is set as the nth position in the pipeline, the model as the rest.

        Parameters
        ----------
        pipeline : sklearn Pipeline class
            the pipeline containing fragmentor, preprocessing and the model

        fragmentor_pos_in_pipeline : int
            the position of the fragmentor in the pipeline, 0 by default

        Returns
        -------
        None
        """
        self.pipeline = pipeline
        if self.fragmentor is None:
            self.fragmentor = self.pipeline[fragmentor_pos_in_pipeline]
        self.descriptors = np.array(self.fragmentor.get_feature_names())
        if isinstance(self.fragmentor, ComplexFragmentor):
            self.complex = True
            if self.structure_cols is None:
                self.structure_cols = list(
                    set(
                        [
                            c
                            for c, f in self.fragmentor.associator
                            if isinstance(f, supported_fragmentors)
                        ]
                    )
                )
        self.model = Pipeline(
            [p for i, p in enumerate(pipeline.steps) if i != fragmentor_pos_in_pipeline]
        )
        if issubclass(self.pipeline[-1].__class__, base.ClassifierMixin):
            self.model_type = "C"
            if self.colormap is None:
                self.colormap = Blues
        else:
            if self.colormap is None:
                self.colormap = PiYG

    # Largest increase of a fragment count tried when looking for the change
    # that flips a classifier's prediction.
    MAX_INCREASE = 100

    def _is_structural(self, descriptor: str) -> bool:
        if not self.complex:
            return True
        return descriptor.split("::", 1)[0] in self.structure_cols

    def _descriptor_weights(self, descriptor_vector: DataFrame) -> np.ndarray:
        """
        Weight of every descriptor for the given (single row) descriptor vector.

        Regression: the change of the prediction when one occurrence of the
        fragment is removed (true prediction - new prediction).

        Classification: 1 / (smallest change of the fragment count, down to 0 or
        up by at most ``MAX_INCREASE``, that changes the predicted class); 0 if
        no such change exists.

        Only fragments present in the molecule (count > 0) and, for a
        ComplexFragmentor, only structural descriptors get a weight.
        """
        values = descriptor_vector.to_numpy(dtype=float)[0]
        weights = np.zeros(len(values))
        present = [
            j
            for j, d in enumerate(self.descriptors)
            if values[j] > 0 and self._is_structural(d)
        ]
        if not present:
            return weights
        columns = descriptor_vector.columns
        true_prediction = self.model.predict(descriptor_vector)[0]

        if self.model_type == "R":
            rows = np.repeat(values[None, :], len(present), axis=0)
            rows[np.arange(len(present)), present] -= 1
            new_predictions = self.model.predict(pd.DataFrame(rows, columns=columns))
            weights[present] = true_prediction - new_predictions
            return weights

        for j in present:
            count = int(values[j])
            candidates = np.array(
                list(range(count - 1, -1, -1))
                + list(range(count + 1, count + self.MAX_INCREASE + 1))
            )
            rows = np.repeat(values[None, :], len(candidates), axis=0)
            rows[:, j] = candidates
            flipped = (
                self.model.predict(pd.DataFrame(rows, columns=columns))
                != true_prediction
            )
            if flipped.any():
                weights[j] = 1.0 / np.abs(candidates[flipped] - count).min()
        return weights

    def _fragment_atoms(self, target, fragment: str) -> set:
        """Atoms of ``target`` (molecule or reaction) covered by the fragment."""
        fragment = strip_stereo(fragment)
        if "*" in fragment:
            fragment = self._aromatize(fragment)
        if isinstance(target, ReactionContainer):
            mappings = self._frag2cgr(fragment).get_mapping(target.compose())
        else:
            mappings = smiles(fragment).get_mapping(target)
        return set(itertools.chain.from_iterable(m.values() for m in mappings))

    def calculate_atom_contributions(self, mol) -> dict:
        """Calculates the atom contribution with the partial derivative approach for the given molecule.
        If the fragmentor is an object of ComplexFragmentor class, a dataframe with the columns required
        by the ComplexFragmentor is accepted. In the latter case, atom contributions will be calculated
        for each structural column in the ComplexFragmentor.

        Parameters
        ----------
        mol : [MoleculeContainer,CGRContainer,Series]
            the molecule(s) for which the atom contributions will be calculated

        Returns
        -------
        atom_weights: Dict[MoleculeContainer: Dict[int:float]]
            dictionary in form {Molecule: {atom1:weight1, atom2:weight2, ...}}
        """
        targets = [mol[m] for m in self.structure_cols] if self.complex else [mol]
        atom_weights = {}
        for t in targets:
            if isinstance(t, ReactionContainer):
                atom_weights[t] = {
                    i[0]: 0 for react in t.molecules() for i in react.atoms()
                }
            else:
                atom_weights[t] = {i[0]: 0 for i in t.atoms()}

        if not isinstance(mol, Series):
            descriptor_vector = self.fragmentor.transform([mol])
        else:
            descriptor_vector = self.fragmentor.transform(mol)

        weights = self._descriptor_weights(descriptor_vector)
        for d, w in zip(self.descriptors, weights):
            if w == 0:
                continue
            if self.complex:
                mol_name, fragment = d.split("::", 1)
                target = mol[mol_name]
            else:
                fragment, target = d, mol
            for a in self._fragment_atoms(target, fragment):
                atom_weights[target][a] += w
        return atom_weights

    def output_html(
        self,
        mol,
        ipython: bool = True,
        colorbar: bool = False,
        external_limits: List = None,
        contributions: Dict = None,
    ):
        """For the given molecule (DataFrame if complex), generates the SVG image where the contributions
        of atoms are depicted with colors (purple for negative contributions, green for positive, by default).
        The depiction is based on the CGRTools Depict class and method.
        The method returns an HTML object which contains as many pictures, as there are molecules to depict.

        Parameters
        ----------
        mol : [MoleculeContainer,CGRContainer,DataFrame]
            the molecule for which the image of atom contributions will be generated

        contributions: Dict [optional]
            If previously calculated by calculate_atom_contributions and given,
            the contribution of the molecule will not be recalculated.

        ipython: bool [optional]
            If True, an IPython-like object is returned. If False, the html code is returned

        colorbar: bool [optional]
            If True, the colorbar is added to the image

        external_limits: list [optional]
            If given in the format [min, max], it will be used as limits for the color scale.

        Returns
        -------
        html: HTML object
            an HTML object or str containing SVG image for each structure with colored atomic contributions.
        """

        if self.complex:
            svgs = self._draw_multiple_molecules(
                mol,
                colorbar=colorbar,
                external_limits=external_limits,
                contributions=contributions,
            )
        else:
            svgs = self._draw_one_molecule(
                mol,
                colorbar=colorbar,
                external_limits=external_limits,
                contributions=contributions,
            )
        no_wrap_div = (
            '<div style="white-space: nowrap; align-items: middle">'
            + "{}" * len(svgs)
            + "</div>"
        )
        return HTML(no_wrap_div.format(*svgs)) if ipython else no_wrap_div.format(*svgs)

    def output_colorbar_html(
        self,
        minv: float,
        maxv: float,
        width: float,
        height: float,
        orient: str = "vertical",
        nticks: int = 5,
        ipython: bool = True,
    ):
        """
        Returns the colorbar for the contributions as an external svg
        """
        svg = self._colorbar_to_svg(minv, maxv, width, height, orient, nticks)
        no_wrap_div = '<div style="white-space: nowrap; align-items: middle">{}</div>'
        return HTML(no_wrap_div.format(svg)) if ipython else no_wrap_div.format(svg)

    def _draw_one_molecule(
        self,
        mol,
        contributions=None,
        print_limits: bool = False,
        colorbar: bool = False,
        external_limits: List = None,
    ):
        if contributions is None:
            contributions = self.calculate_atom_contributions(mol)

        if external_limits is not None:
            min_value, max_value = external_limits
            if min_value > np.min(list(contributions[mol].values())):
                print(
                    "WARNING! The minimum value of the molecule's atomic contributions is lower than the given lower limit."
                )
            if max_value < np.max(list(contributions[mol].values())):
                print(
                    "WARNING! The maximum value of the molecule's atomic contributions is higher than the given upper limit."
                )
        else:
            max_value = np.max(list(contributions[mol].values()))
            min_value = np.min(list(contributions[mol].values()))

        if print_limits:
            print("Min value:", min_value, ", max value:", max_value)

        for m in contributions.keys():
            contr = contributions[m]
            if isinstance(m, ReactionContainer):
                if self.reaction == "reactants":
                    m = self._unite_mol_list(m.reactants)
                elif self.reaction == "products":
                    m = self._unite_mol_list(m.products)
            ext_svg = m.depict()[:-6]
            ext_svg = '<svg style="background-color:white" ' + ext_svg[4:]
            for k, c in contr.items():
                try:  # for chython versions < 2
                    x, y = m.atom(k).xy[0], -m.atom(k).xy[1]
                except:  # for chython versions >= 2
                    x, y = m.atom(k).xy.x, -m.atom(k).xy.y
                x, y = m.atom(k).x, -m.atom(k).y
                if len(m.atom(k).atomic_symbol) > 1:
                    x -= 0.1
                if self.model_type == "R":
                    color = rgb2hex(
                        self.colormap(
                            (c + max(np.abs([min_value, max_value])))
                            / 2.0
                            / max(np.abs([min_value, max_value]))
                        )
                    )
                elif self.model_type == "C":
                    color = rgb2hex(
                        self.colormap((c - min_value) / (max_value - min_value))
                    )
                ext_svg += '<circle cx="{}" cy="{}" r="0.33" stroke="{}" stroke-width="0.1" fill="none" />'.format(
                    x, y, color
                )
            ext_svg += "</svg>"
            if colorbar:
                cm_svg = self._colorbar_to_svg(
                    min_value,
                    max_value,
                    width=float(ext_svg.split('"')[3][:-2]) / 8 + 1.01,
                    height=float(ext_svg.split('"')[3][:-2]),
                )
                return [ext_svg, cm_svg]
            return [ext_svg]

    def _draw_multiple_molecules(
        self,
        mol_series: pd.Series,
        colorbar: bool = True,
        contributions: Dict = None,
        print_limits: bool = False,
        external_limits: List = None,
    ):
        if contributions is None:
            contributions = self.calculate_atom_contributions(mol_series)
        if external_limits is None:
            numerical_contributions = sum(
                [list(cc.values()) for cc in contributions.values()], []
            )
            if self.model_type == "C":
                max_value = np.max(numerical_contributions)
                min_value = np.min(numerical_contributions)
            else:  # R
                max_value = np.max(np.abs(numerical_contributions))
                min_value = -max_value
        else:
            min_value, max_value = external_limits
        nb_mol = len(self.structure_cols)
        svgs = []
        for m in range(nb_mol):
            svgs += self._draw_one_molecule(
                mol_series[self.structure_cols][m],
                contributions={
                    mol_series[self.structure_cols][m]: contributions[
                        mol_series[self.structure_cols][m]
                    ]
                },
                print_limits=print_limits,
                external_limits=[min_value, max_value],
                colorbar=True if (colorbar and m + 1 == nb_mol) else False,
            )
        return svgs

    def _plot_to_svg(self) -> str:
        s = StringIO()
        plt.savefig(s, format="svg")
        plt.close()  # https://stackoverflow.com/a/18718162/14851404
        return s.getvalue()

    def _colorbar_to_svg(
        self,
        min_value: float,
        max_value: float,
        width: float,
        height: float,
        orient: str = "vertical",
        nticks: int = 5,
    ):
        cm = 1 / 2.54
        fig = plt.figure(figsize=(1, 8))
        if orient == "vertical":
            ax = fig.add_axes((0.05, 0.15, 0.15, 0.80))
        else:
            ax = fig.add_axes((0.05, 0.50, 0.80, 0.45))

        if self.model_type == "C":
            norm = mpl.colors.Normalize(vmin=min_value, vmax=max_value)
            cb1 = mpl.colorbar.ColorbarBase(
                ax,
                cmap=self.colormap,
                norm=norm,
                orientation=orient,
                ticks=np.linspace(min_value, max_value, nticks),
            )
        else:
            norm = mpl.colors.Normalize(
                vmin=-max(np.abs(min_value), np.abs(max_value)),
                vmax=max(np.abs(min_value), np.abs(max_value)),
            )
            cb1 = mpl.colorbar.ColorbarBase(
                ax,
                cmap=self.colormap,
                norm=norm,
                orientation=orient,
                ticks=np.linspace(
                    -max(np.abs(min_value), np.abs(max_value)),
                    max(np.abs(min_value), np.abs(max_value)),
                    nticks,
                ),
            )

        cb1.ax.tick_params(labelsize="small")
        fig.set_size_inches(width * cm, height * cm / 2)

        return self._plot_to_svg()[156:]

    def _full_mapping_from_descriptor(self, mol, isida_fragment):
        subfragments = isida_fragment.split(",")
        central_atom = subfragments[-1][1:]
        subfragments = [i[1:-1] for i in subfragments[:-1]]

        full_mapping = []

        for atom in mol.atoms():
            if atom[1].atomic_symbol == central_atom:
                struct = mol.augmented_substructure(
                    [atom[0]], deep=len(self._only_atoms(subfragments[0])) - 1
                )
                for frag in set(subfragments):
                    needed_count = subfragments.count(frag)
                    real_frags = list(smiles(self._aromatize(frag)).get_mapping(struct))
                    real_frags = [i for i in real_frags if i[1] == atom[0]]
                    real_count = len(real_frags)
                    if needed_count < real_count:
                        for f in real_frags:
                            last_atom = f[len(self._only_atoms(subfragments[0]))]
                            smaller_struct = mol.augmented_substructure(
                                [atom[0]],
                                deep=len(self._only_atoms(subfragments[0])) - 2,
                            )
                            if last_atom in [j[0] for j in smaller_struct.atoms()]:
                                real_count -= 1
                    if needed_count == real_count:
                        for f in real_frags:
                            full_mapping += f.values()
        return set(full_mapping)

    def _aromatize(self, text):
        res = list(text)
        for i, symbol in enumerate(res):
            if symbol == "*":
                res[i - 1] = res[i - 1].lower()
                res[i + 1] = res[i + 1].lower()

        for i, symbol in enumerate(res):
            if symbol == "*":
                res[i] = ""

        return "".join(res)

    def _only_atoms(self, text):
        res = list(text)
        for i, symbol in enumerate(res):
            if symbol == "*" or symbol == "=" or symbol == "-" or symbol == "#":
                res[i] = ""
        return "".join(res)

    def _isida2cgrtools(self, text):
        res = list(text)
        for i, symbol in enumerate(res):
            if symbol == "+":
                res[i] = "#"
        text = "".join(res)
        text = (
            text.replace("2>1", "[=>-]").replace("2>3", "[=>#]").replace("2>0", "[=>.]")
        )
        text = (
            text.replace("1>2", "[->=]").replace("1>3", "[->#]").replace("1>0", "[->.]")
        )
        text = (
            text.replace("3>2", "[#>=]").replace("3>1", "[#>-]").replace("3>0", "[#>.]")
        )
        text = (
            text.replace("0>2", "[.>=]").replace("0>3", "[.>#]").replace("0>1", "[.>-]")
        )
        return text

    def _frag2cgr(self, frag_smiles):
        if ">" in frag_smiles:
            frag1 = frag_smiles
            while frag1.find(">") > 0:
                dyn_bond = frag1[frag1.index(">") - 2 : frag1.index(">") + 3]
                frag1 = frag1.replace(dyn_bond, dyn_bond[1], 1)
            frag2 = frag_smiles
            while frag2.find(">") > 0:
                dyn_bond = frag2[frag2.index(">") - 2 : frag2.index(">") + 3]
                frag2 = frag2.replace(dyn_bond, dyn_bond[-2], 1)
            frag_cgr = ReactionContainer(
                reactants=[smiles(frag1)], products=[smiles(frag2)]
            ).compose()
        else:
            frag_cgr = ReactionContainer(
                reactants=[smiles(frag_smiles)], products=[smiles(frag_smiles)]
            ).compose()

        return frag_cgr

    def _unite_mol_list(self, mols):
        if len(mols) == 1:
            return mols[0]
        elif len(mols) == 2:
            return mols[0].union(mols[1], remap=True)
        else:
            uni = mols[0].union(mols[1], remap=True)
            for i in range(2, len(mols)):
                uni = uni.union(mols[i], remap=True)
            return uni


__all__ = ["ColorAtom"]
