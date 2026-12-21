"""SMILES -> DGL graph with FLARE's atom/bond features."""
from __future__ import annotations

import numpy as np
from rdkit import Chem

from fest.constants import ELEMENTS


class MolToGraph:
    """Atom order = RDKit parse order (matches FastMAGMa indices)."""

    def __init__(self, atom_feature: str = "full", bond_feature: str = "full"):
        import dgllife.utils as cu

        self.cu = cu
        self.node_featurizer = self._atom_featurizer(atom_feature)
        self.edge_featurizer = self._bond_featurizer(bond_feature)

    def __call__(self, smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return self.cu.mol_to_bigraph(
            mol, node_featurizer=self.node_featurizer, edge_featurizer=self.edge_featurizer,
            add_self_loop=True, num_virtual_nodes=0, canonical_atom_order=False)

    def _atom_featurizer(self, mode):
        cu = self.cu

        def bond_types(atom):
            bt = np.array([cu.bond_type_one_hot(b) for b in atom.GetBonds()])
            return [any(bt[:, i]) for i in range(bt.shape[1])]

        def atom_type(atom):
            return cu.atom_type_one_hot(atom, allowable_set=list(ELEMENTS), encode_unknown=True)

        if mode == "light":
            funcs = [cu.atom_mass, atom_type]
        elif mode == "medium":
            funcs = [cu.atom_mass, atom_type, bond_types, cu.atom_total_degree_one_hot,
                     cu.atom_total_num_H_one_hot, cu.atom_is_aromatic_one_hot,
                     cu.atom_is_in_ring_one_hot]
        elif mode == "full":
            funcs = [cu.atom_mass, atom_type, bond_types, cu.atom_degree_one_hot,
                     cu.atom_total_degree_one_hot, cu.atom_explicit_valence_one_hot,
                     cu.atom_implicit_valence_one_hot, cu.atom_hybridization_one_hot,
                     cu.atom_total_num_H_one_hot, cu.atom_formal_charge_one_hot,
                     cu.atom_num_radical_electrons_one_hot, cu.atom_is_aromatic_one_hot,
                     cu.atom_is_in_ring_one_hot, cu.atom_chiral_tag_one_hot]
        else:
            raise ValueError(f"atom_feature must be light/medium/full, got {mode}")
        return cu.BaseAtomFeaturizer({"h": cu.ConcatFeaturizer(funcs)})

    def _bond_featurizer(self, mode):
        cu = self.cu
        if mode == "light":
            return cu.BaseBondFeaturizer(
                featurizer_funcs={"e": cu.ConcatFeaturizer([cu.bond_type_one_hot])}, self_loop=True)
        if mode == "full":
            return cu.CanonicalBondFeaturizer(bond_data_field="e", self_loop=True)
        raise ValueError(f"bond_feature must be light/full, got {mode}")
