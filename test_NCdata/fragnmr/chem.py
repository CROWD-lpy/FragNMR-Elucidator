"""Fragment graphs, molecular formulas and port assembly."""
import json
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se")
HEAVY = tuple(x for x in ELEMENTS if x != "H")
ATOM_DIM = len(HEAVY) + 9
BONDS = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
VERSION = "nmr_fragment_v3"


def formula_vector(text):
    terms = re.findall(r"([A-Z][a-z]?)(\d*)", text or "")
    if "".join(e + n for e, n in terms) != text or any(e not in ELEMENTS for e, _ in terms):
        raise ValueError(f"不支持的分子式: {text}")
    counts = Counter()
    for e, n in terms:
        counts[e] += int(n or 1)
    return np.asarray([counts[e] for e in ELEMENTS], dtype=np.int64)


def graph_data(mol):
    """保留每个真实原子；双向边由模型打包时产生。"""
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)  # 只使用是否在环中的标记，无需枚举最小环集合。
    real = [a for a in mol.GetAtoms() if a.GetAtomicNum()]
    remap = {a.GetIdx(): i for i, a in enumerate(real)}
    x = []
    for a in real:
        if a.GetSymbol() not in HEAVY:
            raise ValueError(f"不支持元素: {a.GetSymbol()}")
        bonds = [b for b in a.GetBonds() if b.GetOtherAtom(a).GetAtomicNum()]
        orders = [4 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble()) for b in bonds]
        x.append([float(a.GetSymbol() == e) for e in HEAVY] + [
            a.GetTotalNumHs() / 4, len(bonds) / 4,
            (a.GetDegree() - len(bonds)) / 4, float(a.GetIsAromatic()),
            float(a.IsInRing()), sum(b.GetBondTypeAsDouble() for b in a.GetBonds()) / 6,
            orders.count(1) / 4, orders.count(2) / 4, orders.count(3) / 4])
    edges = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in remap and v in remap:
            edges.append([remap[u], remap[v], 4 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble())])
    return {"x": x, "edges": edges}


class Catalog:
    def __init__(self, path):
        if path.suffix == ".json":
            catalog = json.loads(path.read_text(encoding="utf-8"))
        else:
            catalog = torch.load(path, map_location="cpu", weights_only=False)
        if catalog["version"] != VERSION:
            raise ValueError(f"Unsupported fragment catalog format: {catalog['version']}")
        self.__dict__.update(catalog)
        self.formulas = np.asarray(self.formulas, dtype=np.int64)
        self.port_totals = np.asarray(self.port_totals, dtype=np.int64)
        self.max_h_per_element = np.asarray(self.max_h_per_element, dtype=np.float32)

    def __len__(self):
        return len(self.tokens)


    def layout(self, ids):
        return self._layout(tuple(ids))

    @lru_cache(maxsize=1024)
    def _layout(self, ids):
        groups, atom_offset, group_offsets, atom_offsets, internal = [], 0, [], [], []
        for instance, fid in enumerate(ids):
            group_offsets.append(len(groups))
            atom_offsets.append(atom_offset)
            for g in self.groups[fid]:
                groups.append({**g, "instance": instance, "atom": atom_offset + g["host"], "fid": fid})
            internal.extend([[atom_offset + u, atom_offset + v, o] for u, v, o in self.graphs[fid]["edges"]])
            atom_offset += len(self.graphs[fid]["x"])
        return {"groups": groups, "group_offsets": group_offsets, "atom_offsets": atom_offsets,
                "internal": internal, "n_atoms": atom_offset,
                "owners": np.asarray([g["instance"] for g in groups]),
                "orders": np.asarray([g["order"] for g in groups]),
                "atoms": np.asarray([g["atom"] for g in groups]),
                "capacities": np.asarray([g["capacity"] for g in groups], dtype=np.int64)}


    def remaining(self, ids, edges):
        r = self.layout(ids)["capacities"].copy()
        for u, v in edges:
            r[u] -= 1
            r[v] -= 1
        return r

    def pair_mask(self, ids, edges):
        layout = self.layout(ids)
        groups = layout["groups"]
        n = len(groups)
        if not n:
            return np.zeros((0, 0), dtype=bool)
        r = self.remaining(ids, edges)
        inst, order = layout["owners"], layout["orders"]
        mask = (r[:, None] > 0) & (r[None, :] > 0) & (inst[:, None] != inst[None, :])
        mask &= order[:, None] == order[None, :]
        atoms = layout["atoms"]
        for u, v in edges:
            a = np.flatnonzero(atoms == groups[u]["atom"])
            b = np.flatnonzero(atoms == groups[v]["atom"])
            mask[np.ix_(a, b)] = False
            mask[np.ix_(b, a)] = False
        return mask

    def can_finish_bag(self, ids):
        if not ids:
            return False
        if len(ids) == 1 and self.port_totals[ids[0]] == 0:
            return True
        if any(self.port_totals[f] == 0 for f in ids):
            return False
        groups = self.layout(ids)["groups"]
        by_order = Counter()
        for g in groups:
            by_order[g["order"]] += g["capacity"]
        if any(k % 2 for k in by_order.values()) or sum(by_order.values()) // 2 < len(ids) - 1:
            return False
        return bool(np.all(self.pair_mask(ids, []).sum(1) >= self.remaining(ids, [])))

    def partial_feasible(self, ids, edges):
        r = self.remaining(ids, edges)
        if np.any(r < 0) or np.any(self.pair_mask(ids, edges).sum(1) < r):
            return False
        # 不允许在其他片段尚未接入时，把一个连通分量的所有切口封死。
        parents = list(range(len(ids)))
        def root(i):
            while parents[i] != i:
                i = parents[i]
            return i
        groups = self.layout(ids)["groups"]
        for u, v in edges:
            parents[root(groups[u]["instance"])] = root(groups[v]["instance"])
        comps = {root(i) for i in range(len(ids))}
        if len(comps) > 1:
            open_comps = {root(g["instance"]) for g, k in zip(groups, r) if k > 0}
            if open_comps != comps:
                return False
        return True

    def rebuild(self, ids, edges):
        layout = self.layout(ids)
        groups = layout["groups"]
        if not ids or np.any(self.remaining(ids, edges)) or not self.partial_feasible(ids, edges):
            return None
        try:
            with rdBase.BlockLogs():
                rw = Chem.RWMol()
                for fid in ids:
                    mol = Chem.MolFromSmiles(self.tokens[fid], sanitize=False)
                    remap = {}
                    for a in mol.GetAtoms():
                        if a.GetAtomicNum():
                            remap[a.GetIdx()] = rw.AddAtom(Chem.Atom(a))
                    for b in mol.GetBonds():
                        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                        if u in remap and v in remap:
                            rw.AddBond(remap[u], remap[v], b.GetBondType())
                seen = set()
                for u, v in edges:
                    a, b = groups[u], groups[v]
                    key = tuple(sorted((a["atom"], b["atom"])))
                    if a["instance"] == b["instance"] or a["order"] != b["order"] or key in seen:
                        return None
                    seen.add(key)
                    rw.AddBond(a["atom"], b["atom"], BONDS[a["order"]])
                mol = rw.GetMol()
                Chem.SanitizeMol(mol)
                if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetFormalCharge() or a.GetNumRadicalElectrons()
                                                         or a.GetIsotope() for a in mol.GetAtoms()):
                    return None
                smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                formula = rdMolDescriptors.CalcMolFormula(mol)
                parsed = Chem.MolFromSmiles(smiles)
                if parsed is None or rdMolDescriptors.CalcMolFormula(parsed) != formula:
                    return None
                return smiles, formula
        except (ValueError, RuntimeError, IndexError):
            return None
