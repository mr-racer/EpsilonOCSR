"""What an answer may be used for, by its own marks. No model, no picture.

    settle(cx, raw) -> (kind, cx)
  molecule   one concrete structure
  markush    R groups, L, M, unknown ligands: a template, not a compound
  fragment   a bond is cut on the picture: a piece of a molecule
  repeat     a bracket with n, m, x ...: the size is not on the picture, no structure is given out (cx is empty)
A bracket with a whole number is written out before the decision. One that cannot be written out counts as `repeat`.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

from .beta_esmiles import _parse_cxsmiles_parts, expand_odan_beta_esmiles

SGROUP = re.compile(r",?Sg:n:([\d,]+):([^:|]*):[a-z]*")
MAX_REPEAT, MAX_ADDED = 40, 120


def _read(core: str) -> Optional[Chem.Mol]:
    par = Chem.SmilesParserParams()
    par.removeHs = False
    return Chem.MolFromSmiles(core, par)


def unroll(cx: str) -> Optional[str]:
    """The CXSMILES with every numbered bracket repeated, or None when it cannot be done safely."""
    core, names, ring = _parse_cxsmiles_parts(SGROUP.sub("", cx))
    mol = _read(core)
    if mol is None or ring:
        return None
    n0 = mol.GetNumAtoms()
    label: Dict[int, str] = {i: s for i, s in enumerate(names) if s and i < n0}
    w = Chem.RWMol(mol)
    used: set = set()
    for atoms_s, name in SGROUP.findall(cx):
        k, atoms = int(name), sorted(map(int, atoms_s.split(",")))
        inside = set(atoms)
        if not atoms or atoms[-1] >= n0:
            return None
        cuts: List[Tuple[int, int]] = [
            (i, q.GetIdx()) for i in atoms for q in mol.GetAtomWithIdx(i).GetNeighbors() if q.GetIdx() not in inside
        ]
        if not 2 <= k <= MAX_REPEAT or len(cuts) not in (1, 2) or used & inside or k * len(atoms) > MAX_ADDED:
            return None
        used |= inside
        if any(w.GetAtomWithIdx(v).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for c in cuts for v in c):
            return None
        a, o = cuts[-1]
        inner = [b for b in mol.GetBonds() if b.GetBeginAtomIdx() in inside and b.GetEndAtomIdx() in inside]
        if len(cuts) == 2:
            w.RemoveBond(a, o)
        last = a
        for _ in range(k - 1):
            new = {}
            for i in atoms:
                new[i] = w.AddAtom(mol.GetAtomWithIdx(i))
                if i in label:
                    label[new[i]] = label[i]
            for b in inner:
                w.AddBond(new[b.GetBeginAtomIdx()], new[b.GetEndAtomIdx()], b.GetBondType())
            if len(cuts) == 2:
                w.AddBond(last, new[cuts[0][0]], Chem.BondType.SINGLE)
                last = new[a]
            else:
                w.AddBond(o, new[a], Chem.BondType.SINGLE)
                w.GetAtomWithIdx(o).SetNumExplicitHs(0)
        if len(cuts) == 2:
            w.AddBond(last, o, Chem.BondType.SINGLE)
    m = w.GetMol()
    if Chem.SanitizeMol(m, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return None
    text = Chem.MolToSmiles(m)
    if not label:
        return text
    order = list(m.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
    return text + " |$" + ";".join(label.get(i, "") for i in order) + "$|"


def settle(cx: str, raw: str = "") -> Tuple[str, str]:
    """Kind of the answer and the CXSMILES that may be given out. `raw` is the E-SMILES of the same answer."""
    if not cx:
        return "none", ""
    marks = SGROUP.findall(cx)
    if raw.count("|Sg:") > len(marks):  # the bracket names an atom that does not exist and got lost on the way
        return "repeat", ""
    if "Sg:n:" in cx:
        if not marks or not all(n.strip().isdigit() and int(n) > 1 for _, n in marks):
            return "repeat", ""
        done = unroll(cx)
        if done is None:
            return "repeat", ""
        cx = done
    if "<d>" in raw.partition("<sep>")[2]:
        return "fragment", cx
    return ("markush" if "*" in cx.split(" |")[0] else "molecule"), cx


def settle_esmiles(raw: str) -> Tuple[str, str]:
    return settle(expand_odan_beta_esmiles(raw) or "", raw)
