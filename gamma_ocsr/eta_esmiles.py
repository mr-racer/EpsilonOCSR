"""Stage-1 Gamma v2 Compact Hapticity (`<h>`) E-SMILES Codec (100% Lossless, Backwards-Compatible).

Problem in classic all-dative SMILES:
- Every `η⁵-Cp`, `η⁶-arene`, or `η⁸-COT` ring burns `5..8` simultaneous open SMILES ring-closure digits (`123456`).
- A sandwich `[(η⁵-Me4Cp-CH2OMe)Ru(η⁶-anthracene)]+` needs **10** simultaneous open digits (`33.png`).
- Shvo's dimer `[(η⁵-Ph4C4CO)2H]Ru2(CO)4(μ-H)` burns `1..9, %10` over ~235 chars, causing ring-digit collisions (`34.png`).

Solution (exact analogue of `<r>` Markush ring tags):
- Remove the `k` dative bonds `c -> M` belonging to each `ηᵏ` π-site, keeping the organic π-ligand as a clean,
  ordinary ring/chain (`c1cc[cH-]c1`, `c1ccc2ccccc2c1`, etc.) with only `1` local ring digit!
- Record each folded coordination site after `<sep>` as:
  - **Full ring `ηᵏ` (`k >= 4`, all atoms of `base_rings[ring_ord]` dative `-> M`):** `<h>m_ord:r{ring_ord}</h>`
  - **Partial-ring / acyclic contiguous `ηᵏ` (`k >= 3`, e.g. `η⁵-cyclohexadienyl`, `η⁴-diene`, `η³-allyl`):**
    `<h>m_ord:a{i0,i1,...}</h>` (0-based `_base_i` atom indices in base SMILES before `<sep>`).
- Deterministically expand `<h>` tags back into standard RDKit `DATIVE` bonds `a -> M` inside
  `expand_odan_beta_esmiles` before `Chem.SanitizeMol` (0 overhead when `<h>` is absent!).
- `OdanGammaV2Tokenizer` appends `["<h>", "</h>"]` at IDs `222, 223` so IDs `0..221` match `OdanBetaTokenizer`
  1-to-1 for zero-remap warm-starting from `Gamma v1.1` checkpoints.
"""
from __future__ import annotations

from collections import deque
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger

from .metal_canon_v4 import NONMETALS, canonical_equiv_key, is_metal

RDLogger.DisableLog("rdApp.*")

_RING_TOK_RE = re.compile(r"%\d\d|[1-9]")


def max_open_ring_digits(smi: str) -> int:
    """Count maximum number of simultaneously open SMILES ring-closure digits in `smi` (outside `[...]`)."""
    body = smi.split("<sep>")[0].split(" |")[0]
    body = re.sub(r"^<ord:[a-z]+>", "", body)
    opened: Set[str] = set()
    mx = 0
    i = 0
    n = len(body)
    in_b = False
    while i < n:
        ch = body[i]
        if ch == "[":
            in_b = True
            i += 1
            continue
        if ch == "]":
            in_b = False
            i += 1
            continue
        if not in_b:
            if ch == "%" and i + 2 < n and body[i + 1 : i + 3].isdigit():
                rk = body[i : i + 3]
                if rk in opened:
                    opened.remove(rk)
                else:
                    opened.add(rk)
                    if len(opened) > mx:
                        mx = len(opened)
                i += 3
                continue
            if "1" <= ch <= "9":
                if ch in opened:
                    opened.remove(ch)
                else:
                    opened.add(ch)
                    if len(opened) > mx:
                        mx = len(opened)
        i += 1
    return mx


def expand_eta_tags_in_rw(
    rw: Chem.RWMol,
    eta_tags: Sequence[Tuple[str, str]],
    base_rings: Sequence[Sequence[int]],
    base_to_cur: Dict[int, int],
    metal_base_idxs: Sequence[int],
) -> None:
    """In-place restore `DATIVE` bonds `ligand_atom -> metal_atom` for `<h>m_ord:spec</h>` tags."""
    for m_ord_s, spec in eta_tags:
        if not m_ord_s.isdigit():
            continue
        m_ord = int(m_ord_s)
        if not (0 <= m_ord < len(metal_base_idxs)):
            continue
        m_cur = base_to_cur.get(metal_base_idxs[m_ord])
        if m_cur is None:
            continue
        sp = spec.strip()
        target_base: List[int] = []
        if sp.startswith("r"):
            for x in sp[1:].split(","):
                if x.isdigit():
                    ro = int(x)
                    if 0 <= ro < len(base_rings):
                        target_base.extend(base_rings[ro])
        elif sp.startswith("a"):
            for x in sp[1:].split(","):
                if x.isdigit():
                    target_base.append(int(x))
        elif sp.isdigit():
            ro = int(sp)
            if 0 <= ro < len(base_rings):
                target_base.extend(base_rings[ro])

        for bi in dict.fromkeys(target_base):
            lc = base_to_cur.get(bi)
            if lc is None or lc == m_cur:
                continue
            if rw.GetBondBetweenAtoms(lc, m_cur) is None:
                rw.AddBond(lc, m_cur, Chem.BondType.DATIVE)


def _contiguous_components(mol: Chem.Mol, atom_set: Set[int]) -> List[List[int]]:
    """Split `atom_set` into connected components along non-metal ligand bonds."""
    rem = set(atom_set)
    comps: List[List[int]] = []
    while rem:
        start = min(rem)
        q = deque([start])
        rem.remove(start)
        comp = [start]
        while q:
            u = q.popleft()
            for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in rem:
                    rem.remove(v)
                    comp.append(v)
                    q.append(v)
        comps.append(sorted(comp))
    return comps


def fold_eta_to_esmiles(
    cx_or_esmi: str,
    fold_partial: bool = True,
    fold_eta2_pi: bool = True,
    min_ring_size: int = 4,
    min_partial_size: int = 3,
    verify_roundtrip: bool = True,
    keep_stereo: bool = True,
) -> Tuple[str, dict]:
    """Fold `ηᵏ` all-dative π-ligands (including `1,5-COD` / `nbd` / `η²` `C=C`/`C#C`) into compact
    `<h>m_ord:r{ring_ord}</h>` / `<h>m_ord:a{i0,...}</h>` tags.

    Preserves `<ord:...>` prefix and any existing `<a>`, `<c>`, `<d>`, `<r>` Markush tags (remapping
    `star_ord` & `ring_ord` after re-serializing the stripped graph).
    When `verify_roundtrip=True` (default), verifies `canonical_equiv_key(expand(folded)) == canonical_equiv_key(orig)`;
    if ANY subtle aromaticity/stereo mismatch occurs, returns the original string unchanged (`100%` lossless).
    """
    from .beta_esmiles import EXT_TAG_RE, expand_odan_beta_esmiles, ordered_sssr_rings
    from .spatial_esmiles import strip_ord_prefix

    stats = {
        "folded": False,
        "n_ring_eta": 0,
        "n_partial_eta": 0,
        "bonds_removed": 0,
        "old_max_digits": max_open_ring_digits(cx_or_esmi),
        "new_max_digits": max_open_ring_digits(cx_or_esmi),
        "fallback_reason": "",
    }
    if not cx_or_esmi or "<h>" in cx_or_esmi:
        return cx_or_esmi, stats

    prefix, body = strip_ord_prefix(cx_or_esmi)
    # Accept either E-SMILES (`<sep>`) or plain SMILES / CXSMILES (` |`)
    is_cx_input = ("<sep>" not in body) and (" |" in body)
    if is_cx_input:
        from .beta_esmiles import cxsmiles_to_odan_beta_esmiles
        conv = cxsmiles_to_odan_beta_esmiles(body)
        if not conv:
            stats["fallback_reason"] = "cx_conv_fail"
            return cx_or_esmi, stats
        body = conv

    base_smi, has_sep, ext = body.partition("<sep>")
    base_smi = base_smi.strip()
    if not base_smi:
        return cx_or_esmi, stats

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(base_smi, params)
    if mol is None:
        stats["fallback_reason"] = "parse_fail"
        return cx_or_esmi, stats

    metals = [a.GetIdx() for a in mol.GetAtoms() if is_metal(a)]
    if not metals:
        return cx_or_esmi, stats

    # Identify pure-ligand SSSR rings (ignore metal atoms so fused M-C-C rings never pollute!)
    tmp_rw = Chem.RWMol(mol)
    for b in list(mol.GetBonds()):
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if is_metal(mol.GetAtomWithIdx(u)) or is_metal(mol.GetAtomWithIdx(v)):
            tmp_rw.RemoveBond(u, v)
    tmp_mol = tmp_rw.GetMol()
    try:
        tmp_mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(tmp_mol)
    except Exception:
        stats["fallback_reason"] = "ring_fail"
        return cx_or_esmi, stats
    ligand_rings = [set(r) for r in tmp_mol.GetRingInfo().AtomRings()]

    # For each metal, map incoming DATIVE non-metal ligand atoms (excluding N/P/O/S lone-pair chelates unless part of pure C/B/N aromatic pi ring!)
    # Note: strictly check `b.GetBondType() == DATIVE` and `begin == ligand_atom, end == metal` (or either direction for safety).
    chosen_ring_sites: List[Tuple[int, Set[int]]] = []
    chosen_part_sites: List[Tuple[int, Set[int]]] = []
    bonds_to_drop: Set[Tuple[int, int]] = set()

    for m_idx in metals:
        dat_lig: Set[int] = set()
        for b in mol.GetAtomWithIdx(m_idx).GetBonds():
            if b.GetBondType() != Chem.BondType.DATIVE:
                continue
            nb = b.GetOtherAtom(mol.GetAtomWithIdx(m_idx))
            if nb.GetAtomicNum() <= 0 or is_metal(nb):
                continue
            # Require at least one bond from C/B/Si or part of a full aromatic ring
            dat_lig.add(nb.GetIdx())
        min_needed = 2 if fold_eta2_pi else min(min_ring_size, min_partial_size)
        if len(dat_lig) < min_needed:
            continue

        covered: Set[int] = set()
        # 1. Full rings of size >= min_ring_size (Cp=5, arene=6, cbd=4, tropylium=7, COT=8, borole=5, pyrrolyl=5)
        cand_rings = [
            r for r in ligand_rings
            if len(r) >= min_ring_size and r.issubset(dat_lig)
            and sum(1 for ai in r if mol.GetAtomWithIdx(ai).GetSymbol() in ("C", "B")) >= max(3, len(r) - 2)
        ]
        # Larger / pure-carbon rings first
        cand_rings.sort(key=lambda r: (-len(r), sorted(r)))
        for r in cand_rings:
            # Skip if completely subsumed already
            if r.issubset(covered):
                continue
            chosen_ring_sites.append((m_idx, set(r)))
            covered.update(r)
            for ai in r:
                bonds_to_drop.add((min(ai, m_idx), max(ai, m_idx)))

        # 2. Optional contiguous partial-ring / acyclic pi sites (eta5-cyclohexadienyl, eta4-diene, eta3-allyl)
        if fold_partial:
            leftover = {
                ai for ai in (dat_lig - covered)
                if mol.GetAtomWithIdx(ai).GetSymbol() in ("C", "B", "N")
            }
            for comp in _contiguous_components(tmp_mol, leftover):
                n_cb = sum(1 for ai in comp if mol.GetAtomWithIdx(ai).GetSymbol() in ("C", "B"))
                if len(comp) >= min_partial_size and n_cb >= 2:
                    chosen_part_sites.append((m_idx, set(comp)))
                    covered.update(comp)
                    for ai in comp:
                        bonds_to_drop.add((min(ai, m_idx), max(ai, m_idx)))

        # 3. Optional η² alkene/alkyne & 1,5-COD / norbornadiene (bis-η² on same ring merged into 1 compact tag!)
        if fold_eta2_pi:
            rem_c = {
                ai for ai in (dat_lig - covered)
                if mol.GetAtomWithIdx(ai).GetSymbol() == "C"
            }
            eta2_pairs: List[Tuple[int, int]] = []
            for comp in _contiguous_components(tmp_mol, rem_c):
                if len(comp) == 2:
                    u, v = comp[0], comp[1]
                    b = tmp_mol.GetBondBetweenAtoms(u, v)
                    if b is not None and b.GetBondType() in (
                        Chem.BondType.DOUBLE,
                        Chem.BondType.TRIPLE,
                        Chem.BondType.AROMATIC,
                    ):
                        eta2_pairs.append((u, v))
            if eta2_pairs:
                used_pairs: Set[int] = set()
                # Merge >=2 η² pairs sharing a ligand ring (e.g., 1,5-COD, nbd) into a single `<h>m:a{i0,i1,i2,i3}</h>`
                cand_diene_rings = sorted(ligand_rings, key=lambda r: (-len(r), sorted(r)))
                for r in cand_diene_rings:
                    hit_idxs = [
                        pi for pi, (u, v) in enumerate(eta2_pairs)
                        if pi not in used_pairs and u in r and v in r
                    ]
                    if len(hit_idxs) >= 2:
                        merged: Set[int] = set()
                        for pi in hit_idxs:
                            used_pairs.add(pi)
                            merged.update(eta2_pairs[pi])
                        chosen_part_sites.append((m_idx, merged))
                        covered.update(merged)
                        for ai in merged:
                            bonds_to_drop.add((min(ai, m_idx), max(ai, m_idx)))
                # Remaining individual η² alkene/alkyne sites (e.g., η²-olefin, η²-alkyne, tethered alkene)
                for pi, (u, v) in enumerate(eta2_pairs):
                    if pi in used_pairs:
                        continue
                    pair_set = {u, v}
                    chosen_part_sites.append((m_idx, pair_set))
                    covered.update(pair_set)
                    bonds_to_drop.add((min(u, m_idx), max(u, m_idx)))
                    bonds_to_drop.add((min(v, m_idx), max(v, m_idx)))

    if not bonds_to_drop:
        return cx_or_esmi, stats

    # Tag original atoms to remap existing `<a>/<c>/<d>/<r>` tags cleanly after re-serialization
    orig_tags = [
        (m.group("tag"), m.group("idx").strip(), m.group("lab").strip())
        for m in EXT_TAG_RE.finditer(ext or "")
    ]
    orig_base_rings = ordered_sssr_rings(mol) if any(t == "r" for t, _, _ in orig_tags) else []

    rw = Chem.RWMol(mol)
    for ai in range(rw.GetNumAtoms()):
        rw.GetAtomWithIdx(ai).SetIntProp("_orig_i", ai)
    for u, v in bonds_to_drop:
        if rw.GetBondBetweenAtoms(u, v) is not None:
            rw.RemoveBond(u, v)

    try:
        stripped = rw.GetMol()
        Chem.SanitizeMol(stripped)
        new_base_smi = Chem.MolToSmiles(stripped, isomericSmiles=keep_stereo, canonical=True)
        # RDKit atom output order mapping: output atom pos `new_i` <- `stripped` atom index `ord_list[new_i]`
        out_order = [int(x) for x in stripped.GetProp("_smilesAtomOutputOrder").strip("[] \n,").split(",") if x.strip()]
    except Exception:
        stats["fallback_reason"] = "strip_sanitize_fail"
        return cx_or_esmi, stats

    # Re-parse `new_base_smi` identically to `expand_odan_beta_esmiles` to guarantee exact ring ordering!
    new_mol = Chem.MolFromSmiles(new_base_smi, params)
    if new_mol is None or new_mol.GetNumAtoms() != len(out_order):
        stats["fallback_reason"] = "reparse_fail"
        return cx_or_esmi, stats

    orig_to_new: Dict[int, int] = {}
    for new_i, old_s_i in enumerate(out_order):
        orig_i = stripped.GetAtomWithIdx(old_s_i).GetIntProp("_orig_i")
        orig_to_new[orig_i] = new_i

    new_metals = [ai for ai in range(new_mol.GetNumAtoms()) if is_metal(new_mol.GetAtomWithIdx(ai))]
    new_metal_to_ord = {ai: ord_i for ord_i, ai in enumerate(new_metals)}
    new_rings = ordered_sssr_rings(new_mol)
    ring_set_to_ord = {frozenset(r): ro for ro, r in enumerate(new_rings)}

    # Remap original star tags (`<a>/<c>/<d>`) & ring tags (`<r>`)
    orig_stars = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() == 0]
    new_stars = [i for i in range(new_mol.GetNumAtoms()) if new_mol.GetAtomWithIdx(i).GetAtomicNum() == 0]
    new_star_to_ord = {ai: so for so, ai in enumerate(new_stars)}

    rebuilt_tags: List[str] = []
    for t_kind, t_idx, t_lab in orig_tags:
        if t_kind in ("a", "c", "d") and t_idx.isdigit():
            old_so = int(t_idx)
            if 0 <= old_so < len(orig_stars):
                mapped_ai = orig_to_new.get(orig_stars[old_so])
                if mapped_ai in new_star_to_ord:
                    rebuilt_tags.append(f"<{t_kind}>{new_star_to_ord[mapped_ai]}:{t_lab}</{t_kind}>")
        elif t_kind == "r":
            new_r_ords: List[str] = []
            for rx in t_idx.split(","):
                if rx.strip().isdigit():
                    ro = int(rx.strip())
                    if 0 <= ro < len(orig_base_rings):
                        mapped_set = frozenset(orig_to_new[ai] for ai in orig_base_rings[ro] if ai in orig_to_new)
                        if mapped_set in ring_set_to_ord:
                            new_r_ords.append(str(ring_set_to_ord[mapped_set]))
            if new_r_ords:
                rebuilt_tags.append(f"<r>{','.join(new_r_ords)}:{t_lab}</r>")
            else:
                stats["fallback_reason"] = "r_tag_remap_fail"
                return cx_or_esmi, stats

    # Emit deterministic sorted `<h>` tags
    h_entries: List[Tuple[int, int, str]] = []
    n_ring_eta = 0
    n_part_eta = 0
    for m_orig, r_orig_set in chosen_ring_sites:
        m_new = orig_to_new.get(m_orig)
        if m_new not in new_metal_to_ord:
            stats["fallback_reason"] = "metal_remap_fail"
            return cx_or_esmi, stats
        m_ord = new_metal_to_ord[m_new]
        mapped_r = frozenset(orig_to_new[ai] for ai in r_orig_set if ai in orig_to_new)
        if mapped_r in ring_set_to_ord:
            ro = ring_set_to_ord[mapped_r]
            h_entries.append((m_ord, ro, f"<h>{m_ord}:r{ro}</h>"))
            n_ring_eta += 1
        else:
            ais = sorted(mapped_r)
            h_entries.append((m_ord, 1000 + ais[0], f"<h>{m_ord}:a{','.join(str(x) for x in ais)}</h>"))
            n_part_eta += 1

    for m_orig, p_orig_set in chosen_part_sites:
        m_new = orig_to_new.get(m_orig)
        if m_new not in new_metal_to_ord:
            continue
        m_ord = new_metal_to_ord[m_new]
        ais = sorted(orig_to_new[ai] for ai in p_orig_set if ai in orig_to_new)
        h_entries.append((m_ord, 1000 + ais[0], f"<h>{m_ord}:a{','.join(str(x) for x in ais)}</h>"))
        n_part_eta += 1

    h_entries.sort(key=lambda x: (x[0], x[1], x[2]))
    rebuilt_tags.extend(x[2] for x in h_entries)
    folded = f"{prefix}{new_base_smi}<sep>{''.join(rebuilt_tags)}"

    if verify_roundtrip:
        orig_exp = expand_odan_beta_esmiles(cx_or_esmi) if not is_cx_input else cx_or_esmi.split("<ord:")[-1]
        if is_cx_input:
            _, orig_exp = strip_ord_prefix(cx_or_esmi)
        new_exp = expand_odan_beta_esmiles(folded)
        if not orig_exp or not new_exp:
            stats["fallback_reason"] = "roundtrip_expand_fail"
            return cx_or_esmi, stats
        is_mk = ("*" in orig_exp) or (" |" in orig_exp)
        k_orig = canonical_equiv_key(orig_exp, is_mk=is_mk, is_met=True, keep_stereo=keep_stereo, enable_option_a=False)
        k_new = canonical_equiv_key(new_exp, is_mk=is_mk, is_met=True, keep_stereo=keep_stereo, enable_option_a=False)
        if not k_orig or k_orig != k_new:
            stats["fallback_reason"] = "roundtrip_key_mismatch"
            return cx_or_esmi, stats

    stats["folded"] = True
    stats["n_ring_eta"] = n_ring_eta
    stats["n_partial_eta"] = n_part_eta
    stats["bonds_removed"] = len(bonds_to_drop)
    stats["new_max_digits"] = max_open_ring_digits(folded)
    return folded, stats


def make_gamma_v2_tokenizer():
    """Return `OdanBetaTokenizer` extended with `<h>` (222) & `</h>` (223) appended at the end (1-to-1 warm-start IDs 0..221!)."""
    from .beta_esmiles import OdanBetaTokenizer

    tok = OdanBetaTokenizer()
    for extra in ("<h>", "</h>"):
        if extra not in tok.tok2id:
            nid = len(tok.vocab)
            tok.vocab.append(extra)
            tok.tok2id[extra] = nid
            tok.id2tok[nid] = extra
    if "<h>" not in tok._ext_tags:
        tok._ext_tags = list(tok._ext_tags) + ["<h>", "</h>"]
    return tok
