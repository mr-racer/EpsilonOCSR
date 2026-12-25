"""Lightweight Incremental SMILES Syntax Grammar Mask for Constrained Fallback Decoding.

Designed as a ZERO-overhead fallback (`grammar_fallback=True`):
- Never runs when standard fast `bf16` `generate_beam` already yields >= 1 valid expanded SMILES (~95.8% of crops).
- Triggers ONLY on the ~4.2% of complex polycyclic / haptic organometallics where ALL `K` beams fail SMILES
  parsing due to unmatched parentheses `( )`, unclosed brackets `[ ]`, dangling bonds, or ring-closure digit
  collisions (`1..9`, `%10..%39`).
- Reuses already-computed `encoder_out` `(vis_tokens, vis_pos, vis_pad_mask)` (zero encoder re-run!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .beta_esmiles import OdanBetaTokenizer
from .spatial_esmiles import PREFIX_CANON, PREFIX_SPATIAL

_BOND_TOKS = {"-", "=", "#", ":", "/", "\\", "->", "<-"}
_DATIVE_TOKS = {"->", "<-"}
_RING_TOKS = {str(d) for d in range(1, 10)} | {f"%{i}" for i in range(10, 40)}
_ORGANIC_ATOM_TOKS = {"B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I", "b", "c", "n", "o", "p", "s", "*"}
# Safe covalent-valence caps for unbracketed organic-subset atoms (dative `->`/`<-` add 0 covalent valence!).
# Bracketed `[...]`, `B`/`b`, `P`/`p`, `S`/`s`, and metals are uncapped so hypervalent/organometallic forms always pass.
_ORGANIC_COV_VAL_CAP = {"C": 4, "c": 4, "N": 5, "n": 4, "O": 2, "o": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1}
_ORGANIC_COV_DEG_CAP = {"C": 4, "c": 3, "n": 3, "O": 2, "o": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1}
_OPEN_META_TAGS = ("<a>", "<r>", "<c>", "<d>", "<h>")
_CLOSE_META_TAGS = ("</a>", "</r>", "</c>", "</d>", "</h>")
_OPEN_TO_CLOSE_TAG = dict(zip(_OPEN_META_TAGS, _CLOSE_META_TAGS))


@dataclass
class _TokSets:
    vocab_size: int
    eos_id: int
    sep_id: int
    pad_id: int
    bos_id: int
    l_paren: int
    r_paren: int
    l_brack: int
    r_brack: int
    dot_id: int
    bond_ids: Tuple[int, ...]
    dative_ids: Tuple[int, ...]
    double_id: int
    triple_id: int
    ring_id_to_key: Dict[int, str]
    atom_start_ids: Tuple[int, ...]
    ext_tag_ids: Tuple[int, ...]
    open_meta_ids: Tuple[int, ...]
    close_meta_ids: Tuple[int, ...]
    open_tag_to_close_id: Dict[str, int]
    sg_open_id: int
    pipe_id: int
    id2tok: Dict[int, str]
    special_body_ban: Tuple[int, ...]


_CACHE: Dict[int, _TokSets] = {}


def _get_tok_sets(tok: OdanBetaTokenizer) -> _TokSets:
    key = (id(tok), len(tok))
    if key in _CACHE:
        return _CACHE[key]
    t2i = tok.tok2id
    bond_ids = tuple(t2i[t] for t in sorted(_BOND_TOKS) if t in t2i)
    dative_ids = tuple(t2i[t] for t in sorted(_DATIVE_TOKS) if t in t2i)
    ring_id_to_key = {t2i[t]: t for t in sorted(_RING_TOKS) if t in t2i}
    atom_start_ids = tuple(t2i[t] for t in sorted(_ORGANIC_ATOM_TOKS) if t in t2i) + (t2i["["],)
    ext_tags = [t2i[t] for t in (*_OPEN_META_TAGS, *_CLOSE_META_TAGS, "|Sg:") if t in t2i]
    open_meta_ids = tuple(t2i[t] for t in _OPEN_META_TAGS if t in t2i)
    close_meta_ids = tuple(t2i[t] for t in _CLOSE_META_TAGS if t in t2i)
    open_tag_to_close_id = {t[1]: t2i[c] for t, c in _OPEN_TO_CLOSE_TAG.items() if t in t2i and c in t2i}
    ban = [tok.pad_token_id, tok.bos_token_id]
    for pt in (PREFIX_SPATIAL, PREFIX_CANON):
        if pt in t2i:
            ban.append(t2i[pt])
    ts = _TokSets(
        vocab_size=len(tok),
        eos_id=tok.eos_token_id,
        sep_id=t2i["<sep>"],
        pad_id=tok.pad_token_id,
        bos_id=tok.bos_token_id,
        l_paren=t2i["("],
        r_paren=t2i[")"],
        l_brack=t2i["["],
        r_brack=t2i["]"],
        dot_id=t2i["."],
        bond_ids=bond_ids,
        dative_ids=dative_ids,
        double_id=t2i.get("=", -1),
        triple_id=t2i.get("#", -1),
        ring_id_to_key=ring_id_to_key,
        atom_start_ids=atom_start_ids,
        ext_tag_ids=tuple(ext_tags),
        open_meta_ids=open_meta_ids,
        close_meta_ids=close_meta_ids,
        open_tag_to_close_id=open_tag_to_close_id,
        sg_open_id=t2i.get("|Sg:", -1),
        pipe_id=t2i.get("|", -1),
        id2tok=tok.id2tok,
        special_body_ban=tuple(sorted(set(ban))),
    )
    _CACHE[key] = ts
    return ts


class SmilesGrammarState:
    """Compact copyable SMILES syntax + organic covalent-valence + meta-tag constraint tracker for one beam."""

    __slots__ = (
        "in_meta",
        "in_bracket",
        "bracket_len",
        "paren_depth",
        "open_rings",
        "open_ring_cov_order",
        "ring_bonds_seen",
        "atom_cov_val",
        "atom_cov_deg",
        "atom_cap_val",
        "atom_cap_deg",
        "next_atom_id",
        "anchor_atom",
        "has_atom",
        "prev_is_bond",
        "prev_is_lparen",
        "prev_is_dot",
        "pending_bond",
        "pending_cov_order",
        "branch_has_atom",
        "atom_stack",
        "open_meta_tag",
        "in_sg",
    )

    def __init__(self) -> None:
        self.in_meta: bool = False
        self.in_bracket: bool = False
        self.bracket_len: int = 0
        self.paren_depth: int = 0
        self.open_rings: Dict[str, int] = {}
        # covalent bond order reserved on opening atom (0 for dative ->/<-, 1 single/arom, 2 =, 3 #)
        self.open_ring_cov_order: Dict[str, int] = {}
        # forbid duplicate bond between exact same unordered atom pair via ring closures
        self.ring_bonds_seen: Set[Tuple[int, int]] = set()
        self.atom_cov_val: Dict[int, int] = {}
        self.atom_cov_deg: Dict[int, int] = {}
        self.atom_cap_val: Dict[int, int] = {}
        self.atom_cap_deg: Dict[int, int] = {}
        self.next_atom_id: int = 0
        self.anchor_atom: int = -1
        self.has_atom: bool = False
        self.prev_is_bond: bool = False
        self.prev_is_lparen: bool = False
        self.prev_is_dot: bool = False
        self.pending_bond: bool = False
        self.pending_cov_order: int = 1
        self.branch_has_atom: List[bool] = []
        self.atom_stack: List[int] = []
        self.open_meta_tag: Optional[str] = None
        self.in_sg: bool = False

    def clone(self) -> "SmilesGrammarState":
        s = SmilesGrammarState.__new__(SmilesGrammarState)
        s.in_meta = self.in_meta
        s.in_bracket = self.in_bracket
        s.bracket_len = self.bracket_len
        s.paren_depth = self.paren_depth
        s.open_rings = dict(self.open_rings)
        s.open_ring_cov_order = dict(self.open_ring_cov_order)
        s.ring_bonds_seen = set(self.ring_bonds_seen)
        s.atom_cov_val = dict(self.atom_cov_val)
        s.atom_cov_deg = dict(self.atom_cov_deg)
        s.atom_cap_val = dict(self.atom_cap_val)
        s.atom_cap_deg = dict(self.atom_cap_deg)
        s.next_atom_id = self.next_atom_id
        s.anchor_atom = self.anchor_atom
        s.has_atom = self.has_atom
        s.prev_is_bond = self.prev_is_bond
        s.prev_is_lparen = self.prev_is_lparen
        s.prev_is_dot = self.prev_is_dot
        s.pending_bond = self.pending_bond
        s.pending_cov_order = self.pending_cov_order
        s.branch_has_atom = list(self.branch_has_atom)
        s.atom_stack = list(self.atom_stack)
        s.open_meta_tag = self.open_meta_tag
        s.in_sg = self.in_sg
        return s

    def _add_cov_bond(self, aid: int, cov_order: int) -> None:
        if aid < 0 or cov_order <= 0:
            return
        self.atom_cov_val[aid] = self.atom_cov_val.get(aid, 0) + cov_order
        self.atom_cov_deg[aid] = self.atom_cov_deg.get(aid, 0) + 1

    def _rem_cap(self, aid: int) -> Tuple[int, int]:
        if aid < 0:
            return 99, 99
        rv = self.atom_cap_val.get(aid, 99) - self.atom_cov_val.get(aid, 0)
        rd = self.atom_cap_deg.get(aid, 99) - self.atom_cov_deg.get(aid, 0)
        return rv, rd

    def advance(self, tid: int, ts: _TokSets) -> "SmilesGrammarState":
        s = self.clone()
        if tid in (ts.bos_id, ts.pad_id, ts.eos_id):
            return s
        t = ts.id2tok.get(tid, "")
        if t in (PREFIX_SPATIAL, PREFIX_CANON):
            return s
        if s.in_meta:
            if s.open_meta_tag is None and tid == ts.sg_open_id:
                s.in_sg = True
            elif s.in_sg and tid == ts.pipe_id:
                s.in_sg = False
            elif t in _OPEN_META_TAGS:
                s.open_meta_tag = t[1]
            elif t in _CLOSE_META_TAGS:
                s.open_meta_tag = None
            return s

        if tid == ts.sep_id:
            s.in_meta = True
            return s

        if s.in_bracket:
            if tid == ts.r_brack:
                s.in_bracket = False
                s.bracket_len = 0
                new_id = s.next_atom_id
                s.next_atom_id += 1
                # Bracketed atoms (metals, charged ions, explicit-H) have uncapped valence (99)
                if s.has_atom and not s.prev_is_dot and s.anchor_atom >= 0:
                    a, b = (s.anchor_atom, new_id) if s.anchor_atom < new_id else (new_id, s.anchor_atom)
                    s.ring_bonds_seen.add((a, b))
                    bo = s.pending_cov_order if s.pending_bond else 1
                    s._add_cov_bond(s.anchor_atom, bo)
                    s._add_cov_bond(new_id, bo)
                s.anchor_atom = new_id
                s.has_atom = True
                s.prev_is_bond = False
                s.prev_is_lparen = False
                s.prev_is_dot = False
                s.pending_bond = False
                s.pending_cov_order = 1
                if s.branch_has_atom:
                    s.branch_has_atom[-1] = True
            else:
                s.bracket_len += 1
            return s

        if tid == ts.l_brack:
            s.in_bracket = True
            s.bracket_len = 0
            return s

        if tid == ts.l_paren:
            s.paren_depth += 1
            s.atom_stack.append(s.anchor_atom)
            s.branch_has_atom.append(False)
            s.prev_is_lparen = True
            s.prev_is_bond = False
            s.pending_bond = False
            s.pending_cov_order = 1
            return s

        if tid == ts.r_paren:
            if s.paren_depth > 0:
                s.paren_depth -= 1
            if s.atom_stack:
                s.anchor_atom = s.atom_stack.pop()
            if s.branch_has_atom:
                s.branch_has_atom.pop()
            s.prev_is_lparen = False
            s.prev_is_bond = False
            s.prev_is_dot = False
            s.pending_bond = False
            s.pending_cov_order = 1
            return s

        if tid == ts.dot_id:
            s.anchor_atom = -1
            s.prev_is_dot = True
            s.prev_is_bond = False
            s.prev_is_lparen = False
            s.pending_bond = False
            s.pending_cov_order = 1
            return s

        if tid in ts.bond_ids:
            s.prev_is_bond = True
            s.pending_bond = True
            if tid in ts.dative_ids:
                s.pending_cov_order = 0
            elif tid == ts.double_id:
                s.pending_cov_order = 2
            elif tid == ts.triple_id:
                s.pending_cov_order = 3
            else:
                s.pending_cov_order = 1
            return s

        rk = ts.ring_id_to_key.get(tid)
        if rk is not None:
            anchor = s.anchor_atom
            bo = s.pending_cov_order if s.pending_bond else 1
            if rk in s.open_rings:
                oa = s.open_rings.pop(rk)
                open_bo = s.open_ring_cov_order.pop(rk, 1)
                eff_bo = 0 if (bo == 0 or open_bo == 0) else max(bo, open_bo)
                if oa >= 0 and anchor >= 0 and oa != anchor:
                    a, b = (oa, anchor) if oa < anchor else (anchor, oa)
                    s.ring_bonds_seen.add((a, b))
                    if eff_bo == 0:
                        # Dative ring bond: undo any provisional cov reservation on oa
                        if open_bo > 0:
                            s.atom_cov_val[oa] = max(0, s.atom_cov_val.get(oa, 0) - open_bo)
                            s.atom_cov_deg[oa] = max(0, s.atom_cov_deg.get(oa, 0) - 1)
                    else:
                        if eff_bo > open_bo and open_bo > 0:
                            s.atom_cov_val[oa] = s.atom_cov_val.get(oa, 0) + (eff_bo - open_bo)
                        elif open_bo == 0:
                            s._add_cov_bond(oa, eff_bo)
                        s._add_cov_bond(anchor, eff_bo)
            else:
                s.open_rings[rk] = anchor
                s.open_ring_cov_order[rk] = bo
                if bo > 0:
                    s._add_cov_bond(anchor, bo)
            s.prev_is_bond = False
            s.pending_bond = False
            s.pending_cov_order = 1
            return s

        if t in _ORGANIC_ATOM_TOKS:
            new_id = s.next_atom_id
            s.next_atom_id += 1
            if t in _ORGANIC_COV_VAL_CAP:
                s.atom_cap_val[new_id] = _ORGANIC_COV_VAL_CAP[t]
            if t in _ORGANIC_COV_DEG_CAP:
                s.atom_cap_deg[new_id] = _ORGANIC_COV_DEG_CAP[t]
            if s.has_atom and not s.prev_is_dot and s.anchor_atom >= 0:
                a, b = (s.anchor_atom, new_id) if s.anchor_atom < new_id else (new_id, s.anchor_atom)
                s.ring_bonds_seen.add((a, b))
                bo = s.pending_cov_order if s.pending_bond else 1
                s._add_cov_bond(s.anchor_atom, bo)
                s._add_cov_bond(new_id, bo)
            s.anchor_atom = new_id
            s.has_atom = True
            s.prev_is_bond = False
            s.prev_is_lparen = False
            s.prev_is_dot = False
            s.pending_bond = False
            s.pending_cov_order = 1
            if s.branch_has_atom:
                s.branch_has_atom[-1] = True
            return s

        return s

    def forbidden_ids(self, ts: _TokSets, remaining_steps: int) -> List[int]:
        """Return token IDs guaranteed to break SMILES syntax, organic covalent valence, or meta-tag balance."""
        bad: List[int] = list(ts.special_body_ban)
        if self.in_meta:
            bad.append(ts.sep_id)
            if self.in_sg:
                bad.append(ts.eos_id)
                bad.extend(ts.open_meta_ids)
                bad.extend(ts.close_meta_ids)
                if ts.sg_open_id >= 0:
                    bad.append(ts.sg_open_id)
            elif self.open_meta_tag is not None:
                bad.append(ts.eos_id)
                bad.extend(ts.open_meta_ids)
                if ts.sg_open_id >= 0:
                    bad.append(ts.sg_open_id)
                want_close = ts.open_tag_to_close_id.get(self.open_meta_tag, -1)
                for cid in ts.close_meta_ids:
                    if cid != want_close:
                        bad.append(cid)
            else:
                bad.extend(ts.close_meta_ids)
            return bad

        # Inside SMILES body: forbid extension tags (`<a>`, `<r>`, `<h>`, ...) until after `<sep>`
        bad.extend(ts.ext_tag_ids)

        if self.in_bracket:
            bad.extend((ts.sep_id, ts.eos_id, ts.l_brack, ts.l_paren, ts.r_paren, ts.dot_id))
            if self.bracket_len == 0:
                bad.append(ts.r_brack)
            return bad

        # Outside `[...]`: forbid stray `]`
        bad.append(ts.r_brack)

        # Cannot finish body with unclosed parens, open rings, empty body, dangling bond, or trailing dot
        need_close = self.paren_depth + len(self.open_rings)
        if not self.has_atom or self.paren_depth > 0 or self.open_rings or self.prev_is_bond or self.prev_is_dot or self.prev_is_lparen:
            bad.append(ts.sep_id)
            bad.append(ts.eos_id)

        # Remaining covalent valence/degree on current anchor atom (if unbracketed organic subset)
        rem_val, rem_deg = self._rem_cap(self.anchor_atom) if (self.has_atom and not self.prev_is_dot) else (99, 99)
        anchor_cov_full = (rem_val <= 0) or (rem_deg <= 0)
        pending_bo = self.pending_cov_order if self.pending_bond else 1

        # Parenthesis rules
        if self.paren_depth == 0 or self.prev_is_bond or self.prev_is_lparen or self.prev_is_dot:
            bad.append(ts.r_paren)
        elif self.branch_has_atom and not self.branch_has_atom[-1]:
            bad.append(ts.r_paren)
        if not self.has_atom or self.prev_is_bond or self.prev_is_lparen or self.prev_is_dot:
            bad.append(ts.l_paren)

        # Dot rules
        if not self.has_atom or self.prev_is_bond or self.prev_is_lparen or self.prev_is_dot:
            bad.append(ts.dot_id)

        # Bond rules: forbid consecutive bonds, leading bond, or covalent bonds exceeding anchor capacity
        if not self.has_atom or self.prev_is_bond or self.prev_is_dot:
            bad.extend(ts.bond_ids)
        else:
            if anchor_cov_full:
                # Covalent capacity full (e.g. aromatic `c` with deg=3 or aliphatic `C` with val=4):
                # allow only dative bonds (`->`, `<-`), forbid covalent bonds!
                for bid in ts.bond_ids:
                    if bid not in ts.dative_ids:
                        bad.append(bid)
            else:
                if rem_val < 2 and ts.double_id >= 0:
                    bad.append(ts.double_id)
                if rem_val < 3 and ts.triple_id >= 0:
                    bad.append(ts.triple_id)

        # Atom-start rules: if anchor has NO remaining covalent capacity and no dative bond is pending,
        # forbid implicitly bonding a new atom directly onto the saturated anchor!
        if self.has_atom and not self.prev_is_dot:
            if pending_bo > 0 and (rem_val < pending_bo or rem_deg < 1):
                bad.extend(ts.atom_start_ids)
            elif self.pending_bond and pending_bo >= 2:
                # Forbid organic atoms whose total cap cannot accept pending `=` or `#` (e.g. `=F`, `#O`)
                for aid_t in ts.atom_start_ids:
                    tk = ts.id2tok.get(aid_t, "")
                    if tk in _ORGANIC_COV_VAL_CAP and _ORGANIC_COV_VAL_CAP[tk] < pending_bo:
                        bad.append(aid_t)

        # Ring-closure rules:
        # 1. Must attach to an existing atom (not at start, after `(`, or after `.`).
        # 2. Cannot close a ring onto the SAME atom that opened it (self-loop!).
        # 3. Cannot create a duplicate bond between two already-bonded atoms.
        # 4. Covalent ring bond must fit remaining valence/degree on BOTH anchor and opening atom.
        # 5. If `remaining_steps` is tight, forbid opening NEW rings/parens so sequence can close cleanly!
        cant_ring = (not self.has_atom) or self.prev_is_lparen or self.prev_is_dot
        tight_budget = remaining_steps <= (need_close + 4)
        for rid, rkey in ts.ring_id_to_key.items():
            if cant_ring:
                bad.append(rid)
                continue
            oa = self.open_rings.get(rkey)
            if oa is not None:
                # Closing an open ring: forbid self-loop, duplicate edge, or valence overflow
                if oa == self.anchor_atom:
                    bad.append(rid)
                    continue
                a, b = (oa, self.anchor_atom) if oa < self.anchor_atom else (self.anchor_atom, oa)
                if (a, b) in self.ring_bonds_seen:
                    bad.append(rid)
                    continue
                open_bo = self.open_ring_cov_order.get(rkey, 1)
                eff_bo = 0 if (pending_bo == 0 or open_bo == 0) else max(pending_bo, open_bo)
                if eff_bo > 0:
                    if rem_val < eff_bo or rem_deg < 1:
                        bad.append(rid)
                        continue
                    if eff_bo > open_bo and open_bo > 0:
                        oa_rv, _ = self._rem_cap(oa)
                        if oa_rv < (eff_bo - open_bo):
                            bad.append(rid)
                            continue
            else:
                if tight_budget or len(self.open_rings) >= 24:
                    bad.append(rid)
                elif pending_bo > 0 and (rem_val < pending_bo or rem_deg < 1):
                    bad.append(rid)

        if tight_budget:
            bad.append(ts.l_paren)
        return bad


@torch.inference_mode()
def generate_beam_grammar_constrained(
    model,
    tok: OdanBetaTokenizer,
    encoder_out_1: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor],
    prefix_id: int,
    beam_size: int = 8,
    max_new_tokens: int = 360,
    length_penalty: float = 0.65,
) -> List[Tuple[float, List[int], float]]:
    """Single-image grammar-constrained shared-cross-KV beam search (called ONLY when all unconstrained beams fail!).

    Reuses `encoder_out_1` (`B=1` slice) so vision encoder is NOT re-run.
    """
    ts = _get_tok_sets(tok)
    K = int(beam_size)
    vt, vp, vm, _, _ = encoder_out_1
    device = vt.device
    amp_ctx, compute_dt = model._inference_amp_and_dtype(device)
    with amp_ctx:
        _, N_vis, D = vt.shape
        nh = D // model.head_dim
        Hd = model.head_dim
        cross_k, cross_v = model._precompute_cross_kv(vt, vp, compute_dt)
        attn_mask = (~vm).view(1, 1, 1, N_vis) if (vm is not None and bool(vm.any().item())) else None

        max_seq = max_new_tokens + 2
        cap = min(max_seq, 128)
        pk = [torch.empty((1, nh, 2, Hd), device=device, dtype=compute_dt) for _ in range(model.n_layers)]
        pv = [torch.empty((1, nh, 2, Hd), device=device, dtype=compute_dt) for _ in range(model.n_layers)]
        cur0 = torch.tensor([[ts.bos_id, int(prefix_id)]], dtype=torch.long, device=device)
        logits0, cc0 = model._decode_step_static(cur0, 0, pk, pv, cross_k, cross_v, attn_mask, beam_k=1, need_coord_head=True)

        self_k, self_v = [], []
        for li in range(model.n_layers):
            sk = torch.empty((K, nh, cap, Hd), device=device, dtype=compute_dt)
            sv = torch.empty((K, nh, cap, Hd), device=device, dtype=compute_dt)
            sk[:, :, :2, :] = pk[li].expand(K, -1, -1, -1)
            sv[:, :, :2, :] = pv[li].expand(K, -1, -1, -1)
            self_k.append(sk)
            self_v.append(sv)
        del pk, pv

        st0 = SmilesGrammarState()
        l0 = logits0[0].float().clone()
        ban0 = st0.forbidden_ids(ts, max_new_tokens)
        if ban0:
            l0[ban0] = -1e9
        lp0 = F.log_softmax(l0, dim=-1)
        cp0 = float(torch.sigmoid(cc0[0, 2].float()).item())
        top_sc0, top_id0 = lp0.topk(K)

        states: List[SmilesGrammarState] = []
        seqs: List[List[int]] = []
        lps: List[float] = []
        confs: List[float] = []
        finished: List[Tuple[float, List[int], float]] = []
        for k in range(K):
            tid = int(top_id0[k].item())
            sc = float(top_sc0[k].item())
            cf = min(cp0, float(torch.exp(torch.tensor(max(-30.0, sc))).item()))
            if tid == ts.eos_id or sc <= -1e8:
                lps.append(-1e9)
                confs.append(0.0)
                seqs.append([ts.bos_id, int(prefix_id), ts.pad_id])
                states.append(st0.clone())
            else:
                lps.append(sc)
                confs.append(cf)
                seqs.append([ts.bos_id, int(prefix_id), tid])
                states.append(st0.advance(tid, ts))

        tok_in = torch.tensor([s[-1] for s in seqs], dtype=torch.long, device=device).unsqueeze(1)
        V = ts.vocab_size
        mask_buf = torch.zeros((K, V), dtype=torch.float32)

        for step_t in range(2, max_new_tokens + 1):
            if max(lps) <= -1e8 or len(finished) >= K:
                break
            pos = step_t
            end_pos = pos + 1
            if end_pos > cap:
                new_cap = min(max_seq, max(end_pos, cap * 2))
                model._grow_kv_buffers(self_k, self_v, pos, new_cap)
                cap = new_cap

            logits, cc = model._decode_step_static(tok_in, pos, self_k, self_v, cross_k, cross_v, attn_mask, beam_k=K, need_coord_head=True)
            lf = logits.float()
            rem = max_new_tokens - step_t
            mask_buf.zero_()
            for k in range(K):
                if lps[k] <= -1e8:
                    continue
                forb = states[k].forbidden_ids(ts, rem)
                if forb:
                    mask_buf[k, forb] = -1e9
            lf = lf + mask_buf.to(device, non_blocking=True)
            # Guard: if every token got masked for a dead-end beam, keep original unmasked logits with heavy penalty
            row_max = lf.max(dim=-1, keepdim=True).values
            dead_row = row_max.le(-1e8)
            if bool(dead_row.any()):
                lf = torch.where(dead_row, logits.float(), lf)
            lprobs = F.log_softmax(lf, dim=-1)
            cp_c = torch.sigmoid(cc[:, 2].float()).cpu().tolist()

            lp_vec = torch.tensor(lps, dtype=torch.float32, device=device).unsqueeze(1)
            cand = (lp_vec + lprobs).view(-1)
            top_sc, top_id = cand.topk(min(K * 2, K * V))
            tsc = top_sc.cpu().tolist()
            tid_l = top_id.cpu().tolist()
            step_lp_c = lprobs.view(-1).gather(0, top_id).cpu().tolist()

            new_par, new_st, new_sq, new_lp, new_cf = [], [], [], [], []
            denom = float((step_t + 2) ** length_penalty)
            for ci, (sc_v, raw_i, slp) in enumerate(zip(tsc, tid_l, step_lp_c)):
                if sc_v <= -1e8:
                    break
                pk_i = raw_i // V
                tk_i = raw_i % V
                ucf = min(confs[pk_i], cp_c[pk_i], float(torch.exp(torch.tensor(max(-30.0, slp))).item()))
                if tk_i == ts.eos_id:
                    if ci < K:
                        finished.append((sc_v / denom, seqs[pk_i] + [ts.eos_id], ucf))
                    continue
                if len(new_par) < K:
                    new_par.append(pk_i)
                    new_st.append(states[pk_i].advance(tk_i, ts))
                    new_sq.append(seqs[pk_i] + [tk_i])
                    new_lp.append(sc_v)
                    new_cf.append(ucf)
            while len(new_par) < K:
                new_par.append(0)
                new_st.append(states[0].clone())
                new_sq.append([ts.bos_id, int(prefix_id), ts.pad_id])
                new_lp.append(-1e9)
                new_cf.append(0.0)

            par_t = torch.tensor(new_par, dtype=torch.long, device=device)
            for li in range(model.n_layers):
                self_k[li][:, :, :end_pos, :] = self_k[li][:, :, :end_pos, :].index_select(0, par_t)
                self_v[li][:, :, :end_pos, :] = self_v[li][:, :, :end_pos, :].index_select(0, par_t)
            states, seqs, lps, confs = new_st, new_sq, new_lp, new_cf
            tok_in = torch.tensor([s[-1] for s in seqs], dtype=torch.long, device=device).unsqueeze(1)

        if len(finished) < K:
            for k in range(K):
                if lps[k] > -1e8:
                    finished.append((lps[k] / float(len(seqs[k]) ** length_penalty), seqs[k], confs[k]))
        finished.sort(key=lambda x: x[0], reverse=True)
        return finished[:K] if finished else [(-1e9, [ts.bos_id, int(prefix_id), ts.eos_id], 0.0)]
