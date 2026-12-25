"""Choice of the answer among the beams (Marginal MAP + ChemGraphHead + IonChargeHead + ChemPlausibility + Ring 2D XY).

The reranking recipe of ODAN-OCSR Gamma v1.1 with the learned choice of Epsilon on top:
  - Expands E-SMILES 2.0 (`<a>`, `<r>`, `<c>`, `<d>`) via `expand_odan_beta_esmiles`.
  - Applies `metal-coord-canon-v4` (`canon_v3`, Option A) to metal-containing candidates.
  - Groups canonical equivalents and computes softmax-weighted length-normalized Marginal MAP log-prob.
  - Scores each group with `pure_chem_head_score` (16 counts + 98 presence + 3-class IonChargeHead),
    Tier-1/Tier-2 organometallic plausibility (`chem_plausibility`), and 2D `<r>` ring grounding distance.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

from .beta_esmiles import (
    OdanBetaTokenizer,
    canonical_markush_signature,
    expand_odan_beta_esmiles,
    is_chemically_valid_cxsmiles,
    pure_chem_head_score,
)
from . import choice
from .chem_plausibility import AdaptedOSPrior, _default_prior, evaluate_plausibility
from .metal_canon_v4 import canon_v3, is_metal

RDLogger.DisableLog("rdApp.*")

# Stereo marks and isotopes: only these make the key without stereo differ from the molecule itself.
_MARKS = re.compile(r"[@/\\]|\[\d")

# Calibrated strictly on cal_* in Gamma v1.1 (gamma_v1_1_final_report.json)
DEFAULT_RERANKER_CFG: Dict[str, float] = {
    "w_head": 0.25,
    "w_carbon": 1.0,
    "w_ion_charge": 0.35,
    "q_conf_thresh": 0.85,
    "w_same": 0.02,
    "w_diff": 0.005,
    "beta_vec": 0.15,
    "lambda_xy": 0.25,
    "w_hard": 2.5,
}


@dataclass
class RerankedPrediction:
    cxsmiles: str
    raw_esmiles: str
    token_ids: List[int]
    confidence: float
    veto: bool
    is_metal: bool
    is_markush: bool
    signals: Dict[str, float] = field(default_factory=dict)
    groups: Optional[List[Dict[str, Any]]] = None


def _has_metal_in_cxsmiles(cx_smi: str) -> bool:
    core = (cx_smi or "").split(" |")[0].strip()
    if not core:
        return False
    mol = Chem.MolFromSmiles(core, sanitize=False)
    if mol is None:
        return False
    return any(is_metal(a) for a in mol.GetAtoms())


def _canonicalize_candidate(
    raw_s: str,
    enable_option_a: bool = True,
    pre_expanded: Optional[str] = None,
    deadline: Optional[float] = None,
    seen: Optional[Dict[str, Optional[Tuple[str, str]]]] = None,
) -> Optional[Tuple[str, str, bool, bool]]:
    """Expand & canonicalize one raw E-SMILES beam -> `(rep_cxsmiles, group_key, is_metal, is_markush)`.

    `seen` keeps the metal form of variants of one picture: many of them are the same complex in another order of atoms.
    """
    exp = pre_expanded if pre_expanded is not None else expand_odan_beta_esmiles(raw_s)
    if not exp:
        return None
    is_mk = ("*" in exp.split(" |")[0]) or (" |" in exp)
    if is_mk and not is_chemically_valid_cxsmiles(exp):
        return None
    is_met = _has_metal_in_cxsmiles(exp)
    has_ring_m = (" |" in exp) and (",m:" in exp or " |m:" in exp)

    if is_met and not is_mk:
        plain = None
        if seen is not None:
            m = Chem.MolFromSmiles(exp)
            plain = Chem.MolToSmiles(m) if m is not None else exp
            if plain in seen:
                known = seen[plain]
                return (known[0], known[1], True, False) if known else None
        rep, err = canon_v3(exp, enable_option_a=enable_option_a, keep_stereo=True, deadline=deadline)
        gk = None
        if rep and not err:
            if _MARKS.search(rep):
                gk, err = canon_v3(rep, enable_option_a=enable_option_a, keep_stereo=False, deadline=deadline)
            else:
                gk = rep
        found = (rep, gk) if rep and gk and not err else None
        if plain is not None:
            seen[plain] = found
        return (found[0], found[1], True, False) if found else None

    if is_mk:
        gk = canonical_markush_signature(exp, keep_stereo=True)
        if not gk:
            return None
        return exp, gk, is_met, True

    mp = Chem.MolFromSmiles(exp)
    if mp is None:
        return None
    rep = Chem.MolToSmiles(mp, isomericSmiles=True)
    return rep, rep, False, False


def rerank_beams(
    beams: Sequence[Tuple[str, float, float, List[int]]],
    tok: OdanBetaTokenizer,
    c16: Optional[Sequence[float]] = None,
    p98: Optional[Sequence[float]] = None,
    q3: Optional[Sequence[float]] = None,
    ring_xy_dists: Optional[Sequence[float]] = None,
    prior: Optional[AdaptedOSPrior] = None,
    cfg: Optional[Dict[str, float]] = None,
    length_penalty: float = 0.65,
    enable_option_a: bool = True,
    pre_expanded: Optional[str] = None,
    compute_veto: bool = True,
    per_item_timeout_s: Optional[float] = 5.0,
    dual_beams: Optional[Sequence[Tuple[str, float, float, List[int]]]] = None,
    dual_ring_xy_dists: Optional[Sequence[float]] = None,
    dual_weight: float = 0.70,
    calibration: Optional[Dict[str, Any]] = None,
    keep_groups: bool = False,
) -> RerankedPrediction:
    """Select the best candidate from decoded beams with the plain rule or the learned one.

    Each element of `beams` (and optional `dual_beams`) is `(raw_esmiles, min_conf, norm_lp, token_ids)`.
    When `dual_beams` is provided (e.g. secondary `<ord:spatial>` beams for `<ord:canon>` metals),
    computes the exact 2-source Marginal-MAP mixture `[1.0, dual_weight]` matching `exp_002`.
    When `dual_beams` is empty/`None`, behavior is bit-identical to single-source reranking.
    If no valid SMILES exists in any beam, returns an empty `cxsmiles=""` with `veto=True`.
    With `calibration` the learned rule of `choice.py` picks among the groups. `signals` describe the answer for the
    confidence formula, `keep_groups` returns the groups with their features (for fitting only).
    """
    has_dual = bool(dual_beams) and float(dual_weight) > 0.0
    if not beams and not has_dual:
        return RerankedPrediction("", "", [], 0.0, True, False, False)

    deadline = (
        time.monotonic() + float(per_item_timeout_s)
        if per_item_timeout_s is not None and float(per_item_timeout_s) > 0.0
        else None
    )

    c = {**DEFAULT_RERANKER_CFG, **(cfg or {})}
    w_head = float(c["w_head"])
    w_carbon = float(c["w_carbon"])
    w_q = float(c["w_ion_charge"])
    q_thr = float(c["q_conf_thresh"])
    w_same = float(c["w_same"])
    w_diff = float(c["w_diff"])
    beta_vec = float(c["beta_vec"])
    l_xy = float(c["lambda_xy"])
    w_hard = float(c["w_hard"])

    os_prior = prior if prior is not None else _default_prior()
    rxy_l = ring_xy_dists or []
    dual_rxy_l = dual_ring_xy_dists or []

    # Fast path for single greedy beam without dual-order (zero overhead on organics!)
    if len(beams) == 1 and not has_dual:
        raw_s, conf_v, _, tids = beams[0]
        parsed = _canonicalize_candidate(
            raw_s, enable_option_a=enable_option_a, pre_expanded=pre_expanded, deadline=deadline
        )
        if parsed is None:
            return RerankedPrediction("", raw_s, list(tids), float(conf_v), True, False, False)
        rep, _, is_met, is_mk = parsed
        pen, vt_h = pure_chem_head_score(
            rep, c16, p98, w_carbon=w_carbon, head_ion_charge_probs=q3, w_ion_charge=w_q, q_conf_thresh=q_thr
        )
        pl = evaluate_plausibility(rep, prior=os_prior) if is_met else None
        veto = bool(float(conf_v) < 0.12 or (compute_veto and (vt_h or (pl and pl.tier1_bad))))
        g = {
            "smiles": rep, "raw_esmiles": raw_s, "token_ids": list(tids), "best_beam_lp": 0.0, "src_lps": {0: [(0.0, 1.0)]},
            "rank": {0: 0}, "conf": float(conf_v), "head_pen": pen, "head_veto": vt_h, "is_metal": is_met, "is_markush": is_mk,
            "pl": pl, "t1": 1.0 if pl and pl.tier1_bad else 0.0, "mass": 1.0, "shape": choice.shape(rep),
        }
        return RerankedPrediction(
            rep, raw_s, list(tids), float(conf_v), veto, is_met, is_mk, choice.signals([g], 0, None), [g] if keep_groups else None
        )

    if beams and has_dual:
        assert dual_beams is not None
        src_list: List[Tuple[Sequence[Tuple[str, float, float, List[int]]], Sequence[float], float]] = [
            (beams, rxy_l, 1.0),
            (dual_beams, dual_rxy_l, float(dual_weight)),
        ]
    elif beams:
        src_list = [(beams, rxy_l, 1.0)]
    else:
        assert dual_beams is not None
        src_list = [(dual_beams, dual_rxy_l, 1.0)]

    src_ws = [sw for _, _, sw in src_list]
    sum_sw = sum(src_ws)

    groups: Dict[str, dict] = {}
    seen: Dict[str, Optional[Tuple[str, str]]] = {}
    timed_out = False
    for si, (src_beams, src_rxy, _sw) in enumerate(src_list):
        if timed_out:
            break
        for ri, (raw_s, conf_v, norm_lp, tids) in enumerate(src_beams):
            if deadline is not None and groups and time.monotonic() >= deadline:
                timed_out = True
                break
            parsed = _canonicalize_candidate(raw_s, enable_option_a=enable_option_a, deadline=deadline, seen=seen)
            if parsed is None:
                continue
            rep, gk, is_met, is_mk = parsed
            tok_len = max(3, len(tids) if tids else len(tok.encode(raw_s)))
            denom = float(tok_len ** length_penalty)
            raw_lp = float(norm_lp) * denom
            rxy = float(src_rxy[ri]) if ri < len(src_rxy) else 0.0

            if gk not in groups:
                pen, vt_h = pure_chem_head_score(
                    rep, c16, p98, w_carbon=w_carbon, head_ion_charge_probs=q3, w_ion_charge=w_q, q_conf_thresh=q_thr
                )
                src_lps: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
                src_lps[si].append((raw_lp, denom))
                stereo_mass = choice.new_stereo_mass()
                stereo_mass[rep] += math.exp(max(-50.0, raw_lp))
                groups[gk] = {
                    "smiles": rep,
                    "raw_esmiles": raw_s,
                    "token_ids": list(tids),
                    "best_beam_lp": float(norm_lp),
                    "src_lps": src_lps,
                    "rank": {si: ri},
                    "stereo_mass": stereo_mass,
                    "conf": float(conf_v),
                    "head_pen": pen,
                    "head_veto": vt_h,
                    "rxy": rxy,
                    "is_metal": is_met,
                    "is_markush": is_mk,
                    "pl": evaluate_plausibility(rep, prior=os_prior) if is_met else None,
                }
            else:
                g = groups[gk]
                g["src_lps"][si].append((raw_lp, denom))
                g["rank"].setdefault(si, ri)
                g["stereo_mass"][rep] += math.exp(max(-50.0, raw_lp))
                g["conf"] = max(g["conf"], float(conf_v))
                if float(norm_lp) > g["best_beam_lp"]:
                    g["best_beam_lp"] = float(norm_lp)
                    g["smiles"] = rep
                    g["raw_esmiles"] = raw_s
                    g["token_ids"] = list(tids)
                if rxy > 0.0 and (g["rxy"] == 0.0 or rxy < g["rxy"]):
                    g["rxy"] = rxy

    if not groups:
        fallback = beams[0] if beams else dual_beams[0]  # type: ignore[index]
        raw0, conf0, _, tids0 = fallback
        return RerankedPrediction("", raw0, list(tids0), float(conf0), True, False, False)

    hf_cnt = Counter(g["pl"].heavy_formula for g in groups.values() if g["pl"] and g["pl"].valid)
    single_src = len(src_ws) == 1
    for g in groups.values():
        if single_src:
            prs = g["src_lps"][0]
            mx = max(x[0] for x in prs)
            ww = [math.exp(x[0] - mx) for x in prs]
            z = sum(ww)
            ed = sum(w * x[1] for w, x in zip(ww, prs)) / z
            eff_lp = (mx + math.log(z)) / ed
            g["elp"] = {0: eff_lp}
        else:
            sp = []
            for si, sw in enumerate(src_ws):
                prs = g["src_lps"].get(si)
                if prs:
                    mx = max(x[0] for x in prs)
                    ww = [math.exp(x[0] - mx) for x in prs]
                    z = sum(ww)
                    ed = sum(w * x[1] for w, x in zip(ww, prs)) / z
                    elp = (mx + math.log(z)) / ed
                else:
                    elp = -1.6
                sp.append((elp, sw))
            g["elp"] = {si: x[0] for si, x in enumerate(sp)}
            m_el = max(x[0] for x in sp)
            eff_lp = m_el + math.log(sum(sw * math.exp(elp - m_el) for elp, sw in sp) / sum_sw)

        pl = g["pl"]
        t1 = (w_hard * pl.tier1_severity) if (pl and pl.tier1_bad) else 0.0
        same_hf = bool(pl and pl.valid and hf_cnt[pl.heavy_formula] >= 2)
        t2raw = pl.tier2_score(beta_vec=beta_vec) if (pl and pl.valid and pl.has_metal) else 0.0
        t2 = (w_same if same_hf else w_diff) * t2raw
        g.update(eff=eff_lp, t1=t1, t2raw=t2raw, same_hf=same_hf, score=eff_lp - w_head * g["head_pen"] - t1 + t2 - l_xy * g["rxy"])

    ranked = sorted(groups.values(), key=lambda g: -g["score"])
    choice.masses(ranked, len(src_ws))
    for g in ranked:
        g["shape"] = choice.shape(g["smiles"])
    k, learned = 0, None
    rule = (calibration or {}).get("choice", {}).get("metal" if ranked[0]["is_metal"] else "other")
    if (rule or keep_groups) and len(ranked) > 1:
        for g in ranked:
            g["charge_pen"] = g["head_pen"] - pure_chem_head_score(
                g["smiles"], c16, p98, w_carbon=w_carbon, head_ion_charge_probs=q3, w_ion_charge=0.0, q_conf_thresh=q_thr
            )[0]
    if rule and len(ranked) > 1:
        learned = [choice.linear(rule, x) - choice.RING * g["rxy"] for x, g in zip(choice.feature_rows(ranked), ranked)]
        k = max(range(len(ranked)), key=learned.__getitem__)
    best_g = ranked[k]
    veto = bool(best_g["head_veto"] or (best_g["pl"] and best_g["pl"].tier1_bad) or best_g["conf"] < 0.12)
    return RerankedPrediction(
        cxsmiles=best_g["smiles"],
        raw_esmiles=best_g["raw_esmiles"],
        token_ids=best_g["token_ids"],
        confidence=float(best_g["conf"]),
        veto=veto,
        is_metal=bool(best_g["is_metal"]),
        is_markush=bool(best_g["is_markush"]),
        signals=choice.signals(ranked, k, learned),
        groups=ranked if keep_groups else None,
    )
