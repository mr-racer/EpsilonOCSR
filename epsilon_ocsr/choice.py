"""Learned choice among the variants of one picture and the calibrated confidence of the answer.

Both are small linear models over numbers that the beam search and the encoder heads have already produced, so they add
no reading of the picture. The weights live in `data/epsilon_calibration.json` and belong to one checkpoint. They were
fitted on pictures of articles that neither the training nor the checking sets contain.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rdkit import Chem

FEATURES = (
    "score", "gap", "eff", "elp_first", "elp_second", "best_lp", "conf", "head_pen", "charge_pen", "head_veto", "tier1",
    "tier1_bad", "tier2", "same_formula", "markush", "rank_first", "rank_second", "count_first", "count_second", "both",
    "is_top", "place", "heavy", "metals", "frags", "charged", "net", "dative", "stars", "valid_chem", "mass",
)
SIGNALS = (
    "conf", "best_lp", "gap", "mass", "mass_graph", "log_odds", "log_odds_stereo", "stereo_rival", "agree", "count",
    "kinds", "head_pen", "head_veto", "tier1", "metal", "markush", "length", "centres", "heavy", "metals", "learned_gap",
)
RING = 0.25
TRACE = ("trace_sum", "trace_min", "trace_mean")


def shape(smiles: str) -> Dict[str, float]:
    m = Chem.MolFromSmiles(smiles.split(" |")[0], sanitize=False)
    if m is None:
        return dict.fromkeys(("heavy", "metals", "frags", "charged", "net", "dative", "stars"), 0.0)
    from .metal_canon_v4 import is_metal

    charges = [a.GetFormalCharge() for a in m.GetAtoms()]
    return dict(
        heavy=m.GetNumHeavyAtoms(),
        metals=sum(a.GetAtomicNum() > 0 and bool(is_metal(a)) for a in m.GetAtoms()),
        frags=len(Chem.GetMolFrags(m)),
        charged=sum(q != 0 for q in charges),
        net=sum(charges),
        dative=sum(b.GetBondType() == Chem.BondType.DATIVE for b in m.GetBonds()),
        stars=sum(a.GetAtomicNum() == 0 for a in m.GetAtoms()),
    )


def masses(groups: Sequence[Dict[str, Any]], n_src: int) -> None:
    """Share of every group in the probability of all found variants, the two orders of writing count alike."""
    for g in groups:
        g["mass"] = 0.0
    used = 0
    for si in range(n_src):
        rows = [(g, lp) for g in groups for lp, _ in g["src_lps"].get(si, ())]
        if not rows:
            continue
        used += 1
        top = max(lp for _, lp in rows)
        z = sum(math.exp(lp - top) for _, lp in rows)
        for g, lp in rows:
            g["mass"] += math.exp(lp - top) / z
    for g in groups:
        g["mass"] /= max(1, used)


def feature_rows(groups: Sequence[Dict[str, Any]]) -> List[List[float]]:
    """`groups` are sorted by the plain score, the first one is the answer of the plain rule. The distance of ring labels
    (`rxy`) keeps its fixed weight outside the learned part, so it is taken out of the score here."""
    base = [g["score"] + RING * g["rxy"] for g in groups]
    top = max(base)
    out = []
    for i, g in enumerate(groups):
        s = g["shape"]
        r = [min(g["rank"].get(k, 99), n) / n for k, n in ((0, 8), (1, 6))]
        c = [len(g["src_lps"].get(k, ())) / n for k, n in ((0, 8), (1, 6))]
        out.append([float(v) for v in (
            base[i], base[i] - top, g["eff"], g["elp"].get(0, -1.6), g["elp"].get(1, -1.6), g["best_beam_lp"],
            g["conf"], g["head_pen"], g["charge_pen"], g["head_veto"], g["t1"], bool(g["pl"] and g["pl"].tier1_bad),
            g["t2raw"], g["same_hf"], g["is_markush"], r[0], r[1], c[0], c[1], c[0] > 0 and c[1] > 0, i == 0, min(i, 6) / 6, s["heavy"] / 50, s["metals"], s["frags"],
            s["charged"], s["net"] != 0, s["dative"] / 4, s["stars"], bool(g["pl"] and g["pl"].valid), g["mass"],
        )])
    return out


def linear(model: Dict[str, Any], x: Sequence[float]) -> float:
    far = float(model.get("clip", math.inf))
    return model.get("bias", 0.0) + sum(
        max(-far, min(far, (v - m) / s)) * w for v, m, s, w in zip(x, model["mean"], model["scale"], model["weights"])
    )


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def graph_key(smiles: str) -> str:
    """The same text without stereo marks, enough to tell variants that differ by stereo only."""
    core, _, ext = smiles.partition(" |")
    m = Chem.MolFromSmiles(core)
    return (Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else core) + ("|" + ext if ext else "")


def signals(groups: Sequence[Dict[str, Any]], k: int, learned: Optional[Sequence[float]]) -> Dict[str, float]:
    """What the variants say about the chosen answer `groups[k]`."""
    g = groups[k]
    others = [x for i, x in enumerate(groups) if i != k]
    own = graph_key(g["smiles"]) if "@" in g["smiles"] or any("@" in x["smiles"] for x in others) else None
    twins = [x for x in others if own is not None and graph_key(x["smiles"]) == own]
    stereo = g.get("stereo_mass") or {}
    split = 1.0 - max(stereo.values()) / max(1e-9, sum(stereo.values())) if stereo else 0.0
    mass_graph = min(1.0, g["mass"] + sum(x["mass"] for x in twins))
    mass = g["mass"] * (1.0 - split)
    odds = lambda a, b: math.log((a + 1e-3) / (b + 1e-3))
    s = g["shape"]
    rest = [learned[i] for i in range(len(groups)) if i != k] if learned else []
    return dict(
        conf=g["conf"],
        best_lp=max(g["best_beam_lp"], -3.0),
        gap=min(1.0, g["best_beam_lp"] - max((x["best_beam_lp"] for x in others), default=-3.0)),
        mass=mass,
        mass_graph=mass_graph,
        log_odds=odds(mass, 1.0 - mass),
        log_odds_stereo=odds(mass, max(0.0, mass_graph - mass)) if twins or split > 0 else 7.0,
        stereo_rival=float(bool(twins) or split > 0),
        agree=float(len(g["src_lps"]) > 1 and g["rank"].get(0) == 0 and g["rank"].get(1) == 0),
        count=sum(len(v) for v in g["src_lps"].values()) / 14,
        kinds=len(groups) / 10,
        head_pen=max(-6.0, min(6.0, g["head_pen"])),
        head_veto=float(g["head_veto"]),
        tier1=float(g["t1"] > 0),
        metal=float(g["is_metal"]),
        markush=float(g["is_markush"]),
        length=len(g["token_ids"]) / 100,
        centres=min(6, g["smiles"].replace("@@", "@").count("@")) / 3,
        heavy=s["heavy"] / 50,
        metals=float(s["metals"]),
        learned_gap=max(-5.0, min(5.0, learned[k] - max(rest))) if rest else 5.0,
    )


def trace_signals(trace: Optional[Sequence[float]]) -> List[float]:
    """The head's belief in every written token, together for the whole answer."""
    v = [min(0.9999, max(1e-3, float(x))) for x in (trace or ()) if x is not None and math.isfinite(float(x))]
    if not v:
        return [-3.0, 0.5, 0.5]
    return [max(-8.0, sum(map(math.log, v))), min(v), sum(v) / len(v)]


def confidence(cal: Dict[str, Any], sig: Dict[str, float], trace: Optional[Sequence[float]], searched: bool) -> Dict[str, float]:
    """Probability that the answer is right as a whole, that its graph is right, that its stereo is right given the graph."""
    part = cal["searched" if searched else "greedy"]
    x = [sig[n] for n in SIGNALS] + trace_signals(trace)
    return {name: sigmoid(linear(part[name], x)) for name in ("whole", "graph", "stereo")}


def load(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = Path(path) if path else Path(__file__).with_name("data") / "epsilon_calibration.json"
    if not p.is_file():
        return None
    cal = json.loads(p.read_text(encoding="utf-8"))
    if tuple(cal["features"]) != FEATURES or tuple(cal["signals"]) != SIGNALS + TRACE:
        raise ValueError(f"{p} was fitted for another version of the features")
    return cal


def new_stereo_mass() -> Dict[str, float]:
    return defaultdict(float)
