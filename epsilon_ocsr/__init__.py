"""Epsilon OCSR: structures of organic molecules, metal complexes and Markush templates from article pictures."""
from __future__ import annotations

from .abbreviations import clean_label, resolve_abbreviation_to_star
from .beta_esmiles import (
    COUNT_DIM_BETA,
    COUNT_NAMES_BETA,
    OdanBetaTokenizer,
    PRESENCE_DIM,
    canonical_markush_signature,
    compute_ring_r_xy_distance,
    expand_odan_beta_esmiles,
    is_chemically_valid_cxsmiles,
    normalize_markush_label,
    pure_chem_head_score,
    select_order_prefix,
)
from .chem_plausibility import AdaptedOSPrior, PlausibilityReport, evaluate_plausibility
from .eta_esmiles import expand_eta_tags_in_rw, fold_eta_to_esmiles, make_gamma_v2_tokenizer
from .graph import cxsmiles_to_smiles_and_molfile, extract_graph_from_esmiles
from .metal_canon_v4 import canon_v3, canonical_equiv_key, drawn_smiles_v4, is_n4_macrocycle_metal, repair_v4
from .rules import settle, settle_esmiles
from .reranker import DEFAULT_RERANKER_CFG, RerankedPrediction, rerank_beams

__version__ = "3.0.0"

__all__ = [
    "AdaptedOSPrior",
    "COUNT_DIM_BETA",
    "COUNT_NAMES_BETA",
    "DEFAULT_RERANKER_CFG",
    "DeltaOCSR",
    "EpsilonOCSR",
    "GammaOCSR",
    "GpuBatchItem",
    "OdanBetaTokenizer",
    "PRESENCE_DIM",
    "PlausibilityReport",
    "PreprocessedCrop",
    "RerankedPrediction",
    "canon_v3",
    "canonical_equiv_key",
    "canonical_markush_signature",
    "clean_label",
    "compute_ring_r_xy_distance",
    "cxsmiles_to_smiles_and_molfile",
    "drawn_smiles_v4",
    "evaluate_plausibility",
    "expand_eta_tags_in_rw",
    "expand_odan_beta_esmiles",
    "extract_graph_from_esmiles",
    "fold_eta_to_esmiles",
    "is_chemically_valid_cxsmiles",
    "is_n4_macrocycle_metal",
    "make_gamma_v2_tokenizer",
    "normalize_markush_label",
    "pure_chem_head_score",
    "repair_v4",
    "rerank_beams",
    "resolve_abbreviation_to_star",
    "select_order_prefix",
    "settle",
    "settle_esmiles",
]


def __getattr__(name: str):
    if name in ("EpsilonOCSR", "DeltaOCSR", "GammaOCSR", "GpuBatchItem", "PreprocessedCrop"):
        from . import interface
        return getattr(interface, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
