"""Offline unit tests for GammaOCSR inference components (no checkpoint or GPU required)."""
from __future__ import annotations

import numpy as np
from rdkit import Chem

from gamma_ocsr import (
    OdanBetaTokenizer,
    cxsmiles_to_smiles_and_molfile,
    expand_odan_beta_esmiles,
    extract_graph_from_esmiles,
    rerank_beams,
    resolve_abbreviation_to_star,
)
from gamma_ocsr.remote import decode_image, encode_image


def test_bundled_abbreviations_load():
    # From MolScribe table + explicit overrides + MolParser CSV
    assert resolve_abbreviation_to_star("OTBS", n_attach=1) is not None
    assert resolve_abbreviation_to_star("CO2Et", n_attach=1) is not None
    assert resolve_abbreviation_to_star("PPh3", n_attach=1, is_dative=True) is not None
    assert resolve_abbreviation_to_star("PF6-", n_attach=0) is not None


def test_vertex_markush_smiles_and_molfile_aliases():
    cx = expand_odan_beta_esmiles("<ord:spatial>*OC(C=C)C(*)O<sep><a>0:R</a><a>1:R1</a>")
    assert cx is not None and "|$" in cx
    smi, molfile, is_ring = cxsmiles_to_smiles_and_molfile(cx)
    assert is_ring is False
    assert " |" not in smi
    assert smi.count("*") == 2
    assert "\nA " in molfile
    assert "R1" in molfile


def test_ring_markush_attaches_star_without_dot():
    cx = expand_odan_beta_esmiles("<ord:spatial>c1ccccc1<sep><r>0:R1</r>")
    assert cx is not None and "m:" in cx
    smi, molfile, is_ring = cxsmiles_to_smiles_and_molfile(cx)
    assert is_ring is True
    assert " |" not in smi
    assert "." not in smi  # clean_smiles cannot strip '*' via dot-splitting!
    assert "*" in smi
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    assert any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    assert "\nA " in molfile


def test_extract_graph_from_esmiles_inverts_rx_ry_and_preserves_labels():
    tok = OdanBetaTokenizer()
    esmi = "<ord:spatial>c1ccccc1*<sep><a>0:R1</a>"
    # Simulate crop 200x100 with rx=0.8, ry=0.9
    orig_coords = [(0.1 + 0.1 * i, 0.2 + 0.05 * i) for i in range(7)]
    scaled_coords = [(x * 0.8, y * 0.9) for x, y in orig_coords]
    ids, _, cxy = tok.encode_with_coords(esmi, scaled_coords)
    conf = [0.95] * len(ids)

    atoms, bonds = extract_graph_from_esmiles(
        raw_esmiles=esmi,
        token_ids=ids,
        xy_trace=cxy,
        conf_trace=conf,
        width=200,
        height=100,
        rx=0.8,
        ry=0.9,
        tok=tok,
    )
    assert len(atoms) == 7
    assert len(bonds) == 7
    assert atoms[6]["atom_symbol"] == "[R1]"
    assert abs(atoms[0]["px"] - 20.0) < 0.5
    assert abs(atoms[0]["py"] - 20.0) < 0.5
    assert abs(atoms[6]["px"] - 140.0) < 0.5
    assert abs(atoms[6]["py"] - 50.0) < 0.5


def test_rerank_beams_marginal_map_and_organometallic():
    tok = OdanBetaTokenizer()
    esmi_a = "<ord:spatial>CC(=O)O*<sep><a>0:Et</a>"
    esmi_b = "<ord:spatial>CCOC(C)=O<sep>"
    ids_a = tok.encode(esmi_a)
    ids_b = tok.encode(esmi_b)
    # Two equivalent synonyms should marginalize cleanly into ethyl acetate
    res = rerank_beams(
        [(esmi_a, 0.91, -0.15, ids_a), (esmi_b, 0.90, -0.16, ids_b)],
        tok,
    )
    assert res.cxsmiles == "CCOC(C)=O"
    assert not res.is_metal
    assert not res.is_markush


def test_remote_encode_decode_roundtrip():
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[5:15, 10:20] = [12, 34, 56]
    b64 = encode_image(img)
    dec = decode_image(b64)
    assert dec.shape == img.shape
    assert np.array_equal(dec, img)


def test_swiglu_fuse_gate_up_exact_parity():
    try:
        import torch
        from gamma_ocsr.model import SwiGLU
    except ImportError as exc:
        import pytest
        pytest.skip(f"optional dep missing: {exc}")

    torch.manual_seed(0)
    ffn = SwiGLU(d_model=32, ffn_dim=64, dropout=0.0).eval()
    x = torch.randn(4, 3, 32)
    with torch.inference_mode():
        y_ref = ffn(x)
        ffn.fuse_gate_up()
        y_fused = ffn(x)
    assert torch.allclose(y_ref, y_fused, atol=1e-5)
    # state_dict keeps w_gate / w_up keys intact
    sd = ffn.state_dict()
    assert "w_gate.weight" in sd and "w_up.weight" in sd and "w_down.weight" in sd


def test_rerank_single_beam_pre_expanded_matches_full():
    tok = OdanBetaTokenizer()
    esmi = "<ord:spatial>CCOC(C)=O<sep>"
    ids = tok.encode(esmi)
    exp = expand_odan_beta_esmiles(esmi)
    full = rerank_beams([(esmi, 0.95, 0.0, ids)], tok)
    fast = rerank_beams([(esmi, 0.95, 0.0, ids)], tok, pre_expanded=exp, compute_veto=False)
    assert fast.cxsmiles == full.cxsmiles
    assert fast.raw_esmiles == full.raw_esmiles
    assert fast.token_ids == full.token_ids
    assert fast.confidence == full.confidence


def test_build_cross_attn_mask_none_and_additive():
    try:
        import torch
        from gamma_ocsr.beta_model import OdanBetaOCSRModel
    except ImportError as exc:
        import pytest
        pytest.skip(f"optional dep missing: {exc}")

    all_valid = torch.zeros((2, 16), dtype=torch.bool)
    assert OdanBetaOCSRModel._build_cross_attn_mask(all_valid, 2, 16, torch.float32) is None
    with_pad = torch.zeros((2, 16), dtype=torch.bool)
    with_pad[0, 12:] = True
    m = OdanBetaOCSRModel._build_cross_attn_mask(with_pad, 2, 16, torch.float32)
    assert m is not None and m.shape == (2, 1, 1, 16)
    assert (m[0, 0, 0, :12] == 0.0).all()
    assert torch.isinf(m[0, 0, 0, 12:]).all() and (m[0, 0, 0, 12:] < 0).all()
    assert (m[1] == 0.0).all()


def test_prepare_one_image_and_pack_prepared_crops():
    try:
        import torch
        from gamma_ocsr.interface import PreprocessedCrop, _pack_prepared_crops, _prepare_one_image
    except ImportError as exc:
        import pytest
        pytest.skip(f"optional dep missing: {exc}")

    img = np.full((80, 120, 3), 255, dtype=np.uint8)
    crop = _prepare_one_image(img, 448, 576)
    assert isinstance(crop, PreprocessedCrop)
    assert crop.arr_u8.shape == (448, 576, 3)
    assert crop.orig_wh == (120, 80)

    u8_t, vhw_t, ok_idx, orig_whs, rxrys = _pack_prepared_crops([crop, None, crop], 448, 576, pin_memory=False)
    assert u8_t is not None and vhw_t is not None
    assert u8_t.shape == (2, 448, 576, 3) and u8_t.dtype == torch.uint8
    assert ok_idx == [0, 2]
    assert orig_whs == [(120, 80), (120, 80)]
    assert len(rxrys) == 2


def test_canonical_resonance_guards_mof_and_isolates_fragments():
    import time
    from gamma_ocsr.metal_canon_v4 import canon_v3

    # MOF-лиганд (триазинтрибензоат, 33 атома, 36 сопряжённых связей) и 4-карбоксипорфирин
    # раньше вешали C++ RDKit ResonanceMolSupplier на >5 минут; с фрагментным гардом — миллисекунды.
    heavy_cases = [
        "[Zn]1<-O=C(c2ccc(-c3nc(-c4ccc(C(=O)[O-])cc4)nc(-c4ccc(C(=O)[O-])cc4)n3)cc2)O1",
        "O=C([O-])c1ccc(-c2c3ccc4n3->[Fe]35<-n6c(c(-c7ccc(C(=O)[O-])cc7)c7ccc(n73)c(-c3ccc(C(=O)[O-])cc3)c3ccc(n35)c(-c3ccc(C(=O)[O-])cc3)c26)cc4)cc1",
        "O=C1O[Co]<-O=C(O1)c1c(C(=O)[O-])c(C(=O)[O-])c(C(=O)[O-])c(C(=O)[O-])c1C(=O)[O-]",
    ]
    for smi in heavy_cases:
        t0 = time.perf_counter()
        out, err = canon_v3(smi, keep_stereo=True)
        dt = time.perf_counter() - t0
        assert out is not None and err == "", (smi, err)
        assert dt < 1.0, f"canonical_resonance took {dt:.2f}s on {smi}"

    # Несвязанные PPh3-лиганды не попадают в ResonanceMolSupplier: acac канонизируется инвариантно и быстро.
    a = "CC1=CC(C)=O->[Fe](O1)(<-P(c1ccccc1)(c1ccccc1)c1ccccc1)(<-P(c1ccccc1)(c1ccccc1)c1ccccc1)<-P(c1ccccc1)(c1ccccc1)c1ccccc1"
    b = "CC1=O->[Fe](OC(C)=C1)(<-P(c1ccccc1)(c1ccccc1)c1ccccc1)(<-P(c1ccccc1)(c1ccccc1)c1ccccc1)<-P(c1ccccc1)(c1ccccc1)c1ccccc1"
    ca, ea = canon_v3(a, keep_stereo=True)
    cb, eb = canon_v3(b, keep_stereo=True)
    assert ea == "" and eb == ""
    assert ca == cb and ca is not None


def test_rerank_beams_respects_per_item_timeout():
    tok = OdanBetaTokenizer()
    esmi_a = "<ord:spatial>CCOC(C)=O<sep>"
    esmi_b = "<ord:spatial>CCC(=O)OC<sep>"
    ids_a = tok.encode(esmi_a)
    ids_b = tok.encode(esmi_b)
    # Даже с крошечным дедлайном первая валидная гипотеза возвращается без исключения.
    res = rerank_beams(
        [(esmi_a, 0.92, -0.10, ids_a), (esmi_b, 0.85, -0.50, ids_b)],
        tok,
        per_item_timeout_s=5.0,
    )
    assert res.cxsmiles == "CCOC(C)=O"


def test_delta_v2_2_tokenizer_and_eta_hapticity_roundtrip_and_graph():
    from gamma_ocsr import (
        evaluate_plausibility,
        expand_odan_beta_esmiles,
        is_n4_macrocycle_metal,
        make_gamma_v2_tokenizer,
    )

    tok222 = OdanBetaTokenizer()
    tok224 = make_gamma_v2_tokenizer()
    assert len(tok222) == 222
    assert len(tok224) == 224
    assert tok224.tok2id["<h>"] == 222
    assert tok224.tok2id["</h>"] == 223
    # IDs 0..221 strictly identical
    assert tok224.vocab[:222] == tok222.vocab

    # Compact <h> η5-Cp sandwich expands cleanly into dative bonds, valid SMILES, molfile, and 2D graph
    esmi_eta = "<ord:canon>[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1<sep><h>0:r0</h><h>0:r1</h>"
    exp = expand_odan_beta_esmiles(esmi_eta)
    assert exp is not None
    mol = Chem.MolFromSmiles(exp)
    assert mol is not None
    fe = next(a for a in mol.GetAtoms() if a.GetSymbol() == "Fe")
    assert fe.GetDegree() == 10  # 2x η5-Cp dative bonds restored!

    smi, molfile, is_ring = cxsmiles_to_smiles_and_molfile(exp)
    assert not is_ring and smi and molfile and "Fe" in smi

    # Reranker handles <h> candidates cleanly
    ids = tok224.encode(esmi_eta)
    rr = rerank_beams([(esmi_eta, 0.92, -0.05, ids)], tok224)
    assert rr.cxsmiles and rr.is_metal and not rr.is_markush

    # CoordConfHead 2D graph extraction ignores post-<sep> <h> tokens cleanly
    coords = [(0.1 + 0.05 * i, 0.2 + 0.03 * i) for i in range(11)]
    ids_c, _, cxy = tok224.encode_with_coords(esmi_eta, coords)
    atoms, bonds = extract_graph_from_esmiles(
        raw_esmiles=esmi_eta,
        token_ids=ids_c,
        xy_trace=cxy,
        conf_trace=[0.95] * len(ids_c),
        width=200,
        height=200,
        rx=1.0,
        ry=1.0,
        tok=tok224,
    )
    assert len(atoms) == 11
    assert atoms[0]["atom_symbol"] == "[Fe+2]"

    # Generic metal chimera check (`M` bonded to concrete metal)
    pl = evaluate_plausibility("*[Mn](Cl)Cl |$M;;;$|")
    assert "generic_metal_chimera" in pl.tier1_reasons

    # New Delta abbreviations & n_attach=0 multipliers
    assert resolve_abbreviation_to_star("BF3K", n_attach=1) is not None
    assert resolve_abbreviation_to_star("Troc", n_attach=1) is not None
    assert resolve_abbreviation_to_star("(OCH2CH2)3OMe", n_attach=1) is not None
    assert resolve_abbreviation_to_star("2HCl", n_attach=0) == "Cl.Cl"

    # N4 macrocycle detector on Cu-porphyrin
    porph = Chem.MolFromSmiles(
        "Cc1ccc(C2=C3C=CC4=[N]3->[Cu]35<-[N]6=C(C=CC6=C4)C(c4ccc(C)cc4)=C4C=CC(=[N]->34)C(C=O)=C3C=CC2=[N]->53)cc1"
    )
    assert porph is not None
    cu = next(a for a in porph.GetAtoms() if a.GetSymbol() == "Cu")
    assert is_n4_macrocycle_metal(porph, cu)

    # Metal Markush preserves CXSMILES labels through reranker AND V2000 A-line aliases in molfile
    esmi_mm = "<ord:canon>*C1[O][Rh]234(<-*)[O]C(*)=[O]->[Rh]2(<-*)(<-[O]=1)(<-[O]=C(*)[O]3)<-[O]=C(*)[O]4<sep><a>0:R</a><a>1:L</a><a>2:R</a><a>3:L</a><a>4:R</a><a>5:R</a>"
    rr_mm = rerank_beams([(esmi_mm, 0.90, -0.1, tok224.encode(esmi_mm))], tok224)
    assert rr_mm.is_metal and rr_mm.is_markush
    assert "|$" in rr_mm.cxsmiles and "R" in rr_mm.cxsmiles and "L" in rr_mm.cxsmiles
    smi_mm, mb_mm, is_ring_mm = cxsmiles_to_smiles_and_molfile(rr_mm.cxsmiles)
    assert not is_ring_mm and "->" in smi_mm and "\nA " in mb_mm
    m_rt = Chem.MolFromMolBlock(mb_mm, sanitize=False)
    assert m_rt is not None
    rt_aliases = sorted(a.GetProp("molFileAlias") for a in m_rt.GetAtoms() if a.HasProp("molFileAlias"))
    assert rt_aliases == ["L", "L", "R", "R", "R", "R"]


def test_mol_gate_head_optional_architecture():
    try:
        import torch
        from gamma_ocsr import DeltaOCSR, GammaOCSR
        from gamma_ocsr.beta_model import ChemGraphHead
    except ImportError as exc:
        import pytest
        pytest.skip(f"optional dep missing: {exc}")

    assert DeltaOCSR is GammaOCSR
    head = ChemGraphHead(d_model=64, hidden=32, use_ion_charge_head=True, use_mol_gate_head=True).eval()
    tokens = torch.randn(2, 16, 64)
    with torch.inference_mode():
        c16, p98, q3, mg = head.forward_with_heads(tokens)
        c16_b, p98_b, q3_b = head.forward_with_charge(tokens)
    assert c16.shape == (2, 16) and p98.shape == (2, 98) and q3.shape == (2, 3) and mg.shape == (2,)
    assert torch.allclose(c16, c16_b) and torch.allclose(p98, p98_b) and torch.allclose(q3, q3_b)


def test_decode_per_item_timeout_returns_empty(monkeypatch):
    try:
        import torch
        import gamma_ocsr.beta_model as bm
        from gamma_ocsr.beta_model import OdanBetaOCSRModel
    except ImportError as exc:
        import pytest
        pytest.skip(f"optional dep missing: {exc}")

    # Минимальная заглушка декодера: не генерирует EOS, но шаг продвигает монотонные часы.
    model = OdanBetaOCSRModel.__new__(OdanBetaOCSRModel)
    torch.nn.Module.__init__(model)
    model.n_layers = 1
    model.n_heads = 2
    model.head_dim = 8
    model.d_model = 16
    model.vocab_size = 10
    model.max_seq_len = 64
    model.embed_tokens = torch.nn.Embedding(10, 16)
    model._decode_graph_runner = None

    now = [0.0]
    monkeypatch.setattr(bm.time, "monotonic", lambda: now[0])

    def fake_step(tok_ids, pos, self_k, self_v, cross_k, cross_v, attn_mask, beam_k=1, need_coord_head=True):
        now[0] += 2.0
        n = tok_ids.shape[0]
        logits = torch.full((n, 10), -5.0)
        logits[:, 4] = 5.0  # не EOS (eos_id=2)
        cc = torch.zeros((n, 3)) if need_coord_head else None
        return logits, cc

    def fake_prefill(tok_ids, self_k, self_v, cross_k, cross_v, attn_mask, beam_k=1, need_coord_head=True):
        n = tok_ids.shape[0]
        logits = torch.full((n, 10), -5.0)
        logits[:, 4] = 5.0
        cc = torch.zeros((n, 3)) if need_coord_head else None
        return logits, cc

    model._decode_step_static = fake_step
    model._prefill_prefix_static = fake_prefill

    ck = [torch.zeros((1, 2, 4, 8))]
    cv = [torch.zeros((1, 2, 4, 8))]
    enc_meta = (ck[0], cv[0], None, torch.zeros((1, 16)), torch.zeros((1, 98)))

    # Beam search с per_item_timeout_s=5.0 обрывается кооперативно и отдаёт [] вместо зависания.
    res_beam, _, _ = model.generate_beam(
        ck[0], bos_id=1, prefix_id=3, eos_id=2, pad_id=0,
        beam_size=2, max_new_tokens=60, encoder_out=enc_meta,
        precomputed_cross_kv=(ck, cv, None), use_cuda_graph=False,
        per_item_timeout_s=5.0,
    )
    assert res_beam == [[]]
    assert now[0] < 20.0

    # Greedy с per_item_timeout_s=5.0 тоже обрывается кооперативно и отдаёт [].
    now[0] = 0.0
    seqs_g, xy_g, _, _, _ = model.generate_greedy(
        ck[0], bos_id=1, prefix_id=3, eos_id=2,
        max_new_tokens=60, encoder_out=enc_meta,
        precomputed_cross_kv=(ck, cv, None), use_cuda_graph=False,
        per_item_timeout_s=5.0,
    )
    assert seqs_g == [[]] and xy_g == [[]]
    assert now[0] < 20.0
