"""A low belief in the graph gives no structure, and the belief formula ships with the features it was fitted for."""
from epsilon_ocsr import choice
from epsilon_ocsr.interface import EpsilonOCSR, GpuBatchItem


def _engine(refuse_below, refuse=True):
    eng = EpsilonOCSR.__new__(EpsilonOCSR)
    eng.calibration = dict(choice.load(), refuse_below=refuse_below)
    eng.refuse = refuse
    return eng


def _item():
    return GpuBatchItem("Cc1ccccc1", "<ord:spatial>Cc1ccccc1", [], 0.9, None, None, (64, 64), (1.0, 1.0),
                        signals=dict.fromkeys(choice.SIGNALS, 0.5))


def test_low_belief_gives_nothing():
    out = _engine(1.0).postprocess_item(_item(), return_atoms_bonds=True, return_confidence=True)
    assert out["smiles"] == "" and out["molfile"] == "" and out["atoms"] == [] and out["decision"] == "none"
    assert out["cxsmiles"] == "Cc1ccccc1"


def test_belief_above_the_threshold_gives_the_structure():
    out = _engine(0.0).postprocess_item(_item(), return_confidence=True)
    assert out["smiles"] == "Cc1ccccc1" and out["decision"] in ("check", "confident")
    assert 0.0 < out["confidence"] < 1.0


def test_refusal_can_be_switched_off():
    out = _engine(1.0, refuse=False).postprocess_item(_item(), return_confidence=True)
    assert out["smiles"] == "Cc1ccccc1" and out["decision"] == "none"


def test_metals_need_a_higher_belief():
    eng = _engine(0.0)
    p = eng.postprocess_item(_item(), return_confidence=True)["confidence"]
    eng.calibration.update(confident_from=p - 0.01, confident_from_metal=p + 0.01)
    metal = GpuBatchItem("Cl[Pd]Cl", "<ord:canon>[Cl][Pd][Cl]", [], 0.9, None, None, (64, 64), (1.0, 1.0),
                         signals=dict.fromkeys(choice.SIGNALS, 0.5))
    assert eng.postprocess_item(_item(), return_confidence=True)["decision"] == "confident"
    assert eng.postprocess_item(metal, return_confidence=True)["decision"] == "check"


def test_shipped_settings_fit_the_code():
    cal = choice.load()
    assert set(cal["choice"]) == {"metal"} and 0 < cal["refuse_below"] < cal["confident_from"] <= cal["confident_from_metal"] < 1
    for part in ("searched", "greedy"):
        for name in ("whole", "graph", "stereo"):
            assert len(cal[part][name]["weights"]) == len(choice.SIGNALS) + len(choice.TRACE)
    assert len(cal["choice"]["metal"]["weights"]) == len(choice.FEATURES)
