"""Separate processes give the same as a plain loop, and a failure of the processes does not lose the batch."""
import os

from epsilon_ocsr.cpu_pool import CpuPool
from epsilon_ocsr.eta_esmiles import make_gamma_v2_tokenizer
from epsilon_ocsr.reranker import rerank_beams


def _die(x: int) -> int:
    if os.environ.get("EPSILON_TEST_MAIN") != str(os.getpid()):
        os._exit(1)
    return x + 1


def _beams(tok):
    texts = ["<ord:canon>[Cl][Pd]([Cl])<-[N]1=CC=CC=C1", "<ord:canon>[Cl][Pd]([Cl])<-[NH3]", "<ord:canon>c1ccccc1"]
    return [(t, 0.9 - 0.1 * i, -0.1 * i, tok.encode(t)) for i, t in enumerate(texts)]


def test_processes_and_loop_agree():
    tok = make_gamma_v2_tokenizer()
    kept = dict(tok=tok, prior=None, cfg=None, calibration=None)
    calls = [((_beams(tok)[i % 2 :],), dict(per_item_timeout_s=5.0)) for i in range(6)]
    pool = CpuPool(2, kept)
    try:
        there = pool.map(rerank_beams, calls, kept)
        assert len(pool._helpers) == 2
    finally:
        pool.close()
    here = CpuPool(0, {}).map(rerank_beams, calls, kept)
    assert there == here and here[0].cxsmiles


def test_dead_process_falls_back(monkeypatch):
    monkeypatch.setenv("EPSILON_TEST_MAIN", str(os.getpid()))
    pool = CpuPool(2, {})
    assert pool.map(_die, [((i,), {}) for i in range(8)]) == list(range(1, 9))
    assert pool.workers == 0
    assert pool.map(_die, [((i,), {}) for i in range(8)]) == list(range(1, 9))
