"""What may be given out: brackets with a number are written out, brackets with a letter give no structure."""
import pytest
from rdkit import Chem

from epsilon_ocsr.rules import settle_esmiles


def same(a, b):
    return Chem.CanonSmiles(a.split(" |")[0]) == Chem.CanonSmiles(b)


@pytest.mark.parametrize("raw, kind, smiles", [
    ("<ord:spatial>c1ccccc1CCO<sep>", "molecule", "c1ccccc1CCO"),
    ("<ord:spatial>c1ccccc1CCO<sep>|Sg:n:6:n:ht|", "repeat", ""),
    ("<ord:spatial>c1ccccc1CCO<sep>|Sg:n:6:x:ht||Sg:n:7:3:ht|", "repeat", ""),
    ("<ord:spatial>c1ccccc1CCO<sep>|Sg:n:6:4:ht|", "molecule", "c1ccccc1CCCCCO"),
    ("<ord:spatial>COCCN<sep>|Sg:n:1,2,3:2:ht|", "molecule", "COCCOCCN"),
    ("<ord:spatial>*Cc1ccccc1<sep><d>0:<dum></d>", "fragment", "*Cc1ccccc1"),
    ("<ord:spatial>*Cc1ccccc1<sep><a>0:R1</a>", "markush", "*Cc1ccccc1"),
    ("<ord:spatial>*Cc1ccccc1<sep><a>0:Ph</a>", "molecule", "C(c1ccccc1)c1ccccc1"),
    ("<ord:spatial>CCC1CCCC1<sep>|Sg:n:4:3:ht|", "molecule", "CCC1CCCCCC1"),
    ("<ord:spatial>CCO<sep>|Sg:n:1:1-2:ht|", "repeat", ""),
    ("<ord:spatial>*C1OC(O)CC1<sep><a>0:R1</a>|Sg:n:7:n:ht|", "repeat", ""),
    ("<ord:spatial>CCO<sep>|Sg:n:9:3:ht|", "repeat", ""),
    ("<ord:spatial>*COCCN<sep><a>0:R1</a>|Sg:n:2,3,4:2:ht|", "markush", "*COCCOCCN"),
])
def test_settle(raw, kind, smiles):
    got_kind, cx = settle_esmiles(raw)
    assert got_kind == kind, cx
    assert (cx == "") if not smiles else same(cx, smiles)


def test_labels_survive_the_repeat():
    kind, cx = settle_esmiles("<ord:spatial>*COCCN<sep><a>0:R1</a>|Sg:n:2,3,4:3:ht|")
    assert kind == "markush"
    core, names = cx.split(" |$")
    star = [a.GetIdx() for a in Chem.MolFromSmiles(core).GetAtoms() if a.GetAtomicNum() == 0]
    assert [names.split("$")[0].split(";")[i] for i in star] == ["R1"]
