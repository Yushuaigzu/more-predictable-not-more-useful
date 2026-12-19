from copy import deepcopy

import pytest

from dialects_v2 import ledger, design


def test_diagnostic_is_the_only_reused_sample():
    seen = {}
    cases = design.worlds()
    assert ledger.check_graphs("pilot-c", cases, seen) == 24
    assert ledger.check_graphs("bridge", cases, seen) == 0
    other = deepcopy(cases[0])
    other["uid"] = "unseen"
    other["stages"][0][1].reverse()
    with pytest.raises(ValueError, match="Repeated graph"):
        ledger.check_graphs("test-d", [other], seen)
    with pytest.raises(ValueError, match="Duplicate graph"):
        ledger.check_graphs("test-d", [other, cases[0]], {})
    with pytest.raises(ValueError, match="exactly C"):
        ledger.check_graphs("bridge", cases[1:], seen)


def test_frozen_sample_requires_complete_gate_and_matching_size():
    pilot = dict(power=dict(passed=True, n=168, trials=[dict(n=168, power=.901)]),
                 gates={str(i): True for i in range(7)}, proceed=True)
    ledger.sample_gate(dict(n=168), pilot)
    with pytest.raises(ValueError, match="Formal sample"):
        ledger.sample_gate(dict(n=176), pilot)
    pilot["gates"]["4"] = False
    with pytest.raises(ValueError, match="Formal sample"):
        ledger.sample_gate(dict(n=168), pilot)


def test_calibration_cannot_be_replaced():
    training = dict(notation=dict(score_sha256="frozen"))
    spec = dict(policy=dict(training_sha256="frozen"))
    ledger.dependencies("order", spec, None, None, None, training)
    spec["policy"]["training_sha256"] = "replaced"
    with pytest.raises(ValueError, match="frozen notation"):
        ledger.dependencies("order", spec, None, None, None, training)


def test_every_block_has_one_eligible_deployment():
    items = [dict(stage="read",model=m,source=m+".json",sha256=m,accepted=True,matches=50,blocks=6)
             for m in design.MODELS]
    items.append(dict(stage="read",model="M3",source="bad.json",sha256="x",accepted=False,matches=46,blocks=0))
    records={"preflights":dict(attempts=items,rejected=1)}
    files={"checks/"+r["source"]:r["sha256"] for r in items}
    def check():
        return ledger.verify_preflights(records.get,files,("read",),24)
    assert check()==dict(checks=7,rejected=1,blocks=36)
    items[2]["blocks"]=5
    with pytest.raises(ValueError,match="coverage"):
        check()
    items[-1]["blocks"]=1
    with pytest.raises(ValueError,match="Rejected deployment"):
        check()
