from invoiceiq.extract.calibration import Calibrator, ece, threshold_for_precision
from invoiceiq.llm.client import _parse_json, get_llm, start_ledger


def test_mock_llm_is_deterministic_and_metered():
    led = start_ledger()
    llm = get_llm()
    a = llm.complete_json("t", "cheap", "sys", "user text", mock=lambda: {"x": 1})
    b = llm.complete_json("t", "agent", "sys", "user text", mock=lambda: {"x": 1})
    assert a == b == {"x": 1}
    assert len(led.calls) == 2 and not any(c.live for c in led.calls)
    assert led.calls[1].cost_usd > led.calls[0].cost_usd  # sonnet priced above haiku


def test_parse_json_handles_fences():
    assert _parse_json('Here:\n```json\n{"a": 2}\n```') == {"a": 2}


def test_calibration_and_threshold():
    scores = [i / 100 for i in range(100)] * 3
    correct = [1 if s > 0.5 else 0 for s in scores]
    cal = Calibrator.fit(scores, correct)
    assert cal(0.9) == 1.0 and cal(0.1) == 0.0
    e_raw, _ = ece(scores, correct)
    e_cal, _ = ece([cal(s) for s in scores], correct)
    assert e_cal < e_raw
    t = threshold_for_precision([cal(s) for s in scores], correct, 0.99)
    assert t is not None and t >= 0.5
