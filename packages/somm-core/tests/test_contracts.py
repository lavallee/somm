import pytest

from somm_core.contracts import check_contract, declared

LABELS = {"type": "string", "enum": ["SAME", "DIFFERENT"]}
VERDICT = {
    "type": "object",
    "required": ["verdict"],
    "properties": {
        "verdict": {"enum": ["verified", "dropped", "needs_review"]},
        "reason": {"type": "string", "maxLength": 200},
    },
}


def test_label_contract_accepts_exact_label_and_rejects_prose():
    assert check_contract(LABELS, " SAME\n").ok
    r = check_contract(LABELS, "They are the SAME event, although DIFFERENT in tone")
    assert not r.ok and "not in enum" in r.failures[0]


def test_think_block_is_not_part_of_a_text_answer():
    assert check_contract(LABELS, "<think>hmm</think>DIFFERENT").ok


def test_json_contract_passes_fenced_json():
    assert check_contract(VERDICT, '```json\n{"verdict": "dropped", "reason": "x"}\n```').ok


def test_truncated_json_fails_even_though_the_call_was_ok():
    # the ledger said outcome=ok; the contract says it never arrived
    r = check_contract(VERDICT, '{"verdict": "verif')
    assert not r.ok and r.failures == ["response is not parseable JSON"]


def test_enum_and_required_violations_are_named():
    r = check_contract(VERDICT, '{"verdict": "maybe"}')
    assert not r.ok and "not in enum" in r.failures[0]
    assert "missing required 'verdict'" in check_contract(VERDICT, '{"reason": "x"}').failures[0]


def test_empty_response_fails():
    assert check_contract(LABELS, "").failures == ["empty response"]


def test_unsupported_keywords_are_reported_not_passed():
    r = check_contract({"type": "string", "format": "email"}, "x")
    assert r.ok and r.unchecked == ["$.format"]


def test_no_contract_is_an_error_not_a_pass():
    assert not declared({}) and not declared(None)
    with pytest.raises(ValueError):
        check_contract({}, "x")
