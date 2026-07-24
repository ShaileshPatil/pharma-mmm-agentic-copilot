from src.governance import human_review_flags


def test_human_review_not_flagged_when_all_clear():
    rhat = {"intercept": 1.01, "TV": 1.00}
    flag, reasons = human_review_flags(rhat, proposed_shift_pct=10.0)
    assert flag is False
    assert reasons == []


def test_human_review_flagged_on_poor_convergence():
    rhat = {"intercept": 1.01, "TV": 1.25}
    flag, reasons = human_review_flags(rhat, proposed_shift_pct=10.0)
    assert flag is True
    assert any("R-hat" in r for r in reasons)


def test_human_review_flagged_on_large_reallocation():
    rhat = {"intercept": 1.01, "TV": 1.01}
    flag, reasons = human_review_flags(rhat, proposed_shift_pct=20.0)
    assert flag is True
    assert any("reallocation" in r for r in reasons)


def test_human_review_flags_both_reasons_when_both_triggered():
    rhat = {"intercept": 1.30}
    flag, reasons = human_review_flags(rhat, proposed_shift_pct=25.0)
    assert flag is True
    assert len(reasons) == 2
