import numpy as np
from src.transforms import geometric_adstock, hill_saturation


def test_adstock_zero_decay_is_passthrough():
    spend = np.array([10.0, 20.0, 0.0, 5.0])
    out = geometric_adstock(spend, decay=0.0)
    assert np.allclose(out, spend)


def test_adstock_carries_forward_with_positive_decay():
    spend = np.array([100.0, 0.0, 0.0, 0.0])
    out = geometric_adstock(spend, decay=0.5)
    assert out[0] == 100.0
    assert out[1] == 50.0
    assert out[2] == 25.0
    assert out[3] == 12.5


def test_adstock_output_never_shorter_than_input_and_nonnegative():
    spend = np.array([5.0, 0.0, 12.0, 3.0, 0.0])
    out = geometric_adstock(spend, decay=0.4)
    assert len(out) == len(spend)
    assert np.all(out >= 0)


def test_saturation_is_bounded_between_0_and_1():
    x = np.array([0.0, 10.0, 100.0, 1000.0, 1e6])
    out = hill_saturation(x, k=200.0, s=1.8)
    assert np.all(out >= 0) and np.all(out < 1.0)


def test_saturation_at_zero_spend_is_zero():
    out = hill_saturation(np.array([0.0]), k=100.0, s=2.0)
    assert out[0] == 0.0


def test_saturation_is_monotonically_nondecreasing():
    x = np.linspace(0, 2000, 50)
    out = hill_saturation(x, k=300.0, s=1.5)
    assert np.all(np.diff(out) >= -1e-9)
