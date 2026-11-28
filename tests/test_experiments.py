"""Regression coverage for the paired bootstrap and reported sampling intervals."""
import numpy as np

from src.config import load_config
from src.eval.experiments import _rate
from src.eval.port_ablation import paired_f1_interval


def test_paired_f1_retains_pairing_and_sign() -> None:
    """Identical predictions cancel, while perfect versus flipped predictions differ."""
    cfg = load_config()
    truth = np.asarray(["a", "b"] * 100)
    assert paired_f1_interval(truth, truth, truth, ["a", "b"], cfg) == [0, 0]
    assert paired_f1_interval(truth, truth, truth[::-1], ["a", "b"], cfg) == [1, 1]


def test_no_eligible_observations_is_unmeasured() -> None:
    """An empty denominator cannot yield a measured rate."""
    assert _rate(np.array([]), load_config())["rate"] == "not measured"
