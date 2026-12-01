"""Regression coverage for the paired bootstrap and reported sampling intervals."""

import numpy as np

from src.config import load_config
from src.eval.experiments import _rate, _replay_batch_latency
from src.eval.outcomes import paired_errors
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


def test_paired_abstentions_count_as_missed_true_labels() -> None:
    truth = np.asarray(["a", "b"] * 50)
    reviewed = np.full(len(truth), "Needs Human Review")
    assert paired_f1_interval(truth, reviewed, truth, ["a", "b"], load_config()) == [
        -1,
        -1,
    ]


def test_exact_cost_control_matches_input_output_and_count() -> None:
    from src.eval.equal_cost import equal_token_control

    truth = np.asarray(["Normal", "Attack"] * 4)
    before = np.full(8, "Normal")
    arms = {
        "full": {
            "indices": np.array([0, 1, 2]),
            "first_binary": truth,
            "tokens": np.array([[10, 2], [20, 4], [90, 9]]),
        },
        "random": {
            "indices": np.array([3, 4, 5]),
            "first_binary": truth,
            "tokens": np.array([[11, 3], [19, 3], [200, 50]]),
        },
    }
    result = equal_token_control(arms, truth, before, load_config())
    for arm in result["arms"].values():
        assert (arm["escalations"], arm["input_tokens"], arm["output_tokens"]) == (
            2,
            30,
            6,
        )

def test_serial_replay_adds_only_cached_call_durations() -> None:
    """A cache hit adds its generation time to its batch, weighted by batch size."""
    result = _replay_batch_latency([(2, 4.0), (1, 30.0)], np.array([6, 0, 0]))
    assert np.isclose(result["mean"], (10 + 10 + 30) / 3)
    assert np.isclose(result["p95"], 28)

def test_paired_errors_distinguish_corrections_from_new_errors() -> None:
    """An unchanged error cannot be counted as a correction or a regression."""
    truth = np.array(["Normal", "Attack", "Normal", "Attack"])
    base = np.array(["Normal", "Normal", "Attack", "Attack"])
    final = np.array(["Attack", "Attack", "Attack", "Attack"])
    assert paired_errors(truth, base, final) == {
        "tier1_errors": 2, "cascade_errors": 2,
        "errors_corrected": 1, "errors_introduced": 1,
    }
