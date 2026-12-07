"""Unit tests for the from-scratch entropy balancing solver on toy data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import load_step  # noqa: E402

eb = load_step("03_entropy_balancing")


@pytest.fixture
def toy() -> tuple[np.ndarray, np.ndarray]:
    """Controls drawn from a shifted distribution, so raw means are clearly imbalanced."""
    rng = np.random.default_rng(0)
    n = 2000
    x1 = rng.normal(0, 1, n)
    x2 = rng.binomial(1, 0.3, n)
    x3 = rng.exponential(5000, n)  # earnings-like scale, to exercise standardisation
    Xc = np.column_stack([x1, x2, x3, x1 ** 2])
    target = np.array([0.4, 0.45, 6000.0, 1.3])
    return Xc, target


def test_weighted_means_match_target(toy):
    Xc, target = toy
    w = eb.entropy_balance(Xc, target)
    assert np.allclose(w @ Xc, target, rtol=1e-6, atol=1e-6)
    assert not np.allclose(Xc.mean(axis=0), target, rtol=0.05)  # the test is not trivial


def test_weights_are_a_distribution(toy):
    Xc, target = toy
    w = eb.entropy_balance(Xc, target)
    assert (w > 0).all() and np.isclose(w.sum(), 1.0)
    assert 1 < eb.effective_sample_size(w) < len(w)


def test_infeasible_target_raises(toy):
    Xc, _ = toy
    # A binary covariate cannot be reweighted to a mean above 1.
    with pytest.raises(RuntimeError):
        eb.entropy_balance(Xc[:, :2], np.array([0.0, 1.2]))
