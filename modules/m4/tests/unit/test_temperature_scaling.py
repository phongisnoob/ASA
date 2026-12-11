import numpy as np
import pytest

from asa_m4.acoustic.posterior_processor import apply_temperature, log_softmax
from asa_m4.exceptions import ScoreValidationError


def _logits(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 4.0, size=(7, 40))


def test_temperature_equals_scaled_logit_softmax():
    logits = _logits()
    for t in (0.5, 1.0, 2.5):
        np.testing.assert_allclose(
            apply_temperature(log_softmax(logits), t), log_softmax(logits / t), atol=1e-10
        )


def test_temperature_keeps_rows_normalised_and_argmax():
    lp = log_softmax(_logits(1))
    out = apply_temperature(lp, 3.0)
    np.testing.assert_allclose(np.exp(out).sum(axis=1), 1.0, atol=1e-12)
    assert (out.argmax(axis=1) == lp.argmax(axis=1)).all()
    # softening raises the entropy of every frame
    ent = lambda x: -(np.exp(x) * x).sum(axis=1)  # noqa: E731
    assert (ent(out) > ent(lp)).all()


@pytest.mark.parametrize("t", [0.0, -1.0, float("nan"), float("inf")])
def test_temperature_rejects_invalid(t):
    with pytest.raises(ScoreValidationError):
        apply_temperature(log_softmax(_logits()), t)
