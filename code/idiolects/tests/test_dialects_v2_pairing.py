import numpy as np
import pytest

from dialects_v2 import pairing as p


def test_fixed_pair_prediction_excludes_family_and_recovers_known_slopes():
    a, b, residual = p.transfer.panel()
    rng = np.random.default_rng(123)
    base = rng.normal(2, .3, size=len(a))
    moments = np.zeros((17, 3, 26))
    moments[:, 0] = base
    moments[:, 1] = 1 + base**2
    weights = p.standardized_weights(moments, a, b, residual)
    assert weights.shape == (17, 26) and np.allclose(weights.std(1), 1)
    assert np.abs(weights @ np.eye(6)[a]).max() < 1e-12
    assert np.abs(weights @ np.eye(6)[b]).max() < 1e-12
    # Deliberately leave all within-family and self entries missing.
    cubes = {k: np.full((12, 6, 6), np.nan) for k in p.TARGETS}
    for k, slope in zip(p.TARGETS, (.05, -.02)):
        cubes[k][:, a, b] = .45 + .02*a - .03*b + slope*weights[0]
    result = p.fit(cubes, ["first", "second"]*6, weights, rng)
    for key, expected in zip(p.TARGETS, (5, -2)):
        assert result[key]["estimate_pp"] == pytest.approx(expected)
        assert np.allclose(result[key]["ci95_pp"], expected)
        assert np.allclose(result[key]["fixed_ci95_pp"], expected)


def test_degenerate_prediction_refused():
    a, b, residual = p.transfer.panel()
    pure = np.zeros((17, 3, 26))
    pure[:, 1] = 1
    with pytest.raises(ValueError, match="Degenerate familiarity"):
        p.standardized_weights(pure, a, b, residual)
    with pytest.raises(ValueError, match="Degenerate reader"):
        p.standardized_weights(np.zeros_like(pure), a, b, residual)


def test_does_not_evaluate_pilot_or_late_weights(tmp_path):
    for name, locked in [("test-d", 5), ("pilot-d", 1)]:
        folder = tmp_path/name
        p.w.save(folder/"evidence.json", dict(verified=True, cohort=name, protocol="x"))
        p.w.save(folder/"lock.json", dict(locked_at=3, protocol="x"))
        with pytest.raises(ValueError, match="later verified"):
            p.eligibility(folder, dict(locked_at=locked))
