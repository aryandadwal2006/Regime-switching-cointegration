import numpy as np

from regime_switching_cointegration.hmm import SwitchingARHMM
from regime_switching_cointegration.synthetic import simulate_cointegrated_pair


def test_hmm_probability_and_transition_invariants():
    frame = simulate_cointegrated_pair(n=5_000, seed=31)
    model = SwitchingARHMM(n_regimes=2, max_iter=150).fit(
        frame["spread"].to_numpy()
    )
    probabilities = model.predict_proba(frame["spread"].to_numpy())

    assert probabilities.shape == (5_000, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(probabilities >= 0.0)
    np.testing.assert_allclose(
        model.transition_matrix_.sum(axis=1),
        np.ones(2),
        atol=1e-10,
    )
    assert np.all(np.abs(model.phi_) < 1.0)
    assert model.phi_[0] <= model.phi_[1]


def test_filtered_probabilities_do_not_use_future_observations():
    frame = simulate_cointegrated_pair(n=1_500, seed=12)
    values = frame["spread"].to_numpy()
    model = SwitchingARHMM(max_iter=100).fit(values[:1_000])
    full = model.predict_proba(values)
    prefix = model.predict_proba(values[:1_000])
    np.testing.assert_allclose(full[:1_000], prefix, atol=1e-10)


def test_model_rejects_non_finite_data():
    model = SwitchingARHMM()
    values = np.zeros(200)
    values[20] = np.nan
    try:
        model.fit(values)
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-finite input")
