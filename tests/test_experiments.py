from regime_switching_cointegration.experiments import run_cointegration_monte_carlo


def test_monte_carlo_output_contains_both_data_generating_processes():
    results = run_cointegration_monte_carlo(replications=3, n=400, seed=101)
    assert len(results) == 6
    assert set(results["dgp"]) == {
        "cointegrated",
        "independent_random_walks",
    }
    assert results["pvalue"].between(0.0, 1.0).all()
