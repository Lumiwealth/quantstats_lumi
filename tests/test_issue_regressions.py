import builtins

import numpy as np
import pandas as pd

import quantstats_lumi.stats as stats
import quantstats_lumi.utils as utils


def test_omega_accepts_series_without_values_attribute_error():
    returns = pd.Series([0.02, -0.01, 0.03, -0.005])

    result = stats.omega(returns)

    assert np.isfinite(result)


def test_conditional_value_at_risk_dataframe_calculates_each_column():
    rng = np.random.default_rng(42)
    data = pd.Series(rng.normal(0.001, 0.02, 1000))
    returns = pd.DataFrame(
        {
            "strategy": data,
            "benchmark": data * 2,
        }
    )

    cvar = stats.conditional_value_at_risk(returns, confidence=0.95, prepare_returns=False)
    var = stats.value_at_risk(returns, confidence=0.95, prepare_returns=False)

    assert isinstance(cvar, pd.Series)
    assert list(cvar.index) == ["strategy", "benchmark"]
    assert not np.allclose(cvar.to_numpy(), var)
    assert cvar["strategy"] < var[0]
    assert cvar["benchmark"] < var[1]


def test_in_notebook_uses_run_line_magic_for_ipython_9(monkeypatch):
    class ZMQInteractiveShell:
        def __init__(self):
            self.calls = []

        def run_line_magic(self, name, argument):
            self.calls.append((name, argument))

    shell = ZMQInteractiveShell()
    monkeypatch.setattr(builtins, "get_ipython", lambda: shell, raising=False)

    assert utils._in_notebook(matplotlib_inline=True) is True
    assert shell.calls == [("matplotlib", "inline")]


def test_rolling_greeks_uses_only_returns_in_the_window():
    """Issue #93 / PR #94: rolling alpha must not depend on returns outside its window."""
    index = pd.date_range("2024-01-01", periods=6)
    benchmark = pd.Series([0.02, -0.01, 0.01, 0.03, -0.02, 0.04], index=index)
    returns = 0.8 * benchmark + 0.001
    returns.iloc[0] -= 0.01
    returns.iloc[-1] += 0.03

    result = stats.rolling_greeks(returns, benchmark, periods=4)

    assert result.alpha.iloc[:3].isna().all()
    np.testing.assert_allclose(result.iloc[4][["beta", "alpha"]], [0.8, 0.001])

    # Changing future returns must never alter an earlier window's rolling alpha
    returns_later_changed = returns.copy()
    returns_later_changed.iloc[5] += 0.50
    result_later = stats.rolling_greeks(returns_later_changed, benchmark, periods=4)
    np.testing.assert_allclose(result_later.alpha.iloc[4], result.alpha.iloc[4])


def test_recovery_factor_uses_compounded_return_by_default_and_honors_compounded_flag():
    """Finance Errata FE-S-0005: Recovery Factor divides compounded return by compounded max drawdown."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-03", "2025-12-31")
    bench = pd.Series(rng.normal(0.0004, 0.01, len(idx)), idx, name="SPY")
    strat = pd.Series(0.8 * bench.values + rng.normal(0.0002, 0.006, len(idx)), idx, name="Strategy")
    strat.loc["2025-09-30"] = 0.05

    compounded_rf = stats.recovery_factor(strat, prepare_returns=False)
    simple_rf = stats.recovery_factor(strat, prepare_returns=False, compounded=False)
    expected_comp = abs(stats.comp(strat)) / abs(stats.max_drawdown(strat))
    expected_simple = abs(strat.sum()) / abs(stats.max_drawdown(strat))

    assert np.isclose(compounded_rf, expected_comp, rtol=1e-9)
    assert np.isclose(simple_rf, expected_simple, rtol=1e-9)
    assert round(compounded_rf, 2) == 0.37
    assert round(simple_rf, 2) == 0.29

    # DataFrame input must return per-column Series
    df = pd.DataFrame({"Strategy": strat, "Benchmark": bench})
    df_rf = stats.recovery_factor(df, prepare_returns=False)
    assert isinstance(df_rf, pd.Series)
    assert np.isclose(df_rf["Strategy"], compounded_rf, rtol=1e-9)


def test_treynor_ratio_annualizes_return_with_periods():
    """Finance Errata FE-S-0001: Treynor Ratio compares annualized return against annual rf."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-03", "2025-12-31")
    bench = pd.Series(rng.normal(0.0004, 0.01, len(idx)), idx, name="SPY")
    strat = pd.Series(0.8 * bench.values + rng.normal(0.0002, 0.006, len(idx)), idx, name="Strategy")
    strat.loc["2025-09-30"] = 0.05
    rf = 0.045

    tr = stats.treynor_ratio(strat, bench, periods=252, rf=rf)
    tot = stats.comp(strat)
    ann_ret = (1.0 + tot) ** (252.0 / len(strat)) - 1.0
    beta = stats.greeks(strat, bench, periods=252)["beta"]
    assert np.isclose(tr, (ann_ret - rf) / beta, rtol=1e-9)
    assert f"{tr * 100:.2f}%" == "-11.31%"

    # Constant-rate series over 1 year vs 3 years must produce the same annualized Treynor Ratio
    short_idx = pd.bdate_range("2024-01-01", periods=252)
    long_idx = pd.bdate_range("2022-01-01", periods=756)
    base_b = np.tile([0.002, -0.001, 0.003, -0.002], 252 // 4)
    b1 = pd.Series(base_b, index=short_idx)
    s1 = pd.Series(0.5 * base_b + 0.0005, index=short_idx)
    b3 = pd.Series(np.tile(base_b, 3), index=long_idx)
    s3 = pd.Series(0.5 * np.tile(base_b, 3) + 0.0005, index=long_idx)
    tr1 = stats.treynor_ratio(s1, b1, periods=252, rf=0.02)
    tr3 = stats.treynor_ratio(s3, b3, periods=252, rf=0.02)
    assert np.isclose(tr1, tr3, rtol=1e-6)


def test_rolling_period_return_windows_exclude_boundary_start_date():
    """Finance Errata FE-S-0003: 3M, 6M, and 1Y windows must exclude the prior-period closing day."""
    import quantstats_lumi.reports as reports

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-03", "2025-12-31")
    bench = pd.Series(rng.normal(0.0004, 0.01, len(idx)), idx, name="SPY")
    strat = pd.Series(0.8 * bench.values + rng.normal(0.0002, 0.006, len(idx)), idx, name="Strategy")
    # Mark Morrissey's exact trace series (boundary spike on 3M start 2025-09-30)
    strat.loc["2025-09-30"] = 0.05

    table = reports.metrics(
        strat,
        bench,
        rf=0.045,
        display=False,
        mode="full",
        compounded=True,
        periods_per_year=252,
        prepare_returns=False,
        match_dates=False,
        internal="True",
    )
    col = [c for c in table.columns if c != "Benchmark" and "SPY" not in str(c)][0]
    assert table.loc["3M", col] == "8.57%"
    assert table.loc["Recovery Factor", col] == "0.37"
    assert table.loc["Treynor Ratio", col] == "-11.31%"

    # Also verify 6M and 1Y exclude their boundary start dates while MTD/YTD remain inclusive
    strat_boundaries = strat.copy()
    strat_boundaries.loc["2025-06-30"] = 0.08
    strat_boundaries.loc["2024-12-31"] = 0.10
    table2 = reports.metrics(
        strat_boundaries,
        bench,
        rf=0.045,
        display=False,
        mode="full",
        compounded=True,
        periods_per_year=252,
        prepare_returns=False,
        match_dates=False,
        internal="True",
    )
    end = strat_boundaries.index[-1]
    expected_6m = stats.comp(strat_boundaries[strat_boundaries.index > (end - pd.DateOffset(months=6))]) * 100
    expected_1y = stats.comp(strat_boundaries[strat_boundaries.index > (end - pd.DateOffset(years=1))]) * 100
    assert table2.loc["6M", col] == f"{round(expected_6m, 2)}%"
    assert table2.loc["1Y", col] == f"{round(expected_1y, 2)}%"


def test_yearly_returns_plot_emits_no_fixed_locator_warning():
    """Issue #92: yearly_returns bar plot must not emit Matplotlib set_ticklabels FixedLocator warnings."""
    import warnings
    import quantstats_lumi.plots as plots

    r = pd.Series([0.1, -0.05], index=pd.date_range("2025", periods=2, freq="YE"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plots.yearly_returns(r, show=False)
    tick_warnings = [w for w in caught if "set_ticklabels" in str(w.message)]
    assert tick_warnings == []
