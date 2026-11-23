#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# QuantStats: Portfolio analytics for quants
# https://github.com/ranaroussi/quantstats
#
# Copyright 2019-2023 Ran Aroussi
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re as _regex
from base64 import b64encode as _b64encode
from datetime import datetime as _dt
from html import escape as _html_escape
from io import StringIO
from math import ceil as _ceil
from math import sqrt as _sqrt

import numpy as _np
import pandas as _pd
from dateutil.relativedelta import relativedelta
from tabulate import tabulate as _tabulate

from . import __version__
from . import plots as _plots
from . import stats as _stats
from . import utils as _utils

try:
    from IPython.display import HTML as iHTML
    from IPython.display import display as iDisplay
except ImportError:
    from IPython.core.display import HTML as iHTML
    from IPython.core.display import display as iDisplay


def _get_trading_periods(periods_per_year=365):
    """returns trading periods per year and half year"""
    half_year = _ceil(periods_per_year / 2)
    return periods_per_year, half_year


def _match_dates(returns, benchmark):
    """match dates of returns and benchmark"""
    fix_instance = lambda x: x[x.columns[0]] if isinstance(x, _pd.DataFrame) else x
    loc = max(fix_instance(returns).ne(0).idxmax(), fix_instance(benchmark).ne(0).idxmax())
    returns = returns.loc[loc:]
    benchmark = benchmark.loc[loc:]

    return returns, benchmark


def _format_duration_seconds(seconds) -> str:
    try:
        seconds_int = max(0, int(round(float(seconds))))
    except Exception:
        return "unknown"

    hours, remainder = divmod(seconds_int, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:d}:{seconds:02d}"


_NUMERIC_DISPLAY_RE = _regex.compile(
    r"^\s*(?P<sign>[-+])?(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?P<suffix>%?)\s*$"
)

_INTEGER_DISPLAY_METRICS = {
    "Longest DD Days",
    "Avg. Drawdown Days",
    "Time to Recovery (Days)",
    "Time Underwater (Days)",
}


def _format_metric_cell_for_display(metric_name, value):
    """Add thousands separators without changing metric semantics."""
    metric_name = str(metric_name).strip()
    if not metric_name:
        return value
    if value is None:
        return "-"
    try:
        if _pd.isna(value):
            return "-"
    except Exception:
        pass

    if isinstance(value, (_np.integer, int, _np.floating, float)):
        numeric = float(value)
        if _np.isnan(numeric) or _np.isinf(numeric):
            return "-"
        if metric_name in _INTEGER_DISPLAY_METRICS:
            return f"{numeric:,.0f}"
        return f"{numeric:,.2f}"

    text = str(value).strip()
    if text in {"", "-"}:
        return text

    match = _NUMERIC_DISPLAY_RE.match(text)
    if not match:
        return text

    raw_number = match.group("number")
    suffix = match.group("suffix")
    sign = match.group("sign") or ""
    try:
        numeric = float(f"{sign}{raw_number.replace(',', '')}")
    except ValueError:
        return text

    if metric_name in _INTEGER_DISPLAY_METRICS and not suffix:
        decimals = 0
    elif "e" in raw_number.lower():
        decimals = 2
    elif "." in raw_number:
        decimals = len(raw_number.rsplit(".", 1)[1])
    else:
        decimals = 0

    return f"{numeric:,.{decimals}f}{suffix}"


def _format_metrics_for_display(metrics_df):
    """Return a copy of a metrics table with readable numeric display strings."""
    if not isinstance(metrics_df, _pd.DataFrame):
        return metrics_df

    display_df = metrics_df.copy()
    for metric_name in display_df.index:
        for column_name in display_df.columns:
            display_df.at[metric_name, column_name] = _format_metric_cell_for_display(
                metric_name, display_df.at[metric_name, column_name]
            )
    return display_df


def html(
    returns,
    benchmark: _pd.Series = None,
    rf: float = 0.0,
    grayscale: bool = False,
    title: str = "Strategy Tearsheet",
    output: str = None,
    compounded: bool = True,
    periods_per_year: int = 365,
    download_filename: str = "tearsheet.html",
    figfmt: str = "svg",
    template_path: str = None,
    match_dates: bool = True,
    parameters: dict = None,
    log_scale: bool = False,
    show_match_volatility: bool = True,
    show_log_returns=None,
    lumibot_version=None,
    backtesting_data_source=None,
    backtesting_data_sources=None,
    backtest_time_seconds=None,
    **kwargs,
):
    """
    Generates a full HTML tearsheet with performance metrics and plots

    Parameters
    ----------
    returns : pd.Series, pd.DataFrame
        Strategy returns
    benchmark : pd.Series, optional
        Benchmark returns
    rf : float, optional
        Risk-free rate, default is 0
    grayscale : bool, optional
        Plot in grayscale, default is False
    title : str, optional
        Title of the HTML report, default is "Strategy Tearsheet"
    output : str, optional
        Output file path
    compounded : bool, optional
        Whether to use compounded returns, default is True
    periods_per_year : int, optional
        Trading periods per year, default is 365
    download_filename : str, optional
        Download filename, default is "tearsheet.html"
    figfmt : str, optional
        Figure format, default is "svg"
    template_path : str, optional
        Custom template path
    match_dates : bool, optional
        Match dates of returns and benchmark, default is True
    parameters : dict, optional
        Strategy parameters
    lumibot_version : str, optional
        Optional metadata shown in the report header.
    backtesting_data_source : str, optional
        Optional metadata shown in the report header.
    backtesting_data_sources : str, optional
        Optional metadata shown in the report header.
    backtest_time_seconds : float, optional
        Optional metadata shown in the report header (elapsed seconds).

    Returns
    -------
    None
    """

    if output is None and not _utils._in_notebook():
        raise ValueError("`output` must be specified")

    if match_dates:
        returns = returns.dropna()

    win_year, win_half_year = _get_trading_periods(periods_per_year)

    tpl = ""
    with open(template_path or __file__[:-4] + ".html") as f:
        tpl = f.read()
        f.close()

    # prepare timeseries
    if match_dates:
        returns = returns.dropna()
    returns = _utils._prepare_returns(returns)

    strategy_title = kwargs.get("strategy_title", "Strategy")
    if (
        isinstance(returns, _pd.DataFrame)
        and len(returns.columns) > 1
        and isinstance(strategy_title, str)
    ):
        strategy_title = list(returns.columns)

    if benchmark is not None:
        benchmark_title = kwargs.get("benchmark_title", "Benchmark")
        if kwargs.get("benchmark_title") is None:
            if isinstance(benchmark, str):
                benchmark_title = benchmark
            elif isinstance(benchmark, _pd.Series):
                benchmark_title = benchmark.name or "Benchmark"
            elif isinstance(benchmark, _pd.DataFrame):
                benchmark_title = benchmark[benchmark.columns[0]].name or "Benchmark"

        meta_parts = []

        if lumibot_version is None:
            lumibot_version = kwargs.get("lumibot_version")
        if lumibot_version:
            meta_parts.append(f"LumiBot {lumibot_version}")

        if backtesting_data_sources is None and backtesting_data_source is None:
            backtesting_data_sources = kwargs.get("backtesting_data_sources")
            backtesting_data_source = kwargs.get("backtesting_data_source")
        backtesting_data_sources = backtesting_data_sources or backtesting_data_source
        if backtesting_data_sources:
            meta_parts.append(f"DataSource {backtesting_data_sources}")

        if backtest_time_seconds is None:
            backtest_time_seconds = kwargs.get("backtest_time_seconds")
        if backtest_time_seconds is not None:
            try:
                meta_parts.append(
                    f"Backtest time {_format_duration_seconds(backtest_time_seconds)}"
                )
            except Exception:
                pass

        meta_text = ""
        if meta_parts:
            meta_text = " | " + " | ".join(meta_parts)

        tpl = tpl.replace(
            "{{benchmark_title}}", f"Benchmark is {benchmark_title.upper()}{meta_text} | "
        )
        benchmark = _utils._prepare_benchmark(benchmark, returns.index, rf)
        if match_dates is True:
            returns, benchmark = _match_dates(returns, benchmark)
    else:
        benchmark_title = None

    # Assign names/columns after all preparations and matching
    if benchmark is not None:
        benchmark.name = benchmark_title
    if isinstance(returns, _pd.Series):
        returns.name = strategy_title
    elif isinstance(returns, _pd.DataFrame):
        returns.columns = strategy_title

    # Check for no trades condition
    no_trades_occurred = False
    if returns.empty:
        no_trades_occurred = True
    else:
        sum_abs_returns = 0.0
        if isinstance(returns, _pd.Series):
            # Assuming returns is numeric after _prepare_returns
            sum_abs_returns = returns.abs().sum()
        elif isinstance(returns, _pd.DataFrame):
            # Assuming returns DataFrame columns are numeric after _prepare_returns
            sum_abs_returns = returns.select_dtypes(include=[_np.number]).abs().sum().sum()
        
        if abs(sum_abs_returns) < 1e-9: # Using a small epsilon for float comparison
            no_trades_occurred = True

    no_trades_html_message = ""
    if no_trades_occurred:
        no_trades_html_message = "<div style='text-align: center; padding: 10px; background-color: #fff3cd; color: #856404; border: 1px solid #ffeeba; border-radius: .25rem; margin-bottom: 1rem;'><strong>Note:</strong> No trades or significant activity occurred during this period. Metrics shown below may reflect this.</div>"

    date_range = returns.index.strftime("%e %b, %Y")
    tpl = tpl.replace("{{date_range}}", date_range[0] + " - " + date_range[-1])
    tpl = tpl.replace("{{title}}", title)
    tpl = tpl.replace("{{v}}", __version__)

    if benchmark is not None:
        benchmark.name = benchmark_title
    if isinstance(returns, _pd.Series):
        returns.name = strategy_title
    elif isinstance(returns, _pd.DataFrame):
        returns.columns = strategy_title

    mtrx = metrics(
        returns=returns,
        benchmark=benchmark,
        rf=rf,
        display=False,
        mode="full",
        sep=True,
        internal="True",
        compounded=compounded,
        periods_per_year=periods_per_year,
        prepare_returns=False,
        match_dates=match_dates,
        benchmark_title=benchmark_title,
        strategy_title=strategy_title,
        custom_metrics=kwargs.get("custom_metrics"),
        risk_capital=kwargs.get("risk_capital"),
    )[2:]

    mtrx.index.name = "Metric"
    display_mtrx = _format_metrics_for_display(mtrx)
    # tpl = tpl.replace("{{metrics}}", _html_table(mtrx)) # Original line
    
    # Modified replacement for metrics table
    metrics_table_html = _html_table(display_mtrx)
    # The "no trades" message is no longer prepended here.
    tpl = tpl.replace("{{metrics}}", metrics_table_html, 1)

    # Add all of the summary metrics
    # Ensure these are cast to str and the no_trades_html_message is NOT with CAGR here.

    # CAGR #
    cagr_value = display_mtrx.loc["CAGR% (Annual Return)", strategy_title]
    cagr_str = str(cagr_value)
    tpl = tpl.replace("{{cagr}}", cagr_str)

    # Total Return #
    total_return_value = display_mtrx.loc["Total Return", strategy_title]
    total_return_str = str(total_return_value)
    tpl = tpl.replace("{{total_return}}", total_return_str)

    # Max Drawdown #
    max_drawdown_value = display_mtrx.loc["Max Drawdown", strategy_title]
    max_drawdown_str = str(max_drawdown_value)
    tpl = tpl.replace("{{max_drawdown}}", max_drawdown_str)

    # RoMaD #
    romad_value = display_mtrx.loc["RoMaD", strategy_title]
    romad_str = str(romad_value)
    tpl = tpl.replace("{{romad}}", romad_str)

    # Longest Drawdown Duration #
    longest_dd_days_value = display_mtrx.loc["Longest DD Days", strategy_title]
    tpl = tpl.replace("{{longest_dd_days}}", str(longest_dd_days_value))

    # Sharpe #
    sharpe_value = display_mtrx.loc["Sharpe", strategy_title]
    sharpe_str = str(sharpe_value)
    tpl = tpl.replace("{{sharpe}}", sharpe_str)

    # Sortino #
    sortino_value = display_mtrx.loc["Sortino", strategy_title]
    sortino_str = str(sortino_value)
    tpl = tpl.replace("{{sortino}}", sortino_str)


    if isinstance(returns, _pd.DataFrame):
        num_cols = len(returns.columns)
        for i in reversed(range(num_cols + 1, num_cols + 3)):
            str_td = "<td></td>" * i
            tpl = tpl.replace(
                f"<tr>{str_td}</tr>", '<tr><td colspan="{}"><hr></td></tr>'.format(i)
            )

    tpl = tpl.replace(
        "<tr><td></td><td></td><td></td></tr>", '<tr><td colspan="3"><hr></td></tr>'
    )
    tpl = tpl.replace(
        "<tr><td></td><td></td></tr>", '<tr><td colspan="2"><hr></td></tr>'
    )

    if parameters is not None:
        tpl = tpl.replace("{{parameters_section}}", parameters_section(parameters))

    if benchmark is not None:
        yoy = _stats.compare(
            returns, benchmark, "YE", compounded=compounded, prepare_returns=False
        )
        if isinstance(returns, _pd.Series):
            yoy.columns = [benchmark_title, strategy_title, "Multiplier", "Won"]
        elif isinstance(returns, _pd.DataFrame):
            yoy.columns = list(
                _pd.core.common.flatten([benchmark_title, strategy_title])
            )
        yoy.index.name = "Year"
        tpl = tpl.replace("{{eoy_title}}", "<h3>EOY Returns vs Benchmark</h3>")
        tpl = tpl.replace("{{eoy_table}}", _html_table(yoy))
    else:
        # pct multiplier
        yoy = _pd.DataFrame(_utils.group_returns(returns, returns.index.year) * 100)
        if isinstance(returns, _pd.Series):
            yoy.columns = ["Return"]
            yoy["Cumulative"] = _utils.group_returns(returns, returns.index.year, True)
            yoy["Return"] = yoy["Return"].round(2).astype(str) + "%"
            yoy["Cumulative"] = (yoy["Cumulative"] * 100).round(2).astype(str) + "%"
        elif isinstance(returns, _pd.DataFrame):
            # Don't show cumulative for multiple strategy portfolios
            # just show compounded like when we have a benchmark
            yoy.columns = list(_pd.core.common.flatten(strategy_title))

        yoy.index.name = "Year"
        tpl = tpl.replace("{{eoy_title}}", "<h3>EOY Returns</h3>")
        tpl = tpl.replace("{{eoy_table}}", _html_table(yoy))

    if isinstance(returns, _pd.Series):
        dd = _stats.to_drawdown_series(returns)
        dd_info = _stats.drawdown_details(dd).sort_values(
            by="max drawdown", ascending=True
        )[:10]
        dd_info = dd_info[["start", "end", "max drawdown", "days"]]
        dd_info.columns = ["Started", "Recovered", "Drawdown", "Days"]
        tpl = tpl.replace("{{dd_info}}", _html_table(dd_info, False))
    elif isinstance(returns, _pd.DataFrame):
        dd_info_list = []
        for col in returns.columns:
            dd = _stats.to_drawdown_series(returns[col])
            dd_info = _stats.drawdown_details(dd).sort_values(
                by="max drawdown", ascending=True
            )[:10]
            dd_info = dd_info[["start", "end", "max drawdown", "days"]]
            dd_info.columns = ["Started", "Recovered", "Drawdown", "Days"]
            dd_info_list.append(_html_table(dd_info, False))

        dd_html_table = ""
        for html_str, col in zip(dd_info_list, returns.columns):
            dd_html_table = (
                dd_html_table + f"<h3>{col}</h3><br>" + StringIO(html_str).read()
            )
        tpl = tpl.replace("{{dd_info}}", dd_html_table)

    active = kwargs.get("active_returns", False)

    # Backwards-compatible switch:
    # - Historically the second chart was "Volatility Matched" (match_volatility=True).
    # - We now prefer a log-scale cumulative chart instead (more interpretable).
    # - If the caller does not specify show_log_returns, inherit the old flag so existing
    #   calls still get a second chart by default.
    if show_log_returns is None:
        show_log_returns = show_match_volatility

    figfile = _utils._file_stream()
    _plots.returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(8, 5),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        cumulative=compounded,
        prepare_returns=False,
    )
    first_plot_html = _embed_figure(figfile, figfmt) # Get the HTML for the first plot

    # Prepend the no_trades_html_message if no trades occurred, then add the plot.
    tpl = tpl.replace(
        "{{returns}}",
        (no_trades_html_message + first_plot_html) if no_trades_occurred else first_plot_html,
        1,
    )

    # Replace the legacy "Volatility Matched" chart with a log-scale cumulative chart.
    if show_log_returns:
        figfile = _utils._file_stream()
        _plots.log_returns(
            returns,
            benchmark,
            grayscale=grayscale,
            figsize=(8, 5),
            subtitle=False,
            savefig={"fname": figfile, "format": figfmt},
            show=False,
            ylabel=False,
            cumulative=compounded,
            prepare_returns=False,
        )
        tpl = tpl.replace("{{log_returns}}", _embed_figure(figfile, figfmt))
    else:
        tpl = tpl.replace("{{log_returns}}", "")

    # Ensure the removed legacy placeholder does not leak into HTML if present in a custom template.
    tpl = tpl.replace("{{vol_returns}}", "")

    figfile = _utils._file_stream()
    _plots.yearly_returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(8, 4),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        compounded=compounded,
        prepare_returns=False,
    )
    tpl = tpl.replace("{{eoy_returns}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    _plots.histogram(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(7, 4),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        compounded=compounded,
        prepare_returns=False,
    )
    tpl = tpl.replace("{{monthly_dist}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    _plots.daily_returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(8, 3),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        prepare_returns=False,
        active=active,
    )
    tpl = tpl.replace("{{daily_returns}}", _embed_figure(figfile, figfmt))

    if benchmark is not None:
        figfile = _utils._file_stream()
        _plots.rolling_beta(
            returns,
            benchmark,
            grayscale=grayscale,
            figsize=(8, 3),
            subtitle=False,
            window1=win_half_year,
            window2=win_year,
            savefig={"fname": figfile, "format": figfmt},
            show=False,
            ylabel=False,
            prepare_returns=False,
        )
        tpl = tpl.replace("{{rolling_beta}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    _plots.rolling_volatility(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(8, 3),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        period=win_half_year,
        periods_per_year=win_year,
    )
    tpl = tpl.replace("{{rolling_vol}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    _plots.rolling_sharpe(
        returns,
        grayscale=grayscale,
        figsize=(8, 3),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        period=win_half_year,
        periods_per_year=win_year,
    )
    tpl = tpl.replace("{{rolling_sharpe}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    _plots.rolling_sortino(
        returns,
        grayscale=grayscale,
        figsize=(8, 3),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
        period=win_half_year,
        periods_per_year=win_year,
    )
    tpl = tpl.replace("{{rolling_sortino}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    if isinstance(returns, _pd.Series):
        _plots.drawdowns_periods(
            returns,
            grayscale=grayscale,
            figsize=(8, 4),
            subtitle=False,
            title=returns.name,
            savefig={"fname": figfile, "format": figfmt},
            show=False,
            ylabel=False,
            compounded=compounded,
            prepare_returns=False,
            log_scale=log_scale,
        )
        tpl = tpl.replace("{{dd_periods}}", _embed_figure(figfile, figfmt))
    elif isinstance(returns, _pd.DataFrame):
        embed = []
        for col in returns.columns:
            _plots.drawdowns_periods(
                returns[col],
                grayscale=grayscale,
                figsize=(8, 4),
                subtitle=False,
                title=col,
                savefig={"fname": figfile, "format": figfmt},
                show=False,
                ylabel=False,
                compounded=compounded,
                prepare_returns=False,
            )
            embed.append(figfile)
        tpl = tpl.replace("{{dd_periods}}", _embed_figure(embed, figfmt))

    figfile = _utils._file_stream()
    _plots.drawdown(
        returns,
        grayscale=grayscale,
        figsize=(8, 3),
        subtitle=False,
        savefig={"fname": figfile, "format": figfmt},
        show=False,
        ylabel=False,
    )
    tpl = tpl.replace("{{dd_plot}}", _embed_figure(figfile, figfmt))

    figfile = _utils._file_stream()
    if isinstance(returns, _pd.Series):
        _plots.monthly_heatmap(
            returns,
            benchmark,
            grayscale=grayscale,
            figsize=(8, 4),
            cbar=False,
            returns_label=returns.name,
            savefig={"fname": figfile, "format": figfmt},
            show=False,
            ylabel=False,
            compounded=compounded,
            active=active,
        )
        tpl = tpl.replace("{{monthly_heatmap}}", _embed_figure(figfile, figfmt))
    elif isinstance(returns, _pd.DataFrame):
        embed = []
        for col in returns.columns:
            _plots.monthly_heatmap(
                returns[col],
                benchmark,
                grayscale=grayscale,
                figsize=(8, 4),
                cbar=False,
                returns_label=col,
                savefig={"fname": figfile, "format": figfmt},
                show=False,
                ylabel=False,
                compounded=compounded,
                active=active,
            )
            embed.append(figfile)
        tpl = tpl.replace("{{monthly_heatmap}}", _embed_figure(embed, figfmt))

    figfile = _utils._file_stream()

    if isinstance(returns, _pd.Series):
        _plots.distribution(
            returns,
            grayscale=grayscale,
            figsize=(8, 4),
            subtitle=False,
            title=returns.name,
            savefig={"fname": figfile, "format": figfmt},
            show=False,
            ylabel=False,
            compounded=compounded,
            prepare_returns=False,
        )
        tpl = tpl.replace("{{returns_dist}}", _embed_figure(figfile, figfmt))
    elif isinstance(returns, _pd.DataFrame):
        embed = []
        for col in returns.columns:
            _plots.distribution(
                returns[col],
                grayscale=grayscale,
                figsize=(8, 4),
                subtitle=False,
                title=col,
                savefig={"fname": figfile, "format": figfmt},
                show=False,
                ylabel=False,
                compounded=compounded,
                prepare_returns=False,
            )
            embed.append(figfile)
        tpl = tpl.replace("{{returns_dist}}", _embed_figure(embed, figfmt))

    tpl = _regex.sub(r"\{\{(.*?)\}\}", "", tpl)
    tpl = tpl.replace("white-space:pre;", "")

    if output is None:
        # _open_html(tpl)
        _download_html(tpl, download_filename)
        return

    with open(output, "w", encoding="utf-8") as f:
        f.write(tpl)

    print(f"HTML report saved to: {output}")

    # Return the metrics
    return display_mtrx


def full(
    returns,
    benchmark=None,
    rf=0.0,
    grayscale=False,
    figsize=(8, 5),
    display=True,
    compounded=True,
    periods_per_year=365,
    match_dates=True,
    **kwargs,
):
    """calculates and plots full performance metrics"""

    # prepare timeseries
    if match_dates:
        returns = returns.dropna()
    returns = _utils._prepare_returns(returns)
    if benchmark is not None:
        benchmark = _utils._prepare_benchmark(benchmark, returns.index, rf)
        if match_dates is True:
            returns, benchmark = _match_dates(returns, benchmark)

    benchmark_title = None
    if benchmark is not None:
        benchmark_title = kwargs.get("benchmark_title", "Benchmark")
    strategy_title = kwargs.get("strategy_title", "Strategy")
    active = kwargs.get("active_returns", False)

    if (
        isinstance(returns, _pd.DataFrame)
        and len(returns.columns) > 1
        and isinstance(strategy_title, str)
    ):
        strategy_title = list(returns.columns)

    if benchmark is not None:
        benchmark.name = benchmark_title
    if isinstance(returns, _pd.Series):
        returns.name = strategy_title
    elif isinstance(returns, _pd.DataFrame):
        returns.columns = strategy_title

    dd = _stats.to_drawdown_series(returns)

    if isinstance(dd, _pd.Series):
        col = _stats.drawdown_details(dd).columns[4]
        dd_info = _stats.drawdown_details(dd).sort_values(by=col, ascending=True)[:5]
        if not dd_info.empty:
            dd_info.index = range(1, min(6, len(dd_info) + 1))
            dd_info.columns = map(lambda x: str(x).title(), dd_info.columns)
    elif isinstance(dd, _pd.DataFrame):
        col = _stats.drawdown_details(dd).columns.get_level_values(1)[4]
        dd_info_dict = {}
        for ptf in dd.columns:
            dd_info = _stats.drawdown_details(dd[ptf]).sort_values(
                by=col, ascending=True
            )[:5]
            if not dd_info.empty:
                dd_info.index = range(1, min(6, len(dd_info) + 1))
                dd_info.columns = map(lambda x: str(x).title(), dd_info.columns)
            dd_info_dict[ptf] = dd_info

    if _utils._in_notebook():
        iDisplay(iHTML("<h4>Performance Metrics</h4>"))
        iDisplay(
            metrics(
                returns=returns,
                benchmark=benchmark,
                rf=rf,
                display=display,
                mode="full",
                compounded=compounded,
                periods_per_year=periods_per_year,
                prepare_returns=False,
                benchmark_title=benchmark_title,
                strategy_title=strategy_title,
            )
        )

        if isinstance(dd, _pd.Series):
            iDisplay(iHTML('<h4 style="margin-bottom:20px">Worst 5 Drawdowns</h4>'))
            if dd_info.empty:
                iDisplay(iHTML("<p>(no drawdowns)</p>"))
            else:
                iDisplay(dd_info)
        elif isinstance(dd, _pd.DataFrame):
            for ptf, dd_info in dd_info_dict.items():
                iDisplay(
                    iHTML(
                        '<h4 style="margin-bottom:20px">%s - Worst 5 Drawdowns</h4>'
                        % ptf
                    )
                )
                if dd_info.empty:
                    iDisplay(iHTML("<p>(no drawdowns)</p>"))
                else:
                    iDisplay(dd_info)

        iDisplay(iHTML("<h4>Strategy Visualization</h4>"))
    else:
        print("[Performance Metrics]\n")
        metrics(
            returns=returns,
            benchmark=benchmark,
            rf=rf,
            display=display,
            mode="full",
            compounded=compounded,
            periods_per_year=periods_per_year,
            prepare_returns=False,
            benchmark_title=benchmark_title,
            strategy_title=strategy_title,
        )
        print("\n\n")
        print("[Worst 5 Drawdowns]\n")
        if isinstance(dd, _pd.Series):
            if dd_info.empty:
                print("(no drawdowns)")
            else:
                print(
                    _tabulate(
                        dd_info, headers="keys", tablefmt="simple", floatfmt=".2f"
                    )
                )
        elif isinstance(dd, _pd.DataFrame):
            for ptf, dd_info in dd_info_dict.items():
                if dd_info.empty:
                    print("(no drawdowns)")
                else:
                    print(f"{ptf}\n")
                    print(
                        _tabulate(
                            dd_info, headers="keys", tablefmt="simple", floatfmt=".2f"
                        )
                    )

        print("\n\n")
        print("[Strategy Visualization]\nvia Matplotlib")

    plots(
        returns=returns,
        benchmark=benchmark,
        grayscale=grayscale,
        figsize=figsize,
        mode="full",
        periods_per_year=periods_per_year,
        prepare_returns=False,
        benchmark_title=benchmark_title,
        strategy_title=strategy_title,
        active=active,
    )

def basic(
    returns,
    benchmark=None,
    rf=0.0,
    grayscale=False,
    figsize=(8, 5),
    display=True,
    compounded=True,
    periods_per_year=365,
    match_dates=True,
    **kwargs,
):
    """calculates and plots basic performance metrics"""

    # prepare timeseries
    if match_dates:
        returns = returns.dropna()
    returns = _utils._prepare_returns(returns)
    if benchmark is not None:
        benchmark = _utils._prepare_benchmark(benchmark, returns.index, rf)
        if match_dates is True:
            returns, benchmark = _match_dates(returns, benchmark)

    benchmark_title = None
    if benchmark is not None:
        benchmark_title = kwargs.get("benchmark_title", "Benchmark")
    strategy_title = kwargs.get("strategy_title", "Strategy")
    active = kwargs.get("active_returns", False)

    if (
        isinstance(returns, _pd.DataFrame)
        and len(returns.columns) > 1
        and isinstance(strategy_title, str)
    ):
        strategy_title = list(returns.columns)

    if _utils._in_notebook():
        iDisplay(iHTML("<h4>Performance Metrics</h4>"))
        metrics(
            returns=returns,
            benchmark=benchmark,
            rf=rf,
            display=display,
            mode="basic",
            compounded=compounded,
            periods_per_year=periods_per_year,
            prepare_returns=False,
            benchmark_title=benchmark_title,
            strategy_title=strategy_title,
        )
        iDisplay(iHTML("<h4>Strategy Visualization</h4>"))
    else:
        print("[Performance Metrics]\n")
        metrics(
            returns=returns,
            benchmark=benchmark,
            rf=rf,
            display=display,
            mode="basic",
            compounded=compounded,
            periods_per_year=periods_per_year,
            prepare_returns=False,
            benchmark_title=benchmark_title,
            strategy_title=strategy_title,
        )

        print("\n\n")
        print("[Strategy Visualization]\nvia Matplotlib")

    plots(
        returns=returns,
        benchmark=benchmark,
        grayscale=grayscale,
        figsize=figsize,
        mode="basic",
        periods_per_year=periods_per_year,
        prepare_returns=False,
        benchmark_title=benchmark_title,
        strategy_title=strategy_title,
        active=active,
    )

def parameters_section(parameters):
    """returns a formatted section for strategy parameters"""
    if parameters is None:
        return ""

    tpl = """
    <div class="section full-width-section" id="params">
        <div class="section-header">
            <h3>Parameters Used</h3>
        </div>
        <div class="section-body">
            <div class="table-wrapper">
                <table>
    """

    tpl += "<thead><tr><th>Parameter</th><th>Value</th></tr></thead>"

    for key, value in parameters.items():
        if not isinstance(value, (int, float, str)):
            value = str(value)

        tpl += (
            "<tr>"
            f"<td>{_html_escape(str(key))}</td>"
            f"<td>{_html_escape(str(value))}</td>"
            "</tr>"
        )
    tpl += """
                </table>
            </div>
        </div>
    </div>
    """

    return tpl


def _sanitize_metric_scalar(value):
    """Normalize custom metric values for table/json outputs."""
    if value is None:
        return "-"
    if isinstance(value, (bool,)):
        return bool(value)
    if isinstance(value, (_np.integer, int)):
        return int(value)
    if isinstance(value, (_np.floating, float)):
        numeric = float(value)
        if _np.isnan(numeric) or _np.isinf(numeric):
            return "-"
        return numeric
    return str(value)


def _coerce_metric_cell(value):
    """Normalize table cell values for machine-readable metric export."""
    if value is None:
        return "-"
    if isinstance(value, (_np.integer, int)):
        return int(value)
    if isinstance(value, (_np.floating, float)):
        numeric = float(value)
        if _np.isnan(numeric) or _np.isinf(numeric):
            return "-"
        return numeric
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "-"):
            return "-"
        is_percent = text.endswith("%")
        cleaned = text[:-1].strip() if is_percent else text
        cleaned = cleaned.replace(",", "")
        try:
            numeric = float(cleaned)
            return numeric / 100.0 if is_percent else numeric
        except (ValueError, TypeError):
            return text
    return str(value)


def _append_custom_metrics_rows(metrics_table, custom_metrics, strategy_columns, benchmark_column=None):
    """
    Append user-provided custom metrics to the final metrics table.

    Supported value formats:
    - {"Metric A": 1.23} -> applies to first strategy column
    - {"Metric B": {"strategy": 1.23, "benchmark": 0.45}}
    - {"Metric C": {"Strategy": 1.23, "Benchmark (SPY)": 0.45}}
    """
    if not isinstance(custom_metrics, dict) or not custom_metrics:
        return metrics_table

    if isinstance(strategy_columns, str):
        strategy_columns = [strategy_columns]
    strategy_columns = list(strategy_columns or [])

    table = metrics_table.copy()
    columns = list(table.columns)
    first_strategy_col = strategy_columns[0] if strategy_columns else (columns[0] if columns else None)
    benchmark_col = benchmark_column if benchmark_column in columns else None

    for raw_name, raw_value in custom_metrics.items():
        name = str(raw_name).strip()
        if not name:
            continue

        row = {col: "-" for col in columns}

        if isinstance(raw_value, dict):
            for key, value in raw_value.items():
                target = None
                key_str = str(key)
                lower = key_str.lower()
                if key_str in row:
                    target = key_str
                elif lower == "strategy" and first_strategy_col in row:
                    target = first_strategy_col
                elif lower == "benchmark" and benchmark_col in row:
                    target = benchmark_col
                if target is not None:
                    row[target] = _sanitize_metric_scalar(value)
        elif first_strategy_col is not None:
            row[first_strategy_col] = _sanitize_metric_scalar(raw_value)

        table.loc[name] = row

    return table


def _worst_three_month_return(returns_series, compounded=True):
    series = returns_series.dropna()
    if series.empty:
        return _np.nan
    monthly = series.resample("ME").apply(_stats.comp if compounded else _np.sum)
    if monthly.empty:
        return _np.nan
    if compounded:
        rolling = (1.0 + monthly).rolling(3).apply(_np.prod, raw=True) - 1.0
    else:
        rolling = monthly.rolling(3).sum()
    return float(rolling.min()) if not rolling.dropna().empty else _np.nan


def _time_to_recovery_days(returns_series):
    series = returns_series.dropna()
    if series.empty:
        return _np.nan
    dd_series = _stats.to_drawdown_series(series)
    dd_details = _stats.drawdown_details(dd_series)
    if dd_details is None or dd_details.empty:
        return 0.0
    worst = dd_details.sort_values(by="max drawdown", ascending=True).iloc[0]
    valley = worst.get("valley")
    end = worst.get("end")
    if valley is None or end is None or _pd.isna(valley) or _pd.isna(end):
        return _np.nan
    valley_ts = _pd.to_datetime(valley, errors="coerce")
    end_ts = _pd.to_datetime(end, errors="coerce")
    if _pd.isna(valley_ts) or _pd.isna(end_ts):
        return _np.nan
    delta_days = (end_ts - valley_ts).days
    return float(max(0, int(delta_days)))


def _time_underwater_days(returns_series):
    series = returns_series.dropna()
    if series.empty:
        return 0.0
    dd_series = _stats.to_drawdown_series(series)
    dd_details = _stats.drawdown_details(dd_series)
    if dd_details is None or dd_details.empty or "days" not in dd_details.columns:
        return 0.0
    return float(_pd.to_numeric(dd_details["days"], errors="coerce").fillna(0).sum())


def _percent_positive_months(returns_series, compounded=True):
    series = returns_series.dropna()
    if series.empty:
        return _np.nan
    monthly = series.resample("ME").apply(_stats.comp if compounded else _np.sum)
    if monthly.empty:
        return _np.nan
    return float((monthly > 0).mean() * 100.0)


def _annualized_return_on_risk_capital(
    returns_series,
    periods_per_year=252,
    compounded=True,
    explicit_risk_capital=None,
):
    series = returns_series.dropna()
    trading_days = int(len(series))
    if trading_days <= 0:
        return _np.nan

    total_return = float(_stats.comp(series) if compounded else series.sum())
    risk_capital = explicit_risk_capital
    if risk_capital is None:
        try:
            risk_capital = abs(float(_stats.max_drawdown(series)))
        except Exception:
            risk_capital = _np.nan

    try:
        risk_capital = float(risk_capital)
    except Exception:
        risk_capital = _np.nan

    if _np.isnan(risk_capital) or _np.isinf(risk_capital) or risk_capital <= 0:
        return _np.nan

    return (total_return / risk_capital) * (float(periods_per_year) / float(trading_days))

def _format_total_return_percent(value):
    """Keep nonzero changes visible while preserving large-return labels."""
    if value == 0:
        return "0%"
    if abs(value) < 0.005:
        return "{:.2g}%".format(value)
    if abs(value) < 1:
        return "{:,.2f}%".format(value)
    return "{:,.0f}%".format(value)


def metrics(
    returns,
    benchmark=None,
    rf=0.0,
    display=True,
    mode="basic",
    sep=False,
    compounded=True,
    periods_per_year=365,
    prepare_returns=True,
    match_dates=True,
    **kwargs,
):
    """calculates and displays various performance metrics"""

    if match_dates:
        returns = returns.dropna()
    returns.index = returns.index.tz_localize(None)
    win_year, _ = _get_trading_periods(periods_per_year)

    benchmark_colname = kwargs.get("benchmark_title", "Benchmark")
    strategy_colname = kwargs.get("strategy_title", "Strategy")

    if benchmark is not None:
        if isinstance(benchmark, str):
            benchmark_colname = f"Benchmark ({benchmark.upper()})"
        elif isinstance(benchmark, _pd.DataFrame) and len(benchmark.columns) > 1:
            raise ValueError(
                "`benchmark` must be a pandas Series, "
                "but a multi-column DataFrame was passed"
            )

    if isinstance(returns, _pd.DataFrame):
        if len(returns.columns) > 1:
            blank = [""] * len(returns.columns)
            if isinstance(strategy_colname, str):
                strategy_colname = list(returns.columns)
    else:
        blank = [""]

    if prepare_returns:
        df = _utils._prepare_returns(returns)

    if isinstance(returns, _pd.Series):
        df = _pd.DataFrame({"returns": returns})
    elif isinstance(returns, _pd.DataFrame):
        df = _pd.DataFrame(
            {
                "returns_" + str(i + 1): returns[strategy_col]
                for i, strategy_col in enumerate(returns.columns)
            }
        )

    if benchmark is not None:
        benchmark = _utils._prepare_benchmark(benchmark, returns.index, rf)
        if match_dates is True:
            returns, benchmark = _match_dates(returns, benchmark)
        df["benchmark"] = benchmark
        if isinstance(returns, _pd.Series):
            blank = ["", ""]
            df["returns"] = returns
        elif isinstance(returns, _pd.DataFrame):
            blank = [""] * len(returns.columns) + [""]
            for i, strategy_col in enumerate(returns.columns):
                df["returns_" + str(i + 1)] = returns[strategy_col]

    if isinstance(returns, _pd.Series):
        s_start = {"returns": df["returns"].index.strftime("%Y-%m-%d")[0]}
        s_end = {"returns": df["returns"].index.strftime("%Y-%m-%d")[-1]}
        s_rf = {"returns": rf}
    elif isinstance(returns, _pd.DataFrame):
        df_strategy_columns = [col for col in df.columns if col != "benchmark"]
        s_start = {
            strategy_col: df[strategy_col].dropna().index.strftime("%Y-%m-%d")[0]
            for strategy_col in df_strategy_columns
        }
        s_end = {
            strategy_col: df[strategy_col].dropna().index.strftime("%Y-%m-%d")[-1]
            for strategy_col in df_strategy_columns
        }
        s_rf = {strategy_col: rf for strategy_col in df_strategy_columns}

    if "benchmark" in df:
        s_start["benchmark"] = df["benchmark"].index.strftime("%Y-%m-%d")[0]
        s_end["benchmark"] = df["benchmark"].index.strftime("%Y-%m-%d")[-1]
        s_rf["benchmark"] = rf

    df = df.fillna(0)

    risk_capital_input = kwargs.get("risk_capital")

    def _risk_capital_for_col(col_name):
        if isinstance(risk_capital_input, dict):
            # Prefer exact column match (returns_1 / benchmark), then friendly aliases.
            if col_name in risk_capital_input:
                return risk_capital_input[col_name]
            if col_name == "benchmark" and "benchmark" in risk_capital_input:
                return risk_capital_input.get("benchmark")
            if col_name != "benchmark":
                if "strategy" in risk_capital_input:
                    return risk_capital_input.get("strategy")
                if col_name in strategy_colname if isinstance(strategy_colname, list) else [strategy_colname]:
                    return risk_capital_input.get(col_name)
            return None
        if isinstance(risk_capital_input, (int, float, _np.integer, _np.floating)):
            return float(risk_capital_input)
        return None

    # pct multiplier
    pct = 100 if display or "internal" in kwargs else 1
    if kwargs.get("as_pct", False):
        pct = 100

    # return df
    dd = _calc_dd(
        df,
        display=(display or "internal" in kwargs),
        as_pct=kwargs.get("as_pct", False),
    )

    metrics = _pd.DataFrame()
    metrics["Start Period"] = _pd.Series(s_start)
    metrics["End Period"] = _pd.Series(s_end)
    metrics["Risk-Free Rate % "] = _pd.Series(s_rf) * 100
    metrics["Time in Market % "] = _stats.exposure(df, prepare_returns=False) * pct

    metrics["~"] = blank

    if compounded:
        metrics["Total Return"] = (_stats.comp(df) * pct).map(_format_total_return_percent)
    else:
        metrics["Total Return"] = (df.sum() * pct).map("{:,.2f}%".format)

    metrics["CAGR% (Annual Return) "] = _stats.cagr(df, rf, compounded, win_year) * pct

    metrics["~~~~~~~~~~~~~~"] = blank

    metrics["Sharpe"] = _stats.sharpe(df, rf, win_year, True)
    metrics["RoMaD"] = _stats.romad(df, win_year, True)

    if benchmark is not None:
        metrics["Corr to Benchmark "] = _stats.benchmark_correlation(df, benchmark, True)
    metrics["Prob. Sharpe Ratio %"] = (
        _stats.probabilistic_sharpe_ratio(df, rf, win_year, False) * pct
    )
    # pass trials=<number of strategy variants tried> to also report the
    # deflated Sharpe ratio (Bailey & Lopez de Prado, 2014)
    if kwargs.get("trials") is not None:
        metrics["Deflated Sharpe Ratio %"] = (
            _stats.deflated_sharpe_ratio(
                df,
                kwargs["trials"],
                rf,
                win_year,
                trials_sr_std=kwargs.get("trials_sr_std"),
            )
            * pct
        )
    if mode.lower() == "full":
        metrics["Smart Sharpe"] = _stats.smart_sharpe(df, rf, win_year, True)

    metrics["Sortino"] = _stats.sortino(df, rf, win_year, True)
    if mode.lower() == "full":
        metrics["Smart Sortino"] = _stats.smart_sortino(df, rf, win_year, True)

    metrics["Sortino/√2"] = metrics["Sortino"] / _sqrt(2)
    if mode.lower() == "full":
        metrics["Smart Sortino/√2"] = metrics["Smart Sortino"] / _sqrt(2)
    metrics["Omega"] = _stats.omega(df, rf, 0.0, win_year)

    metrics["~~~~~~~~"] = blank
    metrics["Max Drawdown %"] = blank
    metrics["Longest DD Days"] = blank

    if mode.lower() == "full":
        if isinstance(returns, _pd.Series):
            ret_vol = (
                _stats.volatility(df["returns"], win_year, True, prepare_returns=False)
                * pct
            )
        elif isinstance(returns, _pd.DataFrame):
            ret_vol = [
                _stats.volatility(
                    df[strategy_col], win_year, True, prepare_returns=False
                )
                * pct
                for strategy_col in df_strategy_columns
            ]
        if "benchmark" in df:
            bench_vol = (
                _stats.volatility(
                    df["benchmark"], win_year, True, prepare_returns=False
                )
                * pct
            )

            vol_ = [ret_vol, bench_vol]
            if isinstance(ret_vol, list):
                metrics["Volatility (ann.) %"] = list(_pd.core.common.flatten(vol_))
            else:
                metrics["Volatility (ann.) %"] = vol_

            if isinstance(returns, _pd.Series):
                metrics["R^2"] = _stats.r_squared(
                    df["returns"], df["benchmark"], prepare_returns=False
                )
                metrics["Information Ratio"] = _stats.information_ratio(
                    df["returns"], df["benchmark"], prepare_returns=False
                )
            elif isinstance(returns, _pd.DataFrame):
                metrics["R^2"] = (
                    [
                        _stats.r_squared(
                            df[strategy_col], df["benchmark"], prepare_returns=False
                        ).round(2)
                        for strategy_col in df_strategy_columns
                    ]
                ) + ["-"]
                metrics["Information Ratio"] = (
                    [
                        _stats.information_ratio(
                            df[strategy_col], df["benchmark"], prepare_returns=False
                        ).round(2)
                        for strategy_col in df_strategy_columns
                    ]
                ) + ["-"]
        else:
            if isinstance(returns, _pd.Series):
                metrics["Volatility (ann.) %"] = [ret_vol]
            elif isinstance(returns, _pd.DataFrame):
                metrics["Volatility (ann.) %"] = ret_vol

        metrics["Calmar"] = _stats.calmar(df, prepare_returns=False, periods=win_year)
        metrics["Skew"] = _stats.skew(df, prepare_returns=False)
        metrics["Kurtosis"] = _stats.kurtosis(df, prepare_returns=False)

        metrics["~~~~~~~~~~"] = blank

        metrics["Expected Daily %%"] = (
            _stats.expected_return(df, compounded=compounded, prepare_returns=False)
            * pct
        )
        metrics["Expected Monthly %%"] = (
            _stats.expected_return(
                df, compounded=compounded, aggregate="ME", prepare_returns=False
            )
            * pct
        )
        metrics["Expected Yearly %%"] = (
            _stats.expected_return(
                df, compounded=compounded, aggregate="YE", prepare_returns=False
            )
            * pct
        )

        metrics["Daily Value-at-Risk %"] = -abs(
            _stats.var(df, prepare_returns=False) * pct
        )
        metrics["Expected Shortfall (cVaR) %"] = -abs(
            _stats.cvar(df, prepare_returns=False) * pct
        )

    # returns
    metrics["~~"] = blank
    comp_func = _stats.comp if compounded else lambda x: _np.sum(x, axis=0)

    today = df.index[-1]  # _dt.today()
    metrics["MTD %"] = comp_func(df[df.index >= _dt(today.year, today.month, 1)]) * pct

    d = today - relativedelta(months=3)
    metrics["3M %"] = comp_func(df[df.index >= d]) * pct

    d = today - relativedelta(months=6)
    metrics["6M %"] = comp_func(df[df.index >= d]) * pct

    metrics["YTD %"] = comp_func(df[df.index >= _dt(today.year, 1, 1)]) * pct

    d = today - relativedelta(years=1)
    metrics["1Y %"] = comp_func(df[df.index >= d]) * pct

    d = today - relativedelta(months=35)
    metrics["3Y (ann.) %"] = (
        _stats.cagr(df[df.index >= d], 0.0, compounded, win_year) * pct
    )

    d = today - relativedelta(months=59)
    metrics["5Y (ann.) %"] = (
        _stats.cagr(df[df.index >= d], 0.0, compounded, win_year) * pct
    )

    d = today - relativedelta(years=10)
    metrics["10Y (ann.) %"] = (
        _stats.cagr(df[df.index >= d], 0.0, compounded, win_year) * pct
    )

    metrics["All-time (ann.) %"] = _stats.cagr(df, 0.0, compounded, win_year) * pct

    # best/worst
    if mode.lower() == "full":
        metrics["~~~"] = blank
        metrics["Best Day %"] = (
            _stats.best(df, compounded=compounded, prepare_returns=False) * pct
        )
        metrics["Worst Day %"] = _stats.worst(df, prepare_returns=False) * pct
        metrics["Best Month %"] = (
            _stats.best(
                df, compounded=compounded, aggregate="ME", prepare_returns=False
            )
            * pct
        )
        metrics["Worst 1-Month Return %"] = (
            _stats.worst(df, aggregate="ME", prepare_returns=False) * pct
        )
        metrics["Best Year %"] = (
            _stats.best(
                df, compounded=compounded, aggregate="YE", prepare_returns=False
            )
            * pct
        )
        metrics["Worst Year %"] = (
            _stats.worst(
                df, compounded=compounded, aggregate="YE", prepare_returns=False
            )
            * pct
        )

    # dd
    metrics["~~~~"] = blank
    for ix, row in dd.iterrows():
        metrics[ix] = row
    metrics["Recovery Factor"] = _stats.recovery_factor(df)
    metrics["Ulcer Index"] = _stats.ulcer_index(df)
    metrics["Serenity Index"] = _stats.serenity_index(df, rf)

    annualized_on_risk_capital = {}
    worst_three_month = {}
    time_to_recovery = {}
    fifth_percentile_tail_loss = {}
    time_underwater = {}
    percent_positive_months = {}

    for col in df.columns:
        series = df[col]
        annualized_on_risk_capital[col] = (
            _annualized_return_on_risk_capital(
                series,
                periods_per_year=periods_per_year,
                compounded=compounded,
                explicit_risk_capital=_risk_capital_for_col(col),
            )
            * pct
        )
        worst_three_month[col] = _worst_three_month_return(series, compounded=compounded) * pct
        time_to_recovery[col] = _time_to_recovery_days(series)
        fifth_percentile_tail_loss[col] = _np.percentile(series.dropna(), 5) * pct if not series.dropna().empty else _np.nan
        time_underwater[col] = _time_underwater_days(series)
        percent_positive_months[col] = _percent_positive_months(series, compounded=compounded)

    metrics["Annualized Return on Risk Capital %"] = _pd.Series(annualized_on_risk_capital)
    metrics["Worst 3-Month Return %"] = _pd.Series(worst_three_month)
    metrics["Time to Recovery (Days)"] = _pd.Series(time_to_recovery)
    metrics["5th Percentile Tail Loss %"] = _pd.Series(fifth_percentile_tail_loss)
    metrics["Time Underwater (Days)"] = _pd.Series(time_underwater)
    metrics["Percent Positive Months"] = _pd.Series(percent_positive_months)

    # win rate
    if mode.lower() == "full":
        metrics["~~~~~"] = blank
        metrics["Avg. Up Month %"] = (
            _stats.avg_win(
                df, compounded=compounded, aggregate="ME", prepare_returns=False
            )
            * pct
        )
        metrics["Avg. Down Month %"] = (
            _stats.avg_loss(
                df, compounded=compounded, aggregate="ME", prepare_returns=False
            )
            * pct
        )

        # Get the win rate
        win_rate = _stats.win_rate(df, prepare_returns=False)

        # Number of win days in total
        metrics["Win Days"] = win_rate * len(df)

        # Number of loss days in total
        metrics["Loss Days"] = len(df) - metrics["Win Days"]

        metrics["Win Days %%"] = win_rate * pct
        metrics["Win Month %%"] = (
            _stats.win_rate(
                df, compounded=compounded, aggregate="ME", prepare_returns=False
            )
            * pct
        )
        metrics["Win Quarter %%"] = (
            _stats.win_rate(
                df, compounded=compounded, aggregate="QE", prepare_returns=False
            )
            * pct
        )
        metrics["Win Year %%"] = (
            _stats.win_rate(
                df, compounded=compounded, aggregate="YE", prepare_returns=False
            )
            * pct
        )

        if "benchmark" in df:
            metrics["~~~~~~~~~~~~"] = blank
            if isinstance(returns, _pd.Series):
                greeks = _stats.greeks(
                    df["returns"], df["benchmark"], win_year, prepare_returns=False
                )
                metrics["Beta"] = [str(round(greeks["beta"], 2)), "-"]
                metrics["Alpha"] = [str(round(greeks["alpha"], 2)), "-"]
                metrics["Correlation"] = [
                    str(round(df["benchmark"].corr(df["returns"]) * pct, 2)) + "%",
                    "-",
                ]
                metrics["Treynor Ratio"] = [
                    str(
                        round(
                            _stats.treynor_ratio(
                                df["returns"], df["benchmark"], win_year, rf
                            )
                            * pct,
                            2,
                        )
                    )
                    + "%",
                    "-",
                ]
            elif isinstance(returns, _pd.DataFrame):
                greeks = [
                    _stats.greeks(
                        df[strategy_col],
                        df["benchmark"],
                        win_year,
                        prepare_returns=False,
                    )
                    for strategy_col in df_strategy_columns
                ]
                metrics["Beta"] = [str(round(g["beta"], 2)) for g in greeks] + ["-"]
                metrics["Alpha"] = [str(round(g["alpha"], 2)) for g in greeks] + ["-"]
                metrics["Correlation"] = (
                    [
                        str(round(df["benchmark"].corr(df[strategy_col]) * pct, 2))
                        + "%"
                        for strategy_col in strategy_colname
                    ]
                ) + ["-"]
                metrics["Treynor Ratio"] = (
                    [
                        str(
                            round(
                                _stats.treynor_ratio(
                                    df[strategy_col], df["benchmark"], win_year, rf
                                )
                                * pct,
                                2,
                            )
                        )
                        + "%"
                        for strategy_col in strategy_colname
                    ]
                ) + ["-"]

    # prepare for display
    for col in metrics.columns:
        try:
            metrics[col] = metrics[col].astype(float).round(2)
            if display or "internal" in kwargs:
                metrics[col] = metrics[col].astype(str)
        except Exception:
            pass
        if (display or "internal" in kwargs) and "*int" in col:
            metrics[col] = metrics[col].str.replace(".0", "", regex=False)
            metrics.rename({col: col.replace("*int", "")}, axis=1, inplace=True)
        if (display or "internal" in kwargs) and "%" in col:
            metrics[col] = metrics[col] + "%"

    try:
        metrics["Longest DD Days"] = _pd.to_numeric(metrics["Longest DD Days"]).astype(
            "int"
        )
        metrics["Avg. Drawdown Days"] = _pd.to_numeric(
            metrics["Avg. Drawdown Days"]
        ).astype("int")

        if display or "internal" in kwargs:
            metrics["Longest DD Days"] = metrics["Longest DD Days"].astype(str)
            metrics["Avg. Drawdown Days"] = metrics["Avg. Drawdown Days"].astype(str)
    except Exception:
        metrics["Longest DD Days"] = "-"
        metrics["Avg. Drawdown Days"] = "-"
        if display or "internal" in kwargs:
            metrics["Longest DD Days"] = "-"
            metrics["Avg. Drawdown Days"] = "-"

    metrics.columns = [col if "~" not in col else "" for col in metrics.columns]
    metrics = metrics.T

    if "benchmark" in df:
        column_names = [strategy_colname, benchmark_colname]
        if isinstance(strategy_colname, list):
            metrics.columns = list(_pd.core.common.flatten(column_names))
        else:
            metrics.columns = column_names
    else:
        if isinstance(strategy_colname, list):
            metrics.columns = strategy_colname
        else:
            metrics.columns = [strategy_colname]

    # cleanups
    metrics.replace([-0, "-0"], 0, inplace=True)
    metrics.replace(
        [
            _np.nan,
            -_np.nan,
            _np.inf,
            -_np.inf,
            "-nan%",
            "nan%",
            "-nan",
            "nan",
            "-inf%",
            "inf%",
            "-inf",
            "inf",
        ],
        "-",
        inplace=True,
    )

    # move benchmark to be the first column always if present
    if "benchmark" in df:
        metrics = metrics[
            [benchmark_colname]
            + [col for col in metrics.columns if col != benchmark_colname]
        ]

    metrics = _append_custom_metrics_rows(
        metrics,
        kwargs.get("custom_metrics"),
        strategy_colname,
        benchmark_colname if "benchmark" in df else None,
    )

    if display:
        print(_tabulate(metrics, headers="keys", tablefmt="simple"))
        return None

    if not sep:
        metrics = metrics[metrics.index != ""]

    # remove spaces from column names
    metrics = metrics.T
    metrics.columns = [
        c.replace(" %", "").replace(" *int", "").strip() for c in metrics.columns
    ]
    metrics = metrics.T

    return metrics


def plots(
    returns,
    benchmark=None,
    grayscale=False,
    figsize=(8, 5),
    mode="basic",
    compounded=True,
    periods_per_year=365,
    prepare_returns=True,
    match_dates=True,
    **kwargs,
):
    """Plots for strategy performance"""

    benchmark_colname = kwargs.get("benchmark_title", "Benchmark")
    strategy_colname = kwargs.get("strategy_title", "Strategy")
    active = kwargs.get("active", "False")

    if (
        isinstance(returns, _pd.DataFrame)
        and len(returns.columns) > 1
        and isinstance(strategy_colname, str)
    ):
        strategy_colname = list(returns.columns)

    win_year, win_half_year = _get_trading_periods(periods_per_year)

    if match_dates is True:
        returns = returns.dropna()

    if prepare_returns:
        returns = _utils._prepare_returns(returns)

    if isinstance(returns, _pd.Series):
        returns.name = strategy_colname
    elif isinstance(returns, _pd.DataFrame):
        returns.columns = strategy_colname

    if mode.lower() != "full":
        _plots.snapshot(
            returns,
            grayscale=grayscale,
            figsize=(figsize[0], figsize[0]),
            show=True,
            mode=("comp" if compounded else "sum"),
            benchmark_title=benchmark_colname,
            strategy_title=strategy_colname,
        )

        if isinstance(returns, _pd.Series):
            _plots.monthly_heatmap(
                returns,
                benchmark,
                grayscale=grayscale,
                figsize=(figsize[0], figsize[0] * 0.5),
                show=True,
                ylabel=False,
                compounded=compounded,
                active=active,
            )
        elif isinstance(returns, _pd.DataFrame):
            for col in returns.columns:
                _plots.monthly_heatmap(
                    returns[col].dropna(),
                    benchmark,
                    grayscale=grayscale,
                    figsize=(figsize[0], figsize[0] * 0.5),
                    show=True,
                    ylabel=False,
                    returns_label=col,
                    compounded=compounded,
                    active=active,
                )

        return

    returns = _pd.DataFrame(returns)

    # prepare timeseries
    if benchmark is not None:
        benchmark = _utils._prepare_benchmark(benchmark, returns.index)
        benchmark.name = benchmark_colname
        if match_dates is True:
            returns, benchmark = _match_dates(returns, benchmark)

    _plots.returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(figsize[0], figsize[0] * 0.6),
        show=True,
        ylabel=False,
        prepare_returns=False,
    )

    _plots.log_returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(figsize[0], figsize[0] * 0.5),
        show=True,
        ylabel=False,
        prepare_returns=False,
    )

    if benchmark is not None:
        _plots.returns(
            returns,
            benchmark,
            match_volatility=True,
            grayscale=grayscale,
            figsize=(figsize[0], figsize[0] * 0.5),
            show=True,
            ylabel=False,
            prepare_returns=False,
        )

    _plots.yearly_returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(figsize[0], figsize[0] * 0.5),
        show=True,
        ylabel=False,
        prepare_returns=False,
    )

    _plots.histogram(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=(figsize[0], figsize[0] * 0.5),
        show=True,
        ylabel=False,
        prepare_returns=False,
    )

    small_fig_size = (figsize[0], figsize[0] * 0.35)
    if len(returns.columns) > 1:
        small_fig_size = (
            figsize[0],
            figsize[0] * (0.33 * (len(returns.columns) * 0.66)),
        )

    _plots.daily_returns(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=small_fig_size,
        show=True,
        ylabel=False,
        prepare_returns=False,
        active=active,
    )

    if benchmark is not None:
        _plots.rolling_beta(
            returns,
            benchmark,
            grayscale=grayscale,
            window1=win_half_year,
            window2=win_year,
            figsize=small_fig_size,
            show=True,
            ylabel=False,
            prepare_returns=False,
        )

    _plots.rolling_volatility(
        returns,
        benchmark,
        grayscale=grayscale,
        figsize=small_fig_size,
        show=True,
        ylabel=False,
        period=win_half_year,
    )

    _plots.rolling_sharpe(
        returns,
        grayscale=grayscale,
        figsize=small_fig_size,
        show=True,
        ylabel=False,
        period=win_half_year,
    )

    _plots.rolling_sortino(
        returns,
        grayscale=grayscale,
        figsize=small_fig_size,
        show=True,
        ylabel=False,
        period=win_half_year,
    )

    if isinstance(returns, _pd.Series):
        _plots.drawdowns_periods(
            returns,
            grayscale=grayscale,
            figsize=(figsize[0], figsize[0] * 0.5),
            show=True,
            ylabel=False,
            prepare_returns=False,
        )
    elif isinstance(returns, _pd.DataFrame):
        for col in returns.columns:
            _plots.drawdowns_periods(
                returns[col],
                grayscale=grayscale,
                figsize=(figsize[0], figsize[0] * 0.5),
                show=True,
                ylabel=False,
                title=col,
                prepare_returns=False,
            )

    _plots.drawdown(
        returns,
        grayscale=grayscale,
        figsize=(figsize[0], figsize[0] * 0.4),
        show=True,
        ylabel=False,
    )

    if isinstance(returns, _pd.Series):
        _plots.monthly_heatmap(
            returns,
            benchmark,
            grayscale=grayscale,
            figsize=(figsize[0], figsize[0] * 0.5),
            returns_label=returns.name,
            show=True,
            ylabel=False,
            active=active,
        )
    elif isinstance(returns, _pd.DataFrame):
        for col in returns.columns:
            _plots.monthly_heatmap(
                returns[col],
                benchmark,
                grayscale=grayscale,
                figsize=(figsize[0], figsize[0] * 0.5),
                show=True,
                ylabel=False,
                returns_label=col,
                compounded=compounded,
                active=active,
            )

    if isinstance(returns, _pd.Series):
        _plots.distribution(
            returns,
            grayscale=grayscale,
            figsize=(figsize[0], figsize[0] * 0.5),
            show=True,
            title=returns.name,
            ylabel=False,
            prepare_returns=False,
        )
    elif isinstance(returns, _pd.DataFrame):
        for col in returns.columns:
            _plots.distribution(
                returns[col],
                grayscale=grayscale,
                figsize=(figsize[0], figsize[0] * 0.5),
                show=True,
                title=col,
                ylabel=False,
                prepare_returns=False,
            )


def _calc_dd(df, display=True, as_pct=False):
    """Returns drawdown stats"""
    dd = _stats.to_drawdown_series(df)
    dd_info = _stats.drawdown_details(dd)

    if dd_info.empty:
        return _pd.DataFrame()

    if "returns" in dd_info:
        ret_dd = dd_info["returns"]
    # to match multiple columns like returns_1, returns_2, ...
    elif (
        any(dd_info.columns.get_level_values(0).str.contains("returns"))
        and dd_info.columns.get_level_values(0).nunique() > 1
    ):
        ret_dd = dd_info.loc[
            :, dd_info.columns.get_level_values(0).str.contains("returns")
        ]
    else:
        ret_dd = dd_info

    if (
        any(ret_dd.columns.get_level_values(0).str.contains("returns"))
        and ret_dd.columns.get_level_values(0).nunique() > 1
    ):
        dd_stats = {
            col: {
                "Max Drawdown %": ret_dd[col]
                .sort_values(by="max drawdown", ascending=True)["max drawdown"]
                .values[0]
                / 100,
                "Longest DD Days": str(
                    _np.round(
                        ret_dd[col]
                        .sort_values(by="days", ascending=False)["days"]
                        .values[0]
                    )
                ),
                "Avg. Drawdown %": ret_dd[col]["max drawdown"].mean() / 100,
                "Avg. Drawdown Days": str(_np.round(ret_dd[col]["days"].mean())),
            }
            for col in ret_dd.columns.get_level_values(0)
        }
    else:
        dd_stats = {
            "returns": {
                "Max Drawdown %": ret_dd.sort_values(by="max drawdown", ascending=True)[
                    "max drawdown"
                ].values[0]
                / 100,
                "Longest DD Days": str(
                    _np.round(
                        ret_dd.sort_values(by="days", ascending=False)["days"].values[0]
                    )
                ),
                "Avg. Drawdown %": ret_dd["max drawdown"].mean() / 100,
                "Avg. Drawdown Days": str(_np.round(ret_dd["days"].mean())),
            }
        }
    if "benchmark" in df and (dd_info.columns, _pd.MultiIndex):
        bench_dd = dd_info["benchmark"].sort_values(by="max drawdown")
        dd_stats["benchmark"] = {
            "Max Drawdown %": bench_dd.sort_values(by="max drawdown", ascending=True)[
                "max drawdown"
            ].values[0]
            / 100,
            "Longest DD Days": str(
                _np.round(
                    bench_dd.sort_values(by="days", ascending=False)["days"].values[0]
                )
            ),
            "Avg. Drawdown %": bench_dd["max drawdown"].mean() / 100,
            "Avg. Drawdown Days": str(_np.round(bench_dd["days"].mean())),
        }

    # pct multiplier
    pct = 100 if display or as_pct else 1

    dd_stats = _pd.DataFrame(dd_stats).T
    dd_stats["Max Drawdown %"] = dd_stats["Max Drawdown %"].astype(float) * pct
    dd_stats["Avg. Drawdown %"] = dd_stats["Avg. Drawdown %"].astype(float) * pct

    return dd_stats.T


def _html_table(obj, showindex="default"):
    """Returns HTML table"""
    obj = _tabulate(
        obj, headers="keys", tablefmt="html", floatfmt=".2f", showindex=showindex
    )
    obj = obj.replace(' style="text-align: right;"', "")
    obj = obj.replace(' style="text-align: left;"', "")
    obj = obj.replace(' style="text-align: center;"', "")
    obj = _regex.sub("<td> +", "<td>", obj)
    obj = _regex.sub(" +</td>", "</td>", obj)
    obj = _regex.sub("<th> +", "<th>", obj)
    obj = _regex.sub(" +</th>", "</th>", obj)
    return obj


def _download_html(html, filename="quantstats-tearsheet.html"):
    """Downloads HTML report"""
    jscode = _regex.sub(
        " +",
        " ",
        """<script>
    var bl=new Blob(['{{html}}'],{type:"text/html"});
    var a=document.createElement("a");
    a.href=URL.createObjectURL(bl);
    a.download="{{filename}}";
    a.hidden=true;document.body.appendChild(a);
    a.innerHTML="download report";
    a.click();</script>""".replace("\n", ""),
    )
    jscode = jscode.replace("{{html}}", _regex.sub(" +", " ", html.replace("\n", "")))
    if _utils._in_notebook():
        iDisplay(iHTML(jscode.replace("{{filename}}", filename)))


def _open_html(html):
    """Opens HTML in a new tab"""
    jscode = _regex.sub(
        " +",
        " ",
        """<script>
    var win=window.open();win.document.body.innerHTML='{{html}}';
    </script>""".replace("\n", ""),
    )
    jscode = jscode.replace("{{html}}", _regex.sub(" +", " ", html.replace("\n", "")))
    if _utils._in_notebook():
        iDisplay(iHTML(jscode))


def _embed_figure(figfiles, figfmt):
    """Embeds the figure bytes in the html output"""
    if isinstance(figfiles, list):
        embed_string = "\n"
        for figfile in figfiles:
            figbytes = figfile.getvalue()
            if figfmt == "svg":
                return figbytes.decode()
            data_uri = _b64encode(figbytes).decode()
            embed_string.join(
                '<img src="data:image/{};base64,{}" />'.format(figfmt, data_uri)
            )
    else:
        figbytes = figfiles.getvalue()
        if figfmt == "svg":
            return figbytes.decode()
        data_uri = _b64encode(figbytes).decode()
        embed_string = '<img src="data:image/{};base64,{}" />'.format(figfmt, data_uri)
    return embed_string


def metrics_json(
    returns,
    benchmark=None,
    rf=0.0,
    compounded=True,
    periods_per_year=365,
    prepare_returns=True,
    match_dates=True,
    rolling_period=126,
    output=None,
    summary_only=False,
    **kwargs,
):
    """Export all performance metrics and time series data as a JSON-serializable dict.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Strategy returns (daily).
    benchmark : pd.Series, optional
        Benchmark returns (daily).
    rf : float
        Risk-free rate (annualized).
    compounded : bool
        Whether to compound returns.
    periods_per_year : int
        Trading periods per year (default 365).
    prepare_returns : bool
        Whether to clean/prepare the returns series.
    match_dates : bool
        Whether to align dates between strategy and benchmark.
    rolling_period : int
        Window size for rolling metrics (default 126, approx half-year).
    output : str, optional
        If provided, write JSON to this file path.
    **kwargs
        Additional keyword arguments passed to metrics().

    summary_only : bool
        When True, only metadata + scalar_metrics are exported. This is the
        preferred shape for tearsheet summary artifacts.
    Returns
    -------
    dict
        JSON-serializable dictionary with keys: metadata, scalar_metrics,
        time_series, aggregated, drawdowns.
    """
    import json

    if match_dates:
        returns = returns.dropna()
    returns.index = returns.index.tz_localize(None)

    if prepare_returns:
        returns = _utils._prepare_returns(returns)

    if benchmark is not None:
        if prepare_returns:
            benchmark = _utils._prepare_returns(benchmark)
        if match_dates:
            returns, benchmark = _match_dates(returns, benchmark)

    custom_metrics = kwargs.get("custom_metrics")

    # 1. Scalar metrics from the full metrics() function.
    # Use internal formatting so percent-bearing metrics are consistently rendered
    # with "%" suffixes (except known edge rows like Percent Positive Months).
    mtrx = metrics(
        returns,
        benchmark=benchmark,
        rf=rf,
        display=False,
        mode="full",
        internal="True",
        compounded=compounded,
        periods_per_year=periods_per_year,
        prepare_returns=False,
        match_dates=False,
        **kwargs,
    )

    _decimal_percent_rows_without_suffix = {"Percent Positive Months"}

    def _normalize_metric_value(metric_name, value):
        """Normalize row values into canonical machine-typed scalars."""
        if isinstance(value, dict):
            return {k: _normalize_metric_value(metric_name, v) for k, v in value.items()}
        if not isinstance(value, (_np.integer, int, _np.floating, float)):
            return value

        numeric = float(value)
        if _np.isnan(numeric) or _np.isinf(numeric):
            return "-"

        # This row is semantically percentage-like but currently appears without "%"
        # in the table output. Normalize to raw decimal for JSON contract.
        if metric_name in _decimal_percent_rows_without_suffix and abs(numeric) > 1.0:
            return numeric / 100.0

        return numeric

    # Convert metrics DataFrame to dict (metric_name -> value or column-mapped dict)
    scalar_metrics = {}
    if mtrx is not None and not mtrx.empty:
        for idx in mtrx.index:
            metric_name = str(idx)
            row = mtrx.loc[idx]
            if isinstance(row, _pd.Series):
                row_payload = {}
                for col_name, raw_val in row.items():
                    coerced = _coerce_metric_cell(raw_val)
                    row_payload[str(col_name)] = _normalize_metric_value(metric_name, coerced)
                non_dash = {k: v for k, v in row_payload.items() if v != "-"}
                if len(non_dash) == 1:
                    scalar_metrics[metric_name] = list(non_dash.values())[0]
                else:
                    scalar_metrics[metric_name] = row_payload
            else:
                scalar_metrics[metric_name] = _normalize_metric_value(metric_name, _coerce_metric_cell(row))

    # Ensure custom metrics are present as scalar values for machine-readability.
    if isinstance(custom_metrics, dict):
        for key, value in custom_metrics.items():
            metric_name = str(key).strip()
            if not metric_name:
                continue
            if isinstance(value, dict):
                scalar_metrics[metric_name] = {
                    str(k): _sanitize_metric_scalar(v) for k, v in value.items()
                }
            else:
                scalar_metrics[metric_name] = _sanitize_metric_scalar(value)

    metadata = {
        "start_date": str(returns.index[0].date()) if len(returns) > 0 else None,
        "end_date": str(returns.index[-1].date()) if len(returns) > 0 else None,
        "total_days": len(returns),
        "risk_free_rate": rf,
        "periods_per_year": periods_per_year,
        "compounded": compounded,
        "summary_only": bool(summary_only),
        "quantstats_version": __version__,
    }

    # Optional compact summary tables for machine-readable tearsheet consumers.
    summary_tables = {}
    try:
        strategy_yearly = (returns + 1).resample("YE").prod() - 1 if compounded else returns.resample("YE").sum()
        strategy_yearly.index = strategy_yearly.index.year
        strategy_yearly = strategy_yearly.dropna()
        if benchmark is not None:
            benchmark_yearly = (benchmark + 1).resample("YE").prod() - 1 if compounded else benchmark.resample("YE").sum()
            benchmark_yearly.index = benchmark_yearly.index.year
            benchmark_yearly = benchmark_yearly.dropna()
            shared_years = sorted(set(strategy_yearly.index).intersection(set(benchmark_yearly.index)))
            eoy_rows = []
            for yr in shared_years:
                strategy_val = float(strategy_yearly.loc[yr])
                benchmark_val = float(benchmark_yearly.loc[yr])
                multiplier = strategy_val / benchmark_val if benchmark_val not in (0.0, -0.0) else None
                eoy_rows.append(
                    {
                        "year": int(yr),
                        "strategy": strategy_val,
                        "benchmark": benchmark_val,
                        "multiplier": float(multiplier) if multiplier is not None else None,
                        "won": bool(strategy_val > benchmark_val),
                    }
                )
            if eoy_rows:
                summary_tables["eoy_returns_vs_benchmark"] = eoy_rows
        elif not strategy_yearly.empty:
            summary_tables["yearly_returns"] = [
                {"year": int(yr), "strategy": float(strategy_yearly.loc[yr])}
                for yr in strategy_yearly.index
            ]
    except Exception:
        pass

    try:
        dd_series_summary = _stats.to_drawdown_series(returns)
        dd_details_summary = _stats.drawdown_details(dd_series_summary)
        if dd_details_summary is not None and not dd_details_summary.empty:
            dd_rows = []
            for _, row in dd_details_summary.head(20).iterrows():
                dd_entry = {}
                for col in dd_details_summary.columns:
                    val = row[col]
                    if hasattr(val, "isoformat"):
                        dd_entry[col] = val.isoformat()
                    elif isinstance(val, (int, float, _np.integer, _np.floating)):
                        dd_entry[col] = float(val)
                    else:
                        dd_entry[col] = str(val)
                dd_rows.append(dd_entry)
            if dd_rows:
                summary_tables["drawdowns"] = dd_rows
    except Exception:
        pass

    if summary_only:
        result = {
            "metadata": metadata,
            "scalar_metrics": scalar_metrics,
        }
        if summary_tables:
            result["summary_tables"] = summary_tables
        result = _json_sanitize(result)
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, default=_json_default, allow_nan=False)
        return result

    # 2. Time series data
    time_series = {}

    # Cumulative returns
    cum_returns = _stats.compsum(returns) if compounded else returns.cumsum()
    time_series["cumulative_returns"] = _series_to_dict(cum_returns)

    # Daily returns
    time_series["daily_returns"] = _series_to_dict(returns)

    # Rolling Sharpe
    try:
        rs = _stats.rolling_sharpe(returns, rf=rf, rolling_period=rolling_period)
        if rs is not None and not rs.empty:
            time_series["rolling_sharpe"] = _series_to_dict(rs)
    except Exception:
        pass

    # Rolling Sortino
    try:
        rsort = _stats.rolling_sortino(returns, rf=rf, rolling_period=rolling_period)
        if rsort is not None and not rsort.empty:
            time_series["rolling_sortino"] = _series_to_dict(rsort)
    except Exception:
        pass

    # Rolling Volatility
    try:
        rvol = _stats.rolling_volatility(returns, rolling_period=rolling_period)
        if rvol is not None and not rvol.empty:
            time_series["rolling_volatility"] = _series_to_dict(rvol)
    except Exception:
        pass

    # Drawdown series
    try:
        dd_series = _stats.to_drawdown_series(returns)
        if dd_series is not None and not dd_series.empty:
            time_series["drawdown"] = _series_to_dict(dd_series)
    except Exception:
        pass

    # Rolling Beta (requires benchmark)
    if benchmark is not None:
        try:
            rbeta = _stats.rolling_greeks(returns, benchmark, periods=periods_per_year)
            if rbeta is not None and not rbeta.empty:
                time_series["rolling_beta"] = _series_to_dict(rbeta)
        except Exception:
            pass

        # Benchmark cumulative returns
        bench_cum = _stats.compsum(benchmark) if compounded else benchmark.cumsum()
        time_series["benchmark_cumulative_returns"] = _series_to_dict(bench_cum)

    # 3. Aggregated data
    aggregated = {}

    # Monthly returns
    try:
        monthly = _stats.monthly_returns(returns, eoy=False, compounded=compounded, prepare_returns=False)
        if monthly is not None and not monthly.empty:
            if isinstance(monthly, _pd.DataFrame):
                aggregated["monthly_returns"] = _dataframe_to_dict(monthly)
            else:
                aggregated["monthly_returns"] = _series_to_dict(monthly)
    except Exception:
        pass

    # Yearly returns
    try:
        yearly = _stats.compsum(returns).resample("YE").last()
        if yearly is not None and not yearly.empty:
            # Convert to year-over-year returns
            yearly_pct = yearly.pct_change().dropna()
            aggregated["yearly_returns"] = _series_to_dict(yearly_pct)
    except Exception:
        pass

    # 4. Drawdown details
    drawdowns_list = []
    try:
        dd_series = _stats.to_drawdown_series(returns)
        dd_details = _stats.drawdown_details(dd_series)
        if dd_details is not None and not dd_details.empty:
            for _, row in dd_details.head(20).iterrows():
                dd_entry = {}
                for col in dd_details.columns:
                    val = row[col]
                    if hasattr(val, "isoformat"):
                        dd_entry[col] = val.isoformat()
                    elif isinstance(val, (int, float, _np.integer, _np.floating)):
                        dd_entry[col] = float(val)
                    else:
                        dd_entry[col] = str(val)
                drawdowns_list.append(dd_entry)
    except Exception:
        pass

    result = {
        "metadata": metadata,
        "scalar_metrics": scalar_metrics,
        "time_series": time_series,
        "aggregated": aggregated,
        "drawdowns": drawdowns_list,
    }
    result = _json_sanitize(result)

    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=_json_default, allow_nan=False)

    return result


def _series_to_dict(series):
    """Convert a pandas Series with datetime index to a JSON-serializable dict."""
    if series is None or series.empty:
        return {}
    result = {}
    for idx, val in series.items():
        key = str(idx.date()) if hasattr(idx, "date") else str(idx)
        if isinstance(val, (float, _np.floating)):
            result[key] = None if _np.isnan(val) or _np.isinf(val) else float(val)
        elif isinstance(val, (int, _np.integer)):
            result[key] = int(val)
        else:
            result[key] = val
    return result


def _dataframe_to_dict(df):
    """Convert a pandas DataFrame to a nested dict (row_label -> col_label -> value)."""
    if df is None or df.empty:
        return {}
    result = {}
    for idx in df.index:
        row_key = str(idx)
        row_data = {}
        for col in df.columns:
            val = df.loc[idx, col]
            if isinstance(val, (float, _np.floating)):
                row_data[str(col)] = None if _np.isnan(val) or _np.isinf(val) else float(val)
            elif isinstance(val, (int, _np.integer)):
                row_data[str(col)] = int(val)
            else:
                row_data[str(col)] = val
        result[row_key] = row_data
    return result


def _json_default(obj):
    """Default JSON serializer for objects not serializable by default json code."""
    sanitized = _json_sanitize(obj)
    if sanitized is not obj:
        return sanitized
    if isinstance(obj, (_np.integer,)):
        return int(obj)
    if isinstance(obj, (_np.floating,)):
        return None if _np.isnan(obj) or _np.isinf(obj) else float(obj)
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, _pd.Timestamp):
        return str(obj)
    return str(obj)


def _json_sanitize(obj):
    """Recursively convert objects to strict JSON values with no NaN/Infinity."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (_np.integer, int)):
        return int(obj)
    if isinstance(obj, (_np.floating, float)):
        numeric = float(obj)
        return None if _np.isnan(numeric) or _np.isinf(numeric) else numeric
    if isinstance(obj, _np.ndarray):
        return [_json_sanitize(value) for value in obj.tolist()]
    if isinstance(obj, _pd.Series):
        return {str(key): _json_sanitize(value) for key, value in obj.items()}
    if isinstance(obj, _pd.DataFrame):
        return {
            str(index): {str(col): _json_sanitize(value) for col, value in row.items()}
            for index, row in obj.iterrows()
        }
    if isinstance(obj, dict):
        return {str(key): _json_sanitize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(value) for value in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj
