"""Figures for the report. Every function saves to FIGURES_DIR and returns the figure."""
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import paths
from .evaluation import calibration_table

HIGHLIGHT_COLOR = "#2a6fdb"
MUTED_COLOR = "#b8b8b0"


def _save(figure, file_name: str, figures_dir: Optional[Path] = None):
    figures_dir = Path(figures_dir or paths.FIGURES_DIR)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / file_name, dpi=160, bbox_inches="tight")
    return figure


def plot_big_exits_in_top_k(results: pd.DataFrame, k: int = 200, highlight: Optional[str] = None,
                            file_name: str = "big_exits_top_k.png", title: Optional[str] = None):
    table = results.sort_values(f"big@{k}")
    figure, axis = plt.subplots(figsize=(8, 0.42 * len(table) + 1.2))
    colors = [HIGHLIGHT_COLOR if method == highlight else MUTED_COLOR for method in table.method]
    axis.barh(table.method, table[f"big@{k}"], color=colors)
    for position, value in enumerate(table[f"big@{k}"]):
        axis.text(value + 0.3, position, f"{value:.0f}", va="center")
    axis.set_xlabel(f"big exits among top {k} picks")
    axis.set_title(title or f"Big exits captured in the top {k}")
    axis.spines[["top", "right"]].set_visible(False)
    return _save(figure, file_name)


def plot_success_versus_tail(results: pd.DataFrame, k: int = 200, file_name: str = "success_vs_tail.png"):
    """Any-exit hits vs big-exit hits in the top K: optimising for 'success' is not the same as catching the tail."""
    table = results[results.method != "random (expected)"]
    figure, axis = plt.subplots(figsize=(6.5, 5))
    axis.scatter(table[f"any@{k}"], table[f"big@{k}"], color=HIGHLIGHT_COLOR)
    for _, row in table.iterrows():
        axis.annotate(row.method, (row[f"any@{k}"], row[f"big@{k}"]), fontsize=7,
                      xytext=(4, 3), textcoords="offset points")
    axis.set_xlabel(f"any exits in top {k}")
    axis.set_ylabel(f"big exits in top {k}")
    axis.set_title("Picking exits is not picking big exits")
    axis.spines[["top", "right"]].set_visible(False)
    return _save(figure, file_name)


def plot_calibration(probabilities_by_method: Dict[str, np.ndarray], labels: np.ndarray,
                     file_name: str = "calibration.png"):
    figure, axis = plt.subplots(figsize=(5.5, 5))
    largest = 0.0
    for method_name, probability in probabilities_by_method.items():
        table = calibration_table(probability, labels)
        axis.plot(table.mean_predicted, table.observed_rate, marker="o", label=method_name)
        largest = max(largest, table.mean_predicted.max(), table.observed_rate.max())
    axis.plot([0, largest], [0, largest], linestyle="--", color="grey", linewidth=1)
    axis.set_xlabel("predicted big-exit probability (bin mean)")
    axis.set_ylabel("observed big-exit rate")
    axis.set_title("Calibration (10 quantile bins)")
    axis.legend(fontsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    return _save(figure, file_name)


def plot_generation_quality(real_summary: pd.DataFrame, generated_summary: pd.DataFrame,
                            file_name: str = "generation_quality.png"):
    """Both tables: one row per path with columns events_in_horizon, terminal_token, first_gap_months,
    round_log_amounts (list). Compares real test futures with generated paths."""
    figure, axes = plt.subplots(1, 4, figsize=(17, 3.8))

    real_counts = real_summary.events_in_horizon.value_counts(normalize=True).sort_index()
    generated_counts = generated_summary.events_in_horizon.value_counts(normalize=True).sort_index()
    count_index = sorted(set(real_counts.index) | set(generated_counts.index))
    width = 0.4
    axes[0].bar(np.array(count_index) - width / 2, real_counts.reindex(count_index, fill_value=0), width, label="real")
    axes[0].bar(np.array(count_index) + width / 2, generated_counts.reindex(count_index, fill_value=0), width, label="generated")
    axes[0].set_title("events within 3 years"); axes[0].legend()

    bins = np.linspace(0, 36, 25)
    axes[1].hist(real_summary.first_gap_months.dropna(), bins=bins, density=True, alpha=0.6, label="real")
    axes[1].hist(generated_summary.first_gap_months.dropna(), bins=bins, density=True, alpha=0.6, label="generated")
    axes[1].set_title("months to first event")

    real_amounts = np.concatenate([np.array(values, dtype=float) for values in real_summary.round_log_amounts] or [np.array([])])
    generated_amounts = np.concatenate([np.array(values, dtype=float) for values in generated_summary.round_log_amounts] or [np.array([])])
    amount_bins = np.linspace(4, 9, 26)
    axes[2].hist(real_amounts, bins=amount_bins, density=True, alpha=0.6, label="real")
    axes[2].hist(generated_amounts, bins=amount_bins, density=True, alpha=0.6, label="generated")
    axes[2].set_title("round size, log10 USD")

    terminal_order = ["IPO", "ACQ", "CLOSE", ""]
    terminal_labels = ["IPO", "ACQ", "CLOSE", "none"]
    real_terminal = real_summary.terminal_token.value_counts(normalize=True).reindex(terminal_order, fill_value=0)
    generated_terminal = generated_summary.terminal_token.value_counts(normalize=True).reindex(terminal_order, fill_value=0)
    positions = np.arange(len(terminal_order))
    axes[3].bar(positions - width / 2, real_terminal, width, label="real")
    axes[3].bar(positions + width / 2, generated_terminal, width, label="generated")
    axes[3].set_xticks(positions, terminal_labels); axes[3].set_yscale("log")
    axes[3].set_title("outcome within 3 years (log scale)")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return _save(figure, file_name)


def plot_what_if(scenario_probabilities: Dict[str, float], company_name: str, file_name: str = "what_if.png"):
    figure, axis = plt.subplots(figsize=(6.5, 3.2))
    names = list(scenario_probabilities)
    values = [100 * scenario_probabilities[name] for name in names]
    axis.barh(names, values, color=[MUTED_COLOR] + [HIGHLIGHT_COLOR] * (len(names) - 1))
    for position, value in enumerate(values):
        axis.text(value + 0.2, position, f"{value:.1f}%", va="center")
    axis.set_xlabel("P(big exit within 3 years), %")
    axis.set_title(f"{company_name}: conditional predictions (not causal effects)")
    axis.invert_yaxis()
    axis.spines[["top", "right"]].set_visible(False)
    return _save(figure, file_name)


def plot_portfolio_illustration(illustration: dict, portfolio_size: int = 20,
                                file_name: str = "portfolio_illustration.png"):
    """Histogram of random portfolios' realised big exits, the model's predicted distribution for its
    own picks, and vertical lines for each method's realised count."""
    figure, axis = plt.subplots(figsize=(7.5, 4))
    maximum = int(max(illustration["predicted_counts"].max(), illustration["random_counts"].max(),
                      max(illustration["realised"].values())))
    bins = np.arange(-0.5, maximum + 1.5, 1)
    axis.hist(illustration["random_counts"], bins=bins, density=True, alpha=0.5, color=MUTED_COLOR,
              label="random portfolios (realised)")
    axis.hist(illustration["predicted_counts"], bins=bins, density=True, alpha=0.5, color=HIGHLIGHT_COLOR,
              label="model top picks (predicted)")
    for line_style, (name, value) in zip(["-", "--", ":", "-."], illustration["realised"].items()):
        axis.axvline(value, color="black", linestyle=line_style, linewidth=1.2, label=f"{name}: {value:.0f} realised")
    axis.set_xlabel(f"big exits in a {portfolio_size}-company portfolio")
    axis.set_ylabel("share of simulations")
    axis.set_title("Illustration under independence (not a portfolio optimiser)")
    axis.legend(fontsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    return _save(figure, file_name)


def plot_example_paths(example_paths, company_name: str, horizon_months: float = 36.0,
                       file_name: str = "example_paths.png", transparent: bool = False, actual_events=None):
    """One row per generated path: funding rounds are circles (area ~ amount), IPO star, ACQ diamond, CLOSE cross."""
    stage_colors = {"SEED": "#9db4d6", "A": "#6f93c4", "B": "#41699f", "C": "#2c4f82", "DPLUS": "#1f3864",
                    "VENT": "#7f7f7f", "OTHER": "#b0b0b0"}
    terminal_style = {"IPO": ("*", "#d4a017", 330), "ACQ": ("D", "#2e8b57", 110), "CLOSE": ("X", "#c0392b", 130)}
    figure, axis = plt.subplots(figsize=(8.2, 0.42 * len(example_paths) + 1.9))
    generated_count = len(example_paths)
    big_exit_paths = [any(event.get("big_exit") for event in events) for events in example_paths]
    if actual_events is not None:      # the real trajectory goes in as the first row
        example_paths = [actual_events] + list(example_paths)
        big_exit_paths = [any(event.get("big_exit") for event in actual_events)] + big_exit_paths
    for row, events in enumerate(example_paths):
        if big_exit_paths[row]:
            axis.axhspan(row - 0.45, row + 0.45, color="#fff4d6", zorder=0)
        axis.hlines(row, 0, horizon_months, color="#d9dde5", linewidth=1.2, zorder=1)
        if events and events[-1]["token"] in terminal_style:
            axis.hlines(row, 0, events[-1]["month"], color="#8a94a6", linewidth=1.8, zorder=2)
        for event in events:
            if event["token"] in terminal_style:
                marker, color, size = terminal_style[event["token"]]
                axis.scatter(event["month"], row, marker=marker, s=size, color=color, zorder=3, edgecolor="white", linewidth=0.6)
            else:
                size = 30 if event["log_amount"] is None else 18 * max(event["log_amount"] - 4.5, 0.4) ** 2
                axis.scatter(event["month"], row, s=size, color=stage_colors.get(event["token"], "#888888"),
                             zorder=3, edgecolor="white", linewidth=0.6)
    from matplotlib.lines import Line2D
    legend_items = [Line2D([], [], marker="o", linestyle="", color=stage_colors[token], markersize=7,
                           label=token.replace("DPLUS", "D+")) for token in ("SEED", "A", "B", "C", "DPLUS", "VENT", "OTHER")]
    legend_items += [Line2D([], [], marker=marker, linestyle="", color=color, markersize=9 if marker != "*" else 12, label=name)
                     for name, (marker, color, _) in terminal_style.items()]
    from matplotlib.patches import Patch
    legend_items.append(Patch(facecolor="#fff4d6", edgecolor="#e6d7a8", label="big exit (IPO or acquisition >= $100M)"))
    axis.legend(handles=legend_items, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                frameon=False, fontsize=8, handletextpad=0.2, columnspacing=0.9)
    axis.set_yticks(range(len(example_paths)))
    row_labels = [f"path {index + 1}" for index in range(generated_count)]
    if actual_events is not None:
        row_labels = ["actual"] + row_labels
    axis.set_yticklabels(row_labels, fontsize=8)
    if actual_events is not None:
        axis.get_yticklabels()[0].set_fontweight("bold")
        axis.hlines(0.5, -0.5, horizon_months + 1, color="#555555", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    axis.set_xlim(-0.5, horizon_months + 1)
    axis.set_ylim(len(example_paths) - 0.4, -0.8)
    axis.set_xlabel("months after 2010-01-01")
    generated_big = sum(big_exit_paths[1:] if actual_events is not None else big_exit_paths)
    axis.set_title(f"{company_name}: {generated_count} generated paths, {generated_big} end in a big exit "
                   f"(shaded). Circle area ~ round size", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figures_dir = Path(paths.FIGURES_DIR)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / file_name, dpi=200, bbox_inches="tight", transparent=transparent)
    return figure
