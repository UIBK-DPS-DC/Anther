"""New figures only; share the paper's palette, typography and export helper."""

import re
import subprocess
from pathlib import Path

import numpy as np

from .model import ROOT
from plot_style import FONT_SIZE, IEEE_COLUMN_WIDTH, apply_clean_style, plt, save_figure, tab10

SERIES = {
    "static_a": ("Static A", "#707070", "o"),
    "static_c": ("Static C", tab10(1), "s"),
    "static_b": ("Static B", tab10(2), "v"),
    "anther_abc": ("Anther A/B/C", tab10(0), "D"),
    "anther_ac": ("Anther A/C", tab10(4), "^"),
}


def curve(ax, rows, xkey, metric, policy, factor=1, percentage=False):
    selected = sorted([r for r in rows if r["policy"] == policy and r[f"{metric}_mean"] is not None], key=lambda r: r[xkey])
    if not selected:
        return
    label, color, marker = SERIES[policy]
    x = np.array([r[xkey] for r in selected])
    mean = np.array([r[f"{metric}_mean"] for r in selected]) * factor
    lo = np.array([r[f"{metric}_ci95_low"] for r in selected]) * factor
    hi = np.array([r[f"{metric}_ci95_high"] for r in selected]) * factor
    if ax.get_yscale() == "log":
        lo = np.maximum(lo, np.maximum(1e-9, mean * 0.01))
    if percentage:
        lo, hi = np.maximum(0, lo), np.minimum(100, hi)
    ax.plot(x, mean, marker=marker, color=color, label=label, linewidth=1.1, markersize=3)
    ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0)


def plot_results(summary, config, destination):
    destination = Path(destination)
    for regime in config["regimes"]:
        rows = [r for r in summary if r["regime"] == regime["name"] and r["per"] == 0.1]
        fig, axes = plt.subplots(2, 2)
        axes = axes.ravel()
        specifications = [
            ("latency_p95_s", "P95 completion (h)", 1 / 3600, True),
            ("energy_mean_j", "Energy / node (J)", 1, True),
            ("feasibility_rate", "Deadline + budget (%)", 100, False),
            ("gateway_duty_budget_utilization", "DL budget used (%)", 100, False),
        ]
        for ax, (metric, ylabel, factor, logarithmic) in zip(axes, specifications):
            ax.set_xscale("log")
            if logarithmic:
                ax.set_yscale("log")
            else:
                ax.set_ylim(-3, 103)
            for policy in config["policies"]:
                curve(ax, rows, "fleet_size", metric, policy, factor, percentage=not logarithmic)
            ax.set_xlabel("Fleet size, N")
            ax.set_ylabel(ylabel)
            ax.set_xticks(config["fleet_sizes"], labels=[str(n) for n in config["fleet_sizes"]])
            apply_clean_style(ax)
        if any(r["delivery_success_rate_mean"] < 1 for r in rows):
            days = config["horizon_s"] / 86400
            axes[0].text(0.03, 0.97, f"Unfinished transfers are right-censored at {days:g} days.",
                         transform=axes[0].transAxes, va="top", bbox={"facecolor": "white"})
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(config["policies"]),
                   frameon=False, bbox_to_anchor=(0.5, 0))
        filename = "fleet_scaling_comparison.pdf" if regime["name"] == "nominal" else f"fleet_scaling_{regime['name']}.pdf"
        save_figure(fig, destination / filename, layout="single")
        plt.close(fig)
    rows = [r for r in summary if r["regime"] == "nominal" and r["fleet_size"] == config["per_plot_fleet_size"]]
    fig, axes = plt.subplots(1, 2)
    for ax, metric, ylabel, factor in zip(axes, ("latency_p95_s", "energy_per_delivered_j"),
                                          ("P95 completion (h)", "Energy / delivered (J)"), (1 / 3600, 1)):
        ax.set_yscale("log")
        for policy in config["policies"]:
            curve(ax, rows, "per", metric, policy, factor)
        ax.set_xlabel("Packet error rate (%)")
        ax.set_xticks(config["pers"], labels=[f"{100*p:g}" for p in config["pers"]])
        ax.set_ylabel(ylabel)
        apply_clean_style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0))
    save_figure(fig, destination / "per_sensitivity_comparison.pdf")
    plt.close(fig)


def latex_check(output, plots):
    output, plots = Path(output).resolve(), Path(plots).resolve()
    source = r"""\documentclass[journal]{IEEEtran}
\usepackage{graphicx}
\begin{document}
\title{Fleet/PER figure integration check}\author{Anther experiment}\maketitle
\typeout{FLEET_COLUMN_WIDTH=\the\columnwidth}
\typeout{FLEET_TEXT_WIDTH=\the\textwidth}
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{PERPDF}
\caption{PER sensitivity at N=NNODES. Shaded bands are 95\% Student-t confidence intervals across independent trials.}
\end{figure}
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{FLEETPDF}
\caption{Fleet scaling at PER=0.10: latency, energy, joint feasibility and gateway data duty-budget utilization.}
\end{figure}
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{PRESSUREPDF}
\caption{The same experiment with half the gateway downlink budget reserved for background traffic. Unfinished transfers are right-censored at HORIZONDAYS days.}
\end{figure}
\clearpage
\end{document}
"""
    source = source.replace("PERPDF", (plots / "per_sensitivity_comparison.pdf").as_posix())
    source = source.replace("FLEETPDF", (plots / "fleet_scaling_comparison.pdf").as_posix())
    source = source.replace("PRESSUREPDF", (plots / "fleet_scaling_gateway_pressure.pdf").as_posix())
    import json
    config = json.loads((output / "config.resolved.json").read_text())
    source = source.replace("NNODES", str(config["per_plot_fleet_size"]))
    source = source.replace("HORIZONDAYS", f"{config['horizon_s']/86400:g}")
    (output / "latex_smoke.tex").write_text(source)
    for _ in range(2):
        result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "latex_smoke.tex"],
                                cwd=output, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"IEEEtran compilation failed:\n{result.stdout}")
    log = (output / "latex_smoke.log").read_text(errors="replace")
    bad = [line for line in log.splitlines() if "Overfull" in line or "LaTeX Warning" in line]
    if bad:
        raise RuntimeError("IEEEtran layout warnings: " + "\n".join(bad))
    from pypdf import PdfReader
    widths = {}
    for name, width in (("fleet_scaling_comparison.pdf", IEEE_COLUMN_WIDTH), ("fleet_scaling_gateway_pressure.pdf", IEEE_COLUMN_WIDTH),
                        ("per_sensitivity_comparison.pdf", IEEE_COLUMN_WIDTH)):
        page = PdfReader(plots / name).pages[0]
        measured = float(page.mediabox.width) / 72
        if abs(measured - width) > 1e-5:
            raise AssertionError((name, measured, width))
        sizes = {float(value) for value in re.findall(rb"/\S+\s+([0-9.]+)\s+Tf\b", page.get_contents().get_data())}
        if FONT_SIZE not in sizes:
            raise AssertionError((name, sizes))
        widths[name] = measured
    return {"passed": True, "pdf_width_inches": widths,
            "column_width_tex": re.search(r"FLEET_COLUMN_WIDTH=(.*)", log).group(1),
            "text_width_tex": re.search(r"FLEET_TEXT_WIDTH=(.*)", log).group(1),
            "layout_warnings": bad, "compiled_pdf": "latex_smoke.pdf"}
