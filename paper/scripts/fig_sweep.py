#!/usr/bin/env python3
"""Figures of the sweep (paper/data/throughput_vs_n.csv, extract_sweep.py): throughput_vs_n (rebuild, exact start, step at
0.1 spacings with update_cells, peak memory, against n per input) and step_vs_displacement (step rate at 128³ against
the displacement per step). Usage: fig_sweep.py [commit] (default: the newest commit in the file)."""

import csv
import os
import sys
from collections import defaultdict


from paperfig import COLOR, DATA, DOUBLE, INPUTS, LABEL, LW, MARKER, figstyle, figure, save

SIZES = [32768, 262144, 2097152, 16777216]
SIZE_LABEL = ["32³", "64³", "128³", "256³"]


def load(commit=None):
    rows = list(csv.DictReader(open(os.path.join(DATA, "throughput_vs_n.csv"))))
    commit = commit or rows[-1]["commit"]
    table = defaultdict(dict)
    for r in rows:
        if r["commit"] == commit:
            table[(r["input"], r["path"])][int(r["n"])] = r
    clocks = sorted(
        {int(c) for r in rows if r["commit"] == commit for c in r["sm_clock_MHz"].split()}
    )
    return commit, table, clocks


def clock_text(clocks):
    return (
        f"{clocks[0]} MHz"
        if len(clocks) == 1
        else f"{clocks[0]}–{clocks[-1]} MHz"
        if clocks
        else "clock ?"
    )


def throughput(commit, table, clocks):
    # the build: rebuild, exact start and its peak memory; the moving step against n is a figure of its own (step_vs_n)
    fig, axes = figure(DOUBLE, 64, ncols=3)
    against_n(
        table,
        [
            (axes[0], "rebuild", "Mcells_s_median", "(a)", 1.75),
            (axes[1], "start", "Mcells_s_median", "(b)", 1.2),
            (axes[2], "start", "bytes_per_cell", "(c)", 1.2),
        ],
    )
    axes[0].set_ylabel("rebuild, M cells/s")
    axes[1].set_ylabel("exact start, M cells/s")
    axes[2].set_ylabel("peak memory, B/cell")
    axes[0].legend(loc="upper left", ncol=2, fontsize=10, bbox_to_anchor=(0.12, 1.0))
    fig.tight_layout()
    save(fig, "throughput_vs_n", DOUBLE)


def step_vs_n(ax, table, text="(a)"):
    """The mesh update against problem size, per input, at 0.1 spacings per step."""
    against_n(table, [(ax, "step 0.1", "Mcells_s_median", text, 1.75)])
    ax.set_ylabel("mesh update, M cells/s")
    ax.legend(loc="upper left", ncol=2, fontsize=10, bbox_to_anchor=(0.12, 1.0))


def against_n(table, panels):
    """One quantity of the sweep against the number of cells, a curve per input; `room` is the headroom for a legend."""
    for ax, path, col, text, room in panels:
        top = 0
        for kind in INPUTS:
            got = table.get((kind, path), {})
            pts = [(i, float(got[n][col])) for i, n in enumerate(SIZES) if n in got and got[n][col]]
            if pts:
                ax.plot(
                    *zip(*pts),
                    color=COLOR[kind],
                    marker=MARKER[kind],
                    lw=LW,
                    ms=7,
                    label=LABEL[kind],
                )
                top = max(top, max(y for _, y in pts))
        ax.set_xticks(range(len(SIZES)), SIZE_LABEL)
        ax.set_xlim(-0.3, len(SIZES) - 0.7)
        ax.set_ylim(0, room * top if top else 1)
        ax.text(0.03, 0.96, text, transform=ax.transAxes, va="top")
        ax.set_ylabel("B/cell" if col == "bytes_per_cell" else "M cells/s")
        figstyle.decorate(ax)
        ax.xaxis.set_minor_locator(matplotlib_null())
        ax.set_xlabel("cells n")


def matplotlib_null():
    import matplotlib.ticker

    return matplotlib.ticker.NullLocator()


def displacement(ax, table, text="(b)"):
    """The mesh update at 128³ against how far the points move per step; the band is the exact start (building again)."""
    for kind in INPUTS:
        pts = sorted(
            (float(p.split()[1]), float(got[2097152]["Mcells_s_median"]))
            for (k, p), got in table.items()
            if k == kind and p.startswith("step") and 2097152 in got
        )
        if pts:
            ax.plot(
                *zip(*pts), color=COLOR[kind], marker=MARKER[kind], lw=LW, ms=7, label=LABEL[kind]
            )
    starts = [
        float(table[(k, "start")][2097152]["Mcells_s_median"])
        for k in INPUTS
        if 2097152 in table.get((k, "start"), {})
    ]
    if starts:
        ax.axhspan(min(starts), max(starts), color="0.85", zorder=0)
        ax.text(0.0105, min(starts) * 1.1, "exact start", fontsize=11, color="0.3", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("displacement per step / Δ")
    ax.set_ylabel("mesh update, M cells/s")
    ax.set_ylim(min(starts) * 0.8 if starts else None, 450)
    ax.text(0.03, 0.96, text, transform=ax.transAxes, va="top")
    figstyle.decorate(ax)


def main():
    commit, table, clocks = load(sys.argv[1] if len(sys.argv) > 1 else None)
    throughput(commit, table, clocks)


if __name__ == "__main__":
    main()
