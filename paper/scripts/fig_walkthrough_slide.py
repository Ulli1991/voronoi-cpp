#!/usr/bin/env python3
"""Slide version of the walk-through (scripts/overview_figure.py, unchanged; the paper version is fig_walkthrough.py):
16:9 at 13.33 x 7.5 in, two rows of six panels, the top row "Build" (1-6), the bottom row "Step" (7-12), the same 2D
example and numbering. Panel titles only, at least 14 pt on the slide; the code lines, the badges and the small labels
inside the drawings are dropped. Writes paper/figures/walkthrough_slide.pdf and .png. Needs g++ 15 and Kokkos (OpenMP)
for the 2D driver, as overview_figure.py; one core (run it through Slurm, not on the login node)."""
import io
import os
import sys

from paperfig import OUT, REPO
from fig_walkthrough import words

sys.path.insert(0, os.path.join(REPO, "scripts"))
import overview_figure as of  # noqa: E402

SLIDE_W, SLIDE_H = 13.33, 7.5  # inches
LEFT = 0.6  # design inches for the row labels
TITLE = 22  # design pt: 22 x (13.33 / 19.5) = 15 pt on the slide
SMALL = TITLE - 1  # text below this size inside a drawing is dropped
# the titles too long for one line at slide size, broken by hand (the others as in the paper)
BREAKS = {1: "Quantise\npositions", 2: "Morton\ncell list", 4: "All cells:\nface rings", 9: "Geometry:\nthe dual",
          10: "update_\ncells()"}
SHEET = {}
_init, _panel = of.Sheet.__init__, of.Sheet.panel


def geometry(self):
    """Row height, the height of the 16:9 sheet and the top offset of each row (design inches)."""
    rowh = self.HEAD + self.S + self.TEXT + self.GAP
    height = (6 * self.W + LEFT) * SLIDE_H / SLIDE_W
    spare = height - 2 * rowh
    return rowh, height, (spare * 0.35, spare * 0.6)  # room: 35 % above, 25 % between the rows, 40 % below


def sheet(self, rows, cols):
    """Both of overview_figure's figures draw on one sheet of two rows of six; the second Sheet() returns it."""
    if SHEET:
        self.__dict__ = SHEET["sheet"].__dict__
        return
    _init(self, rows, 6)
    rowh, self.height, tops = geometry(self)
    self.width += LEFT
    self.fig.set_size_inches(self.width, self.height)
    SHEET["sheet"] = self
    for k, label in enumerate(("Build", "Step")):
        middle = self.height - tops[k] - k * rowh - self.HEAD - self.S / 2
        self.fig.text(0.15 / self.width, middle / self.height, label, rotation=90, ha="left", va="center",
                      fontsize=TITLE + 2, fontweight="bold", color=of.INK)


def panel(self, row, col, number, title, where, body, code, window=(0, 1, 0, 1)):
    """Panel n of 12 at row (n - 1) // 6, column (n - 1) % 6: the title only, wrapped to two lines when long."""
    n = int(number)
    rowh, _, tops = geometry(self)
    r = (n - 1) // 6
    title = BREAKS.get(n, words(title))  # each title within its column at slide size
    return _panel(self, r + tops[r] / rowh, (n - 1) % 6 + LEFT / self.W, number, title, [], "", "", window)


def save(self, name):
    """Once both halves are drawn: drop the small labels inside the drawings and the legends, then the PDF scaled to
    13.33 in and the PNG at 150 dpi of the slide."""
    from pypdf import PdfReader, PdfWriter

    if name != "overview_step":
        return
    for ax in self.fig.axes:
        if ax.get_legend():
            ax.get_legend().remove()
        for a in [ax] + list(ax.child_axes):  # the drawings and their insets
            for t in list(a.texts):
                if t.get_fontsize() < SMALL:
                    t.remove()
    of.plt.rcParams["savefig.bbox"] = None  # the whole 16:9 sheet, not cropped to the drawing
    buf = io.BytesIO()
    self.fig.savefig(buf, format="pdf")
    page = PdfReader(buf).pages[0]
    page.scale_by(SLIDE_W * 72 / float(page.mediabox.width))
    writer = PdfWriter()
    writer.add_page(page)
    with open(os.path.join(OUT, "walkthrough_slide.pdf"), "wb") as f:
        writer.write(f)
    self.fig.savefig(os.path.join(OUT, "walkthrough_slide.png"), dpi=150 * SLIDE_W / self.width)
    of.plt.close(self.fig)
    print(f"walkthrough_slide: {SLIDE_W} x {float(page.mediabox.height) / 72:.2f} in, scale {SLIDE_W / self.width:.3f}")


if __name__ == "__main__":
    of.BUILD = os.path.join(REPO, "build-paper-overview")
    of.TITLE = TITLE
    of.Sheet.save = save
    of.Sheet.panel = panel
    of.Sheet.__init__ = sheet
    of.Sheet.W, of.Sheet.HEAD, of.Sheet.TEXT, of.Sheet.GAP = 3.15, 0.9, 0.02, 0.1
    of.main(sys.argv[1:])
