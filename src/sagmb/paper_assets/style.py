"""Figure style, page geometry, provenance and figure export for the SAGMB manuscript assets.

Adapted from subproject 24 ``src/r2/paper_assets/style.py`` (geometry, fonts, Okabe-Ito palette, provenance,
figure floats); new here: a greyscale-legibility check, transparency flattening, and :func:`save_figure`, which
writes every figure in the formats SAGMB accepts plus an alt-text sidecar.

Plotting code uses this module as follows::

    from sagmb.paper_assets import style as S
    fig = S.new_figure(S.FULL_W_CM, 6.0)              # Agg figure, style applied, no pyplot state
    ax = fig.add_subplot()
    for i, (key, df) in enumerate(groups):
        ax.plot(df.x, df.y, **S.series(i), label=key)
    S.save_figure(fig, "fig2_cond_sim", alt_text="...100-150 characters...", caption=caption)

``save_figure`` writes into ``paper/sagmb/figures/``:

* ``<name>.pdf``  vector, for the LaTeX manuscript (TrueType fonts embedded, no creation date);
* ``<name>.tif``  RGB raster, LZW, 600 dpi, no alpha channel (SAGMB: TIF/EPS/JPG, >= 300 dpi);
* ``<name>.eps``  vector, no transparency;
* ``<name>_alt.txt`` the alt text (De Gruyter accessibility guide: 100-150 characters, not the caption);
* ``<name>_provenance.txt`` the source CSVs, when a :class:`Provenance` is given.

All three images are drawn from the same flattened figure: semi-transparent colours are replaced by their
blend over white before saving, so the EPS (which cannot hold transparency), the PDF and the TIF are identical
and what the greyscale check sees is what is printed.  Output is byte-reproducible (fixed
``SOURCE_DATE_EPOCH``, no PDF creation date).

Greyscale legibility (SAGMB: figures must stay legible in black and white): :data:`SERIES` is an ordered subset
of the Okabe-Ito palette whose grey levels (ITU-R 601 luma, as PIL's ``convert("L")``) differ pairwise by at
least :data:`MIN_GREY_DELTA`; :func:`series` pairs each colour with its own marker and dash pattern.
:func:`palette_greyscale_problems` renders a swatch figure, converts it to greyscale and checks the measured
levels; :func:`greyscale_problems` checks the categorical colours actually drawn in a figure, and
``save_figure`` refuses a figure that fails it unless ``grey_exempt`` gives a written reason.

Plotting modules must not draw random numbers (``tests/sagmb/test_paper_assets_style.py`` scans this package
for RNG imports); use :func:`jitter` for deterministic strip-plot offsets.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from .. import common

# ----------------------------------------------------------------------------- paths
# Read at call time (tests point them at temporary directories).
TABLES = common.TABLES                 # analysis CSVs (read-only here)
PAPER = common.PAPER                   # paper/sagmb
REPORTS = common.REPORTS               # outputs/sagmb/reports (not in git)


def tab_dir() -> Path:
    return Path(PAPER) / "tables"


def fig_dir() -> Path:
    return Path(PAPER) / "figures"


# ----------------------------------------------------------------------------- geometry
# A4 (21.0 x 29.7 cm) with 2.5 cm margins on all sides (SAGMB Instructions).
CM = 1.0 / 2.54
TEXT_WIDTH_CM = 21.0 - 2 * 2.5         # 16.0 cm
TEXT_HEIGHT_CM = 29.7 - 2 * 2.5        # 24.7 cm
FULL_W_CM = TEXT_WIDTH_CM
HALF_W_CM = 7.8                        # two figures side by side with a 0.4 cm gap
MAX_H_CM = 21.0                        # leaves room for a caption on the page
FULL_W = FULL_W_CM * CM                # inches
HALF_W = HALF_W_CM * CM
MAX_H = MAX_H_CM * CM
DPI_TIF = 600
MIN_FONT_PT = 6.0                      # smallest legible size at print scale

FONT_SIZES = {"base": 8.0, "small": 7.0, "label": 8.0, "title": 8.5, "panel": 9.0}
# STIX is a Times-compatible serif that ships with matplotlib (identical output on every machine); the
# manuscript is set in Times (mathptmx).
SERIF = ["STIXGeneral", "STIX Two Text", "Times New Roman", "Times", "DejaVu Serif"]

# ----------------------------------------------------------------------------- palette
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",        # bluish green
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",       # reddish purple
    "grey": "#999999",
}
OI = OKABE_ITO
# Categorical series, in order of use: grey levels 87, 119, 158, 0, 213 (pairwise >= 32 apart, and >= 42 from
# the white background).  Orange, green, purple and grey are not in the series because their grey levels
# coincide with those of skyblue, vermillion or each other; use them only for single reference marks.
SERIES_KEYS = ("blue", "vermillion", "skyblue", "black", "yellow")
SERIES = tuple(OI[k] for k in SERIES_KEYS)
MARKERS = ("o", "s", "^", "D", "v")
LINESTYLES = ("-", "--", "-.", (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1)))
# Null / nominal-level reference lines: thin, sparsely dotted black (black is a series colour, so a reference
# line never adds a grey level of its own).
REFERENCE = {"color": OI["black"], "linestyle": (0, (1, 2)), "linewidth": 0.6}
SEQUENTIAL_CMAP = "cividis"            # colour-blind safe, lightness monotone (greyscale legible)
MIN_GREY_DELTA = 30.0                  # minimum grey-level difference (0-255) between categorical colours


def series(i: int) -> dict:
    """Matplotlib keyword arguments of categorical series ``i``: colour, marker and dash pattern."""
    if not 0 <= i < len(SERIES):
        raise ValueError(f"only {len(SERIES)} greyscale-distinct series colours; split the panel or use facets")
    return {"color": SERIES[i], "marker": MARKERS[i], "linestyle": LINESTYLES[i]}


def to_rgba(c) -> tuple[float, float, float, float]:
    from matplotlib.colors import to_rgba as _to_rgba
    return tuple(float(x) for x in _to_rgba(c))


def over_white(c) -> tuple[float, float, float]:
    """Opaque RGB of colour ``c`` (alpha included) drawn over a white background."""
    r, g, b, a = to_rgba(c)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def luma(c) -> float:
    """Grey level 0-255 of colour ``c`` over white, as PIL's ``convert("L")`` (ITU-R 601-2 luma)."""
    r, g, b = over_white(c)
    return 255.0 * (0.299 * r + 0.587 * g + 0.114 * b)


def grey_pair_problems(colors, min_delta: float = MIN_GREY_DELTA, levels: dict | None = None) -> list[str]:
    """Pairs of distinct colours whose grey levels differ by less than ``min_delta``."""
    uniq = {}
    for c in colors:
        key = tuple(round(x, 3) for x in over_white(c))
        uniq.setdefault(key, c)
    lv = levels or {k: luma(c) for k, c in uniq.items()}
    out = []
    for (k1, c1), (k2, c2) in combinations(uniq.items(), 2):
        d = abs(lv[k1] - lv[k2])
        if d < min_delta:
            out.append(f"colours {_hex(c1)} and {_hex(c2)} differ by {d:.0f} grey levels (< {min_delta:g})")
    return out


def _hex(c) -> str:
    from matplotlib.colors import to_hex
    return to_hex(c, keep_alpha=True)


# ----------------------------------------------------------------------------- matplotlib setup
def apply_style() -> None:
    """Set the rcParams of print figures (serif Times-like font, small sizes, no transparency defaults)."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "stix",
        "font.size": FONT_SIZES["base"],
        "axes.titlesize": FONT_SIZES["title"],
        "axes.labelsize": FONT_SIZES["label"],
        "xtick.labelsize": FONT_SIZES["small"],
        "ytick.labelsize": FONT_SIZES["small"],
        "legend.fontsize": FONT_SIZES["small"],
        "legend.frameon": False,
        "legend.framealpha": 1.0,
        "legend.handlelength": 1.8,
        "axes.prop_cycle": cycler(color=list(SERIES), linestyle=list(LINESTYLES)),
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.titlepad": 3.0,
        "axes.labelpad": 2.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "errorbar.capsize": 0,
        "image.cmap": SEQUENTIAL_CMAP,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": DPI_TIF,
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "figure.facecolor": "white",
        "figure.dpi": 100,
    })


def new_figure(width_cm: float = FULL_W_CM, height_cm: float = 6.0, **kw):
    """A ``matplotlib.figure.Figure`` on an Agg canvas (no pyplot, no GUI) with the style applied."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    apply_style()
    kw.setdefault("layout", "constrained")
    fig = Figure(figsize=(width_cm * CM, height_cm * CM), **kw)
    FigureCanvasAgg(fig)
    return fig


def panel_label(ax, letter: str, dx: float = -0.12, dy: float = 1.02) -> None:
    """Bold panel letter ("A", "B", ...) at the top left of ``ax``."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=FONT_SIZES["panel"], fontweight="bold",
            va="bottom", ha="left")


def jitter(n: int, width: float = 0.5) -> list[float]:
    """Deterministic offsets in [-width/2, width/2) for ``n`` points (base-2 van der Corput sequence)."""
    out = []
    for i in range(1, n + 1):
        x, f, k = 0.0, 0.5, i
        while k:
            x += f * (k & 1)
            k >>= 1
            f /= 2
        out.append((x - 0.5) * width)
    return out


# ----------------------------------------------------------------------------- greyscale checks
def to_greyscale(fig, dpi: int = 100):
    """Render ``fig`` (over white) and convert it to an 8-bit greyscale array with PIL (``convert("L")``)."""
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", transparent=False)
    buf.seek(0)
    img = Image.open(buf)
    img.load()
    return np.asarray(_flatten_image(img).convert("L"))


def palette_swatch(colors=SERIES):
    """A figure with one filled square per colour, left to right (for the greyscale check)."""
    from matplotlib.patches import Rectangle

    fig = new_figure(2.0 * len(colors), 2.0, layout=None)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(0, len(colors))
    ax.set_ylim(0, 1)
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=c, edgecolor="none", linewidth=0))
    return fig


def palette_greyscale_problems(colors=SERIES, min_delta: float = MIN_GREY_DELTA) -> list[str]:
    """Render a swatch of ``colors``, convert it to greyscale and check the measured grey levels.

    Problems: a measured level that is more than 2 off the computed luma (the conversion is not the one
    assumed), a pair of colours closer than ``min_delta``, or a colour closer than ``min_delta`` to white."""
    grey = to_greyscale(palette_swatch(colors))
    h, w = grey.shape
    out, levels = [], {}
    for i, c in enumerate(colors):
        measured = float(grey[h // 2, int((i + 0.5) * w / len(colors))])
        key = tuple(round(x, 3) for x in over_white(c))
        levels[key] = measured
        if abs(measured - luma(c)) > 2.0:
            out.append(f"{_hex(c)}: rendered grey level {measured:.0f}, expected {luma(c):.0f}")
        if 255.0 - measured < min_delta:
            out.append(f"{_hex(c)}: grey level {measured:.0f} too close to the white background")
    return out + grey_pair_problems(colors, min_delta, levels)


def categorical_colors(fig) -> list:
    """Colours of the data artists of ``fig`` that encode categories: lines and markers, patches (bars), and
    opaque single-colour collections (scatter, error bars).  Skipped: colour-mapped artists (images, meshes,
    scatter with ``c=values``), semi-transparent fills (confidence bands: their category is the line they
    shade), axes backgrounds, invisible and white elements."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    out = []

    def add(c):
        rgba = to_rgba(c)
        if rgba[3] > 0 and luma(rgba) < 250.0:
            out.append(rgba)

    for ax in fig.axes:
        for a in ax.get_children():
            if not a.get_visible():
                continue
            if isinstance(a, Line2D):
                if a.get_linestyle() not in ("None", "none", "", " "):
                    add(a.get_color())
                if a.get_marker() not in (None, "None", "none", "", " "):
                    add(a.get_markerfacecolor())
                    add(a.get_markeredgecolor())
            elif isinstance(a, Patch) and a is not ax.patch and not _is_spine_or_frame(a):
                add(a.get_facecolor())
            elif isinstance(a, Collection):
                fc = a.get_facecolors()
                if a.get_array() is not None or (len(fc) == 1 and fc[0][3] < 1.0 and fc[0][3] > 0.0):
                    continue
                for col in (fc, a.get_edgecolors()):
                    if len(col) == 1:
                        add(col[0])
    return out


def _is_spine_or_frame(a) -> bool:
    from matplotlib.spines import Spine
    return isinstance(a, Spine)


def greyscale_problems(fig, min_delta: float = MIN_GREY_DELTA) -> list[str]:
    """Categorical colours of ``fig`` whose grey levels are closer than ``min_delta``."""
    return grey_pair_problems(categorical_colors(fig), min_delta)


# ----------------------------------------------------------------------------- transparency
def _artists(fig):
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    return fig.findobj(match=lambda o: isinstance(o, (Line2D, Patch, Collection, Text, AxesImage)))


def _partial(c) -> bool:
    a = to_rgba(c)[3]
    return 0.0 < a < 1.0


def transparency_problems(fig) -> list[str]:
    """Artists of ``fig`` drawn with partial transparency (0 < alpha < 1)."""
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    out = []
    for a in _artists(fig):
        al = a.get_alpha()
        bad = al is not None and 0.0 < al < 1.0
        if isinstance(a, Line2D):
            bad |= any(_partial(c) for c in (a.get_color(), a.get_markerfacecolor(), a.get_markeredgecolor()))
        elif isinstance(a, Patch):
            bad |= _partial(a.get_facecolor()) or _partial(a.get_edgecolor())
        elif isinstance(a, Collection):
            bad |= any(_partial(c) for c in list(a.get_facecolors()) + list(a.get_edgecolors()))
        elif isinstance(a, Text):
            bad |= _partial(a.get_color())
        elif isinstance(a, AxesImage):
            pass
        if bad:
            out.append(f"{type(a).__name__} {a.get_label() or a.get_gid() or ''}".strip())
    return out


@contextmanager
def opaque(fig):
    """Temporarily replace every partially transparent colour of ``fig`` by its blend over white.

    Fully transparent colours (``"none"``) stay transparent; a partially transparent image cannot be blended
    and raises.  The original colours and alphas are restored on exit."""
    import numpy as np
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    def blend(c, alpha=None):
        r, g, b, a = to_rgba(c)
        if alpha is not None and a > 0:
            a = alpha                  # an artist alpha replaces the colour alpha (matplotlib semantics)
        if a <= 0.0:
            return (r, g, b, 0.0)
        return (*over_white((r, g, b, a)), 1.0)

    undo = []
    try:
        for a in _artists(fig):
            al = a.get_alpha()
            al = None if al is None or al >= 1.0 else float(al)
            if isinstance(a, Line2D):
                old = (a.get_color(), a.get_markerfacecolor(), a.get_markeredgecolor(), a.get_alpha())
                a.set_alpha(None)
                a.set_color(blend(old[0], al))
                a.set_markerfacecolor(blend(old[1], al))
                a.set_markeredgecolor(blend(old[2], al))
                undo.append(lambda a=a, o=old: (a.set_color(o[0]), a.set_markerfacecolor(o[1]),
                                                a.set_markeredgecolor(o[2]), a.set_alpha(o[3])))
            elif isinstance(a, Patch):
                old = (a.get_facecolor(), a.get_edgecolor(), a.get_alpha())
                a.set_alpha(None)
                a.set_facecolor(blend(old[0]))
                a.set_edgecolor(blend(old[1]))
                undo.append(lambda a=a, o=old: (a.set_facecolor(o[0]), a.set_edgecolor(o[1]), a.set_alpha(o[2])))
            elif isinstance(a, Collection):
                a.update_scalarmappable()
                old = (np.array(a.get_facecolors()), np.array(a.get_edgecolors()), a.get_alpha(), a.get_array())
                a.set_array(None)
                a.set_alpha(None)
                a.set_facecolor([blend(c) for c in old[0]] if len(old[0]) else "none")
                a.set_edgecolor([blend(c) for c in old[1]] if len(old[1]) else "none")
                undo.append(lambda a=a, o=old: (a.set_facecolor(o[0]), a.set_edgecolor(o[1]),
                                                a.set_alpha(o[2]), a.set_array(o[3])))
            elif isinstance(a, Text):
                old = (a.get_color(), a.get_alpha())
                a.set_alpha(None)
                a.set_color(blend(old[0], al))
                undo.append(lambda a=a, o=old: (a.set_color(o[0]), a.set_alpha(o[1])))
            elif isinstance(a, AxesImage) and al is not None:
                raise ValueError("a partially transparent image cannot be flattened; draw it opaque")
        yield fig
    finally:
        for u in reversed(undo):
            u()


def _flatten_image(img):
    """PIL image composited over white, RGB."""
    from PIL import Image

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


# ----------------------------------------------------------------------------- figure checks
_NUM_IN_TITLE = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")


def alt_text_problems(alt_text: str, caption: str | None = None) -> list[str]:
    """Reasons why ``alt_text`` is not acceptable alt text (De Gruyter: 100-150 characters, not the caption)."""
    out = []
    if not isinstance(alt_text, str) or not alt_text.strip():
        return ["alt text is empty"]
    n = len(alt_text)
    if not 100 <= n <= 150:
        out.append(f"alt text has {n} characters (100-150 required)")
    if alt_text != alt_text.strip() or "\n" in alt_text or "  " in alt_text:
        out.append("alt text must be one line without leading, trailing or double spaces")
    if re.search(r"[\\${}]", alt_text):
        out.append("alt text contains LaTeX markup")
    if re.match(r"(?i)(image|picture|graphic|figure|photo) of\b", alt_text):
        out.append("alt text starts with 'image of' or similar")
    if caption:
        norm = lambda s: re.sub(r"\s+", " ", re.sub(r"\\[A-Za-z]+|[{}$~]", " ", s)).strip().lower()  # noqa: E731
        if norm(alt_text) in norm(caption):
            out.append("alt text repeats the caption")
    return out


def figure_problems(fig) -> list[str]:
    """Size, font-size and title rules of a print figure."""
    out = []
    w, h = fig.get_size_inches()
    if w > FULL_W + 1e-3:
        out.append(f"width {w / CM:.2f} cm exceeds the text width {FULL_W_CM:.1f} cm")
    if h > MAX_H + 1e-3:
        out.append(f"height {h / CM:.2f} cm exceeds {MAX_H_CM:.1f} cm")
    from matplotlib.text import Text
    for t in fig.findobj(match=Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT_PT - 1e-9:
            out.append(f"text {t.get_text()[:30]!r} at {t.get_fontsize():.1f} pt (< {MIN_FONT_PT:g} pt)")
    titles = [fig._suptitle.get_text()] if getattr(fig, "_suptitle", None) is not None else []
    for ax in fig.axes:
        titles += [ax.get_title(loc) for loc in ("left", "center", "right")]
    for t in titles:
        if t and _NUM_IN_TITLE.search(t):
            out.append(f"title {t!r} contains a number (titles carry no numbers)")
    return out


# ----------------------------------------------------------------------------- export
SOURCE_DATE_EPOCH = "1798243200"       # fixed timestamp in PDF/EPS headers (2026-12-26), for reproducible bytes
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@contextmanager
def _fixed_date():
    old = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = old


def tif_problems(path: Path, dpi: int = DPI_TIF) -> list[str]:
    """Check a TIF file: RGB, no alpha, LZW compression, ``dpi`` resolution."""
    from PIL import Image

    out = []
    with Image.open(path) as im:
        if im.mode != "RGB":
            out.append(f"{path.name}: mode {im.mode} (RGB required, no alpha)")
        if im.info.get("compression") != "tiff_lzw":
            out.append(f"{path.name}: compression {im.info.get('compression')!r} (tiff_lzw required)")
        res = im.info.get("dpi")
        if not res or any(abs(float(r) - dpi) > 0.5 for r in res):
            out.append(f"{path.name}: resolution {res} (needs {dpi} dpi)")
    return out


def save_figure(fig, name: str, alt_text: str, *, caption: str | None = None, out_dir: Path | None = None,
                dpi: int = DPI_TIF, sources: "Provenance | None" = None, grey_exempt: str | None = None) -> dict:
    """Write ``<name>.pdf``, ``<name>.tif``, ``<name>.eps`` and ``<name>_alt.txt`` (see the module docstring).

    Raises ``ValueError`` (before writing anything) if the name, the alt text, the figure size, font sizes,
    titles or greyscale legibility fail their checks.  ``grey_exempt`` skips the greyscale check and must say
    why the categories stay distinguishable in black and white (for example "series also differ by marker").
    Returns ``{kind: path}``."""
    if not _NAME.match(name):
        raise ValueError(f"figure name {name!r}: letters, digits and underscores, starting with a letter")
    probs = alt_text_problems(alt_text, caption) + figure_problems(fig)
    if grey_exempt is None:
        probs += greyscale_problems(fig)
    elif len(grey_exempt.strip()) < 10:
        raise ValueError("grey_exempt needs a written reason")
    if probs:
        raise ValueError(f"figure {name}: " + "; ".join(probs))
    from PIL import Image

    out = Path(out_dir) if out_dir is not None else fig_dir()
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{name}{ext}" for k, ext in
             (("pdf", ".pdf"), ("tif", ".tif"), ("eps", ".eps"), ("alt", "_alt.txt"))}
    with _fixed_date(), opaque(fig):
        left = transparency_problems(fig)
        if left:
            raise ValueError(f"figure {name}: transparency left after flattening: {left}")
        fig.savefig(paths["pdf"], format="pdf", facecolor="white", metadata={"CreationDate": None})
        fig.savefig(paths["eps"], format="eps", facecolor="white")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white", transparent=False)
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        _flatten_image(im).save(paths["tif"], format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    tp = tif_problems(paths["tif"], dpi)
    if tp:
        raise ValueError("; ".join(tp))
    if not paths["eps"].read_bytes().startswith(b"%!PS-Adobe-3.0 EPSF-3.0"):
        raise ValueError(f"{paths['eps'].name}: not an EPS file")
    paths["alt"].write_text(alt_text + "\n")
    if sources is not None:
        paths["provenance"] = out / f"{name}_provenance.txt"
        lines = sources.lines()
        if grey_exempt is not None:
            lines.append(f"greyscale check skipped: {grey_exempt}")
        paths["provenance"].write_text("\n".join(lines) + "\n")
    return paths


# ----------------------------------------------------------------------------- provenance
def short_sha(path: Path, n: int = 12) -> str:
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return h[:n]


@dataclass
class Provenance:
    """The CSV files (and row filters) a generated asset was built from.

    The lines name each CSV of ``data/sagmb/tables/`` with the first 12 hex digits of its SHA-256, so a
    regenerated asset is byte-identical when its inputs are (no timestamps)."""

    asset: str
    sources: dict = field(default_factory=dict)   # csv name -> list of filter strings

    def read(self, name: str, filt: str | None = None, **kw):
        import pandas as pd
        name = name if name.endswith(".csv") else name + ".csv"
        df = pd.read_csv(Path(TABLES) / name, **kw)
        self.note(name, filt)
        return df

    def note(self, csv_name: str, filt: str | None = None) -> None:
        lst = self.sources.setdefault(csv_name, [])
        if filt and filt not in lst:
            lst.append(filt)

    def lines(self) -> list[str]:
        out = [f"provenance: {self.asset} generated by src/sagmb/paper_assets from data/sagmb/tables/"]
        for name, filts in self.sources.items():
            f = "; ".join(filts) if filts else "all rows"
            p = Path(TABLES) / name
            sha = f" (sha256 {short_sha(p)})" if p.exists() else " (missing)"
            out.append(f"  {name}{sha}: {f}")
        return out

    def tex_comment(self) -> str:
        return "\n".join("% " + ln for ln in self.lines()) + "\n"


# ----------------------------------------------------------------------------- LaTeX helpers
def latex_text_problems(s: str) -> list[str]:
    """Reasons why ``s`` is not LaTeX-safe text (caption, wording macro): non-ASCII characters, an unescaped
    %, unbalanced $ or braces, Python artefacts (nan, None, inf)."""
    out = []
    bad = sorted({ch for ch in s if ord(ch) > 127})
    if bad:
        out.append("non-ASCII characters: " + " ".join(bad))
    if re.search(r"(?<!\\)%", s):
        out.append("unescaped %")
    if len(re.findall(r"(?<!\\)\$", s)) % 2:
        out.append("unbalanced $")
    depth = 0
    for i, ch in enumerate(s):
        if ch in "{}" and i and s[i - 1] == "\\":
            continue
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth < 0:
            break
    if depth != 0:
        out.append("unbalanced braces")
    if re.search(r"\bnan\b|\bNone\b|\binf\b", s):
        out.append("nan/None/inf in the text")
    return out


def write_float(name: str, caption: str, label: str, width_in: float, prov: Provenance | None = None,
                out_dir: Path | None = None, placement: str = "tbp") -> Path:
    """Write ``<name>_float.tex``: a ``figure`` float including ``<name>.pdf`` at its printed width, with the
    caption and ``label`` (``fig:...``)."""
    probs = latex_text_problems(caption)
    if probs:
        raise ValueError(f"{name}: caption is not LaTeX-safe: {'; '.join(probs)}")
    if not label.startswith("fig:"):
        raise ValueError(f"{name}: figure labels start with 'fig:'")
    frac = width_in / FULL_W
    width = "\\textwidth" if frac >= 0.985 else f"{frac:.2f}\\textwidth"
    out = Path(out_dir) if out_dir is not None else fig_dir()
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}_float.tex"
    lines = ["% generated by src/sagmb/paper_assets (make_paper_assets.py figures); do not edit by hand"]
    if prov is not None:
        lines += ["% " + ln for ln in prov.lines()]
    lines += [f"\\begin{{figure}}[{placement}]", "  \\centering", f"  \\includegraphics[width={width}]{{{name}.pdf}}",
              f"  \\caption{{{caption.strip()}}}", f"  \\label{{{label}}}", "\\end{figure}"]
    p.write_text("\n".join(lines) + "\n")
    return p


def fmt_sig(x, sig: int = 2) -> str:
    """Number with ``sig`` significant digits (plain text, no exponent)."""
    x = float(x)
    if x == 0:
        return "0"
    mag = int(math.floor(math.log10(abs(x))))
    digits = max(sig - 1 - mag, 0)
    return f"{x:.{digits}f}"
