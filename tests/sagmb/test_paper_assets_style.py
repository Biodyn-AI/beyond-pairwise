"""Tests of the figure style and export (sagmb.paper_assets.style) and of the no-RNG rule for plotting code.

* the series palette stays distinct in greyscale: a rendered swatch converted with PIL has the computed grey
  levels, pairwise at least ``MIN_GREY_DELTA`` apart (the full Okabe-Ito palette is not, so the check bites);
* a figure whose categories collide in greyscale is refused unless a reason is given;
* ``save_figure`` writes PDF, TIF (RGB, LZW, 600 dpi, no alpha), EPS (no transparency) and the alt text,
  restores the figure, and is byte-reproducible;
* alt text (100-150 characters, not the caption), size, font-size and title rules;
* no module of ``src/sagmb/paper_assets`` (or the CLI) imports or calls a random number generator.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_style.py``
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sagmb.paper_assets import style as S

ALT = ("Line chart of rejection rate against number of donors for three tests; the pooled test stays far above "
       "the nominal level.")


def _fig(colors=S.SERIES[:3], alpha_band=True):
    fig = S.new_figure(4.0, 3.0)
    ax = fig.add_subplot()
    x = np.arange(5)
    for i, c in enumerate(colors):
        ax.plot(x, x * (i + 1), color=c, marker=S.MARKERS[i % 5], label=f"m{i}")
    if alpha_band:
        ax.fill_between(x, x - 0.5, x + 0.5, color=S.SERIES[0], alpha=0.3, linewidth=0)
    ax.axhline(1.0, **S.REFERENCE)
    ax.set_xlabel("Donors")
    ax.set_title("C1 size")
    return fig


# ----------------------------------------------------------------------------- palette
def test_series_palette_is_greyscale_distinct():
    assert len(S.SERIES) == len(S.MARKERS) == len(S.LINESTYLES) == 5
    assert S.palette_greyscale_problems() == []
    levels = sorted(S.luma(c) for c in S.SERIES)
    assert min(b - a for a, b in zip(levels, levels[1:])) >= S.MIN_GREY_DELTA
    assert 255 - levels[-1] >= S.MIN_GREY_DELTA


def test_full_okabe_ito_palette_fails_the_check():
    probs = S.palette_greyscale_problems(list(S.OKABE_ITO.values()))
    assert any("#e69f00" in p and "#56b4e9" in p for p in probs)      # orange vs sky blue


def test_rendered_grey_levels_match_luma():
    grey = S.to_greyscale(S.palette_swatch(S.SERIES))
    h, w = grey.shape
    for i, c in enumerate(S.SERIES):
        assert abs(float(grey[h // 2, int((i + 0.5) * w / len(S.SERIES))]) - S.luma(c)) <= 2.0


def test_series_kwargs():
    assert S.series(0) == {"color": S.SERIES[0], "marker": "o", "linestyle": "-"}
    with pytest.raises(ValueError):
        S.series(len(S.SERIES))


# ----------------------------------------------------------------------------- figure checks
def test_greyscale_collision_is_refused(tmp_path):
    fig = _fig(colors=(S.OI["orange"], S.OI["skyblue"]), alpha_band=False)
    assert S.greyscale_problems(fig)
    with pytest.raises(ValueError, match="grey levels"):
        S.save_figure(fig, "figX", ALT, out_dir=tmp_path)
    with pytest.raises(ValueError, match="reason"):
        S.save_figure(fig, "figX", ALT, out_dir=tmp_path, grey_exempt="ok")
    paths = S.save_figure(fig, "figX", ALT, out_dir=tmp_path, grey_exempt="series also differ by marker and dash",
                          sources=S.Provenance("paper/sagmb/figures/figX.pdf"))
    assert "greyscale check skipped: series also differ" in paths["provenance"].read_text()


def test_bands_do_not_count_as_categories():
    fig = S.new_figure(4.0, 3.0)
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], color=S.OI["yellow"])
    ax.fill_between([0, 1], [0, 0], [1, 1], color=S.OI["skyblue"], alpha=0.3, linewidth=0)
    assert S.greyscale_problems(fig) == []                  # a light band next to a yellow line is fine
    ax.plot([0, 1], [1, 0], color=S.OI["skyblue"])
    ax.fill_between([0, 1], [1, 1], [2, 2], color=S.OI["orange"], linewidth=0)
    assert S.greyscale_problems(fig)                        # an opaque orange area against a sky-blue line is not
    ax.collections[-1].set_color(S.OI["blue"])
    assert S.greyscale_problems(fig) == []


def test_alt_text_rules():
    assert S.alt_text_problems(ALT) == []
    assert S.alt_text_problems("Too short.")[0].startswith("alt text has 10 characters")
    assert S.alt_text_problems(ALT + " " + ALT)
    assert any("one line" in p for p in S.alt_text_problems(ALT[:60] + "\n" + ALT[61:]))
    assert any("LaTeX" in p for p in S.alt_text_problems(ALT.replace("rate", "$r$")))
    assert any("image of" in p for p in S.alt_text_problems("Image of " + ALT[9:]))
    assert any("repeats" in p for p in S.alt_text_problems(ALT, caption=r"\textbf{Size.} " + ALT + " More text."))
    assert S.alt_text_problems("") == ["alt text is empty"]


def test_figure_rules():
    assert S.figure_problems(_fig()) == []
    wide = S.new_figure(17.0, 5.0)
    wide.add_subplot().set_title("Size at J = 4")
    t = wide.axes[0].text(0, 0, "tiny", fontsize=5)
    probs = S.figure_problems(wide)
    assert any("width" in p for p in probs) and any("contains a number" in p for p in probs)
    assert any("5.0 pt" in p for p in probs)
    t.set_visible(False)


# ----------------------------------------------------------------------------- export
def test_save_figure_outputs(tmp_path, caplog):
    fig = _fig()
    band = [c for c in fig.axes[0].collections][0]
    with caplog.at_level(logging.WARNING):
        paths = S.save_figure(fig, "fig2_cond_sim", ALT, out_dir=tmp_path)
    assert not [r for r in caplog.records if "transparency" in r.getMessage()]
    assert set(paths) == {"pdf", "tif", "eps", "alt"} and all(p.exists() for p in paths.values())
    assert paths["pdf"].read_bytes().startswith(b"%PDF")
    assert paths["eps"].read_bytes().startswith(b"%!PS-Adobe-3.0 EPSF-3.0")
    assert paths["alt"].read_text() == ALT + "\n"
    assert S.tif_problems(paths["tif"]) == []
    with Image.open(paths["tif"]) as im:
        assert im.mode == "RGB" and im.info["compression"] == "tiff_lzw"
        assert tuple(round(float(d)) for d in im.info["dpi"]) == (600, 600)
        assert abs(im.size[0] - 4.0 / 2.54 * 600) <= 2
    assert band.get_alpha() == pytest.approx(0.3)            # the figure is restored after saving


def test_opaque_flattens_and_restores():
    fig = _fig()
    assert S.transparency_problems(fig)
    before = fig.axes[0].collections[0].get_facecolors().copy()
    with S.opaque(fig):
        assert S.transparency_problems(fig) == []
        face = fig.axes[0].collections[0].get_facecolors()[0]
        assert face[3] == 1.0 and np.allclose(face[:3], S.over_white((*before[0][:3], 0.3)))
    assert np.allclose(fig.axes[0].collections[0].get_facecolors(), before)


def test_outputs_are_byte_reproducible(tmp_path):
    a = S.save_figure(_fig(), "figR", ALT, out_dir=tmp_path / "a")
    b = S.save_figure(_fig(), "figR", ALT, out_dir=tmp_path / "b")
    for k in ("pdf", "eps", "tif"):
        assert a[k].read_bytes() == b[k].read_bytes(), k


def test_bad_names_and_alt_text_write_nothing(tmp_path):
    with pytest.raises(ValueError, match="figure name"):
        S.save_figure(_fig(), "fig 2", ALT, out_dir=tmp_path)
    with pytest.raises(ValueError, match="alt text"):
        S.save_figure(_fig(), "fig2", "short", out_dir=tmp_path)
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


def test_write_float(tmp_path):
    p = S.write_float("fig2_cond_sim", r"\textbf{C1 size.} Rejection rates.", "fig:cond-sim", S.HALF_W,
                      out_dir=tmp_path)
    tx = p.read_text()
    assert "\\includegraphics[width=0.49\\textwidth]{fig2_cond_sim.pdf}" in tx and "\\label{fig:cond-sim}" in tx
    with pytest.raises(ValueError, match="LaTeX-safe"):
        S.write_float("f", "50% done", "fig:f", S.FULL_W, out_dir=tmp_path)
    with pytest.raises(ValueError, match="fig:"):
        S.write_float("f", "Fine.", "tab:f", S.FULL_W, out_dir=tmp_path)


def test_style_fonts_and_geometry():
    from matplotlib.font_manager import FontProperties, findfont
    S.apply_style()
    assert "STIX" in Path(findfont(FontProperties(family="serif"))).name
    assert S.TEXT_WIDTH_CM == 16.0 and S.FULL_W == pytest.approx(16.0 / 2.54)


def test_jitter_is_deterministic():
    j = S.jitter(8, 0.4)
    assert j == S.jitter(8, 0.4) and len(set(j)) == 8 and all(-0.2 <= x < 0.2 for x in j)


# ----------------------------------------------------------------------------- no RNG in plotting code
RNG_MODULES = ("random", "secrets", "numpy.random")
RNG_ATTRS = {"random", "default_rng", "RandomState", "Generator", "rng", "seed_for", "rvs", "shuffle", "permutation"}
RNG_OWNERS = {"np", "numpy", "common", "scipy", "stats"}


def rng_uses(source: str) -> list[str]:
    """Imports of a random number generator, and calls of np.random / common.rng / .rvs, in a module."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name in RNG_MODULES or a.name.startswith("numpy.random")]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in RNG_MODULES or mod.startswith("numpy.random"):
                out.append(mod)
            out += [f"{mod}.{a.name}" for a in node.names if a.name in RNG_ATTRS or
                    (mod == "numpy" and a.name == "random")]
        elif isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else None
            if node.attr == "rvs" or (owner in RNG_OWNERS and node.attr in RNG_ATTRS):
                out.append(f"{ast.unparse(node.value)}.{node.attr}")
    return out


def test_rng_scanner_catches_offenders():
    assert rng_uses("import random\nfrom numpy.random import default_rng\nimport numpy as np\nnp.random.seed(1)\n") \
        == ["random", "numpy.random", "numpy.random.default_rng", "np.random"]
    assert rng_uses("from ..common import rng\n") == ["common.rng"]
    assert rng_uses("from .. import common\nx = common.rng('a')\n") == ["common.rng"]
    assert rng_uses("from scipy import stats\nx = stats.norm.rvs(size=3)\n") == ["stats.norm.rvs"]
    assert rng_uses("import numpy as np\nx = np.arange(3)\n") == []


def test_paper_assets_import_no_rng():
    pkg = Path(S.__file__).parent
    files = sorted(pkg.glob("*.py")) + [pkg.parent / "make_paper_assets.py"]
    assert len(files) >= 8
    bad = {f.name: u for f in files if (u := rng_uses(f.read_text()))}
    assert bad == {}, bad
