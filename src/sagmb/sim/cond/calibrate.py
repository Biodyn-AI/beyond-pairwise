"""Calibration of the C1 simulator, run once before any replicate: genes, latent heterogeneity, reachability.

Everything is written to and read from one table, ``sim_cond_calibration.csv`` (quantity, value, source,
derivation), so that the generator, the truths and the summary tables read the same numbers
(``sim.cond_sequencing`` step 0; ``sim.cond_metrics``).

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_generator`` (:func:`solve_gene`, :func:`gene_rows`): for each gene of the pair, sigma_g and m_g so that
  the detection probability P(Y > 0) equals its target d_g and the pooled within-unit reliability (``cond.estimands``
  E6: the within-unit variance of lambda over the within-unit variance of Y / s, each averaged over donors) equals
  its target R_g, by 40-node Gauss-Hermite quadrature and bisection on sigma_g in [0.1, 3] (a target outside the
  reachable range takes the nearer bound and is flagged); a scenario that sets another detection solves m for it and
  keeps the calibrated sigma: the low and high pairs, factors (i) and (iv) of ``sim.cond_s1``, the base detection
  0.3 of ``sim.cond_s6``, the zero-inflated and gamma arms of ``sim.cond_misspec`` and the detection pairs of
  ``sim.cond_dvar``.
* ``sim.cond_taucal`` (:func:`tau_rows`): tau_lat by bisection on [0, 1.5], tolerance 0.005 on tau, on the
  common-random-number stream ``sim.cond.taucal.<target id>`` (500 donors of one state, each with two units of
  10,000 cells that share the donor's effects), so that the covariance over donors of the two units' scale-O z
  equals tau^2; tau_b^2 from a unit of the same donor in a second state, tau_u^2 = tau^2 - tau_b^2; a tau outside
  the values reached on [0, 1.5] runs at the bound, with its realised value; tau_run of the run arm in the same way,
  from half the covariance over 500 units of the run-1-minus-run-2 difference of z on two independent 5,000-cell
  sets per run.
* ``sim.cond_truth`` (:func:`reach_rows`): before any bisection of an effect size, the scale-O delta at the largest
  latent effect allowed (|rho_1| = 0.95) at the cell's detection pair; below the target at the median pair, the cell
  runs at the high pair; below it there too, the cell is recorded as unreachable; the attenuation ceiling at the
  low, median and high pairs.
* ``sim.cond_s0`` to ``sim.cond_dvar`` (:func:`params`): the parameters of each cell-level design cell.

The design values (:class:`Values`) come from ``sagmb.sim.cond.inputs`` through :func:`load_values`; a test passes
a small hand-made set.  :func:`run` makes the three steps; :func:`write` and :func:`read` store the table.

Quantities of the table: the design values under the names of the inputs module (``S``, ``sd_lib``, ``sd_eta``,
``d_TF``, ``pair.<name>.<gene>``, ``s1.depth.largest``, ``comp.plasma_cell.beta_a``, ...) and ``run.shares.<iii>``;
``sigma.<gene>`` and ``m.<variant>.<gene>`` with the implied ``det.<variant>.<gene>`` and ``R.<variant>.<gene>``;
``taucal.<target id>.<tau_lat, tau, tau_b, tau_u, floor, ceiling, bound, trials, mean_z>`` and, for the run arm,
``<tau_run_lat, tau_run, floor, ceiling, bound, trials>``; ``reach.ceiling.tau=<tau>.<pair>``,
``reach.<truth stream id>.max.<pair>`` and, per cell, ``reach.<cell key>.<high, unreachable>``.  The truths of the
cells are added under ``truth.<cell key>`` by ``sagmb.sim.cond.truth``.

Readings, where the texts are silent: the normals that enter a detection only through their sum (eps, the log
library, alpha, eta) are integrated by one 40-node rule over the sum, and the lognormal moments of the reliability
take their closed forms; the low and high pairs keep the sigma solved at the median pair; in the gamma arm the
gamma factor is integrated in closed form and the 40-node rule runs over the normal part; a bisection of tau stops
at the first trial whose realised tau is within 0.005 of the target; the third calibration unit of a donor is drawn
after the first two units of every donor, and tau_b^2 is floored at 0 and capped at tau^2; the calibration units of
tau_run carry the run mean shifts, as the run arm does; the block of D-var has no donor effect, so its m is solved
for the detection of the block itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim import labels
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G

GENES = ("TF", "target")
COLUMNS = ["quantity", "value", "source", "derivation"]
TABLE = "sim_cond_calibration.csv"
GH_NODES = 40
SIGMA_RANGE = (0.1, 3.0)                # bisection range of sigma_g
TAU_LAT_RANGE = (0.0, 1.5)              # bisection range of tau_lat and of tau_run,lat
TAU_TOL = 0.005                         # tolerance on tau
RHO_MAX = 0.95                          # the largest latent effect allowed: |rho_1| = 0.95
S1_DETECTION = (0.5, 0.1)               # sim.cond_s1 (i): TF detection in state 1 and in states 2-4
S2_SHIFTS = (0.5, 1.0, 2.0)             # sim.cond_s2: Delta_mix
S6_DETECTION = 0.3                      # sim.cond_s6: base detection of every gene
S6_SHIFT = 1.0                          # sim.cond_s6: Delta_ab and the marker shift
S3_RHO0 = 0.3
S4A_TARGETS = (0.15, 0.05)              # sim.cond_s4a cell B: scale-O delta_1 of its non-null edges
S4A_RHO_MAX = math.sqrt(0.95 - 0.3 ** 2)   # beta_a1 at beta_a1^2 + beta_a2^2 = 0.95 with the other edge at 0.3
COMP_STATES = ("plasma_cell", "B_cell")    # state 1 and states 2-4 of the compositional arm
CAL, GIVEN = "calibration", "given"
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(GH_NODES)
GH_W = GH_W / math.sqrt(2.0 * math.pi)  # E f(Z) = sum_i GH_W[i] f(GH_X[i]) for Z ~ N(0, 1)

# targets of sim.cond_taucal: (tau, rho0, detection pair), values typed as the key types them
TAU_TARGETS = (tuple((tau, rho0, pair) for tau in (0.05, 0.10, 0.20) for rho0 in (0, 0.3)
                     for pair in ("median", "low"))
               + ((0.05, 0.6, "median"),) + tuple((0.05, rho0, "s6") for rho0 in (0, 0.3)))
TAU_ZERO = tuple((0, rho0, pair) for rho0 in (0, 0.3) for pair in ("median", "low"))   # tau = 0: tau_lat = 0
TAU_RUN_TARGETS = (0.02, 0.05)
TAU_RUN_BASE = (0.05, 0.3, "median")    # tau, rho0 and pair of the run arm


@dataclass(frozen=True)
class Sizes:
    """Sizes of the calibration and truth runs (``sim.cond_taucal``, ``sim.cond_truth``); a test passes smaller
    ones."""
    tau_donors: int = 500
    tau_cells: int = 10_000
    run_cells: int = 5_000
    truth_donors: int = 200
    truth_donors_max: int = 3_200
    truth_cells: int = 10_000
    truth_se: float = 0.002


SIZES = Sizes()


def row(quantity: str, value, derivation: str, source: str = CAL) -> dict:
    """A row of the table."""
    return {"quantity": quantity, "value": float(value), "source": source, "derivation": derivation}


def _token(v) -> str:
    return labels.value_token(v)


# ----------------------------------------------------------------------------
# Design values
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Values:
    """The design values that the calibration starts from (``sagmb.sim.cond.inputs``).

    ``d`` and ``R``: detection and reliability targets (TF, target); ``pairs``: the detection pairs median, low
    and high; ``depth`` and ``sd_lib_range``: (largest, smallest) state depth and library spread of
    ``sim.cond_s1`` (ii) and (iii); ``beta``: the Beta laws of the dominant share in state 1 and in states 2-4;
    ``run_shares``: the largest-run shares of the run arm; ``notes``: quantity -> (source, derivation) of the
    inputs, kept in the table; ``extra``: further rows of the inputs that the table keeps (quantiles, counts).
    """
    S: float
    sd_lib: float
    sd_eta: float
    d: tuple[float, float]
    R: tuple[float, float]
    pairs: dict
    depth: tuple[float, float]
    sd_lib_range: tuple[float, float]
    beta: tuple[tuple[float, float], tuple[float, float]]
    run_shares: tuple
    notes: dict = field(default_factory=dict)
    extra: tuple = ()

    def rows(self) -> list[dict]:
        """The values as rows of the table, under the quantity names of the inputs module."""
        q = [("S", self.S), ("sd_lib", self.sd_lib), ("sd_eta", self.sd_eta)]
        q += [(f"d_{g}", v) for g, v in zip(GENES, self.d)] + [(f"R_{g}", v) for g, v in zip(GENES, self.R)]
        q += [(f"pair.{name}.{g}", v) for name in ("median", "low", "high") for g, v in zip(GENES, self.pairs[name])]
        q += [("s1.depth.largest", self.depth[0]), ("s1.depth.smallest", self.depth[1]),
              ("s1.sd_lib.largest", self.sd_lib_range[0]), ("s1.sd_lib.smallest", self.sd_lib_range[1])]
        q += [(f"comp.{state}.beta_{ab}", v) for state, law in zip(COMP_STATES, self.beta)
              for ab, v in zip("ab", law)]
        out = []
        for name, v in q:
            source, derivation = self.notes.get(name, (GIVEN, "design value passed to the calibration"))
            out.append(row(name, v, derivation, source))
        source, derivation = self.notes.get("run.shares", (GIVEN, "largest-run share of the run arm"))
        width = len(str(len(self.run_shares) - 1))
        out += [row(f"run.shares.{i:0{width}d}", v, derivation, source) for i, v in enumerate(self.run_shares)]
        return out + [dict(x) for x in self.extra]


def load_values(src=None) -> Values:
    """The design values of the real design, from the stored one-gene and design quantities
    (``sagmb.sim.cond.inputs``: :func:`generator_inputs`, :func:`s1_inputs`, :func:`compositional_inputs`,
    :func:`run_shares`); their sources and derivations are kept."""
    from sagmb.sim.cond import inputs as I
    src = src or I.sources()
    g, s1, comp, runs = I.generator_inputs(src), I.s1_inputs(src), I.compositional_inputs(src), I.run_shares(src)
    t = g.targets
    rows = g.rows() + s1.rows() + comp.rows() + runs.rows()
    notes = {x["quantity"]: (x["source"], x["derivation"]) for x in rows}
    notes["run.shares"] = (I.T_RUNS, "largest-run share of in-cap cells of a 10x 3' label block of the immune "
                                     "analysis states with in-cap cells in >= 2 runs (sorted)")
    values = Values(S=g.S, sd_lib=g.sd_lib, sd_eta=g.sd_eta, d=(t.d_tf, t.d_target), R=(t.r_tf, t.r_target),
                    pairs=dict(t.pairs), depth=(s1.depth_largest, s1.depth_smallest),
                    sd_lib_range=(s1.sd_lib_largest, s1.sd_lib_smallest),
                    beta=tuple(tuple(comp.beta[s]) for s in I.COMPOSITIONAL_STATES),
                    run_shares=tuple(float(x) for x in runs.shares), notes=notes)
    named = {x["quantity"] for x in values.rows()}
    return replace(values, extra=tuple(x for x in rows if x["quantity"] not in named))


# ----------------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------------


class Calibration:
    """The calibration table: ``rows`` (a DataFrame with the columns quantity, value, source, derivation) and the
    value of a quantity by ``calibration[quantity]``."""

    def __init__(self, rows) -> None:
        self.rows = pd.DataFrame(rows, columns=COLUMNS).reset_index(drop=True)
        if self.rows["quantity"].duplicated().any():
            twice = sorted(self.rows["quantity"][self.rows["quantity"].duplicated()].unique())
            raise ValueError(f"quantities given twice: {twice[:5]}")
        self._values = dict(zip(self.rows["quantity"], self.rows["value"].astype(float)))

    def __getitem__(self, quantity: str) -> float:
        try:
            return self._values[quantity]
        except KeyError:
            raise KeyError(f"the calibration table has no quantity {quantity!r}") from None

    def __contains__(self, quantity: str) -> bool:
        return quantity in self._values

    def get(self, quantity: str, default=None):
        return self._values.get(quantity, default)

    def add(self, rows) -> "Calibration":
        """A table with ``rows`` (dicts or a DataFrame) added; a quantity already present takes the new row."""
        new = pd.DataFrame(rows, columns=COLUMNS)
        if new.empty:
            return self
        old = self.rows[~self.rows["quantity"].isin(set(new["quantity"]))]
        return Calibration(new if old.empty else pd.concat([old, new], ignore_index=True))

    def pair(self, name: str) -> tuple[float, float]:
        """The detection pair ``name`` (median, low or high): (d_TF, d_target)."""
        return self[f"pair.{name}.TF"], self[f"pair.{name}.target"]

    def run_shares(self) -> np.ndarray:
        """The largest-run shares of the run arm, in the order of the table."""
        q = self.rows["quantity"]
        return self.rows["value"][q.str.startswith("run.shares.")].to_numpy(float)

    def tau(self, tau, rho0, pair: str = "median") -> dict:
        """The tau calibration of (tau, rho0, pair): tau_lat, the realised tau, tau_b and tau_u.  A (tau, rho0,
        pair) that is not a target uses the target with the same tau and rho0 at the median pair."""
        for name in (pair, "median"):
            key = f"taucal.{tau_id(tau, rho0, name)}"
            if f"{key}.tau_lat" in self:
                return {x: self[f"{key}.{x}"] for x in ("tau_lat", "tau", "tau_b", "tau_u")} | {"target": name}
        raise KeyError(f"no tau calibration for tau = {tau}, rho0 = {rho0} at the pair {pair!r} or the median pair")

    def tau_run(self, tau_run) -> dict:
        """The tau_run calibration of the run arm: tau_run_lat and the realised tau_run."""
        key = f"taucal.{tau_run_id(tau_run)}"
        return {x: self[f"{key}.{x}"] for x in ("tau_run_lat", "tau_run")}


def write(calibration: Calibration, path) -> Path:
    """Write the table as CSV (values with 17 significant digits, so that :func:`read` returns them exactly)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    calibration.rows.to_csv(path, index=False, float_format="%.17g", na_rep="nan", lineterminator="\n")
    return path


def read(path) -> Calibration:
    """The table written by :func:`write`."""
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    t["value"] = t["value"].astype(float)               # parsed by Python's float: the exact value written
    return Calibration(t)


def cell_key(cell) -> str:
    """The name of a design cell in the table: its cell label without the leading ``sim.cond.``."""
    return cell.stem[len("sim.cond."):]


# ----------------------------------------------------------------------------
# Gene calibration (sim.cond_generator)
# ----------------------------------------------------------------------------


def detection(m: float, sigma: float, S: float, sd_rest: float, zero_p: float = 0.0, gamma: bool = False) -> float:
    """P(Y > 0) of a gene with log-mean ``m`` and latent SD ``sigma`` at depth ``S``, by the 40-node rule.

    The log of the Poisson mean is log S + m + sigma eps + (the log library about log S) + alpha, a normal variable
    with SD sqrt(sigma^2 + sd_rest^2); ``sd_rest`` is the SD of the part other than sigma eps (within-unit log
    library, eta and alpha; without donor effects the within-unit log library alone).  ``gamma``: the latent factor
    is the gamma factor of ``sim.cond_misspec`` (b), whose Laplace transform (1 + t / k)^-k is exact, and the rule
    runs over the normal part.  ``zero_p``: each count is set to 0 with this probability (a).
    """
    centre = math.log(S) + m
    if gamma:
        k = 1.0 / math.expm1(sigma * sigma)
        zero = np.exp(-k * np.log1p(np.exp(centre + sd_rest * GH_X) / k))
    else:
        zero = np.exp(-np.exp(centre + math.sqrt(sigma * sigma + sd_rest * sd_rest) * GH_X))
    return (1.0 - zero_p) * (1.0 - float(GH_W @ zero))


def reliability(m: float, sigma: float, S: float, sd_lib: float, sd_eta: float, sd_alpha: float = G.SD_ALPHA) -> float:
    """The pooled within-unit reliability of ``cond.estimands`` E6 under the generator: the within-unit variance of
    lambda = exp(L) over the within-unit variance of Y / s, each averaged over donors.

    Within a unit Var(Y / s) = Var(lambda) + E(lambda) E(1 / s); averaged over donors,
    Var(lambda) = exp(2 m + 2 sd_alpha^2 + sigma^2) (exp(sigma^2) - 1) and
    E(lambda) E(1 / s) = exp(m + sigma^2 / 2 + sd_alpha^2 / 2) exp(-log S + sd_lib^2 / 2 + sd_eta^2 / 2):
    the lognormal moments, which the quadrature of the key approximates, in closed form.
    """
    s2 = sigma * sigma
    signal = math.exp(2.0 * m + 2.0 * sd_alpha ** 2 + s2) * math.expm1(s2)
    noise = math.exp(m + s2 / 2.0 + sd_alpha ** 2 / 2.0 - math.log(S) + (sd_lib ** 2 + sd_eta ** 2) / 2.0)
    return signal / (signal + noise)


def solve_m(d: float, sigma: float, S: float, sd_rest: float, zero_p: float = 0.0, gamma: bool = False) -> float:
    """The log-mean m at which :func:`detection` equals ``d`` (bisection; the detection increases with m)."""
    if not 0.0 < d < 1.0 - zero_p:
        raise ValueError(f"a detection target must lie in (0, {1.0 - zero_p}), not {d}")
    lo, hi = -80.0, 40.0
    while hi - lo > 1e-13:
        mid = 0.5 * (lo + hi)
        if detection(mid, sigma, S, sd_rest, zero_p, gamma) < d:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_gene(d: float, R: float, S: float, sd_lib: float, sd_eta: float,
               sd_alpha: float = G.SD_ALPHA) -> tuple[float, float, int]:
    """``(sigma, m, bound)`` of a gene with detection target ``d`` and reliability target ``R``: bisection on sigma
    in [0.1, 3], m solved for the detection at each trial sigma (the reliability increases with sigma at a fixed
    detection).  ``bound`` is -1 or 1 when R lies below or above the reachable range and sigma takes that bound
    (flagged), 0 otherwise."""
    sd_rest = math.sqrt(sd_lib ** 2 + sd_eta ** 2 + sd_alpha ** 2)

    def at(sigma: float) -> tuple[float, float]:
        m = solve_m(d, sigma, S, sd_rest)
        return m, reliability(m, sigma, S, sd_lib, sd_eta, sd_alpha)

    lo, hi = SIGMA_RANGE
    (m_lo, r_lo), (m_hi, r_hi) = at(lo), at(hi)
    if R <= r_lo:
        return lo, m_lo, -1
    if R >= r_hi:
        return hi, m_hi, 1
    while hi - lo > 1e-12:
        mid = 0.5 * (lo + hi)
        if at(mid)[1] < R:
            lo = mid
        else:
            hi = mid
    sigma = 0.5 * (lo + hi)
    return sigma, at(sigma)[0], 0


def dvar_key(gene: str, d: float) -> str:
    """The quantity of the D-var log-mean of a gene at detection ``d``."""
    return f"m.dvar.{_token(float(d))}.{gene}"


def gene_rows(values: Values) -> list[dict]:
    """The rows of the gene calibration: sigma_g and m_g at the median pair, and the m of every variant that a
    scenario key sets, each with the detection and (for the Poisson-lognormal variants) the reliability it implies."""
    v = values
    sd_rest = math.sqrt(v.sd_lib ** 2 + v.sd_eta ** 2 + G.SD_ALPHA ** 2)
    out = []

    def variant(name, g, m, sigma, how, S=v.S, sd_lib=v.sd_lib, solved=True, **arm):
        rest = math.sqrt(sd_lib ** 2 + v.sd_eta ** 2 + G.SD_ALPHA ** 2)
        if solved:
            out.append(row(f"m.{name}.{g}", m, how))
        out.append(row(f"det.{name}.{g}", detection(m, sigma, S, rest, **arm), f"detection implied by {name}"))
        if not arm:
            out.append(row(f"R.{name}.{g}", reliability(m, sigma, S, sd_lib, v.sd_eta),
                           f"pooled within-unit reliability implied by {name}"))

    for i, g in enumerate(GENES):
        sigma, m, bound = solve_gene(v.d[i], v.R[i], v.S, v.sd_lib, v.sd_eta)
        out.append(row(f"sigma.{g}", sigma, f"bisection on [0.1, 3] so that the reliability equals R_{g} at the "
                                            f"detection d_{g} (40-node Gauss-Hermite)"))
        out.append(row(f"sigma.{g}.bound", bound, "1 or -1 when the reliability target lies above or below the "
                                                  "range reachable on [0.1, 3] and sigma takes that bound"))
        variant("median", g, m, sigma, f"log-mean at which the detection equals d_{g}")
        for name in ("low", "high"):
            d = v.pairs[name][i]
            variant(name, g, solve_m(d, sigma, v.S, sd_rest), sigma,
                    f"log-mean at the {name} pair (detection {d}), calibrated sigma kept")
        if g == "TF":                                   # S1 (i): TF detection 0.5 in state 1, 0.1 in states 2-4
            for where, d in zip(("state1", "other"), S1_DETECTION):
                variant(f"s1_i.{where}", g, solve_m(d, sigma, v.S, sd_rest), sigma,
                        f"sim.cond_s1 (i): log-mean at detection {d}, calibrated sigma kept")
        for where, depth, spread in zip(("state1", "other"), v.depth, v.sd_lib_range):
            variant(f"s1_ii.{where}", g, m, sigma, "", S=depth, solved=False)           # the detection follows
            variant(f"s1_iii.{where}", g, m, sigma, "", sd_lib=spread, solved=False)
        variant("s1_iv.state1", g, solve_m(v.d[i], 2.0 * sigma, v.S, sd_rest), 2.0 * sigma,
                f"sim.cond_s1 (iv): log-mean at 2 sigma that keeps the detection d_{g}")
        for shift in S2_SHIFTS:
            variant(f"s2.Delta_mix={_token(shift)}", g, m + shift, sigma, "", solved=False)
        m6 = solve_m(S6_DETECTION, sigma, v.S, sd_rest)
        variant("s6", g, m6, sigma, f"sim.cond_s6: log-mean at the base detection {S6_DETECTION}")
        variant("s6.shifted", g, m6 + S6_SHIFT, sigma, "", solved=False)
        variant("zip", g, solve_m(v.d[i], sigma, v.S, sd_rest, zero_p=G.ZERO_P), sigma,
                f"sim.cond_misspec (a): log-mean at which the detection, zeros included, equals d_{g}",
                zero_p=G.ZERO_P)
        variant("gamma", g, solve_m(v.d[i], sigma, v.S, sd_rest, gamma=True), sigma,
                f"sim.cond_misspec (b): log-mean at which the detection under gamma latent rates equals d_{g}",
                gamma=True)
        out.append(row(f"gamma.k.{g}", 1.0 / math.expm1(sigma * sigma), "shape 1 / (exp(sigma^2) - 1) of the gamma "
                                                                        "factor"))
        fixed = {d[i] for d in D.DVAR_PAIRS if not isinstance(d, str)}
        for d in sorted(fixed | {v.pairs["low"][i], v.pairs["median"][i]}):
            out.append(row(dvar_key(g, d), solve_m(d, sigma, v.S, v.sd_lib),
                           f"sim.cond_dvar: log-mean at which a block without donor effects has detection {d}"))
    return out


# ----------------------------------------------------------------------------
# Tau calibration (sim.cond_taucal)
# ----------------------------------------------------------------------------


def tau_id(tau, rho0, pair: str) -> str:
    """The id of a tau target: ``tau=<tau>,rho0=<rho0>,pair=<median, low or s6>`` in the grammar of
    ``sim.streams``."""
    return labels.cell_id((("tau", tau), ("rho0", rho0), ("pair", pair)))


def tau_run_id(tau_run) -> str:
    """The id of a tau_run target of the run arm: ``tau_run=<tau_run>,rho0=0.3,pair=median``."""
    return labels.cell_id((("tau_run", tau_run), ("rho0", TAU_RUN_BASE[1]), ("pair", TAU_RUN_BASE[2])))


def tau_label(target_id: str) -> str:
    """The common-random-number stream of a target: ``sim.cond.taucal.<target id>``."""
    return labels.sub("sim.cond.taucal", target_id)


def pair_law(cal: Calibration, pair: str, rho: float, tau_lat: float) -> G.Law:
    """The law of a unit of the generator at a detection pair (median, low, high, or s6 for the S6 base
    detection) with latent correlation ``rho``."""
    return G.Law(m=(cal[f"m.{pair}.TF"], cal[f"m.{pair}.target"]), sigma=(cal["sigma.TF"], cal["sigma.target"]),
                 rho=float(rho), S=cal["S"], sd_lib=cal["sd_lib"], sd_eta=cal["sd_eta"], tau_lat=float(tau_lat))


def _z(law: G.Law, donor: tuple, cells: tuple, cache: dict | None, key, **how) -> float:
    """Scale-O z of one calibration unit; the rest of its library, which no trial value changes, is kept in
    ``cache`` under ``key``."""
    scratch = {} if cache is None else cache.setdefault(key, {})
    z = G.unit_z(*G.crn_counts(law, donor, cells, scratch=scratch, **how))[0]
    for k, x in list(scratch.items()):
        scratch[k] = x.astype(np.float32, copy=False)   # counts are whole numbers below 2^24
    return z


def donor_units(label: str, law: G.Law, n_donors: int, n_cells: int, third: bool = False,
                cache: dict | None = None) -> np.ndarray:
    """Scale-O z of the calibration units of ``sim.cond_taucal`` on the stream ``label``: array (n_donors, 2), two
    units per donor that share the donor's effects alpha, eta, b and u and have independent cells.

    ``third``: only the third unit of each donor, array (n_donors,): a unit of the donor in a second state (shared
    alpha, eta and b, its own u, identical marginals), drawn after the first two units of every donor.  The draws
    do not depend on ``law``, so every trial value sees the same random numbers.
    """
    rng = common.rng(label)
    z = np.empty((n_donors, 2))
    donors = []
    for d in range(n_donors):
        donors.append(G.crn_donor(rng))
        for i in range(2):
            cells = G.crn_cells(rng, n_cells)
            if not third:
                z[d, i] = _z(law, donors[d], cells, cache, (d, i))
    if not third:
        return z
    out = np.empty(n_donors)
    for d, donor in enumerate(donors):
        t = math.atanh(law.rho) + law.tau_lat * (donor[0][3] + rng.standard_normal()) / G.SQRT2
        out[d] = _z(law, donor, G.crn_cells(rng, n_cells), cache, (d, 2), t=t)
    return out


def run_units(label: str, law: G.Law, tau_run_lat: float, n_units: int, n_cells: int,
              sd_shift: float = G.SD_RUN_SHIFT, cache: dict | None = None) -> np.ndarray:
    """The run-1-minus-run-2 differences of the scale-O z of the tau_run calibration units: array (n_units, 2), one
    column per cell set.  Each unit has the effects of a donor-state (alpha, eta, b, u) and two 10X runs, each with
    its latent h_r ~ N(0, tau_run_lat^2) and its mean shifts of the two log-rates; each run has two independent
    sets of ``n_cells`` cells (drawn in the order run 1 set 1, run 1 set 2, run 2 set 1, run 2 set 2)."""
    rng = common.rng(label)
    z = np.empty((n_units, 2, 2))
    for d in range(n_units):
        donor = G.crn_donor(rng)
        zd = donor[0]
        t0 = math.atanh(law.rho) + law.tau_lat * (zd[3] + zd[4]) / G.SQRT2
        for run in range(2):
            how = {"t": t0 + tau_run_lat * zd[6 + run], "shift": (sd_shift * zd[8 + run], sd_shift * zd[10 + run])}
            for part in range(2):
                z[d, run, part] = _z(law, donor, G.crn_cells(rng, n_cells), cache, (d, run, part), **how)
    return z[:, 0] - z[:, 1]


def _cov(x, y) -> float:
    return float(np.cov(x, y)[0, 1])


def bisect_tau(f, target: float, lo: float = TAU_LAT_RANGE[0], hi: float = TAU_LAT_RANGE[1],
               tol: float = TAU_TOL) -> dict:
    """Bisection of a latent SD ``x`` on [lo, hi] so that ``f(x)`` equals ``target``.

    ``f`` is evaluated at both bounds first: a target at or below f(lo) runs at lo and one at or above f(hi) at hi
    (``bound`` -1 or 1).  Otherwise the first trial whose value is within ``tol`` of the target is taken.  Returns
    x, its value, the values at the bounds (``floor``, ``ceiling``), ``bound`` and the number of evaluations.
    """
    floor, ceiling = f(lo), f(hi)
    out = {"floor": floor, "ceiling": ceiling, "trials": 2}
    if target <= floor:
        return out | {"x": lo, "value": floor, "bound": -1}
    if target >= ceiling:
        return out | {"x": hi, "value": ceiling, "bound": 1}
    while True:
        mid = 0.5 * (lo + hi)
        value = f(mid)
        out["trials"] += 1
        if abs(value - target) <= tol or hi - lo < 1e-9:
            return out | {"x": mid, "value": value, "bound": 0}
        if value < target:
            lo = mid
        else:
            hi = mid


def tau_rows(cal: Calibration, sizes: Sizes = SIZES, targets=TAU_TARGETS, zero=TAU_ZERO,
             run_targets=TAU_RUN_TARGETS) -> list[dict]:
    """The rows of ``sim.cond_taucal``: for each target (tau, rho0, pair) the solved tau_lat with the realised
    tau, tau_b and tau_u and the values at the bounds; for tau = 0, tau_lat = 0 with its realised tau; for the run
    arm, tau_run_lat with the realised tau_run (tau_run = 0: its realised value at tau_run_lat = 0)."""
    out = []
    done = {}
    for tau, rho0, pair in tuple(targets) + tuple(zero):
        tid = tau_id(tau, rho0, pair)
        label, key = tau_label(tid), f"taucal.{tid}"
        seen, cache = {}, {}

        def realised(x: float) -> float:
            seen[x] = donor_units(label, pair_law(cal, pair, rho0, x), sizes.tau_donors, sizes.tau_cells, cache=cache)
            return math.sqrt(max(_cov(seen[x][:, 0], seen[x][:, 1]), 0.0))

        if tau == 0:
            sol = {"x": 0.0, "value": realised(0.0), "bound": 0, "trials": 1}
        else:
            sol = bisect_tau(realised, float(tau))
        law = pair_law(cal, pair, rho0, sol["x"])
        third = donor_units(label, law, sizes.tau_donors, sizes.tau_cells, third=True, cache=cache)
        tau2 = sol["value"] ** 2
        tau_b2 = min(max(_cov(seen[sol["x"]][:, 0], third), 0.0), tau2)
        how = (f"stream {label}: {sizes.tau_donors} donors, two units of {sizes.tau_cells} cells per donor, "
               "scale-O z")
        out += [row(f"{key}.tau_lat", sol["x"], f"{how}; bisection on [0, 1.5], tolerance {TAU_TOL} on tau"
                    if tau else "tau = 0 means tau_lat = 0"),
                row(f"{key}.tau", sol["value"], f"{how}; realised tau, sqrt of the covariance over donors of the "
                                                "two units' z, at tau_lat"),
                row(f"{key}.tau_b", math.sqrt(tau_b2), "sqrt of the covariance of a unit with a unit of the donor "
                                                       "in a second state (floored at 0, capped at tau^2)"),
                row(f"{key}.tau_u", math.sqrt(tau2 - tau_b2), "sqrt(tau^2 - tau_b^2)"),
                row(f"{key}.bound", sol["bound"], "-1 or 1 when the target lies below the value at tau_lat = 0 or "
                                                  "above the value at 1.5 and runs at that bound"),
                row(f"{key}.trials", sol["trials"], "evaluations of the realised tau"),
                row(f"{key}.mean_z", float(seen[sol["x"]].mean()), "mean scale-O z of the calibration units")]
        if tau:
            out += [row(f"{key}.floor", sol["floor"], "realised tau at tau_lat = 0"),
                    row(f"{key}.ceiling", sol["ceiling"], "realised tau at tau_lat = 1.5")]
        done[(tau, rho0, pair)] = sol["x"]
    if not run_targets:
        return out
    tau, rho0, pair = TAU_RUN_BASE
    base = done.get(TAU_RUN_BASE)
    base = cal.tau(tau, rho0, pair)["tau_lat"] if base is None else base
    law = pair_law(cal, pair, rho0, base)
    for tau_run in (0,) + tuple(run_targets):
        tid = tau_run_id(tau_run)
        label, key = tau_label(tid), f"taucal.{tid}"
        cache = {}

        def realised_run(x: float) -> float:
            d = run_units(label, law, x, sizes.tau_donors, sizes.run_cells, cache=cache)
            return math.sqrt(max(_cov(d[:, 0], d[:, 1]) / 2.0, 0.0))

        if tau_run == 0:
            sol = {"x": 0.0, "value": realised_run(0.0), "bound": 0, "trials": 1}
        else:
            sol = bisect_tau(realised_run, float(tau_run))
        how = (f"stream {label}: {sizes.tau_donors} units of two runs, two sets of {sizes.run_cells} cells per run, "
               f"at tau_lat = {base!r}")
        out += [row(f"{key}.tau_run_lat", sol["x"], f"{how}; bisection on [0, 1.5], tolerance {TAU_TOL}"
                    if tau_run else "tau_run = 0 means tau_run,lat = 0"),
                row(f"{key}.tau_run", sol["value"], f"{how}; realised tau_run, sqrt of half the covariance over "
                                                    "units of the run-1-minus-run-2 difference of z on the two sets"),
                row(f"{key}.bound", sol["bound"], "-1 or 1 when the target runs at a bound of [0, 1.5]"),
                row(f"{key}.trials", sol["trials"], "evaluations of the realised tau_run")]
        if tau_run:
            out += [row(f"{key}.floor", sol["floor"], "realised tau_run at tau_run,lat = 0 (run mean shifts alone)"),
                    row(f"{key}.ceiling", sol["ceiling"], "realised tau_run at tau_run,lat = 1.5")]
    return out


# ----------------------------------------------------------------------------
# Reachability of the effect sizes stated on scale O (sim.cond_truth)
# ----------------------------------------------------------------------------


def reach_rows(cal: Calibration, sizes: Sizes = SIZES, cells=None, ceiling_taus=(0.05, 0.10),
               s4a: bool = True) -> list[dict]:
    """The reachability rows of ``sim.cond_truth``: per truth stream of S3 the scale-O delta_1 at |rho_1| = 0.95
    from rho0 = 0.3 at the median pair (and at the high pair where a target needs it), per cell the pair it runs at
    (``high`` 0 or 1) and whether it is unreachable; the attenuation ceiling at the low, median and high pairs;
    and the same check for the two effect sizes of cell B of S4a (bound beta_a1^2 + beta_a2^2 = 0.95 with the other
    edge of the target at 0.3; its bisection belongs to the S4a generator).  A half-donor cell takes the pair of
    the full-donor cell whose latent effect it applies."""
    from sagmb.sim.cond import truth as T              # the truth module reads this one

    def largest(label: str, pair: str, tau, rho_max: float = RHO_MAX) -> tuple[float, float]:
        other = pair_law(cal, pair, S3_RHO0, cal.tau(tau, S3_RHO0)["tau_lat"])
        crn = T.Crn(label, ("O",), sizes.truth_cells)
        res = T.monte_carlo(crn, [((replace(other, rho=rho_max), 1.0),)] + [((other, 1.0),)] * 3, sizes)
        return float(res.delta[0, 0]), float(res.se[0, 0])

    def rows_of(stem: str, label: str, tau, targets: dict, rho_max: float = RHO_MAX) -> list[dict]:
        out, seen = [], {}
        for pair in ("median", "high"):
            if pair == "high" and all(seen["median"][0] >= x for x in targets.values()):
                break
            seen[pair] = largest(label, pair, tau, rho_max)
            how = f"stream {label}: scale-O delta_1 at the largest latent effect ({rho_max:.6g}), {pair} pair"
            out += [row(f"reach.{stem}.max.{pair}", seen[pair][0], how),
                    row(f"reach.{stem}.max.{pair}.se", seen[pair][1], "its Monte Carlo SE")]
        for key, target in targets.items():
            high = seen["median"][0] < target
            out += [row(f"reach.{key}.high", high, "1 when the largest scale-O delta_1 at the median pair is below "
                                                   "the target and the cell runs at the high pair"),
                    row(f"reach.{key}.unreachable", high and seen["high"][0] < target,
                        "1 when the target is not reached at the high pair either: the cell is not run")]
        return out

    out = []
    for tau in ceiling_taus:
        for pair in ("low", "median", "high"):
            value, se = largest(labels.sub("sim.cond.truth", "s3", "ceiling"), pair, tau)
            key = f"reach.ceiling.tau={_token(tau)}.{pair}"
            out += [row(key, value, f"attenuation ceiling: scale-O delta_1 at |rho_1| = {RHO_MAX} from rho0 = "
                                    f"{S3_RHO0} at the {pair} pair, tau = {tau}"),
                    row(f"{key}.se", se, "its Monte Carlo SE")]
    cells = D.cells("s3") if cells is None else tuple(cells)
    streams: dict = {}
    for c in cells:
        if c.value("arm") != "half":
            streams.setdefault(T.stream(c), []).append(c)
    for label, group in streams.items():
        targets = {cell_key(c): float(c.value("delta_1")) for c in group}
        out += rows_of(label[len("sim.cond.truth."):], label, group[0].value("tau"), targets)
    found = {x["quantity"]: x for x in out}
    for c in cells:
        if c.value("arm") == "half":                    # the pair of the full-donor cell with the same effect
            full = cell_key(c).replace("arm=half", "arm=full")
            for name in ("high", "unreachable"):
                src = found.get(f"reach.{full}.{name}")
                value = cal[f"reach.{full}.{name}"] if src is None else src["value"]
                out.append(row(f"reach.{cell_key(c)}.{name}", value, f"as the full-donor cell {full}"))
    if s4a:
        b = D.cell("s4a", "B")
        targets = {f"{cell_key(b)}.delta_1={_token(x)}": x for x in S4A_TARGETS}
        rows = rows_of(cell_key(b), T.stream(b), b.value("tau"), targets, rho_max=S4A_RHO_MAX)
        high = any(x["value"] == 1.0 for x in rows if x["quantity"].endswith(".high"))
        out += rows + [row(f"reach.{cell_key(b)}.high", high, "1 when an effect size of the cell needs the high "
                                                              "pair: every gene of the arm then runs at it")]
    return out


def run(values: Values, sizes: Sizes = SIZES) -> Calibration:
    """Step 0 of ``sim.cond_sequencing``: the gene calibration, then the tau calibration, then the reachability
    checks, as one table."""
    cal = Calibration(values.rows() + gene_rows(values))
    cal = cal.add(tau_rows(cal, sizes))
    return cal.add(reach_rows(cal, sizes))


# ----------------------------------------------------------------------------
# Parameters of a design cell
# ----------------------------------------------------------------------------


def params(cell, calibration: Calibration, truth=None, effect: float | None = None) -> G.Params:
    """The parameters of a cell-level design cell for ``generator.draw``.

    An S3 cell needs its latent effect Delta (on the atanh scale): ``effect``, or the one of ``truth``
    (``truth.latent['Delta']``), or the one stored in the table by the truth module.  A cell recorded as
    unreachable has no parameters.
    """
    c, sc, K = calibration, cell.scenario, G.K_STATES
    if sc not in ("s0", "s1", "s2", "s2b", "s3", "s6", "comp", "run", "misspec", "dvar"):
        raise ValueError(f"scenario {sc!r} has its own generator")
    sig = np.array([c["sigma.TF"], c["sigma.target"]])

    def pair_m(name: str) -> np.ndarray:
        return np.array([c[f"m.{name}.TF"], c[f"m.{name}.target"]])

    if sc == "dvar":
        d = D.dvar_detections(cell) or c.pair(cell.value("pair"))
        m = np.array([[c[dvar_key("TF", d[0])], c[dvar_key("target", d[1])]]])
        report = {"pair": cell.value("pair"), "detection": tuple(d), "m": m.copy(), "sigma": sig[None, :].copy(),
                  "tau": 0.0, "tau_lat": 0.0}
        return G.Params(scenario=sc, J=1, nbar=float(cell.value("n")), m=m, sigma=sig[None, :].copy(),
                        rho=np.array([float(cell.value("rho"))]), S=np.array([c["S"]]),
                        sd_lib=np.array([c["sd_lib"]]), sd_eta=0.0, tau_lat=0.0, sd_alpha=0.0,
                        n_cells=int(cell.value("n")), report=report)

    rho0, tau = cell.value("rho0"), cell.value("tau")
    pair, tau_pair, extra = "median", "median", {}      # the detection pair, and the pair of the tau target
    report: dict = {}
    if sc == "s0":
        pair = tau_pair = cell.value("pair")
    elif sc == "s6":
        pair = tau_pair = "s6"
    elif sc == "s3":
        key = cell_key(cell)
        if c[f"reach.{key}.unreachable"]:
            raise ValueError(f"the cell {key} is recorded as unreachable and is not run")
        pair = "high" if c[f"reach.{key}.high"] else "median"
    variant = cell.value("arm") if sc == "misspec" else pair     # the log-means solved for the zip or gamma arm
    m, sigma = np.tile(pair_m(variant), (K, 1)), np.tile(sig, (K, 1))
    S, sd_lib, rho = np.full(K, c["S"]), np.full(K, c["sd_lib"]), np.full(K, float(rho0))
    if sc == "s1":
        factor = cell.value("factor")
        if factor == "i":
            m[0, 0], m[1:, 0] = c["m.s1_i.state1.TF"], c["m.s1_i.other.TF"]
        elif factor == "ii":
            S[0], S[1:] = c["s1.depth.largest"], c["s1.depth.smallest"]
        elif factor == "iii":
            sd_lib[0], sd_lib[1:] = c["s1.sd_lib.largest"], c["s1.sd_lib.smallest"]
        elif factor == "iv":
            sigma[0], m[0] = 2.0 * sig, pair_m("s1_iv.state1")
    elif sc == "s2":
        m[0] += cell.value("Delta_mix")
    elif sc == "s2b":
        extra = {"delta_sub": float(cell.value("Delta_sub")), "s_pi": float(cell.value("s_pi"))}
    elif sc == "s3":
        if effect is None:
            effect = truth.latent["Delta"] if truth is not None else c.get(f"truth.{cell_key(cell)}.Delta")
        if effect is None:
            raise ValueError(f"the S3 cell {cell.cell_id} needs its latent effect (its truth)")
        rho_1 = math.tanh(math.atanh(S3_RHO0) + float(effect))
        report |= {"Delta": float(effect), "rho_1": rho_1}
        if cell.value("arm") == "half":
            extra = {"half_rho": rho_1}
        else:
            rho[0] = rho_1
    elif sc == "s6":
        m = np.full((K, G.S6_GENES), c["m.s6.target"])  # sigma_target for the markers and the background genes
        sigma = np.full((K, G.S6_GENES), sig[1])
        m[:, 0], sigma[:, 0] = c["m.s6.TF"], sig[0]
        markers = np.full(G.S6_GENES, -1)
        for k in range(K):
            markers[2 + k * G.S6_MARKERS: 2 + (k + 1) * G.S6_MARKERS] = k
            m[k, markers == k] += G.S6_MARKER_SHIFT
        m[0, :2] += cell.value("Delta_ab")
        extra = {"markers": markers}
    elif sc == "comp":
        first, other = ([c[f"comp.{s}.beta_a"], c[f"comp.{s}.beta_b"]] for s in COMP_STATES)
        extra = {"beta": np.array([first] + [other] * (K - 1))}
    elif sc == "run":
        tr = c.tau_run(cell.value("tau_run"))
        extra = {"run_shares": c.run_shares(), "tau_run_lat": tr["tau_run_lat"]}
        report |= {"tau_run": float(cell.value("tau_run")), "tau_run_real": tr["tau_run"],
                   "tau_run_lat": tr["tau_run_lat"]}
    elif sc == "misspec":
        extra = {"zero_p": G.ZERO_P} if cell.value("arm") == "zip" else {"gamma": True}
    t = c.tau(tau, rho0, tau_pair)
    report |= {"pair": pair, "m": m[:, :2].copy(), "sigma": sigma[:, :2].copy(), "tau": float(tau),
               "tau_real": t["tau"], "tau_b": t["tau_b"], "tau_u": t["tau_u"], "tau_lat": t["tau_lat"],
               "tau_target": tau_id(tau, rho0, t["target"])}
    return G.Params(scenario=sc, J=int(cell.value("J")), nbar=float(cell.value("nbar")), m=m, sigma=sigma, rho=rho,
                    S=S, sd_lib=sd_lib, sd_eta=c["sd_eta"], tau_lat=t["tau_lat"], report=report, **extra)
