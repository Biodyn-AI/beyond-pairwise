"""True estimands of a C1 simulation cell per scale: state means mu_k and contrasts delta_k (``sim.cond_truth``).

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_truth``: delta = 0 on every scale where the states have identical marginals and correlations (S0);
  scale L: mu_k^L = the 40-node Gauss-Hermite mean over b + u ~ N(0, tau_lat^2) of
  atanh(clip(rho_lambda(tanh(atanh(rho_k) + b + u)))), rho_lambda(rho) = (exp(rho sigma_a sigma_b) - 1) /
  sqrt((exp(sigma_a^2) - 1)(exp(sigma_b^2) - 1)) (``cond.estimands`` E6), a donor mixture of the shifted and
  unshifted states in the half-donor arm, and Monte Carlo in the zero-inflated and gamma arms, in the lib_all
  analysis of the compositional arm and in the S2b cells; scales O and D: mu_k = the mean over donors of the scale's
  Fisher z of one 10,000-cell unit per donor, on common random numbers: one stream
  ``sim.cond.truth.<scenario>.<cell id without the effect size>`` per cell, shared by all states and all trial
  effect sizes; 200 donors, doubled (up to 3,200) until the Monte Carlo SE of each delta_k, from the per-donor
  differences, is <= 0.002; delta_k = mu_k - the mean of the other states' mu; an effect size stated on scale O
  (S3) is reached by bisection on the latent effect Delta (atanh scale), tolerance 0.002 on the scale-O delta; the
  TREAT boundary size is reported with the truth SE of delta_1 and the range of rejection rates implied by
  delta_1 +- 2 truth SE (:func:`treat_boundary_range`).
* ``sim.cond_s3`` (the latent Delta of a full-donor target applied to half of the donors; the boundary arm at
  delta_1 = m), ``sim.cond_s2b``, ``sim.cond_s6`` (the oracle states), ``sim.cond_compositional`` (the lib_all
  analysis), ``sim.cond_misspec`` (the scale-L truth by Monte Carlo) and ``sim.cond_metrics`` (what the tables
  print: true_delta, the truth SE).
* ``cond.estimands`` E6: corr_obs = rho_lambda sqrt(R_a R_b) (:func:`e6`).

:func:`truth` gives the :class:`Truth` of a design cell.  The reachability rule of the key is applied by
``calibrate.reach_rows`` before any bisection; a cell recorded as unreachable has no truth.  :func:`rows` and
:func:`store` write a truth to the calibration table, from which :func:`truth` reads it back.

Readings, where the texts are silent: mu_k on O and D is computed by Monte Carlo also where delta is 0 by
construction (the bias of a state mean needs it), at 200 donors because the per-donor differences are then exactly
0; the doubling rule looks at every scale that the cell computes by Monte Carlo and, in the misspecification arms,
also at the SE of mu_k on scale L, whose bias the key reports; a bisection runs at a fixed number of donors, the SE
is checked at its solution and, above 0.002, the donors are doubled (the first donors kept) and the bisection is
run again; it stops at the first trial within 0.002 of the target; the effect size left out of a truth stream
label is delta_1 of S3; scale L2 (S1) takes atanh(clip(rho)), the population value of its statistic under the
generator; the truth units of S6 carry the 198 other genes in their library through the sum of their Poisson
means; the truth units of the run arm have two runs; D-var has no stage 2 and no truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import stats as st

from sagmb import common
from sagmb.cond import stats as S
from sagmb.sim import labels
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G

EFFECT_TOL = 0.002                    # tolerance of a bisection on the scale-O delta
M_FISHER_Z = float(common.PRESPECIFIED["shared"]["margins"]["cond_m_fisher_z"])
ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
HOW = ("construction", "closed form", "Monte Carlo")
MC_SCALES = ("O", "D", "L")           # the scales of the compiled unit statistic


@dataclass(frozen=True, eq=False)
class Truth:
    """The true estimands of a design cell.

    Per scale (keys of the dicts; ``scales``): ``mu`` (K,) state means, ``delta`` (K,) contrasts (state k against
    the unweighted mean of the others), ``se`` (K,) Monte Carlo SE of delta_k (0 where delta is exact), ``se_mu``
    (K,) Monte Carlo SE of mu_k, ``how``: 'construction' (delta is 0 because the states are identical), 'closed
    form' or 'Monte Carlo'.  ``n_donors``: truth donors of the Monte Carlo run; ``flagged``: an SE above 0.002 at
    the largest number of donors; ``unreachable``: the cell's effect size cannot be reached and the cell is not run;
    ``latent``: for S3 the latent effect ``Delta``, ``rho_1``, ``high`` (1 at the high pair), the ``target`` and
    the ``trials`` of the bisection; ``lib_all``: the truths of the lib_all analysis of the compositional arm (the
    truth itself is that of the lib_nondom analysis).
    """
    scenario: str
    cell_id: str
    K: int
    mu: dict = field(default_factory=dict)
    delta: dict = field(default_factory=dict)
    se: dict = field(default_factory=dict)
    se_mu: dict = field(default_factory=dict)
    how: dict = field(default_factory=dict)
    n_donors: int = 0
    flagged: bool = False
    unreachable: bool = False
    latent: dict = field(default_factory=dict)
    lib_all: "Truth | None" = None

    @property
    def scales(self) -> tuple[str, ...]:
        return tuple(self.mu)

    def of(self, analysis: str = "") -> "Truth":
        """The truth of an analysis of the cell: ``lib_all`` in the compositional arm, otherwise the truth."""
        return self.lib_all if analysis == "lib_all" and self.lib_all is not None else self


# ----------------------------------------------------------------------------
# Closed forms
# ----------------------------------------------------------------------------


def rho_lambda(rho, sigma_a: float, sigma_b: float):
    """Correlation of the latent rates lambda_a and lambda_b of a unit whose latent normals have correlation
    ``rho`` (``cond.estimands`` E6)."""
    return np.expm1(np.asarray(rho, dtype=float) * sigma_a * sigma_b) / math.sqrt(
        math.expm1(sigma_a ** 2) * math.expm1(sigma_b ** 2))


def e6(rho, sigma_a: float, sigma_b: float, r_a: float, r_b: float):
    """The attenuation curve of E6: corr_obs = rho_lambda sqrt(R_a R_b)."""
    return rho_lambda(rho, sigma_a, sigma_b) * math.sqrt(r_a * r_b)


def mu_l(rho: float, sigma_a: float, sigma_b: float, tau_lat: float) -> float:
    """mu^L of a state: the 40-node Gauss-Hermite mean over b + u ~ N(0, tau_lat^2) of
    atanh(clip(rho_lambda(tanh(atanh(rho) + b + u)))), clipped at the scale-L clip."""
    r = rho_lambda(np.tanh(math.atanh(rho) + tau_lat * C.GH_X), sigma_a, sigma_b)
    return float(C.GH_W @ S.fisher_z(r, "L"))


def mu_l2(rho: float, tau_lat: float) -> float:
    """mu^L2 of a state: under the generator the L2 statistic of a unit estimates its latent correlation, so the
    state mean is the Gauss-Hermite mean of atanh(clip(tanh(atanh(rho) + b + u)))."""
    return float(C.GH_W @ S.fisher_z(np.tanh(math.atanh(rho) + tau_lat * C.GH_X), "L2"))


def treat_boundary_range(delta: float, se_truth: float, mean_se: float, m: float = M_FISHER_Z,
                         alpha: float = ALPHA) -> tuple[float, float]:
    """The range of TREAT rejection rates implied by a true delta of ``delta`` +- 2 ``se_truth``: one-sided normal
    approximation Phi((|delta| - m) / mean_se - z_(1 - alpha)) with the cell's mean CR2 SE ``mean_se`` (at the
    boundary |delta| = m the rate is alpha)."""
    z = st.norm.ppf(1.0 - alpha)
    lo, hi = (float(st.norm.cdf((abs(delta) + s * 2.0 * se_truth - m) / mean_se - z)) for s in (-1.0, 1.0))
    return lo, hi


# ----------------------------------------------------------------------------
# Monte Carlo on common random numbers
# ----------------------------------------------------------------------------


def stream(cell) -> str:
    """The truth stream of a cell: ``sim.cond.truth.<scenario>.<cell id without the effect size>``, the scenario
    token left out where the cell id begins with ``arm=``.  The effect size is delta_1 of S3."""
    if "=" in cell.cell_id:
        cid = labels.cell_id(tuple(f for f in cell.factors if not (cell.scenario == "s3" and f[0] == "delta_1")))
    else:
        cid = cell.cell_id
    if cid.startswith("arm="):
        return labels.sub("sim.cond.truth", cid)
    return labels.sub("sim.cond.truth", cell.scenario, cid)


class Crn:
    """The truth units of one stream: one unit of ``n_cells`` cells per donor and law, on common random numbers.

    The donor effects, the cell-level normals and libraries and the uniforms of the inverse-CDF Poisson draws of a
    donor are drawn once, in donor order, whatever the laws; the z of a law is a deterministic function of its
    parameters.  The z of the donors computed for a law are kept, so that doubling the donors keeps the first ones
    and a law that a bisection does not change is computed once.
    """

    def __init__(self, label: str, scales=("O",), n_cells: int = C.SIZES.truth_cells, n_other: int = 0,
                 keep_rest: int = 0) -> None:
        self.label, self.scales, self.n_cells, self.n_other = label, tuple(scales), int(n_cells), int(n_other)
        self._z: dict = {}
        self._rest: dict = {}
        self._keep_rest = keep_rest               # donors whose library rest is kept between passes (bisection)

    def z(self, laws, n_donors: int) -> dict:
        """``{law: z}``, arrays (n_donors, n_scales): the Fisher z of each donor's unit under each law."""
        have = {law: len(self._z.setdefault(law, [])) for law in dict.fromkeys(laws)}
        first = min(have.values())
        if first < n_donors:
            rng = common.rng(self.label)
            for d in range(n_donors):
                donor = G.crn_donor(rng, self.n_other)
                cells = G.crn_cells(rng, self.n_cells, self.n_other)
                if d < first:
                    continue
                scratch = dict(self._rest.get(d, ()))
                for law, n in have.items():
                    if n <= d:
                        self._z[law].append(G.unit_z(*G.crn_counts(law, donor, cells, scratch=scratch), self.scales))
                if d < self._keep_rest:           # the rest of the library does not depend on a trial effect
                    self._rest[d] = {k: x.astype(np.float32, copy=False) for k, x in scratch.items()
                                     if k[0] != "core"}
        return {law: np.array(self._z[law][:n_donors]).reshape(n_donors, len(self.scales)) for law in have}


@dataclass(frozen=True, eq=False)
class MonteCarlo:
    """State means and contrasts of a Monte Carlo run: arrays (n_scales, K) ``mu``, ``delta``, ``se`` (of delta,
    from the per-donor differences) and ``se_mu``; ``n_donors``; ``n_used`` (n_scales,): donors with a defined
    unit in every state; ``flagged``: the SE of a delta_k above the bound (at the largest number of donors, when the
    doubling rule ran)."""
    scales: tuple
    mu: np.ndarray
    delta: np.ndarray
    se: np.ndarray
    se_mu: np.ndarray
    n_donors: int
    n_used: np.ndarray
    flagged: bool


def contrast_matrix(K: int) -> np.ndarray:
    """Row k: state k against the unweighted mean of the other states."""
    return np.eye(K) - (1.0 - np.eye(K)) / (K - 1)


def monte_carlo(crn: Crn, mix, sizes: C.Sizes = C.SIZES, n: int | None = None, mu_scales=()) -> MonteCarlo:
    """The Monte Carlo truths of a list of states on the units of ``crn``.

    ``mix[k]``: the laws of state k with their weights, ``((law, weight), ...)``: one law with weight 1, or the
    donor mixture of the half-donor arm.  ``n``: a fixed number of donors (a trial of a bisection); None applies the
    doubling rule: ``sizes.truth_donors`` donors, doubled up to ``sizes.truth_donors_max`` until the SE of every
    delta_k (and of mu_k on the scales ``mu_scales``) is at most ``sizes.truth_se``.
    """
    laws = [law for state in mix for law, _ in state]
    contrast = contrast_matrix(len(mix))
    donors = sizes.truth_donors if n is None else int(n)
    while True:
        z_law = crn.z(laws, donors)
        z = np.stack([sum(w * z_law[law] for law, w in state) for state in mix])        # (K, donors, scales)
        shape = (len(crn.scales), len(mix))
        mu, delta, se, se_mu = (np.full(shape, np.nan) for _ in range(4))
        n_used = np.zeros(len(crn.scales), dtype=np.int64)
        for i in range(len(crn.scales)):
            zs = z[:, :, i]
            zs = zs[:, ~np.isnan(zs).any(axis=0)]
            n_used[i] = zs.shape[1]
            if n_used[i] < 2:
                continue
            diff = contrast @ zs
            mu[i], delta[i] = zs.mean(axis=1), diff.mean(axis=1)
            se[i] = diff.std(axis=1, ddof=1) / math.sqrt(n_used[i])
            se_mu[i] = zs.std(axis=1, ddof=1) / math.sqrt(n_used[i])
        worst = float(np.nanmax(se)) if np.isfinite(se).any() else math.inf
        most = max([worst] + [float(np.nanmax(se_mu[crn.scales.index(s)])) for s in mu_scales])
        if n is not None or most <= sizes.truth_se or donors >= sizes.truth_donors_max:
            return MonteCarlo(crn.scales, mu, delta, se, se_mu, donors, n_used, bool(worst > sizes.truth_se))
        donors = min(2 * donors, sizes.truth_donors_max)


def bisect_effect(f, target: float, hi: float, tol: float = EFFECT_TOL) -> tuple[float, float, int]:
    """Bisection of a latent effect x on [0, hi] so that the scale-O delta ``f(x)`` equals ``target``: the first
    trial within ``tol`` of the target is taken; a target that ``f(hi)`` does not reach runs at ``hi``.  Returns
    x, f(x) and the number of evaluations."""
    lo, trials, top = 0.0, 1, f(hi)
    if top <= target:
        return hi, top, trials
    while True:
        mid = 0.5 * (lo + hi)
        value = f(mid)
        trials += 1
        if abs(value - target) <= tol or hi - lo < 1e-9:
            return mid, value, trials
        if value < target:
            lo = mid
        else:
            hi = mid


# ----------------------------------------------------------------------------
# The truth of a design cell
# ----------------------------------------------------------------------------


def mixture(p: G.Params, lib_all: bool = False) -> list:
    """The laws of the states of a cell with their weights: one law per state; in the half-donor arm state 1 is
    the equal mixture of the shifted and the unshifted law.  Without ``lib_all`` the units are read with
    lib_nondom (no dominant share)."""
    def law(k, rho=None):
        x = p.law(k, rho)
        return x if lib_all else replace(x, beta=None)

    mix = [((law(k), 1.0),) for k in range(p.K)]
    if p.half_rho is not None:
        mix[0] = ((law(0, p.half_rho), 0.5), (law(0), 0.5))
    return mix


def _canonical(state: tuple) -> tuple:
    """A state's laws with the other genes of the library in sorted order: two states of S6 whose marker genes
    differ only in their position have the same law of the pair and of the library."""
    return tuple((replace(law, others=None if law.others is None else tuple(sorted(zip(*law.others)))), w)
                 for law, w in state)


def _closed(p: G.Params, scale: str) -> np.ndarray:
    """mu_k of the closed forms of scales L and L2, per state (a donor mixture in the half-donor arm)."""
    out = np.empty(p.K)
    for k, state in enumerate(mixture(p)):
        out[k] = sum(w * (mu_l(x.rho, *x.sigma, x.tau_lat) if scale == "L" else mu_l2(x.rho, x.tau_lat))
                     for x, w in state)
    return out


def _evaluate(cell, p: G.Params, sizes: C.Sizes, crn: Crn | None = None, latent: dict | None = None) -> Truth:
    """The truth of a cell with the parameters ``p`` (every latent effect already in ``p``)."""
    scales = [s for s in S.SCALES if any(row.scale == s for row in cell.rows)]
    mix = mixture(p)
    identical = all(_canonical(state) == _canonical(mix[0]) for state in mix)
    if identical:                                       # one law for every state: delta is 0 by construction
        mix = [mix[0]] * p.K
    comp = p.beta is not None
    l_by_mc = "L" in scales and cell.scenario in ("misspec", "s2b")
    mc = tuple(s for s in MC_SCALES if s in scales and (s != "L" or l_by_mc or comp))
    if crn is None or crn.scales != mc:
        crn = Crn(stream(cell), mc, sizes.truth_cells, n_other=max(p.m.shape[1] - 2, 0))
    res = monte_carlo(crn, mix, sizes, mu_scales=("L",) if cell.scenario == "misspec" and l_by_mc else ())
    zero = np.zeros(p.K)

    def pack(res: MonteCarlo, use, exact: bool) -> dict:
        out = {"mu": {}, "delta": {}, "se": {}, "se_mu": {}, "how": {}}
        for s in use:
            i = res.scales.index(s)
            out["mu"][s], out["se_mu"][s] = res.mu[i], res.se_mu[i]
            out["delta"][s], out["se"][s] = (zero, zero) if exact else (res.delta[i], res.se[i])
            out["how"][s] = HOW[0] if exact else HOW[2]
        return out

    parts = pack(res, [s for s in mc if s != "L" or l_by_mc], identical)
    for s in ("L", "L2"):
        if s in scales and not (s == "L" and l_by_mc):
            mu = _closed(p, s)
            parts["mu"][s], parts["se_mu"][s], parts["se"][s] = mu, zero, zero
            parts["delta"][s] = zero if np.ptp(mu) == 0.0 else contrast_matrix(p.K) @ mu     # equal means: 0 exactly
            parts["how"][s] = HOW[0] if identical else HOW[1]
    order = {k: {s: v[s] for s in scales if s in v} for k, v in parts.items()}
    lib_all, flagged, donors = None, res.flagged, res.n_donors
    if comp:                                            # the lib_all analysis: every scale by Monte Carlo
        res_all = monte_carlo(crn, mixture(p, lib_all=True), sizes)
        lib_all = Truth(cell.scenario, cell.cell_id, p.K, n_donors=res_all.n_donors, flagged=res_all.flagged,
                        **pack(res_all, mc, False))
    return Truth(cell.scenario, cell.cell_id, p.K, n_donors=donors, flagged=flagged, latent=dict(latent or {}),
                 lib_all=lib_all, **order)


def _s3(cell, cal: C.Calibration, sizes: C.Sizes) -> Truth:
    """An S3 cell: the latent Delta by bisection on the cell's truth stream (full-donor and boundary arms), or
    the Delta of the full-donor cell with the same target, J, nbar and tau (half-donor arm)."""
    key = C.cell_key(cell)
    high = float(cal[f"reach.{key}.high"])
    target = float(cell.value("delta_1"))
    if cal[f"reach.{key}.unreachable"]:
        return Truth(cell.scenario, cell.cell_id, G.K_STATES, unreachable=True,
                     latent={"high": high, "target": target})
    if cell.value("arm") == "half":
        full = D.cell("s3", cell.cell_id.replace("arm=half", "arm=full"))
        effect = truth(full, cal, sizes).latent["Delta"]
        latent = {"Delta": effect, "rho_1": math.tanh(math.atanh(C.S3_RHO0) + effect), "high": high,
                  "target": target, "trials": 0}
        return _evaluate(cell, C.params(cell, cal, effect=effect), sizes, latent=latent)
    crn = Crn(stream(cell), ("O",), sizes.truth_cells, keep_rest=sizes.truth_donors_max)
    top = math.atanh(C.RHO_MAX) - math.atanh(C.S3_RHO0)
    donors = sizes.truth_donors
    while True:                                         # a bisection at a fixed number of donors, then the SE
        def delta_1(x: float) -> float:
            return float(monte_carlo(crn, mixture(C.params(cell, cal, effect=x)), sizes, n=donors).delta[0, 0])

        effect, _, trials = bisect_effect(delta_1, target, top)
        res = monte_carlo(crn, mixture(C.params(cell, cal, effect=effect)), sizes, n=donors)
        if np.nanmax(res.se) <= sizes.truth_se or donors >= sizes.truth_donors_max:
            break
        donors = min(2 * donors, sizes.truth_donors_max)
    latent = {"Delta": effect, "rho_1": math.tanh(math.atanh(C.S3_RHO0) + effect), "high": high, "target": target,
              "trials": trials}
    out = _evaluate(cell, C.params(cell, cal, effect=effect), replace(sizes, truth_donors=donors), crn, latent)
    return replace(out, flagged=bool(np.nanmax(res.se) > sizes.truth_se))


def truth(cell, calibration: C.Calibration, sizes: C.Sizes = C.SIZES) -> Truth:
    """The true state means and contrasts of a design cell per scale of its analysis plan.

    A truth stored in the calibration table (:func:`store`) is read back.  Cell-level scenarios only: the truths of
    S4a, S4b and S5 belong to their own generators.  D-var has no truth (an empty :class:`Truth`).
    """
    stored = from_rows(cell, calibration)
    if stored is not None:
        return stored
    if cell.scenario == "dvar":
        return Truth(cell.scenario, cell.cell_id, 1)
    if cell.scenario == "s3":
        return _s3(cell, calibration, sizes)
    return _evaluate(cell, C.params(cell, calibration), sizes)


# ----------------------------------------------------------------------------
# Rows of the calibration table
# ----------------------------------------------------------------------------

_PARTS = ("mu", "delta", "se", "se_mu")


def rows(t: Truth, cell) -> list[dict]:
    """The truth of a cell as rows of the calibration table: ``truth.<cell key>.<scale>.<mu, delta, se, se_mu>.<k>``
    (states counted from 1), ``.<scale>.how`` (0 construction, 1 closed form, 2 Monte Carlo), ``.n_donors``,
    ``.flagged``, ``.unreachable``, the latent values of S3, and the same under ``.lib_all`` for the lib_all
    analysis."""
    def part(x: Truth, prefix: str) -> list[dict]:
        out = [C.row(f"{prefix}.n_donors", x.n_donors, "truth donors of the Monte Carlo run"),
               C.row(f"{prefix}.flagged", x.flagged, "1 when a Monte Carlo SE exceeds its bound at the largest "
                                                     "number of donors"),
               C.row(f"{prefix}.unreachable", x.unreachable, "1 when the effect size cannot be reached")]
        out += [C.row(f"{prefix}.{name}", v, "latent effect of the cell (sim.cond_s3)") for name, v in
                x.latent.items()]
        for s in x.scales:
            out.append(C.row(f"{prefix}.{s}.how", HOW.index(x.how[s]), f"scale {s}: {x.how[s]} (0 construction, "
                                                                       "1 closed form, 2 Monte Carlo)"))
            for name in _PARTS:
                out += [C.row(f"{prefix}.{s}.{name}.{k + 1}", v, f"scale {s}, state {k + 1}: {name}")
                        for k, v in enumerate(getattr(x, name)[s])]
        return out

    prefix = f"truth.{C.cell_key(cell)}"
    out = part(t, prefix)
    return out + (part(t.lib_all, f"{prefix}.lib_all") if t.lib_all is not None else [])


def store(calibration: C.Calibration, t: Truth, cell) -> C.Calibration:
    """The calibration table with the truth of a cell added."""
    return calibration.add(rows(t, cell))


def from_rows(cell, calibration: C.Calibration) -> Truth | None:
    """The truth of a cell stored in the calibration table, None when it is not there."""
    def part(prefix: str) -> Truth | None:
        if f"{prefix}.n_donors" not in calibration:
            return None
        K = 1 if cell.scenario == "dvar" else G.K_STATES
        parts = {name: {} for name in _PARTS}
        how = {}
        for s in S.SCALES:
            if f"{prefix}.{s}.how" in calibration:
                how[s] = HOW[int(calibration[f"{prefix}.{s}.how"])]
                for name in _PARTS:
                    parts[name][s] = np.array([calibration[f"{prefix}.{s}.{name}.{k + 1}"] for k in range(K)])
        latent = {name: calibration[f"{prefix}.{name}"] for name in ("Delta", "rho_1", "high", "target", "trials")
                  if f"{prefix}.{name}" in calibration}
        return Truth(cell.scenario, cell.cell_id, K, how=how, n_donors=int(calibration[f"{prefix}.n_donors"]),
                     flagged=bool(calibration[f"{prefix}.flagged"]),
                     unreachable=bool(calibration[f"{prefix}.unreachable"]), latent=latent, **parts)

    prefix = f"truth.{C.cell_key(cell)}"
    out = part(prefix)
    return out if out is None else replace(out, lib_all=part(f"{prefix}.lib_all"))
