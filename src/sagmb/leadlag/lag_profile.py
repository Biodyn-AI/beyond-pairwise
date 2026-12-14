"""Exploratory comparison of mean asymmetry and symmetry at every positive lag.

Run from the repository root with PYTHONPATH=src. The simulation treats the donor
curves as observed. The application refits the curves on stored donor-half orderings.
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from sagmb import common
from sagmb.leadlag import curves, halfsample, theta

WINDOW = 0.10
FREQUENCIES = (2, 6)
DONORS = 10
REPLICATES = 2000
CALIBRATION_REPLICATES = 4000
SEED = 42157
NOISE_SD = 0.50
SIGNAL_RMS = 0.18
ALPHA = 0.05


def lag_contrasts(rho):
    """Oriented difference at each positive lag, with the lag axis first."""
    j = rho.shape[0] // 2
    return theta.orientation(rho[j]) * (rho[j + 1:] - rho[:j][::-1])


def sine_basis():
    """The grid samples one complete period, excluding its duplicated endpoint."""
    w = theta.window(WINDOW)
    period = w.grid.size * (1 - WINDOW) / (w.grid.size - 1)
    return np.sin(2 * np.pi * np.outer(FREQUENCIES, w.lags[w.n_half + 1:]) / period)


def evaluate_profiles(coefficients):
    """Exact oriented lag differences for the two-frequency curves in the paper."""
    b = np.asarray(coefficients)
    norm = np.sqrt(1 + np.sum(b * b, axis=-1, keepdims=True))
    return np.sqrt(2) * (b @ sine_basis()) / norm


def alternatives():
    """Set both alternatives to the same RMS lag difference before sampling."""
    basis = sine_basis()
    m = basis.mean(axis=1)
    coefficients = {"Symmetric": np.zeros(2)}
    for name, direction in (("One direction", [1., 0.]), ("Cancelling", [m[1], -m[0]])):
        unit = np.asarray(direction) / np.linalg.norm(direction)
        rms = np.sqrt(np.mean((np.sqrt(2) * unit @ basis) ** 2))
        length = SIGNAL_RMS / np.sqrt(rms ** 2 - SIGNAL_RMS ** 2)
        coefficients[name] = length * unit
    return coefficients


def infer_profiles(full, halves, factors, df):
    """Use the same donor-half variance for both tests; lags are on the last axis."""
    signed = halfsample.infer(full.mean(axis=-1), halves.mean(axis=-1), factors, df)
    lagwise = halfsample.infer(full, halves, factors, df)
    # Bonferroni controls the within-pair family if each marginal test is valid.
    # An unestimable lag contributes no evidence and still counts in the family.
    lag_p = lagwise.ref().p
    omnibus = np.minimum(1, full.shape[-1] * np.min(np.where(np.isfinite(lag_p), lag_p, 1), axis=-1))
    return dict(signed_p=signed.ref().p, signed_se=signed.se, lag_p=lag_p, lag_se=lagwise.se,
                omnibus_p=omnibus)


def simulation_pvalues(draws, coeff, weights):
    signed_p, omnibus_p = [], []
    for start in range(0, len(draws), 50):
        donor_coeff = draws[start:start + 50] + coeff
        full = evaluate_profiles(donor_coeff.mean(axis=1))
        half_coeff = (weights @ donor_coeff).swapaxes(0, 1)
        halves = evaluate_profiles(half_coeff)
        answer = infer_profiles(full, halves, np.ones(weights.shape[0]), DONORS - 1)
        signed_p.extend(answer["signed_p"])
        omnibus_p.extend(answer["omnibus_p"])
    return {"Signed mean": np.array(signed_p), "All-lag symmetry": np.array(omnibus_p)}


def simulate():
    donors = np.arange(DONORS)
    subsets = list(combinations(donors, DONORS // 2))
    weights = np.zeros((len(subsets), DONORS))
    for row, subset in enumerate(subsets):
        weights[row, list(subset)] = 2 / DONORS
    rng = np.random.default_rng(SEED)
    # Pair scenarios on the same independent draws; each dataset supplies one decision per test.
    draws = rng.normal(0, NOISE_SD, size=(REPLICATES, DONORS, len(FREQUENCIES)))
    calibration_draws = rng.normal(0, NOISE_SD, size=(CALIBRATION_REPLICATES, DONORS, len(FREQUENCIES)))
    calibration = simulation_pvalues(calibration_draws, np.zeros(2), weights)
    # Independent simulated null thresholds clarify how much a difference in nominal size
    # contributes to a difference in power. They are never applied to the atlas.
    cutoffs = {method: np.quantile(values, ALPHA, method="lower") for method, values in calibration.items()}
    rows = []
    for name, coeff in alternatives().items():
        profile = evaluate_profiles(coeff)
        for method, p in simulation_pvalues(draws, coeff, weights).items():
            n_reject = int(np.sum(p <= ALPHA))
            calibrated = int(np.sum(p <= cutoffs[method]))
            interval = binomtest(n_reject, REPLICATES).proportion_ci()
            rows.append(dict(scenario=name, method=method, donors=DONORS, halves=len(subsets),
                             datasets=REPLICATES, seed=SEED, alpha=ALPHA, noise_sd=NOISE_SD,
                             b_low=coeff[0], b_high=coeff[1], theta=profile.mean(),
                             min_contrast=profile.min(), max_contrast=profile.max(),
                             rms=np.sqrt(np.mean(profile ** 2)), rejections=n_reject,
                             rate=n_reject / REPLICATES, lo=interval.low, hi=interval.high,
                             calibration_datasets=CALIBRATION_REPLICATES, cutoff=cutoffs[method],
                             calibrated_rejections=calibrated, calibrated_rate=calibrated / REPLICATES))
    pd.DataFrame(rows).to_csv(common.TABLES / "lag_profile_simulation.csv", index=False)


def application():
    from sagmb.leadlag import app_example

    lin = app_example.load("B_plasma")
    root = common.OUT / "app" / "leadlag_example" / lin.name
    pairs = pd.read_parquet(root / "pairs.parquet").query("in_e2").copy()
    ids = lin.genes.ensembl_id.to_numpy()
    ix = pairs.ix.to_numpy()
    iy = pairs.iy.to_numpy()
    if not (np.array_equal(ids[ix], pairs.tf) and np.array_equal(ids[iy], pairs.target)):
        raise ValueError("Stored pair indices differ from the pinned count column order.")
    full_fit = curves.Run(lin.u, lin.donor).fit(lin.X)
    rho, _ = theta.lag_correlations(full_fit.m, ix, iy, WINDOW, spearman=False)
    all_profiles = lag_contrasts(rho).T
    if not np.all(np.isfinite(all_profiles)):
        raise ValueError("A screened full-data pair has undefined lag contrasts.")
    np.testing.assert_allclose(all_profiles.mean(axis=-1), pairs.theta_p_L010, atol=1e-12)
    all_changes = np.any(all_profiles < 0, axis=-1) & np.any(all_profiles > 0, axis=-1)
    pd.DataFrame([dict(pairs=len(pairs), changes_sign=int(all_changes.sum()))]).to_csv(
        common.TABLES / "lag_profile_screen.csv", index=False)
    # The named panel was defined in the preceding biological application. Keep its membership
    # and display order; re-run the half-sample fits only for the genes that occur in the panel.
    panel = pd.read_csv(common.TABLES / "app_leadlag_pairs_named.csv").query("named")
    panel_pairs = panel.merge(pairs.reset_index(names="pair"),
                              left_on=["tf", "target"], right_on=["tf_symbol", "target_symbol"],
                              validate="one_to_one", sort=False, suffixes=("", "_id"))
    if len(panel_pairs) != len(panel):
        raise ValueError("A named pair is missing from the primary screen.")
    genes, local = np.unique(panel_pairs[["ix", "iy"]].to_numpy(), return_inverse=True)
    local = local.reshape(-1, 2)
    expression = lin.X[:, genes].tocsr()
    half_sets = app_example.StoredHalves(lin)
    profiles = []
    full = all_profiles[pairs.index.get_indexer(panel_pairs.pair)]
    signs = panel_pairs.s_L010.to_numpy()
    half_factors = []
    for half in half_sets.halves:
        ordering = half_sets.half(half)
        fit = curves.Run(ordering.u, lin.donor).fit(expression)
        rho, _ = theta.lag_correlations(fit.m, local[:, 0], local[:, 1], WINDOW, spearman=False)
        j = theta.window(WINDOW).n_half
        profiles.append((signs * (rho[j + 1:] - rho[:j][::-1])).T)
        half_factors.append(half.r)
    df = halfsample.kish_df(halfsample.kish_donors(np.bincount(lin.donor)))
    answer = infer_profiles(full, np.array(profiles), half_factors, df)
    np.testing.assert_allclose(answer["signed_p"], panel_pairs.p, atol=1e-6)
    w = theta.window(WINDOW)
    records = []
    for k, row in panel_pairs.iterrows():
        for j, tau in enumerate(w.lags[w.n_half + 1:]):
            records.append(dict(tf=row.tf, target=row.target, lag=tau, contrast=full[k, j],
                                se=answer["lag_se"][k, j], p=answer["lag_p"][k, j],
                                theta=full[k].mean(), signed_p=answer["signed_p"][k],
                                omnibus_p=answer["omnibus_p"][k], df=df,
                                donors=len(lin.donor_names), halves=len(half_factors)))
    pd.DataFrame(records).to_csv(common.TABLES / "lag_profile_named.csv", index=False)


def distinct_symmetry_tests(omnibus_p):
    """Reciprocal directed pairs have the identical two-sided all-lags null."""
    unique = {}
    for pair, p in omnibus_p.items():
        key = tuple(sorted(pair))
        if key in unique and not np.isclose(p, unique[key], atol=1e-12, rtol=0):
            raise ValueError(f"Omnibus p-values for reciprocal rows disagree for {key}.")
        unique[key] = p
    return pd.Series(unique, dtype=float)


def tables():
    sim = pd.read_csv(common.TABLES / "lag_profile_simulation.csv")
    panel = pd.read_csv(common.TABLES / "lag_profile_named.csv")
    screen = pd.read_csv(common.TABLES / "lag_profile_screen.csv").iloc[0]
    name = panel.groupby(["tf", "target"], sort=False)
    summary = name.agg(theta=("theta", "first"), minimum=("contrast", "min"),
                       maximum=("contrast", "max"), signed_p=("signed_p", "first"),
                       omnibus_p=("omnibus_p", "first"))
    unique_tests = distinct_symmetry_tests(summary.omnibus_p)
    smallest = summary.omnibus_p.idxmin()
    irf = summary.loc[("IRF4", "PRDM1")]
    design = sim.iloc[0]
    # The smallest Holm-adjusted value is the smallest nominal p times the panel size.
    macros = {
        "LagProfileDonors": int(design.donors),
        "LagProfileReplicates": f"{int(design.datasets):,}".replace(",", "{,}"),
        "LagProfileCalibration": f"{int(design.calibration_datasets):,}".replace(",", "{,}"),
        "LagProfileFreqLow": FREQUENCIES[0], "LagProfileFreqHigh": FREQUENCIES[1],
        "LagProfileNoise": f"{design.noise_sd:.2f}", "LagProfileRms": f"{sim.rms.max():.2f}",
        "LagProfileChanges": int(screen.changes_sign),
        "LagProfileChangePct": f"{100 * screen.changes_sign / screen.pairs:.1f}",
        "LagProfileNamed": len(summary), "LagProfileUnique": len(unique_tests), "LagProfileLags": panel.lag.nunique(),
        "LagProfileIrfMin": f"{irf.minimum:.4f}", "LagProfileIrfMax": f"{irf.maximum:.4f}",
        "LagProfileBestFactor": smallest[0], "LagProfileBestTarget": smallest[1],
        "LagProfileBestP": f"{summary.omnibus_p.min():.3f}",
        "LagProfileBestAdjusted": f"{min(1, len(unique_tests) * unique_tests.min()):.3f}",
    }
    header = "% Generated by sagmb.leadlag.lag_profile tables.\n"
    (common.PAPER / "numbers_lag_profile.tex").write_text(
        header + "".join(r"\newcommand{" + "\\" + key + "}{" + str(value) + "}\n" for key, value in macros.items())
    )

    caption = (r"Tests of the signed mean and of symmetry at all tested lags on the same simulated curves. "
               r"Each row uses \LagProfileReplicates{} datasets. The nominal column gives the rejection "
               r"percentage with its exact binomial \LeadConfPct\% interval. The last column uses test-specific "
               r"cutoffs estimated from \LagProfileCalibration{} independent datasets with symmetric profiles. "
               r"Both alternatives have root mean square lag difference \LagProfileRms; only the one-direction "
               r"alternative has a nonzero signed mean.}")
    lines = [r"\begin{table}[tbp]", r"\centering\footnotesize", r"\caption{" + caption,
             r"\label{tab:lag-profile-simulation}", r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
             r"Population profile & Test & Nominal (\%) [interval] & Null-calibrated (\%) \\",
             r"\midrule"]
    for row in sim.itertuples():
        lines.append(f"{row.scenario} & {row.method} & {100 * row.rate:.1f} "
                     f"[{100 * row.lo:.1f}, {100 * row.hi:.1f}] & {100 * row.calibrated_rate:.1f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (common.PAPER / "tables/tab_lag_profile_sim.tex").write_text(header + "\n".join(lines) + "\n")

    lines = [r"\begin{table}[tbp]", r"\centering\footnotesize",
             r"\caption{Oriented Pearson correlation differences across the \LagProfileLags{} positive lags "
             r"in the named plasma-cell panel. The signed test uses their mean. The omnibus $p$-value uses "
             r"the smallest lag-specific two-sided $p$-value with a Bonferroni adjustment across lags. "
             r"The displayed $p$-values apply to individual pairs. Exchanging the two genes reverses each "
             r"contrast and leaves both tests unchanged.}", r"\label{tab:lag-profile-panel}",
             r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Factor & Target & Minimum & Maximum & Mean & Signed $p$ & Omnibus $p$ \\",
             r"\midrule"]
    for (tf, target), row in summary.iterrows():
        lines.append(f"{tf} & {target} & ${row.minimum:.4f}$ & ${row.maximum:.4f}$ & "
                     f"${row.theta:.4f}$ & {row.signed_p:.3f} & {row.omnibus_p:.3f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (common.PAPER / "tables/tab_lag_profile_panel.tex").write_text(header + "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "simulation", "application", "tables"))
    stage = parser.parse_args().stage
    if stage in ("all", "simulation"):
        simulate()
    if stage in ("all", "application"):
        application()
    if stage in ("all", "tables"):
        tables()


if __name__ == "__main__":
    main()
