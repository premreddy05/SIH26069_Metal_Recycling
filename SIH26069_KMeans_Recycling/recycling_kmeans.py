#!/usr/bin/env python3
"""
SIH26069 - K-Means Clustering of Metal Recycling Material Streams
by Composition and Recyclability Tier
===================================================================

Pipeline
--------
1. Compile composition, purity and source-origin features for recovered
   metal / material batches (real CSV or built-in synthetic generator).
2. Apply k-Means to segment batches into recyclability-tier clusters.
3. Validate clusters against lab-assessed material-recovery-value ratings.

Usage
-----
    # Demo with synthetic data
    python recycling_kmeans.py

    # Your own data
    python recycling_kmeans.py --data my_batches.csv --lab-col lab_recovery_value

    # Force a number of tiers instead of auto-selecting k
    python recycling_kmeans.py --k 4

Expected CSV columns (names configurable below in COMPOSITION_COLS etc.):
    batch_id, source_origin, fe_pct, al_pct, cu_pct, zn_pct, ni_pct, pb_pct,
    purity_pct, moisture_pct, oil_coating_pct, nonmetal_contam_pct,
    particle_size_mm, lab_recovery_value (0-100, used ONLY for validation)
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Column configuration
# --------------------------------------------------------------------------- #
ID_COL = "batch_id"
ORIGIN_COL = "source_origin"
COMPOSITION_COLS = ["fe_pct", "al_pct", "cu_pct", "zn_pct", "ni_pct", "pb_pct"]
PURITY_COL = "purity_pct"
CONTAM_COLS = ["moisture_pct", "oil_coating_pct", "nonmetal_contam_pct"]
PHYSICAL_COLS = ["particle_size_mm"]
LAB_COL_DEFAULT = "lab_recovery_value"

# Derived features (created in engineer_features)
DERIVED_COLS = [
    "valuable_metal_pct",   # Cu + Ni + Al : high-value fraction
    "ferrous_ratio",        # Fe share of total metal
    "hazard_metal_pct",     # Pb + Zn : penalised / regulated fraction
    "contamination_index",  # moisture + oil + non-metal contamination
    "composition_entropy",  # mixed (high) vs single-metal (low) streams
]

# Features that are right-skewed -> log1p before scaling
SKEWED_COLS = ["particle_size_mm", "contamination_index", "hazard_metal_pct",
               "oil_coating_pct", "nonmetal_contam_pct", "moisture_pct"]


# --------------------------------------------------------------------------- #
# 1. DATA COMPILATION
# --------------------------------------------------------------------------- #
ORIGIN_PROFILES = {
    # alpha = Dirichlet weights over [fe, al, cu, zn, ni, pb]
    # purity = Beta(a, b) in [0,1]; contam = mean contamination %
    "Industrial Offcuts":   dict(alpha=[6, 3, 4, 0.4, 1.0, 0.1], purity=(30, 3), contam=2.0, size=(3.6, 0.5), w=0.20),
    "Construction/Demolition": dict(alpha=[9, 3, 1.0, 0.8, 0.2, 0.4], purity=(9, 4), contam=8.0, size=(4.2, 0.6), w=0.22),
    "Automotive":           dict(alpha=[7, 4, 2.0, 1.2, 0.5, 0.5], purity=(12, 4), contam=7.0, size=(3.9, 0.5), w=0.20),
    "E-Waste":              dict(alpha=[2, 1.5, 6.0, 1.5, 2.0, 1.2], purity=(7, 5), contam=11.0, size=(2.4, 0.5), w=0.14),
    "Household/Municipal":  dict(alpha=[5, 5, 1.0, 0.8, 0.2, 0.2], purity=(5, 6), contam=14.0, size=(3.0, 0.6), w=0.16),
    "Marine/Shipbreaking":  dict(alpha=[10, 1.5, 1.0, 1.5, 0.3, 0.6], purity=(8, 5), contam=12.0, size=(4.6, 0.5), w=0.08),
}
METAL_PRICE_WEIGHT = dict(fe_pct=0.15, al_pct=0.55, cu_pct=1.00, zn_pct=0.35, ni_pct=1.10, pb_pct=0.20)


def generate_synthetic_data(n: int = 1500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a realistic synthetic dataset of recovered metal batches.

    The lab recovery value is generated from physical drivers + noise and is
    NEVER fed to the clustering step; it is only used for validation.
    """
    rng = np.random.default_rng(seed)
    origins = list(ORIGIN_PROFILES)
    probs = np.array([ORIGIN_PROFILES[o]["w"] for o in origins])
    probs /= probs.sum()
    chosen = rng.choice(origins, size=n, p=probs)

    rows = []
    for i, origin in enumerate(chosen):
        p = ORIGIN_PROFILES[origin]
        purity = float(np.clip(rng.beta(*p["purity"]) * 100 * 1.0, 40, 99.8))
        # metal fraction of batch ~ purity-adjacent; remaining is contamination
        contam_total = float(np.clip(rng.gamma(2.0, p["contam"] / 2.0), 0.1, 45))
        moisture = float(np.clip(rng.gamma(2.0, contam_total * 0.15 / 2.0 + 0.2), 0, 20))
        oil = float(np.clip(rng.gamma(1.5, contam_total * 0.25 / 1.5 + 0.1), 0, 20))
        nonmetal = float(np.clip(contam_total - moisture - oil, 0, 40) + rng.gamma(1.2, 0.8))
        # composition inside the metal fraction
        comp = rng.dirichlet(p["alpha"]) * 100.0
        # make the dominant metal reflect purity (purity = dominant metal share)
        dom = int(np.argmax(comp))
        others = np.delete(comp, dom)
        others = others / others.sum() * (100 - purity)
        comp_final = np.insert(others, dom, purity)
        size = float(np.exp(rng.normal(*p["size"])))
        rec = dict(batch_id=f"B{i + 1:05d}", source_origin=origin)
        for col, v in zip(COMPOSITION_COLS, comp_final):
            rec[col] = round(float(v), 3)
        rec.update(
            purity_pct=round(purity, 3),
            moisture_pct=round(moisture, 3),
            oil_coating_pct=round(oil, 3),
            nonmetal_contam_pct=round(nonmetal, 3),
            particle_size_mm=round(size, 2),
        )
        rows.append(rec)
    df = pd.DataFrame(rows)

    # ---- hidden "lab" ground truth: recovery value (0-100) --------------
    price = sum(df[c] * w for c, w in METAL_PRICE_WEIGHT.items()) / 100.0   # 0..~1
    contam = (df.moisture_pct * 0.8 + df.oil_coating_pct * 1.0 + df.nonmetal_contam_pct * 1.4)
    size_pen = np.abs(np.log(df.particle_size_mm) - np.log(40)) * 1.5      # ideal ~40 mm
    value = (
        45 * (df.purity_pct / 100) ** 1.5
        + 40 * price
        - 0.9 * contam
        - 0.15 * (df.pb_pct + 0.5 * df.zn_pct)
        - size_pen
        + 20
    )
    value += rng.normal(0, 4.0, size=n)                                     # lab noise
    df[LAB_COL_DEFAULT] = np.clip(value, 0, 100).round(2)
    return df


def load_data(path: str | None, n: int, seed: int) -> pd.DataFrame:
    if path:
        df = pd.read_csv(path)
        print(f"[data] Loaded {len(df):,} rows from {path}")
    else:
        df = generate_synthetic_data(n=n, seed=seed)
        print(f"[data] Generated {len(df):,} synthetic batches")
    return df


def validate_schema(df: pd.DataFrame, lab_col: str) -> None:
    required = [ORIGIN_COL, PURITY_COL, *COMPOSITION_COLS, *CONTAM_COLS, *PHYSICAL_COLS, lab_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_data(df: pd.DataFrame, lab_col: str) -> pd.DataFrame:
    """Basic cleaning: dedupe, impute, clip impossible values."""
    df = df.copy()
    if ID_COL not in df.columns:
        df.insert(0, ID_COL, [f"B{i + 1:05d}" for i in range(len(df))])
    df = df.drop_duplicates(subset=ID_COL)
    num_cols = [PURITY_COL, *COMPOSITION_COLS, *CONTAM_COLS, *PHYSICAL_COLS]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())
    for c in [PURITY_COL, *COMPOSITION_COLS, *CONTAM_COLS]:
        df[c] = df[c].clip(0, 100)
    df[PHYSICAL_COLS[0]] = df[PHYSICAL_COLS[0]].clip(lower=0.1)
    df[ORIGIN_COL] = df[ORIGIN_COL].fillna("Unknown").astype(str)
    df = df.dropna(subset=[lab_col]).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# FEATURE ENGINEERING
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    comp = df[COMPOSITION_COLS].clip(lower=0)
    total = comp.sum(axis=1).replace(0, np.nan)
    share = comp.div(total, axis=0).fillna(0)

    df["valuable_metal_pct"] = df["cu_pct"] + df["ni_pct"] + df["al_pct"]
    df["ferrous_ratio"] = (df["fe_pct"] / total).fillna(0)
    df["hazard_metal_pct"] = df["pb_pct"] + df["zn_pct"]
    df["contamination_index"] = df[CONTAM_COLS].sum(axis=1)
    df["composition_entropy"] = -(share * np.log(share.replace(0, np.nan))).sum(axis=1).fillna(0)
    return df


def _downweight(x):
    """Module-level (picklable) scaling of one-hot columns."""
    return x * 0.5


def build_preprocessor(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric = [PURITY_COL, *COMPOSITION_COLS, *CONTAM_COLS, *PHYSICAL_COLS, *DERIVED_COLS]
    skewed = [c for c in SKEWED_COLS if c in numeric]
    regular = [c for c in numeric if c not in skewed]

    log_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    pre = ColumnTransformer(
        [
            ("skewed", log_pipe, skewed),
            ("num", StandardScaler(), regular),
            # down-weight one-hot columns so origin informs but doesn't dominate
            ("origin", Pipeline([
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("w", FunctionTransformer(_downweight, feature_names_out="one-to-one")),
            ]), [ORIGIN_COL]),
        ],
        verbose_feature_names_out=False,
    )
    return pre, numeric, skewed


# --------------------------------------------------------------------------- #
# 2. K-MEANS: model selection + fitting
# --------------------------------------------------------------------------- #
def evaluate_k_range(X: np.ndarray, k_min: int, k_max: int) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        rows.append(dict(
            k=k,
            inertia=km.inertia_,
            silhouette=silhouette_score(X, km.labels_),
            calinski_harabasz=calinski_harabasz_score(X, km.labels_),
            davies_bouldin=davies_bouldin_score(X, km.labels_),
        ))
    return pd.DataFrame(rows)


def pick_k(scores: pd.DataFrame, k_floor: int = 3, k_cap: int = 6) -> int:
    """Rank-average of silhouette (max), CH (max), DB (min), within a sensible
    business range - recyclability tiers beyond ~6 are not actionable."""
    s = scores[(scores.k >= k_floor) & (scores.k <= k_cap)].copy()
    s["rank"] = (
        s.silhouette.rank(ascending=False)
        + s.calinski_harabasz.rank(ascending=False)
        + s.davies_bouldin.rank(ascending=True)
    )
    return int(s.sort_values(["rank", "k"]).iloc[0].k)


def stability_ari(X: np.ndarray, k: int, n_runs: int = 10) -> float:
    """Mean pairwise ARI between fits with different seeds on bootstrap samples."""
    rng = np.random.default_rng(RANDOM_STATE)
    ref = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    aris = []
    for r in range(n_runs):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=r).fit(X[idx])
        aris.append(adjusted_rand_score(ref.predict(X[idx]), km.labels_))
    return float(np.mean(aris))


def order_clusters_into_tiers(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Rank clusters WITHOUT using lab values (so validation stays independent).

    Recyclability score = purity + valuable-metal share - contamination
    - hazardous-metal share, all z-scored across batches. The cluster with the
    highest mean score becomes Tier 1 (best), and so on.
    """
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    score = (
        1.0 * z(df[PURITY_COL])
        + 0.8 * z(df["valuable_metal_pct"])
        - 1.0 * z(df["contamination_index"])
        - 0.5 * z(df["hazard_metal_pct"])
    )
    cluster_score = pd.Series(score.values).groupby(labels).mean().sort_values(ascending=False)
    return {cl: f"Tier {rank + 1}" for rank, cl in enumerate(cluster_score.index)}


# --------------------------------------------------------------------------- #
# 3. VALIDATION AGAINST LAB RECOVERY-VALUE RATINGS
# --------------------------------------------------------------------------- #
def lab_rating_bands(lab: pd.Series, k: int) -> pd.Series:
    """Quantile bands of the lab score, matched to the number of tiers.
    Band 1 = highest recovery value so it lines up with Tier 1."""
    codes = pd.qcut(lab.rank(method="first"), q=k, labels=False)
    return (k - codes).astype(int).map(lambda i: f"Lab Band {i}")


def eta_squared(groups: list[np.ndarray]) -> float:
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_t = ((allv - grand) ** 2).sum()
    return float(ss_b / ss_t) if ss_t else np.nan


def validate_against_lab(df: pd.DataFrame, lab_col: str, X: np.ndarray, k: int) -> dict:
    tiers = sorted(df["tier"].unique(), key=lambda t: int(t.split()[1]))
    groups = [df.loc[df.tier == t, lab_col].values for t in tiers]
    tier_num = df["tier"].str.extract(r"(\d+)").astype(int)[0]

    f_stat, f_p = stats.f_oneway(*groups)
    h_stat, h_p = stats.kruskal(*groups)
    rho, rho_p = stats.spearmanr(tier_num, df[lab_col])        # expect negative
    tau, tau_p = stats.kendalltau(tier_num, df[lab_col])

    bands = lab_rating_bands(df[lab_col], k)
    df["lab_band"] = bands
    band_num = bands.str.extract(r"(\d+)").astype(int)[0]
    ari = adjusted_rand_score(band_num, tier_num)
    nmi = normalized_mutual_info_score(band_num, tier_num)
    hom, comp, vm = homogeneity_completeness_v_measure(band_num, tier_num)

    means = [g.mean() for g in groups]
    monotonic = all(means[i] > means[i + 1] for i in range(len(means) - 1))

    # pairwise adjacent-tier Mann-Whitney (Bonferroni)
    pairs = []
    for i in range(len(tiers) - 1):
        u, p = stats.mannwhitneyu(groups[i], groups[i + 1], alternative="greater")
        pairs.append(dict(pair=f"{tiers[i]} > {tiers[i + 1]}",
                          p_value=min(1.0, p * (len(tiers) - 1))))

    return dict(
        n_batches=int(len(df)),
        k=int(k),
        silhouette=float(silhouette_score(X, df["cluster"])),
        calinski_harabasz=float(calinski_harabasz_score(X, df["cluster"])),
        davies_bouldin=float(davies_bouldin_score(X, df["cluster"])),
        anova_F=float(f_stat), anova_p=float(f_p),
        kruskal_H=float(h_stat), kruskal_p=float(h_p),
        eta_squared=eta_squared(groups),
        spearman_rho_tier_vs_lab=float(rho), spearman_p=float(rho_p),
        kendall_tau=float(tau), kendall_p=float(tau_p),
        adjusted_rand_index=float(ari),
        normalized_mutual_info=float(nmi),
        homogeneity=float(hom), completeness=float(comp), v_measure=float(vm),
        tier_means_monotonic_with_lab=bool(monotonic),
        tier_mean_lab_value={t: float(m) for t, m in zip(tiers, means)},
        adjacent_tier_tests=pairs,
    )


# --------------------------------------------------------------------------- #
# PLOTS
# --------------------------------------------------------------------------- #
def plot_k_selection(scores: pd.DataFrame, chosen_k: int, out: Path) -> None:
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a, col, title in zip(
        ax, ["inertia", "silhouette", "calinski_harabasz", "davies_bouldin"],
        ["Elbow (inertia)", "Silhouette (higher better)",
         "Calinski-Harabasz (higher better)", "Davies-Bouldin (lower better)"],
    ):
        a.plot(scores.k, scores[col], marker="o")
        a.axvline(chosen_k, color="crimson", ls="--", label=f"chosen k={chosen_k}")
        a.set_title(title); a.set_xlabel("k"); a.grid(alpha=.3)
    ax[0].legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_pca(X: np.ndarray, df: pd.DataFrame, km: KMeans, out: Path) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    P = pca.fit_transform(X)
    C = pca.transform(km.cluster_centers_)
    tiers = sorted(df.tier.unique(), key=lambda t: int(t.split()[1]))
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("viridis_r", len(tiers))
    for t, col in zip(tiers, palette):
        m = (df.tier == t).values
        ax.scatter(P[m, 0], P[m, 1], s=10, alpha=.6, color=col, label=t)
    for cl, t in df.groupby("cluster").tier.first().items():
        ax.scatter(*C[cl], marker="X", s=200, color="black", edgecolor="white")
        ax.annotate(t, C[cl], xytext=(6, 6), textcoords="offset points", weight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.set_title("k-Means recyclability tiers (PCA projection)")
    ax.legend(title="Tier"); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_silhouette(X: np.ndarray, df: pd.DataFrame, out: Path) -> None:
    s = silhouette_samples(X, df["cluster"])
    fig, ax = plt.subplots(figsize=(7, 5))
    y0 = 0
    tiers = sorted(df.tier.unique(), key=lambda t: int(t.split()[1]))
    for t in tiers:
        v = np.sort(s[(df.tier == t).values])
        ax.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, alpha=.7, label=t)
        y0 += len(v) + 20
    ax.axvline(s.mean(), color="red", ls="--")
    ax.set_title("Silhouette per batch"); ax.set_xlabel("silhouette"); ax.set_yticks([])
    ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_validation(df: pd.DataFrame, lab_col: str, out: Path) -> None:
    order = sorted(df.tier.unique(), key=lambda t: int(t.split()[1]))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="tier", y=lab_col, order=order, palette="viridis_r", ax=ax[0])
    sns.stripplot(data=df.sample(min(len(df), 500), random_state=1), x="tier", y=lab_col,
                  order=order, color="k", size=2, alpha=.3, ax=ax[0])
    ax[0].set_title("Lab recovery value by k-Means tier")
    ct = pd.crosstab(df.tier, df.lab_band, normalize="index").reindex(order)
    sns.heatmap(ct, annot=True, fmt=".0%", cmap="YlGnBu", ax=ax[1])
    ax[1].set_title("Tier vs lab-rating band (row %)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_profiles(profile: pd.DataFrame, out: Path) -> None:
    cols = [PURITY_COL, "valuable_metal_pct", "fe_pct", "hazard_metal_pct", "contamination_index"]
    z = (profile[cols] - profile[cols].mean()) / (profile[cols].std() + 1e-9)
    fig, ax = plt.subplots(figsize=(8, 4 + .3 * len(z)))
    sns.heatmap(z, annot=profile[cols].round(1), fmt="", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("Tier profiles (colour = z-score, text = mean value)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_origin_mix(df: pd.DataFrame, out: Path) -> None:
    order = sorted(df.tier.unique(), key=lambda t: int(t.split()[1]))
    ct = pd.crosstab(df.tier, df[ORIGIN_COL], normalize="index").reindex(order)
    ax = ct.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="tab20")
    ax.set_ylabel("share of tier"); ax.set_title("Source-origin mix per tier")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV of batches (omit to use synthetic data)")
    ap.add_argument("--n", type=int, default=1500, help="synthetic sample size")
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--lab-col", default=LAB_COL_DEFAULT, help="lab recovery value column (validation only)")
    ap.add_argument("--k", type=int, default=None, help="force number of tiers (default: auto)")
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--out", default="outputs", help="output directory")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)

    # ---- Step 1: compile features -----------------------------------
    raw = load_data(args.data, args.n, args.seed)
    validate_schema(raw, args.lab_col)
    df = engineer_features(clean_data(raw, args.lab_col))
    df.to_csv(out / "01_compiled_features.csv", index=False)

    pre, numeric_cols, _ = build_preprocessor(df)
    X = pre.fit_transform(df.drop(columns=[args.lab_col]))     # lab col never used here
    feat_names = list(pre.get_feature_names_out())
    print(f"[features] {X.shape[1]} model features: {len(numeric_cols)} numeric + origin one-hot")

    # ---- Step 2: k-Means ------------------------------------------------
    scores = evaluate_k_range(X, args.k_min, args.k_max)
    scores.to_csv(out / "02_k_selection_scores.csv", index=False)
    k = args.k or pick_k(scores)
    plot_k_selection(scores, k, out / "plot_k_selection.png")
    print(f"[kmeans] chosen k = {k}")
    print(scores.round(3).to_string(index=False))

    km = KMeans(n_clusters=k, n_init=50, random_state=args.seed).fit(X)
    df["cluster"] = km.labels_
    tier_map = order_clusters_into_tiers(df, km.labels_)
    df["tier"] = df["cluster"].map(tier_map)
    stab = stability_ari(X, k)
    print(f"[kmeans] bootstrap stability (mean ARI) = {stab:.3f}")

    profile = (df.groupby("tier")
                 .agg(n=(ID_COL, "count"),
                      **{c: (c, "mean") for c in [PURITY_COL, "valuable_metal_pct", "fe_pct",
                                                  "hazard_metal_pct", "contamination_index"]},
                      lab_mean=(args.lab_col, "mean"))
                 .round(2))
    top_origin = df.groupby("tier")[ORIGIN_COL].agg(lambda s: s.value_counts().idxmax())
    profile["dominant_origin"] = top_origin
    profile.to_csv(out / "03_tier_profiles.csv")
    print("\n[profiles]\n", profile.to_string())

    # ---- Step 3: validate vs lab ratings --------------------------------
    metrics = validate_against_lab(df, args.lab_col, X, k)
    metrics["bootstrap_stability_ari"] = stab
    print("\n[validation]")
    for key in ["silhouette", "calinski_harabasz", "davies_bouldin", "anova_F", "anova_p",
                "kruskal_p", "eta_squared", "spearman_rho_tier_vs_lab",
                "adjusted_rand_index", "normalized_mutual_info", "v_measure",
                "tier_means_monotonic_with_lab"]:
        v = metrics[key]
        print(f"  {key:32s}: {v:.4g}" if isinstance(v, float) else f"  {key:32s}: {v}")
    for p in metrics["adjacent_tier_tests"]:
        print(f"  {p['pair']:20s} Bonferroni p = {p['p_value']:.2e}")

    with open(out / "04_validation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.crosstab(df.tier, df.lab_band).to_csv(out / "05_tier_vs_lab_band_crosstab.csv")

    # ---- outputs ---------------------------------------------------------
    df.drop(columns=["cluster"]).rename(columns={"tier": "recyclability_tier"}) \
      .to_csv(out / "06_batches_with_tiers.csv", index=False)
    plot_pca(X, df, km, out / "plot_pca_tiers.png")
    plot_silhouette(X, df, out / "plot_silhouette.png")
    plot_validation(df, args.lab_col, out / "plot_lab_validation.png")
    plot_profiles(profile, out / "plot_tier_profiles.png")
    plot_origin_mix(df, out / "plot_origin_mix.png")
    joblib.dump({"preprocessor": pre, "kmeans": km, "tier_map": tier_map,
                 "feature_names": feat_names}, out / "model.joblib")
    print(f"\n[done] all artifacts saved in ./{out}/")


# --------------------------------------------------------------------------- #
# Inference helper for new batches
# --------------------------------------------------------------------------- #
def predict_tier(new_batches: pd.DataFrame, model_path: str = "outputs/model.joblib") -> pd.Series:
    """Assign recyclability tiers to new batches using a saved model."""
    bundle = joblib.load(model_path)
    feats = engineer_features(new_batches)
    X = bundle["preprocessor"].transform(feats)
    cl = bundle["kmeans"].predict(X)
    return pd.Series(cl, index=new_batches.index).map(bundle["tier_map"]).rename("recyclability_tier")


if __name__ == "__main__":
    main()
