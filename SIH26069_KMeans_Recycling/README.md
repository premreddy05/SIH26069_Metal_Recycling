# SIH26069 – K-Means Clustering of Metal Recycling Streams

Segments recovered metal/material batches into recyclability tiers using k-Means
and validates the tiers against lab-assessed recovery-value ratings.

## Run
    pip install -r requirements.txt
    python recycling_kmeans.py                      # synthetic demo data
    python recycling_kmeans.py --data batches.csv --lab-col lab_recovery_value
    python recycling_kmeans.py --k 4                # force number of tiers

## Required CSV columns
source_origin, fe_pct, al_pct, cu_pct, zn_pct, ni_pct, pb_pct, purity_pct,
moisture_pct, oil_coating_pct, nonmetal_contam_pct, particle_size_mm,
lab_recovery_value (validation only), batch_id (optional)

## Pipeline
1. Features: composition, purity, contamination, particle size, source origin
   + derived (valuable-metal %, ferrous ratio, hazardous-metal %, contamination
   index, composition entropy). Skewed columns log1p-transformed, then scaled.
2. k-Means: k chosen by rank-averaging silhouette, Calinski-Harabasz and
   Davies-Bouldin over k=3..6 (elbow plot over 2..10). Clusters are ordered into
   Tier 1 (best) .. Tier k using a feature-based recyclability score, NOT the lab data.
3. Validation vs lab values: ANOVA, Kruskal-Wallis, eta-squared, Spearman/Kendall,
   adjacent-tier Mann-Whitney (Bonferroni), ARI/NMI/V-measure vs lab quantile bands,
   monotonicity check, bootstrap stability.

## Outputs (./outputs)
CSV tables (features, k scores, tier profiles, validation crosstab, batches with tiers),
validation_metrics.json, model.joblib, and PNG plots.

## Score new batches
    from recycling_kmeans import predict_tier
    predict_tier(new_df, "outputs/model.joblib")
