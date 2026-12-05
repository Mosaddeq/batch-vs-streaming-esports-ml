# V. Results

## A. Predictive performance

The seven-feature comparison used 461,058 training and 117,212 held-out non-terminal team-rounds from the saved series split. At a 0.5 threshold, accuracy ranged from 0.7590 to 0.7597. Retained XGBoost had the highest ROC-AUC (0.8440), while the selected Random Forest had the highest positive-class F1 (0.7601). Logistic Regression made 176 fewer false-positive predictions than Random Forest and 126 fewer than XGBoost, but missed 252 and 211 more eventual wins, respectively. Random Forest recovered 41 more wins than XGBoost at the cost of 50 more false positives. These are descriptive differences on the same held-out set. See [classification metrics](classification_metrics.csv).

## B. Hyperparameter tuning and probability calibration

Random Forest tuning reduced test log loss by 0.002875 (selected minus baseline, paired 95% interval [−0.003475, −0.002221]) and reduced Brier score from 0.162172 to 0.161709. The improvement is small in absolute terms and supported on this cohort. Logistic Regression selected C=0.1, but test log loss increased by only 0.00000150 and its paired interval spans zero. XGBoost is reported as a retained baseline because its candidate-level records are absent. It had the lowest test log loss (0.483621) and Brier score (0.161248) of the three configurations. The intervals resample whole test series for the within-model before/after contrasts. The saved reliability curves use original probabilities in ten equal-width bins. See [tuning comparison](tuning_comparison.csv), [bootstrap results](bootstrap_summary.csv), and [calibration](calibration_curves.pdf).

## C. Statistical feature association

Score difference had the strongest marginal association with eventual map outcome (Pearson r=0.5880, Spearman ρ=0.6058; 610,160 rows). Economy advantage had r=0.3121, falling to 0.0473 within exact round and score-difference states. Economy ratio showed a weak linear association (r=0.0137) and a stronger rank association (ρ=0.2586). Buy advantage and buy ratio had marginal correlations of 0.1906 and 0.1680 and within-state correlations of 0.0154 and 0.0143.

Across 30,822 verified predecessor observations in 667 series, map-win rates were 67.76% after a previous-round win and 32.08% after a loss. The gap was 35.68 percentage points (95% series-bootstrap interval [31.13, 40.26]). The economy pair (ρ=0.9158) and buy pair (ρ=0.9012) are feature–feature comparisons between measures with shared inputs. General Gold associations include terminal rounds. The momentum result is limited to observations with a verifiable preceding winner. Clustered inference accounts for dependence within series, and the associations do not identify causal effects. TeamMapBias uses corpus-wide outcomes and was excluded from the predictive analysis. See [association summary](feature_association_summary.csv).

## D. Computational efficiency

Selected Logistic Regression had median inference times of 4.127 ms for one row and 4.162 ms for 32 rows. Retained XGBoost took 1.26 and 1.30 times as long. Selected Random Forest took 10.40 and 11.73 times as long as Logistic Regression despite speedups of 1.78× and 1.55× relative to its own baseline. Each median uses 50 local prediction calls after five warm-up calls and includes preprocessing. See [inference timing](inference_timing.pdf).

## E. End-to-end streaming latency

The December seven-feature Logistic Regression replay returned 102/102 predictions across three replays of game 2241, with no publication failures or retrieval timeouts. Pooled median latency was 1,922.283 ms, nearest-rank p95 was 2,426.479 ms, and maximum was 2,600.089 ms. Replay medians ranged from 1,837.938 to 1,948.756 ms and p95 values from 2,077.434 to 2,474.852 ms. These observations are repeated deliveries of 34 distinct events from one game. Six measured events were terminal team-rounds. The producer-to-FastAPI interval includes polling. Dashboard freshness, rendering, and the separate explanation route were outside the measurement. See [per-replay results](streaming_latency_per_replay.csv) and [December ECDF](streaming_latency_ecdf.pdf).

## Manuscript placement

For a 1.5–2-page Results section, use one compact model table covering discrimination and probability metrics, plus the December ECDF. Include the calibration panels if space permits. Keep the nearly overlapping ROC curves, confusion matrices, full association table, and timing comparison as supplementary evidence.
