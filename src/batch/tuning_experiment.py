"""Reproduce the series-grouped, post-round probability comparison."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits

from src.batch.train import (
    build_models,
    build_preprocessor,
    get_feature_columns,
    get_project_root,
    load_gold_dataset,
)

SEED = 42
FOLDS = 3
THRESHOLD = 0.5
BOOTSTRAPS = 5000
REPEATS = 50
WARMUPS = 5
BATCH_SIZES = (1, 32)
OUTPUT = get_project_root() / "experiments" / "hyperparameter_tuning"
GOLD = Path("data/gold/round_team_features.parquet")
RAW = Path("data/raw/valorant_pro_matches_full_data/valorant.sqlite")
HISTORICAL_IDS = Path("artifacts/test_game_ids.json")

# the unchanged configuration is the first candidate, so exact cv ties favor it
SEARCH = {
    "Logistic Regression": [
        {}, {"C": [0.0001, 0.001, 0.01, 0.1, 10.0]},
    ],
    "Random Forest": [
        {},
        {"n_estimators": [96], "max_depth": [8, 13], "min_samples_leaf": [20, 100]},
    ],
    "XGBoost": [
        {},
        {"n_estimators": [120, 280], "max_depth": [3, 7], "min_child_weight": [20]},
    ],
}


def write_json(name, value):
    (OUTPUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_model():
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def classifier_parameters(model):
    parameters = model.named_steps["classifier"].get_params()
    return {
        key: "NaN" if isinstance(value, float) and np.isnan(value) else value
        for key, value in parameters.items()
    }


def prepare_data(root, gold):
    with sqlite3.connect(f"{(root / RAW).as_uri()}?mode=ro", uri=True) as db:
        games = pd.read_sql_query(
            """
            select GameID, MatchID, Map,
                   Team1_TotalRounds as Final1, Team2_TotalRounds as Final2
            from Games
            """,
            db,
        )
        matches = pd.read_sql_query("select MatchID, Date from Matches", db)
    rows = gold.merge(games, on=["GameID", "MatchID", "Map"], how="left", validate="many_to_one")
    rows = rows.merge(matches, on="MatchID", how="left", validate="many_to_one")
    if rows[["GameID", "MatchID", "Final1", "Final2", "Date"]].isna().any().any():
        raise ValueError("missing verified map, series, final-score, or date metadata")
    if rows.groupby("GameID").MatchID.nunique().ne(1).any():
        raise ValueError("each map must belong to exactly one series")
    if rows.duplicated(["GameID", "Round", "Team"]).any():
        raise ValueError("duplicate team-round observations")

    map_targets = rows.groupby(["GameID", "Team"]).Target.agg(["min", "max"])
    valid_maps = map_targets.groupby("GameID").agg(
        teams=("min", "size"), wins=("min", "sum"), max_wins=("max", "sum"),
        minimum=("min", "min"), maximum=("max", "max"),
    )
    valid_maps = valid_maps.query(
        "teams == 2 and wins == 1 and max_wins == 1 and minimum == 0 and maximum == 1"
    )
    labeled = rows[rows.GameID.isin(valid_maps.index)]
    consistent = labeled[
        (labeled.Round >= 1)
        & (labeled.Team1Score + labeled.Team2Score == labeled.Round)
        & labeled.Team1Score.between(0, labeled.Final1)
        & labeled.Team2Score.between(0, labeled.Final2)
    ]
    live = consistent[consistent.Round < consistent.Final1 + consistent.Final2]
    paired = live.groupby(["GameID", "Round"]).Target.transform("size").eq(2)
    eligible = live[paired].sort_values(["MatchID", "GameID", "Round", "Team"]).reset_index(drop=True)
    if eligible.groupby(["GameID", "Round"]).Target.sum().ne(1).any():
        raise ValueError("each eligible round must have complementary targets")
    audit = {
        "raw_rows": len(gold), "raw_maps": gold.GameID.nunique(),
        "raw_series": gold.MatchID.nunique(), "raw_date_min": rows.Date.min(),
        "raw_date_max": rows.Date.max(), "invalid_label_rows": len(rows) - len(labeled),
        "invalid_label_maps": rows.GameID.nunique() - len(valid_maps),
        "inconsistent_score_rows": len(labeled) - len(consistent),
        "terminal_rows": len(consistent) - len(live),
        "unpaired_rows": len(live) - len(eligible),
    }
    return eligible, audit


def partitions(rows, gold, root, audit):
    holdout = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    training, testing = next(holdout.split(rows, groups=rows.MatchID))
    train, test = rows.iloc[training], rows.iloc[testing]
    folds = list(GroupKFold(n_splits=FOLDS).split(train, groups=train.MatchID))
    memberships = {}
    for fold, (fit, validation) in enumerate(folds, start=1):
        assert set(train.iloc[fit].MatchID).isdisjoint(train.iloc[validation].MatchID)
        memberships.update(dict.fromkeys(train.iloc[validation].MatchID, fold))
    assert set(train.MatchID).isdisjoint(test.MatchID)
    assert set(train.GameID).isdisjoint(test.GameID)
    manifest = rows.groupby(["MatchID", "GameID", "Date"], as_index=False).size()
    manifest = manifest.rename(columns={"size": "eligible_rows"})
    manifest["validation_fold"] = manifest.MatchID.map(memberships).astype("Int64")
    manifest["partition"] = np.where(manifest.validation_fold.isna(), "test", "train")
    manifest.to_csv(OUTPUT / "split_manifest.csv", index=False)

    old_ids = set(map(str, json.loads((root / HISTORICAL_IDS).read_text())))
    old_series = set(gold.loc[gold.GameID.isin(old_ids), "MatchID"])
    historical_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    _, original_test = next(historical_split.split(gold, groups=gold.GameID))
    original_ids = set(gold.iloc[original_test].GameID)
    audit.update({
        "historical_artifact_test_maps": len(old_ids),
        "historical_artifact_equals_original_trainer_split": old_ids == original_ids,
        "test_maps_in_historical_holdout": len(set(test.GameID) & old_ids),
        "test_series_with_historical_holdout_maps": len(set(test.MatchID) & old_series),
        "test_maps_in_original_trainer_split": len(set(test.GameID) & original_ids),
        "partitions": {
            name: {
                "rows": len(part), "maps": part.GameID.nunique(), "series": part.MatchID.nunique(),
                "date_min": part.Date.min(), "date_max": part.Date.max(),
            }
            for name, part in (("train", train), ("test", test))
        },
    })
    return train, test, folds


def probability_metrics(target, probability):
    labels = probability >= THRESHOLD
    return {
        "log_loss": log_loss(target, probability),
        "brier": brier_score_loss(target, probability),
        "roc_auc": roc_auc_score(target, probability),
        "accuracy": accuracy_score(target, labels),
        "f1": f1_score(target, labels),
    }


def row_log_loss(target, probability):
    probability = np.clip(probability, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    return -np.where(target == 1, np.log(probability), np.log1p(-probability))


def log_loss_interval(test, before, after):
    target = test.Target.to_numpy()
    difference = row_log_loss(target, after) - row_log_loss(target, before)
    series = test.assign(difference=difference).groupby("MatchID").difference.agg(["sum", "size"])
    totals = series["sum"].to_numpy()
    counts = series["size"].to_numpy()
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(BOOTSTRAPS):
        sample = rng.integers(len(series), size=len(series))
        estimates.append(totals[sample].sum() / counts[sample].sum())
    return np.quantile(estimates, [0.025, 0.975])


def benchmark(models, features):
    # alternate model order and reuse each input frame for every model
    rng = np.random.default_rng(SEED)
    results = {key: {} for key in models}
    for size in BATCH_SIZES:
        batches = [features.iloc[rng.choice(len(features), size, replace=False)] for _ in range(REPEATS)]
        for model in models.values():
            for batch in batches[:WARMUPS]:
                model.predict_proba(batch)
        elapsed = {key: [] for key in models}
        keys = list(models)
        for batch in batches:
            for index in rng.permutation(len(keys)):
                key = keys[index]
                start = perf_counter_ns()
                models[key].predict_proba(batch)
                elapsed[key].append((perf_counter_ns() - start) / 1_000_000)
        for key, timings in elapsed.items():
            results[key][f"inference_ms_batch_{size}"] = float(np.median(timings))
    return results


def save_calibration(test, probabilities):
    import matplotlib.pyplot as plt

    figure, panels = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True, sharey=True, layout="constrained")
    for name, panel in zip(SEARCH, panels):
        panel.plot([0, 1], [0, 1], "--", color="0.6", label="Ideal")
        for variant in ("Before", "After"):
            observed, predicted = calibration_curve(
                test.Target, probabilities[name, variant], n_bins=10, strategy="uniform"
            )
            panel.plot(predicted, observed, marker="o", markersize=4, label=variant)
        panel.set(title=name, xlabel="Mean predicted probability", xlim=(0, 1), ylim=(0, 1))
        panel.set_aspect("equal")
    panels[0].set_ylabel("Observed win fraction")
    panels[-1].legend(loc="lower right", fontsize=8)
    figure.savefig(OUTPUT / "calibration.png", dpi=200)
    plt.close(figure)


def run():
    root = get_project_root()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gold = load_gold_dataset(root)
    features = [column for column in get_feature_columns(gold) if column != "TeamMapBias"]
    rows, audit = prepare_data(root, gold)
    train, test, folds = partitions(rows, gold, root, audit)
    x_train, y_train = train[features], train.Target
    x_test = test[features]
    baselines = build_models(build_preprocessor(features))
    write_json("design.json", {
        "inputs_sha256": {str(path): fingerprint(root / path) for path in (GOLD, RAW, HISTORICAL_IDS)},
        "features": features,
        "feature_missing_rows": {column: int(rows[column].isna().sum()) for column in features},
        "group": "MatchID", "split": "GroupShuffleSplit", "test_fraction": 0.2,
        "cv": "GroupKFold", "folds": FOLDS, "cv_selection": "lowest mean fold log loss",
        "seed": SEED, "threshold": THRESHOLD, "bootstrap_draws": BOOTSTRAPS,
        "preprocessing": {"imputer": "median", "scaler": "StandardScaler"},
        "baseline_parameters": {
            name: classifier_parameters(model) for name, model in baselines.items()
        },
        "search_space": SEARCH,
        "benchmark": {"batch_sizes": BATCH_SIZES, "repeats": REPEATS, "warmups": WARMUPS},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu": cpu_model(),
            "logical_cpus_available": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "native_thread_limit": 4, "joblib_cpu_limit": os.environ.get("LOKY_MAX_CPU_COUNT"),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "joblib",
                "matplotlib", "threadpoolctl",
            )},
        },
        "eligibility_and_split": audit,
    })

    models, selected, cv_tables = {}, {}, []
    with threadpool_limits(limits=4):
        # complete all selection and final fits before computing any test scores
        for name, baseline in baselines.items():
            print(f"searching {name}", flush=True)
            grid = [
                {f"classifier__{key}": values for key, values in params.items()}
                for params in SEARCH[name]
            ]
            search = GridSearchCV(
                baseline, grid, scoring="neg_log_loss", cv=folds,
                n_jobs=1, refit=False, error_score="raise", verbose=3,
            )
            search.fit(x_train, y_train, groups=train.MatchID)
            cv = pd.DataFrame(search.cv_results_)
            scores = cv.filter(regex=r"^split\d+_test_score$").mul(-1)
            scores.columns = [f"fold_{fold}_log_loss" for fold in range(1, FOLDS + 1)]
            scores["mean_log_loss"] = -cv.mean_test_score
            scores["sd_log_loss"] = cv.std_test_score
            scores["rank"] = cv.rank_test_score
            scores["parameters_changed"] = cv.params.map(json.dumps)
            scores.insert(0, "algorithm", name)
            cv_tables.append(scores)
            tuned = clone(baseline).set_params(**search.best_params_)
            selected[name] = {
                "parameters": classifier_parameters(tuned),
                "selected_overrides": search.best_params_,
                "mean_cv_log_loss": -search.best_score_,
                "baseline_mean_cv_log_loss": float(scores.mean_log_loss.iloc[0]),
            }
            for variant, model in (("Before", clone(baseline)), ("After", tuned)):
                print(f"fitting {name} on the full training set ({variant})", flush=True)
                start = perf_counter_ns()
                models[name, variant] = model.fit(x_train, y_train)
                seconds = (perf_counter_ns() - start) / 1_000_000_000
                print(f"finished {name} ({variant}) in {seconds:.1f}s", flush=True)

        probabilities = {
            key: model.predict_proba(x_test)[:, 1].astype(np.float64)
            for key, model in models.items()
        }
        timings = benchmark(models, x_test)

    results = []
    for name in baselines:
        before, after = probabilities[name, "Before"], probabilities[name, "After"]
        row = {"algorithm": name}
        first = probability_metrics(test.Target, before) | timings[name, "Before"]
        second = probability_metrics(test.Target, after) | timings[name, "After"]
        for metric in first:
            row[f"{metric}_before"] = first[metric]
            row[f"{metric}_after"] = second[metric]
            row[f"{metric}_change"] = second[metric] - first[metric]
        interval = log_loss_interval(test, before, after)
        row["log_loss_change_ci95_low"], row["log_loss_change_ci95_high"] = interval
        results.append(row)

    comparison = pd.DataFrame(results)
    pd.concat(cv_tables, ignore_index=True).to_csv(OUTPUT / "cv_scores.csv", index=False)
    write_json("selected_parameters.json", selected)
    comparison.to_csv(OUTPUT / "comparison.csv", index=False)
    save_calibration(test, probabilities)
    return comparison


if __name__ == "__main__":
    print(run().to_string(index=False))
