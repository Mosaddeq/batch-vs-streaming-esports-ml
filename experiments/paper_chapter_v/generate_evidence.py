"""Build Chapter V evidence without exporting models or running benchmarks."""
import argparse
import hashlib
import json
import math
import sqlite3
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_score, recall_score, roc_curve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OFFLINE = ROOT / "experiments/hyperparameter_tuning"
DECEMBER = ROOT / "experiments/streaming_latency/benchmark-20261201T002632Z-c5b79f45fb824604b5269988ff223c32"
sys.path.insert(0, str(ROOT))

from src.batch.train import build_models, build_preprocessor, load_gold_dataset
from src.batch.tuning_experiment import classifier_parameters, prepare_data, probability_metrics

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=350)
    plt.close(fig)


def prepare_cohort(design):
    for relative, expected in design["inputs_sha256"].items():
        with (ROOT / relative).open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Input differs from saved design: {relative}")

    gold = load_gold_dataset(ROOT)
    eligible, _ = prepare_data(ROOT, gold)
    manifest = pd.read_csv(OFFLINE / "split_manifest.csv", dtype={"GameID": str, "MatchID": str})
    keys = ["MatchID", "GameID", "Date"]
    counts = eligible.groupby(keys).size().rename("actual").reset_index()
    checked = manifest.merge(counts, on=keys, how="outer", validate="one_to_one")
    if not checked["eligible_rows"].eq(checked["actual"]).all():
        raise ValueError("Reconstructed eligibility differs from saved manifest")

    rows = eligible.merge(manifest[keys + ["partition"]], on=keys, validate="many_to_one", sort=False)
    train = rows.loc[rows.partition.eq("train")]
    test = rows.loc[rows.partition.eq("test")]
    if (len(train), len(test)) != (461058, 117212) or set(train.MatchID) & set(test.MatchID):
        raise ValueError("Unexpected split size or overlap")
    return train, test


def classification(design, comparison):
    train, test = prepare_cohort(design)
    features = design["features"]
    if (features != ["ScoreDiff", "Round", "EconomyAdv", "EconomyRatio", "BuyAdvantage",
                     "BuyAdvRatio", "PrevRoundWin"] or design["group"] != "MatchID"
            or design["threshold"] != 0.5):
        raise ValueError("Unexpected evaluation design")
    selected = json.loads((OFFLINE / "selected_parameters.json").read_text())
    actual = test.Target
    destination = []
    fig_roc, roc = plt.subplots(figsize=(3.5, 3.25), layout="constrained")
    fig_cm, panels = plt.subplots(1, 3, figsize=(7.1, 2.65), layout="constrained")
    colors = ["#145873", "#b34b24", "#207454"]
    styles = ["-", "--", "-."]
    with threadpool_limits(limits=design["environment"]["native_thread_limit"]):
        for (name, model), panel, color, style in zip(
            build_models(build_preprocessor(features)).items(), panels, colors, styles
        ):
            config = selected.get(name)
            variant = "selected" if config else "retained baseline"
            if config:
                model.set_params(**config["selected_overrides"])
            expected_parameters = config["parameters"] if config else design["baseline_parameters"][name]
            if classifier_parameters(model) != expected_parameters:
                raise ValueError(f"Estimator parameters differ for {name}")
            print(f"Fitting {name} ({variant})", flush=True)
            model.fit(train[features], train.Target)
            if list(model.classes_) != [0, 1]:
                raise ValueError(f"Unexpected class ordering for {name}")
            prob = model.predict_proba(test[features])[:, 1].astype(np.float64)
            predicted = prob >= design["threshold"]
            metrics = probability_metrics(actual, prob)
            saved_variant = "after" if config else "before"
            differences = {key: value - comparison.loc[name, f"{key}_{saved_variant}"]
                           for key, value in metrics.items()}
            print(name, differences, flush=True)
            if max(map(abs, differences.values())) > 1e-10:
                raise ValueError(f"Reproduction differs from saved metrics for {name}: {differences}")
            matrix = confusion_matrix(actual, predicted, labels=[0, 1])
            tn, fp, fn, tp = matrix.ravel()
            destination.append(dict(
                algorithm=name, configuration=variant, observations=len(test), threshold=design["threshold"],
                positive_class=1, **metrics, precision=precision_score(actual, predicted),
                recall=recall_score(actual, predicted), tp=tp, tn=tn, fp=fp, fn=fn,
                **{f"{key}_delta_vs_saved": diff for key, diff in differences.items()}
            ))
            fpr, tpr, _ = roc_curve(actual, prob)
            roc.plot(fpr, tpr, color=color, linestyle=style,
                     label=f"{name} ({metrics['roc_auc']:.3f})")
            ConfusionMatrixDisplay(matrix, display_labels=["Loss", "Win"]).plot(
                ax=panel, colorbar=False, cmap="Blues", values_format=",d"
            )
            panel.set(title=name, xlabel="Predicted", ylabel="Observed")
    roc.plot([0, 1], [0, 1], ":", color="0.5")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    roc.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig_roc, "roc_curves")
    save(fig_cm, "confusion_matrices")
    pd.DataFrame(destination).to_csv(OUT / "classification_metrics.csv", index=False)


def saved_notebook_table(notebook, cell_number):
    cell = notebook["cells"][cell_number - 1]
    html = "".join(next(output["data"]["text/html"] for output in cell["outputs"]
                        if "text/html" in output.get("data", {})))
    table = ET.fromstring(html[html.index("<table"):html.index("</table>") + len("</table>")])
    columns = [field.text or "" for field in table.find("thead").find("tr")]
    entries = [[field.text for field in row] for row in table.find("tbody")]
    frame = pd.DataFrame(entries, columns=["predictor", *columns[1:]]).set_index("predictor")
    return frame.apply(pd.to_numeric)


def extract_offline(design, comparison):
    chosen = json.loads((OFFLINE / "selected_parameters.json").read_text())
    cv = pd.read_csv(OFFLINE / "cv_scores.csv").set_index("algorithm")
    variants = []
    for name, metrics in comparison.iterrows():
        for variant in ("before", "after"):
            parameters = design["baseline_parameters"][name]
            selected_cv = baseline_cv = None
            if name in chosen:
                baseline_cv = chosen[name]["baseline_mean_cv_log_loss"]
                selected_cv = chosen[name]["mean_cv_log_loss"]
                if variant == "after":
                    parameters = chosen[name]["parameters"]
            candidate_rows = cv.loc[[name]] if name in cv.index else cv.iloc[:0]
            selected_row = candidate_rows.loc[candidate_rows["rank"].eq(1) if variant == "after"
                                              else candidate_rows["parameters_changed"].eq("{}")]
            fold_scores = {f"cv_fold_{fold}_log_loss": selected_row.iloc[0][f"fold_{fold}_log_loss"]
                           if len(selected_row) else None for fold in (1, 2, 3)}
            variants.append(dict(
                algorithm=name, variant=variant, observations=117212,
                configuration=("baseline" if variant == "before" else
                               ("selected" if name in chosen else "retained baseline")),
                estimator_parameters=json.dumps(parameters, sort_keys=True),
                mean_cv_log_loss=baseline_cv if variant == "before" else selected_cv, **fold_scores,
                **{metric: metrics[f"{metric}_{variant}"] for metric in
                   ("accuracy", "f1", "roc_auc", "log_loss", "brier")}
            ))
    pd.DataFrame(variants).to_csv(OUT / "tuning_comparison.csv", index=False)
    comparison[["log_loss_change", "log_loss_change_ci95_low", "log_loss_change_ci95_high"]].assign(
        direction="after minus before", cluster="MatchID", clusters=1424, resamples=5000, seed=42,
        weighting="team-round observations", interval="95% percentile"
    ).to_csv(OUT / "bootstrap_summary.csv")
    assoc = json.loads((ROOT / "notebooks/feature_association_tests.ipynb").read_text())
    wald = saved_notebook_table(assoc, 13).drop(columns=["Rows", "GameIDs", "MatchID clusters"])
    within = saved_notebook_table(assoc, 19)[["Round–score groups", "Within-group Pearson r"]]
    saved_notebook_table(assoc, 7).join(wald).join(within).assign(
        population=lambda table: np.where(table.index == "PrevRoundWin",
                                          "verified predecessor subset", "Gold including terminal rounds")
    ).to_csv(OUT / "feature_association_summary.csv")

    timings = []
    for name, row in comparison.iterrows():
        for size in (1, 32):
            baseline = row[f"inference_ms_batch_{size}_before"]
            after = row[f"inference_ms_batch_{size}_after"]
            timings.append(dict(algorithm=name, batch_size=size, baseline_median_ms=baseline,
                                selected_median_ms=after, baseline_over_selected=baseline / after,
                                timed_calls=50, warmup_calls=5))
    timing = pd.DataFrame(timings)
    timing.to_csv(OUT / "inference_timing_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.65), sharey=True, layout="constrained")
    for ax, size in zip(axes, (1, 32)):
        subset = timing.loc[timing.batch_size.eq(size)]
        places = np.arange(len(subset))
        ax.barh(places + 0.16, subset.baseline_median_ms, height=0.29, color="#64748b", label="Baseline")
        ax.barh(places - 0.16, subset.selected_median_ms, height=0.29, color="#145873", label="Selected / retained")
        ax.set(yticks=places, yticklabels=["Logistic regression", "Random forest", "XGBoost"],
               title=f"{size} " + ("row" if size == 1 else "rows"), xlabel="Median inference time (ms/call)", xlim=(0, 85))
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "inference_timing")

    source = OFFLINE / "calibration.png"
    with Image.open(source) as image:
        image.save(OUT / "calibration_curves.png", dpi=(image.width / 7.1, image.width / 7.1))
    calibration = plt.imread(source)
    height, width = calibration.shape[:2]
    fig = plt.figure(figsize=(7.1, 7.1 * height / width))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(calibration)
    ax.set_axis_off()
    fig.savefig(OUT / "calibration_curves.pdf", dpi=width / 7.1, bbox_inches=None)
    plt.close(fig)


def summarize_stream(group):
    observed = group.loc[group.status.eq("observed")].latency_ms
    values = sorted(observed)
    count = len(values)
    timed_out = group.status.eq("timed_out").sum()
    published = count + timed_out
    return dict(published=published, retrieved=count, publication_failures=group.status.eq("publish_failed").sum(),
                publication_unconfirmed=group.status.eq("publish_unconfirmed").sum(), retrieval_timeouts=timed_out,
                retrieval_success_rate=count / published, minimum_ms=min(values), mean_ms=statistics.mean(values),
                median_ms=statistics.median(values), sample_sd_ms=statistics.stdev(values),
                nearest_rank_p95_ms=values[math.ceil(0.95 * count) - 1], maximum_ms=max(values))


def extract_streaming():
    meta = json.loads((DECEMBER / "metadata.json").read_text())
    events = pd.read_csv(DECEMBER / "raw_events.csv", dtype={"source_game_id": str, "replay_id": str})
    expected_game = "latency-" + meta["run_id"] + "-" + events.replay_id + "-" + events.source_game_id
    expected_key = expected_game + ":" + events["round"].astype(str) + ":" + events.team.astype(str)
    if (not events.game_id.eq(expected_game).all() or not events.event_key.eq(expected_key).all()
            or events.event_key.duplicated().any() or set(events.source_game_id) != {"2241"}):
        raise ValueError("Unexpected replay identifiers")
    if events.replay_id.value_counts().to_dict() != meta["planned_replays"]:
        raise ValueError("Event counts differ from the replay plan")
    latency = (events.first_response_monotonic_ns - events.producer_send_monotonic_ns) / 1e6
    np.testing.assert_allclose(latency, events.latency_ms, rtol=0, atol=1e-9)
    events["latency_ms"] = latency
    measured = events.loc[events.phase.eq("measured")]
    if len(measured) != 102 or not measured.status.eq("observed").all():
        raise ValueError("Unexpected measured event coverage")
    for _, group in measured.groupby("replay_id"):
        np.testing.assert_array_equal(np.diff(group.scheduled_send_monotonic_ns), 1_000_000_000)
    if meta["cadence_s"] != 1 or meta["poll_interval_s"] != 0.1:
        raise ValueError("Cadence or polling metadata differs from the documented run")

    artifact = ROOT / meta["model_artifact"]
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError("Artifact hash differs from December metadata")
    model = joblib.load(artifact)
    features = model.feature_names_in_.tolist()
    if features != meta["model_features"] or len(features) != 7 or model.named_steps["classifier"].C != 0.1:
        raise ValueError("Unexpected December model configuration")
    gold = pd.read_parquet(ROOT / meta["source_data"],
                           columns=["GameID", "Team", "MatchID", *features])
    gold["GameID"] = gold.GameID.astype(str)
    joined = events.merge(gold, left_on=["source_game_id", "round", "team"],
                          right_on=["GameID", "Round", "Team"], validate="many_to_one")
    if len(joined) != len(events) or set(joined.MatchID.astype(str)) != {"1451"}:
        raise ValueError("Could not recover December source observations")
    expected = model.predict_proba(joined[features])[:, 1].round(3)
    np.testing.assert_allclose(expected, joined.win_probability, rtol=0, atol=1e-12)
    manifest = pd.read_csv(ROOT / meta["held_out_ids"], dtype={"GameID": str})
    game = manifest.loc[manifest.GameID.eq("2241")]
    if len(game) != 1 or game.iloc[0].partition != "test" or game.iloc[0].eligible_rows != 32:
        raise ValueError("Unexpected benchmark map manifest membership")
    source = ROOT / "data/raw/valorant_pro_matches_full_data/valorant.sqlite"
    db = sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        final_round, = db.execute(
            "SELECT Team1_TotalRounds + Team2_TotalRounds FROM Games WHERE GameID = ?", ("2241",)
        ).fetchone()
    finally:
        db.close()
    terminal = measured["round"].eq(final_round)
    if terminal.sum() != 6:
        raise ValueError("Unexpected terminal event count")

    pd.DataFrame([
        dict(replay=replay, terminal_events=group["round"].eq(final_round).sum(), **summarize_stream(group))
        for replay, group in measured.groupby("replay_id")
    ]).to_csv(OUT / "streaming_latency_per_replay.csv", index=False)
    pd.DataFrame([dict(replays=3, terminal_events=terminal.sum(), **summarize_stream(measured))]).to_csv(
        OUT / "streaming_latency_pooled.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
    samples = np.sort(measured.latency_ms.to_numpy())
    ax.step(np.r_[samples[0], samples], np.arange(len(samples) + 1) / len(samples), where="post",
            color="#145873", label="1 Dec 2026, 102 events")
    p95 = samples[math.ceil(0.95 * len(samples)) - 1]
    ax.axvline(p95, color="#b34b24", linestyle="--", linewidth=1, label=f"p95 = {p95:,.0f} ms")
    ax.set(xlabel="Producer-to-FastAPI latency (ms)", ylabel="Cumulative proportion",
           ylim=(0, 1.02))
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none",
              framealpha=1, fontsize=8)
    save(fig, "streaming_latency_ecdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-final-models", action="store_true",
                        help="Fit three final configurations in memory; no search or timing.")
    parser.add_argument("--extract-saved-evidence", action="store_true",
                        help="Extract existing results and render figures without fitting.")
    args = parser.parse_args()
    if args.fit_final_models or args.extract_saved_evidence:
        design = json.loads((OFFLINE / "design.json").read_text())
        comparison = pd.read_csv(OFFLINE / "comparison.csv", float_precision="round_trip").set_index("algorithm")
    if args.fit_final_models:
        classification(design, comparison)
    if args.extract_saved_evidence:
        extract_offline(design, comparison)
        extract_streaming()


if __name__ == "__main__":
    main()
