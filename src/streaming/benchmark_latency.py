"""Measure producer-send to first matching API response using one monotonic clock."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from time import monotonic_ns, sleep
from uuid import uuid4

import joblib
import pandas as pd
import requests
from kafka import KafkaProducer
from kafka.errors import KafkaError, KafkaTimeoutError

from src.streaming.producer import BOOTSTRAP_SERVERS, FEATURE_COLS, TOPIC_NAME, make_payload

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "data/gold/round_team_features.parquet"
TEST_IDS = ROOT / "artifacts/test_game_ids.json"
MODEL = ROOT / "artifacts/winprob_pipeline.joblib"
NS = 1_000_000_000


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 1 / NS:
        raise argparse.ArgumentTypeError("expected a finite duration of at least one nanosecond")
    return seconds


def positive_count(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive event count")
    return count


def select_events(game_ids, count, split_manifest=None):
    if split_manifest is None:
        held_out = set(map(str, json.loads(TEST_IDS.read_text())))
    else:
        manifest = pd.read_csv(split_manifest, dtype={"GameID": str})
        held_out = set(manifest.loc[manifest["partition"] == "test", "GameID"])
    frame = pd.read_parquet(GOLD, columns=FEATURE_COLS)
    frame["GameID"] = frame["GameID"].astype(str)
    if not game_ids:
        game_ids = sorted(set(frame["GameID"]) & held_out, key=int)[:1]
    if not game_ids or set(game_ids) - held_out:
        raise ValueError(f"Select held-out games from {split_manifest or TEST_IDS}")
    frame = frame.loc[frame["GameID"].isin(game_ids)].sort_values(["GameID", "Round", "Team"])
    if set(game_ids) - set(frame["GameID"]):
        raise ValueError("A selected held-out game is missing from the gold parquet")
    if frame.duplicated(["GameID", "Round", "Team"]).any():
        raise ValueError("Duplicate game/round/team keys in selected gold events")
    if count is not None and count > len(frame):
        raise ValueError(f"Requested {count} events, but selected games have {len(frame)}")
    frame = frame.head(count) if count is not None else frame
    if frame[list(FEATURE_COLS)].isna().any().any():
        raise ValueError("Selected events contain null payload values")
    return [make_payload(row) for row in frame.to_dict("records")]


def history_url(args, game):
    return f"{args.api_url.rstrip('/')}/match/history/{game}"


def response_for(session, args, game):
    response = session.get(history_url(args, game), timeout=args.http_timeout,
                           headers={"Cache-Control": "no-cache"}, allow_redirects=False)
    received = monotonic_ns()
    return response, received


def poll_game(args, game, events, stop):
    with requests.Session() as session:
        while not stop.is_set():
            started = monotonic_ns()
            try:
                response, received = response_for(session, args, game)
                if response.status_code == 200:
                    body = response.json()
                    if body["game_id"] == game:
                        for prediction in body["history"]:
                            key = (prediction["round"], prediction["team"])
                            row = events.get(key)
                            sent = row["producer_send_monotonic_ns"] if row else None
                            if (sent is not None and row["first_response_monotonic_ns"] is None
                                    and 0 <= received - sent <= int(args.timeout * NS)
                                    and math.isfinite(prediction["win_probability"])):
                                row["first_response_monotonic_ns"] = received
                                row["win_probability"] = prediction["win_probability"]
            except (requests.RequestException, ValueError, TypeError, KeyError):
                # Transient HTTP failures cannot count as observations.
                pass
            stop.wait(max(0, args.poll_interval - (monotonic_ns() - started) / NS))


def run_replay(args, producer, source, run_id, phase, replay_id, model_features):
    by_game, attempts = {}, []
    for original in source:
        game = f"latency-{run_id}-{replay_id}-{original['GameID']}"
        payload = {**original, "GameID": game}
        if any(payload[name] != original[name] for name in model_features):
            raise RuntimeError("Replay isolation changed a model input")
        key = payload["Round"], payload["Team"]
        row = {
            "event_key": f"{game}:{key[0]}:{key[1]}", "phase": phase, "replay_id": replay_id,
            "source_game_id": original["GameID"], "game_id": game,
            "round": key[0], "team": key[1], "scheduled_send_monotonic_ns": None,
            "producer_send_monotonic_ns": None, "first_response_monotonic_ns": None,
            "latency_ms": None, "win_probability": None, "status": None, "publish_error": None,
        }
        by_game.setdefault(game, {})[key] = row
        attempts.append((payload, row))

    with requests.Session() as session:
        for game in by_game:
            response, _ = response_for(session, args, game)
            if response.status_code != 404 or response.json().get("detail") != "Game not found":
                raise RuntimeError(f"Expected empty prediction partition for {game}: HTTP {response.status_code}")

    stop = Event()
    pending = []
    with ThreadPoolExecutor(max_workers=len(by_game)) as pool:
        pollers = [pool.submit(poll_game, args, game, events, stop)
                   for game, events in by_game.items()]
        try:
            start = monotonic_ns()
            for index, (payload, row) in enumerate(attempts):
                scheduled = start + index * int(args.cadence * NS)
                row["scheduled_send_monotonic_ns"] = scheduled
                sleep(max(0, (scheduled - monotonic_ns()) / NS))
                try:
                    row["producer_send_monotonic_ns"] = monotonic_ns()
                    future = producer.send(TOPIC_NAME, value=payload)
                    pending.append((future, row))
                except KafkaError as exc:
                    row.update(status="publish_failed", publish_error=str(exc))

            for future, row in pending:
                try:
                    future.get(timeout=max(0, args.publish_timeout -
                                           (monotonic_ns() - row["producer_send_monotonic_ns"]) / NS))
                except KafkaTimeoutError as exc:
                    row.update(status="publish_unconfirmed", publish_error=str(exc))
                except KafkaError as exc:
                    row.update(status="publish_failed", publish_error=str(exc))

            while any(row["first_response_monotonic_ns"] is None
                      and monotonic_ns() < row["producer_send_monotonic_ns"] + int(args.timeout * NS)
                      for _, row in pending):
                sleep(min(args.poll_interval, 0.05))
        finally:
            stop.set()
        for poller in pollers:
            poller.result()

    rows = []
    for _, row in attempts:
        received = row["first_response_monotonic_ns"]
        if received is not None:
            row["latency_ms"] = (received - row["producer_send_monotonic_ns"]) / 1_000_000
            row["status"] = "observed"  # A matching prediction also proves delivery.
        elif row["status"] is None:
            row["status"] = "timed_out"
        rows.append(row)
    return rows


def environment():
    cpu = Path("/proc/cpuinfo")
    memory = Path("/proc/meminfo")
    return {
        "platform": platform.platform(), "hostname": platform.node(),
        "python": platform.python_version(), "logical_cpus": os.cpu_count(),
        "available_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu_model": next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                           if line.startswith("model name")), None) if cpu.exists() else None,
        "memory": memory.read_text().splitlines()[0] if memory.exists() else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-id", action="append", help="Held-out source game ID. Repeat to add games.")
    parser.add_argument("--events", type=positive_count, help="Measured events per replay; default: all selected rows.")
    parser.add_argument("--smoke-events", type=positive_count, default=2)
    parser.add_argument("--warmup-events", type=positive_count, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--cadence", type=positive_seconds, default=1.0, help="Seconds between send deadlines.")
    parser.add_argument("--poll-interval", type=positive_seconds, default=0.1)
    parser.add_argument("--timeout", type=positive_seconds, default=15.0, help="Observation deadline in seconds.")
    parser.add_argument("--http-timeout", type=positive_seconds, default=2.0)
    parser.add_argument("--publish-timeout", type=positive_seconds, default=5.0)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--spark-trigger", help="Override recorded trigger description for a customized Spark deployment.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/streaming_latency")
    parser.add_argument("--split-manifest", type=Path, help="Offline split CSV supplying eligible test game IDs.")
    args = parser.parse_args()
    model_path = Path(os.environ.get("WINPROB_MODEL_PATH", MODEL)).resolve()
    model_features = joblib.load(model_path).feature_names_in_.tolist()
    source = select_events(args.game_id, args.events, args.split_manifest)
    phases = [("smoke", "smoke", source[:args.smoke_events])]
    if not args.smoke_only:
        phases += [("warmup", "warmup", source[:args.warmup_events])]
        phases += [("measured", str(number), source) for number in range(1, 4)]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = uuid4().hex
    kind = "smoke" if args.smoke_only else "benchmark"
    output = (args.output_root / f"{kind}-{timestamp}-{run_id}").resolve()
    with requests.Session() as session:
        session.get(f"{args.api_url.rstrip('/')}/health", timeout=args.http_timeout).raise_for_status()

    producer = KafkaProducer(bootstrap_servers=BOOTSTRAP_SERVERS, acks="all",
                             max_block_ms=math.ceil(args.publish_timeout * 1000),
                             value_serializer=lambda value: json.dumps(value, allow_nan=False).encode())
    try:
        if not producer.partitions_for(TOPIC_NAME):
            raise RuntimeError(f"Kafka topic unavailable: {TOPIC_NAME}")
        metadata = {
            "schema_version": 1, "run_id": run_id, "run_type": kind, "started_at_utc": timestamp,
            "clock": "time.monotonic_ns in the benchmark client process",
            "start": "Immediately before KafkaProducer.send",
            "end": "Immediately after receiving the complete HTTP 200 response body from FastAPI history, if it contains the matching prediction",
            "isolation": "Fresh UUID/replay-prefixed GameID Cassandra partition per source game, verified HTTP 404 before publishing",
            "cadence_s": args.cadence, "poll_interval_s": args.poll_interval,
            "observation_timeout_s": args.timeout, "http_timeout_s": args.http_timeout,
            "publish_timeout_s": args.publish_timeout, "kafka_acks": "all",
            "bootstrap_servers": BOOTSTRAP_SERVERS, "topic": TOPIC_NAME, "api_url": args.api_url,
            "spark_trigger": args.spark_trigger or "Default micro-batch (as fast as possible in repository inference.py)",
            "model_artifact": os.path.relpath(model_path, ROOT),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "model_reference": "Local artifact selected by WINPROB_MODEL_PATH or the Spark inference default",
            "model_features": model_features, "source_data": str(GOLD.relative_to(ROOT)),
            "held_out_ids": os.path.relpath(args.split_manifest or TEST_IDS, ROOT),
            "selected_games": sorted({row["GameID"] for row in source}),
            "planned_replays": {replay: len(events) for _, replay, events in phases},
            "environment": environment(),
        }
        output.mkdir(parents=True)
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"{kind} output: {output}", flush=True)
        with (output / "raw_events.csv").open("x", newline="") as stream:
            writer = None
            for phase, replay, events in phases:
                rows = run_replay(args, producer, events, run_id, phase, replay, model_features)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=rows[0])
                    writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                observed = sum(row["status"] == "observed" for row in rows)
                print(f"{phase} {replay}: {observed}/{len(rows)} observed", flush=True)
                if phase == "smoke" and observed != len(rows):
                    raise SystemExit("Smoke replay failed. See raw_events.csv; measured replays were skipped.")
    finally:
        producer.close(timeout=args.publish_timeout)


if __name__ == "__main__":
    main()
