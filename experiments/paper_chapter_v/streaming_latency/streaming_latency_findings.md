# Section V-E — End-to-End Streaming Latency

The [1 December 2026 benchmark](../../streaming_latency/benchmark-20261201T002632Z-c5b79f45fb824604b5269988ff223c32/metadata.json) replayed held-out GameID 2241 three times. Each measured replay contained 34 team-round events, yielding 102 observations after excluding two smoke and eight warm-up events. Publication was scheduled every 1 s and the FastAPI polling target was 100 ms. The retrieval deadline was 15 s. The model artifact hash and feature order matched the metadata, and the serialized classifier was seven-feature Logistic Regression with `C = 0.1`. Scoring the saved inputs with that artifact reproduced all logged probabilities to three decimals.

Timing used the benchmark client's monotonic clock, from immediately before `KafkaProducer.send` to receipt of the complete body of the first HTTP 200 FastAPI history response containing the matching prediction. This interval includes polling delay. Local model inference timing is a separate measurement. Dashboard freshness and Streamlit rendering and refresh latency are outside this interval.

| Replay | Published | Retrieved | Publish failures | Retrieval timeouts | Success | Min (ms) | Mean (ms) | Median (ms) | Sample SD (ms) | p95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34 | 34 | 0 | 0 | 100% | 961.523 | 1881.759 | 1948.756 | 423.136 | 2474.852 | 2600.089 |
| 2 | 34 | 34 | 0 | 0 | 100% | 1096.599 | 1856.731 | 1933.037 | 330.785 | 2343.250 | 2422.624 |
| 3 | 34 | 34 | 0 | 0 | 100% | 948.600 | 1667.162 | 1837.938 | 354.355 | 2077.434 | 2374.616 |
| Pooled | 102 | 102 | 0 | 0 | 100% | 948.600 | 1801.884 | 1922.283 | 380.194 | 2426.479 | 2600.089 |

The pooled row uses individual events. The p95 is the value at rank `ceil(0.95 × n)` in ascending order, without interpolation. These are ranks 33 per replay and 97 pooled. Retrieval success is retrieved predictions divided by published events. There were zero unconfirmed publications.

- All 102 published events yielded matching predictions. The pooled median was 1.922 s, p95 was 2.426 s, and the maximum was 2.600 s. The recomputed values matched the expected values at the stated precision.
- Replay medians ranged from 1837.938 to 1948.756 ms, a spread of 110.818 ms. The sample SD of the three medians was 59.961 ms.

## Limitations

The three replays repeated the same 34 events from one held-out game at the recorded cadence. Six measured events were terminal team-rounds. The offline predictive evaluation excluded terminal rounds. The benchmark provides no validation of the legacy eight-feature FastAPI explainer, production scalability, or exactly-once delivery.

## Suggested figure caption

Empirical cumulative distribution of producer-to-FastAPI history response latency for 102 measured team-round events across three replays of held-out GameID 2241. Dashed lines mark the median (1.922 s) and nearest-rank 95th percentile (2.426 s).

[Vector PDF](section_v_e/streaming_latency_ecdf.pdf) · [350 DPI PNG](section_v_e/streaming_latency_ecdf.png) · [Per-replay CSV](streaming_latency_per_replay.csv) · [Pooled CSV](streaming_latency_pooled.csv)
