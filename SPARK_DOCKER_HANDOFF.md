# Spark Dockerization development handoff

Branch: `dev`. Permanent worktree: `/home/shadman/thesis-dev`.

The Spark 3.5.1 master, two one-core workers, and client-mode inference driver
were built and run. The application registered with two executors. Existing
Kafka and Cassandra containers were started in place. The isolated two-event
smoke passed with both API predictions matching the eight-feature deployment
model to three decimals. See [the cluster runbook](infra/spark/README.cluster.md)
for commands, versions, networking, checkpoint handling, dashboards, and the
15-second first-run timeout. Raw smoke output is preserved locally in
`evidence/thesis-spark-smoke/` and excluded from Git.

Pending: full replay benchmark, restart/fault recovery, scalability tests,
and packaging connector JARs into the image for offline startup. None of
these are claimed as complete. The `feature/airflow-batch` checkout has its
own uncommitted changes and must remain separate. No remote push is planned
for this handoff.
