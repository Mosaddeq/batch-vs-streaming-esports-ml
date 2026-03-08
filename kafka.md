# Kafka Setup (Docker) – Thesis Pipeline

This document explains how Apache Kafka was installed and configured for the MSc thesis streaming pipeline.

Architecture used in this project:

Producer → Kafka (Docker) → Spark Structured Streaming (WSL) → Console / Storage

Spark runs on the WSL host.  
Kafka runs inside Docker.

---

# 1. Navigate to Thesis Directory

Move to the thesis project root.

```bash
cd ~/thesis
```

---

# 2. Navigate to Infrastructure Directory

Kafka configuration is stored inside the infrastructure directory.

```bash
cd ~/thesis/infra
```

---

# 3. Start Kafka Container

Kafka is started using Docker Compose.

```bash
docker compose up -d
```

---

# 4. Verify Kafka Container

Check whether the Kafka container is running.

```bash
docker ps
```

You should see something like:

```bash
thesis-kafka   0.0.0.0:29092->29092/tcp
```

---

# 5. Check Kafka Logs

Inspect Kafka logs to confirm it started correctly.

```bash
docker logs thesis-kafka
```

Follow logs live if needed:

```bash
docker logs -f thesis-kafka
```

---

# 6. List Existing Kafka Topics

List all topics currently available in Kafka.

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:29092 \
  --list
```

---

# 7. Create Thesis Topic

Create the topic used for the thesis streaming pipeline.

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --create \
  --topic valorant_rounds \
  --bootstrap-server localhost:29092 \
  --partitions 1 \
  --replication-factor 1
```

---

# 8. Verify Topic Creation

List topics again to confirm the topic was created.

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:29092 \
  --list
```

---

# 9. Kafka Connection Address

Kafka is running inside Docker, but Spark and Python run in WSL.

So host applications must connect using:

```bash
localhost:29092
```

---

# 10. Stop Kafka Container

Stop Kafka when it is no longer needed.

```bash
docker compose down
```
