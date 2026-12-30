import os
import time
from cassandra.cluster import Cluster
from cassandra.auth import PlainTextAuthProvider


class CassandraClient:
    def __init__(self):
        host = os.getenv("CASSANDRA_HOST", "127.0.0.1")
        port = int(os.getenv("CASSANDRA_PORT", "9042"))
        keyspace = os.getenv("CASSANDRA_KEYSPACE", "thesis")

        username = os.getenv("CASSANDRA_USERNAME")
        password = os.getenv("CASSANDRA_PASSWORD")

        if username and password:
            auth_provider = PlainTextAuthProvider(
                username=username,
                password=password
            )
            self.cluster = Cluster([host], port=port, auth_provider=auth_provider)
        else:
            self.cluster = Cluster([host], port=port)

        deadline = time.monotonic() + float(os.getenv("CASSANDRA_STARTUP_TIMEOUT", "120"))
        while True:
            try:
                self.session = self.cluster.connect(keyspace)
                break
            except Exception:
                if time.monotonic() >= deadline:
                    self.cluster.shutdown()
                    raise
                time.sleep(3)

        # Allowed columns for custom fetch to prevent SQL injection and ensure valid queries
        self.allowed_columns = {
            "game_id",
            "round",
            "team",
            "opponent",
            "processed_at",
            "score_diff",
            "economy_adv",
            "economy_ratio",
            "buy_advantage",
            "buy_adv_ratio",
            "prev_round_win",
            "team_map_bias",
            "win_probability",
            "target",
            "model_version"
        }

    def get_match_rows(self, game_id: str):
        query = """
        SELECT *
        FROM live_predictions
        WHERE game_id = %s
        """
        rows = self.session.execute(query, [game_id])
        return list(rows)

    #  NEW FUNCTION — CUSTOM COLUMN FETCH
    def get_custom_columns(self, game_id: str, columns: list):
        # Handle "*" case
        if "*" in columns:
            selected_columns = list(self.allowed_columns)
        else:
            # Filter only valid columns
            selected_columns = [
                col for col in columns if col in self.allowed_columns
            ]

        if not selected_columns:
            raise ValueError("No valid columns selected")

        # Build query safely
        column_str = ", ".join(selected_columns)

        query = f"""
        SELECT {column_str}
        FROM live_predictions
        WHERE game_id = %s
        """

        rows = self.session.execute(query, [game_id])

        # Convert Cassandra rows → dict
        result = []
        for row in rows:
            row_dict = {}
            for col in selected_columns:
                val = getattr(row, col)

                # convert timestamp
                if col == "processed_at" and val:
                    val = val.isoformat()

                row_dict[col] = val

            result.append(row_dict)

        return result, selected_columns

    def shutdown(self):
        self.cluster.shutdown()
