import time
import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px


API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


st.set_page_config(
    page_title="Valorant Live Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# Page styling
# --------------------------------------------------
st.markdown("""
<style>
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 0.5rem;
}

h1, h2, h3 {
    margin-top: 0rem;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0px;
}

.sub-title {
    font-size: 13px;
    color: #9aa4b2;
    margin-bottom: 10px;
}

.status-strip {
    background: #111827;
    border: 1px solid #253044;
    border-radius: 12px;
    padding: 9px 14px;
    font-size: 13px;
    color: #cbd5e1;
    margin-bottom: 12px;
}

.team-card {
    background: linear-gradient(145deg, #151a24, #0f131c);
    border: 1px solid #273244;
    border-radius: 14px;
    padding: 12px 16px;
    min-height: 150px;
}

.team-title {
    font-size: 18px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 2px;
}

.compact-text {
    font-size: 13px;
    color: #a8b3c3;
    line-height: 1.6;
}

.driver-box {
    padding: 6px 10px;
    border-radius: 8px;
    font-size: 12px;
    margin-bottom: 6px;
}

.positive-driver {
    background: #123d2a;
    color: #4ade80;
}

.negative-driver {
    background: #402020;
    color: #f87171;
}

[data-testid="stMetricValue"] {
    font-size: 26px;
}

[data-testid="stMetricLabel"] {
    font-size: 12px;
}

hr {
    margin-top: 0.5rem;
    margin-bottom: 0.7rem;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Session state
# --------------------------------------------------
if "selected_game_id" not in st.session_state:
    st.session_state.selected_game_id = None

if "simulation_started" not in st.session_state:
    st.session_state.simulation_started = False


# --------------------------------------------------
# API and data helpers
# --------------------------------------------------
def get_test_games():
    res = requests.get(f"{API_BASE}/demo/test-games")
    res.raise_for_status()
    return res.json()["game_ids"]


def start_simulation(game_id, delay=1.0):
    payload = {"game_id": str(game_id), "delay": delay}
    res = requests.post(f"{API_BASE}/demo/start", json=payload)
    res.raise_for_status()
    return res.json()


def get_current_match(game_id):
    res = requests.get(f"{API_BASE}/match/current/{game_id}")
    if res.status_code == 404:
        return None
    res.raise_for_status()
    return res.json()


def get_match_history(game_id):
    res = requests.get(f"{API_BASE}/match/history/{game_id}")
    if res.status_code == 404:
        return None
    res.raise_for_status()
    return res.json()


def get_explain(game_id, team_id):
    res = requests.get(
        f"{API_BASE}/match/explain/{game_id}",
        params={"team_id": team_id}
    )
    if res.status_code == 404:
        return None
    res.raise_for_status()
    return res.json()


def load_batch_reference():
    try:
        df = pd.read_parquet(os.getenv("REPLAY_OUTPUT_PATH", "data/gold/demo_df.parquet"))

        keep_cols = [
            "GameID",
            "Round",
            "Team",
            "Target",
            "ScoreDiff",
            "EconomyAdv",
            "EconomyRatio",
            "BuyAdvantage",
            "BuyAdvRatio",
            "PrevRoundWin",
            "TeamMapBias",
        ]

        keep_cols = [col for col in keep_cols if col in df.columns]
        return df[keep_cols].copy()

    except Exception:
        return pd.DataFrame()


def calculate_latency_seconds(teams):
    times = []

    for team in teams:
        if team.get("processed_at"):
            times.append(pd.to_datetime(team["processed_at"], utc=True))

    if not times:
        return None

    latest_time = max(times)
    now = pd.Timestamp.utcnow()
    delta = (now - latest_time).total_seconds()

    # Treat the value as stream freshness. If no update arrives for 5 seconds,
    # show that the stream has ended instead of showing increasing staleness.
    if delta > 5:
        return "Stopped"

    return delta


def render_driver(item, positive=True):
    css_class = "positive-driver" if positive else "negative-driver"

    st.markdown(
        f"""
        <div class="driver-box {css_class}">
            {item["feature"]}: {item["contribution"]:.4f}
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown(
    '<div class="main-title">Valorant Live Win Probability Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Producer → Kafka → Spark Structured Streaming → ML Model → Cassandra → FastAPI → Streamlit</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------
st.sidebar.title("Demo Control")

try:
    test_games = get_test_games()
except Exception as e:
    st.sidebar.error(f"API not reachable: {e}")
    st.stop()

selected_game = st.sidebar.selectbox("Select unseen test GameID", test_games)

delay = st.sidebar.slider(
    "Simulation delay",
    min_value=0.2,
    max_value=3.0,
    value=1.0,
    step=0.2
)

if st.sidebar.button("Start Simulation", use_container_width=True):
    try:
        result = start_simulation(selected_game, delay)
        st.session_state.selected_game_id = result["game_id"]
        st.session_state.simulation_started = True
        st.sidebar.success(f"Streaming GameID {result['game_id']}")
    except Exception as e:
        st.sidebar.error(f"Failed: {e}")

st.sidebar.divider()
st.sidebar.caption("Spark streaming must be running before starting simulation.")


if st.session_state.selected_game_id is None:
    st.info("Select a GameID from the sidebar and start the simulation.")
    st.stop()


# --------------------------------------------------
# Load current match data
# --------------------------------------------------
game_id = st.session_state.selected_game_id

current = get_current_match(game_id)
history = get_match_history(game_id)

if current is None or history is None:
    st.warning("Waiting for Cassandra predictions...")
    time.sleep(1)
    st.rerun()

latest_round = current["latest_round"]
teams = current["teams"]

# Wait until both team-perspective rows for the latest round are available.
# Spark/Cassandra may write one team row slightly before the other.
if len(teams) < 2:
    st.warning("Waiting for both team perspectives for the latest round...")
    time.sleep(0.5)
    st.rerun()

teams = teams[:2]
history_df = pd.DataFrame(history["history"])
latency = calculate_latency_seconds(teams)
# --------------------------------------------------
# Compact status strip
# --------------------------------------------------
latency_text = "Stream Ended" if latency == "Stopped" else f"{latency:.2f}s" if latency is not None else "N/A"

st.markdown(
    f"""
    <div class="status-strip">
        Live Match Overview &nbsp; | &nbsp;
        GameID: <b>{game_id}</b> &nbsp; | &nbsp;
        Current Round: <b>{latest_round}</b> &nbsp; | &nbsp;
        Teams: <b>{len(teams)}</b> &nbsp; | &nbsp;
        Serving Latency: <b>{latency_text}</b>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# KPI row
# --------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.metric("GameID", game_id)

with k2:
    st.metric("Round", latest_round)

with k3:
    st.metric("Teams", len(teams))

with k4:
    st.metric("Status", "LIVE" if latency != "Stopped" else "ENDED")

with k5:
    st.metric("Latency", latency_text)


# --------------------------------------------------
# Current match state
# --------------------------------------------------
st.markdown("### Current Match State")

# Keep the dashboard stable while Spark/Cassandra writes both team rows.
# Sometimes one team perspective arrives slightly before the other.
if len(teams) < 2:
    st.warning("Waiting for both team perspectives for the latest round...")
    time.sleep(0.5)
    st.rerun()

teams = teams[:2]

col1, col2 = st.columns(2, gap="large")
team_cols = [col1, col2]

for i, team in enumerate(teams):
    prob = team["win_probability"] * 100
    delta = prob - 50
    delta_color = "#22c55e" if delta >= 0 else "#ef4444"

    card_html = f"""
<div style="background:#111827; border:1px solid #263244; border-radius:14px; padding:14px 16px; min-height:190px;">
    <div style="font-size:20px; font-weight:700; color:white;">Team {team['team']}</div>
    <div style="font-size:13px; color:#9ca3af; margin-top:8px;">Win Probability</div>
    <div style="font-size:36px; font-weight:800; color:white; margin-top:2px;">{prob:.1f}%</div>
    <div style="font-size:13px; color:{delta_color}; margin-bottom:10px;">{delta:+.1f}% vs even</div>
    <div style="font-size:13px; color:#cbd5e1; line-height:1.7;">
        Opponent: {team['opponent']}<br>
        Score Diff: {team['score_diff']}<br>
        Economy Adv: {team['economy_adv']:.0f}<br>
        Buy Advantage: {team['buy_advantage']}<br>
        Previous Round Win: {team['prev_round_win']}
    </div>
</div>
"""

    with team_cols[i]:
        st.markdown(card_html, unsafe_allow_html=True)
# --------------------------------------------------
# Main analytical view: chart and explanation
# --------------------------------------------------
left, right = st.columns([2.5, 1.15])

with left:
    st.markdown("### Probability Trend")

    if not history_df.empty:
        history_df["win_probability_percent"] = history_df["win_probability"] * 100
        history_df["team"] = history_df["team"].astype(str)

        fig = px.line(
            history_df,
            x="round",
            y="win_probability_percent",
            color="team",
            markers=True,
            title=None
        )

        fig.update_traces(
            line=dict(width=3),
            marker=dict(size=6)
        )

        fig.update_layout(
            template="plotly_dark",
            height=340,
            xaxis_title="Round",
            yaxis_title="Win Probability (%)",
            legend_title="Team",
            margin=dict(l=10, r=10, t=15, b=10)
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No prediction history yet.")


with right:
    st.markdown("### Model Explanation")

    explain_team = st.selectbox(
        "Team",
        [team["team"] for team in teams],
        label_visibility="collapsed"
    )

    explanation = get_explain(game_id, explain_team)

    if explanation:
        st.metric(
            "Explained Probability",
            f"{explanation['win_probability'] * 100:.1f}%"
        )

        st.caption("Positive drivers")
        for item in explanation["positive_factors"][:2]:
            render_driver(item, positive=True)

        st.caption("Negative drivers")
        for item in explanation["negative_factors"][:2]:
            render_driver(item, positive=False)
    else:
        st.info("Explanation not available yet.")


# --------------------------------------------------
# Optional details hidden by default to keep the demo compact
# --------------------------------------------------
with st.expander("Batch vs Streaming Comparison"):
    batch_df = load_batch_reference()

    if not batch_df.empty and not history_df.empty:
        stream_df = history_df.copy()

        batch_df["GameID"] = batch_df["GameID"].astype(str)
        batch_df["Round"] = batch_df["Round"].astype(int)
        batch_df["Team"] = batch_df["Team"].astype(int)

        stream_df["round"] = stream_df["round"].astype(int)
        stream_df["team"] = stream_df["team"].astype(int)

        compare_df = stream_df.merge(
            batch_df,
            left_on=["round", "team"],
            right_on=["Round", "Team"],
            how="left"
        )

        compare_df = compare_df.rename(columns={
            "win_probability": "streaming_probability",
            "Target": "actual_target"
        })

        compare_df["streaming_probability_percent"] = (
            compare_df["streaming_probability"] * 100
        )

        compare_view = compare_df[
            [
                "round",
                "team",
                "streaming_probability_percent",
                "actual_target",
                "ScoreDiff",
                "EconomyAdv",
                "BuyAdvantage",
                "PrevRoundWin",
                "TeamMapBias",
            ]
        ].copy()

        st.dataframe(
            compare_view,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Batch layer prepares historical feature rows offline. "
            "Streaming layer scores the same event structure live and stores predictions in Cassandra."
        )

    else:
        st.info("Batch reference or streaming history is not available yet.")


with st.expander("Custom Data View"):
    available_columns = [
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
        "model_version",
    ]

    selected_columns = st.multiselect(
        "Choose columns to display",
        available_columns,
        default=[
            "round",
            "team",
            "opponent",
            "score_diff",
            "win_probability",
            "target",
        ]
    )

    show_all = st.checkbox("Show all columns")

    request_columns = ["*"] if show_all else selected_columns

    if request_columns:
        try:
            res = requests.post(
                f"{API_BASE}/match/custom",
                json={
                    "game_id": game_id,
                    "columns": request_columns,
                }
            )

            if res.status_code == 404:
                st.info("No custom data available yet.")
            else:
                res.raise_for_status()
                custom_data = res.json()
                custom_df = pd.DataFrame(custom_data["rows"])

                st.dataframe(
                    custom_df,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:
            st.error(f"Could not load custom data: {e}")
    else:
        st.info("Select at least one column.")


with st.expander("Prediction History Table"):
    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )


st.caption("Live dashboard refreshes every second.")

time.sleep(1)
st.rerun()
