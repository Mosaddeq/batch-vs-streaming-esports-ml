from fastapi import FastAPI, HTTPException
from src.serving.schemas import (
    HealthResponse,
    MatchHistoryResponse,
    CurrentMatchResponse,
    ExplainResponse
)
from src.serving.cassandra_client import CassandraClient

from src.serving.schemas import CustomFetchRequest, CustomFetchResponse

from src.serving.explain import LogisticExplainer

explainer = LogisticExplainer(
    model_path="artifacts/winprob_pipeline.joblib",
    feature_cols_path="artifacts/feature_cols.json"
)

app = FastAPI(title="Valorant Win Probability API")

db = CassandraClient()


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "service": "valorant-serving-api"
    }


@app.get("/match/history/{game_id}", response_model=MatchHistoryResponse)
def get_match_history(game_id: str):
    rows = db.get_match_rows(game_id)

    if not rows:
        raise HTTPException(status_code=404, detail="Game not found")

    rows = sorted(rows, key=lambda r: (r.round, r.team, r.processed_at))

    history = []
    for row in rows:
        history.append({
            "round": row.round,
            "team": row.team,
            "win_probability": row.win_probability,
            "processed_at": row.processed_at.isoformat() if row.processed_at else ""
        })

    return {
        "game_id": game_id,
        "history": history
    }


@app.get("/match/current/{game_id}", response_model=CurrentMatchResponse)
def get_current_match(game_id: str):
    rows = db.get_match_rows(game_id)

    if not rows:
        raise HTTPException(status_code=404, detail="Game not found")

    latest_round = max(row.round for row in rows)

    # because processed_at is DESC in clustering, there could be multiple rows
    # for same round/team over time. we keep only the newest row per team.
    latest_round_rows = [row for row in rows if row.round == latest_round]

    newest_by_team = {}
    for row in latest_round_rows:
        if row.team not in newest_by_team:
            newest_by_team[row.team] = row

    teams = []
    for row in newest_by_team.values():
        teams.append({
            "team": row.team,
            "opponent": row.opponent,
            "score_diff": row.score_diff,
            "economy_adv": row.economy_adv,
            "buy_advantage": row.buy_advantage,
            "prev_round_win": row.prev_round_win,
            "team_map_bias": row.team_map_bias,
            "win_probability": row.win_probability,
            "processed_at": row.processed_at.isoformat() if row.processed_at else "",
            "leader": row.score_diff > 0
        })

    teams = sorted(teams, key=lambda x: x["team"])

    return {
        "game_id": game_id,
        "latest_round": latest_round,
        "teams": teams
    }


@app.post("/match/custom", response_model=CustomFetchResponse)
def get_custom_data(request: CustomFetchRequest):
    try:
        rows, selected_columns = db.get_custom_columns(
            request.game_id,
            request.columns
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not rows:
        raise HTTPException(status_code=404, detail="Game not found or no data")

    return {
        "game_id": request.game_id,
        "columns": selected_columns,
        "rows": rows
    }

@app.get("/match/explain/{game_id}", response_model=ExplainResponse)
def get_match_explain(game_id: str, team_id: int):
    rows = db.get_match_rows(game_id)

    if not rows:
        raise HTTPException(status_code=404, detail="Game not found")

    # get latest round
    latest_round = max(row.round for row in rows)
    latest_rows = [row for row in rows if row.round == latest_round]

    # pick newest row per team
    newest_by_team = {}
    for row in latest_rows:
        if row.team not in newest_by_team:
            newest_by_team[row.team] = row

    latest_team_row = newest_by_team.get(team_id)

    if latest_team_row is None:
        raise HTTPException(status_code=404, detail="Team not found")

    # build feature dict (IMPORTANT: must match training)
    row_dict = {
        "ScoreDiff": latest_team_row.score_diff,
        "Round": latest_team_row.round,
        "EconomyAdv": latest_team_row.economy_adv,
        "EconomyRatio": latest_team_row.economy_ratio,
        "BuyAdvantage": latest_team_row.buy_advantage,
        "BuyAdvRatio": latest_team_row.buy_adv_ratio,
        "PrevRoundWin": latest_team_row.prev_round_win,
        "TeamMapBias": latest_team_row.team_map_bias
    }

    explained = explainer.explain_row(row_dict)

    return {
        "game_id": game_id,
        "round": latest_team_row.round,
        "team": latest_team_row.team,
        "win_probability": latest_team_row.win_probability,
        "logit": explained["logit"],
        "positive_factors": explained["positive_factors"],
        "negative_factors": explained["negative_factors"]
    }