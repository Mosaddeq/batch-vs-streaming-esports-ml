from typing import List, Any, Dict
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str


class TeamState(BaseModel):
    team: int
    opponent: int
    score_diff: float
    economy_adv: float
    buy_advantage: float
    prev_round_win: int
    team_map_bias: float
    win_probability: float
    processed_at: str
    leader: bool


class CurrentMatchResponse(BaseModel):
    game_id: str
    latest_round: int
    teams: List[TeamState]


class ContributionItem(BaseModel):
    feature: str
    value: float
    coefficient: float
    contribution: float


class ExplainResponse(BaseModel):
    game_id: str
    round: int
    team: int
    win_probability: float
    logit: float
    positive_factors: List[ContributionItem]
    negative_factors: List[ContributionItem]


class HistoryPoint(BaseModel):
    round: int
    team: int
    win_probability: float
    processed_at: str


class MatchHistoryResponse(BaseModel):
    game_id: str
    history: List[HistoryPoint]

class CustomFetchRequest(BaseModel):
    game_id: str
    columns: List[str]


class CustomFetchResponse(BaseModel):
    game_id: str
    columns: List[str]
    rows: List[Dict[str, Any]]