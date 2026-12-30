from __future__ import annotations

from pathlib import Path
import sqlite3
import pandas as pd


# ------------------------------------------------------------
# BUILD FEATURES SCRIPT
# ------------------------------------------------------------
# goal:
# - load the cleaned silver round-level dataset
# - join map + team context from sqlite tables
# - fix team name / map winner mismatch for target creation
# - remove duplicate target conflicts safely
# - create economy, buy, momentum, and map bias features
# - save the final ml-ready dataset to the gold layer
#
# run from thesis root with:
# python -m src.batch.build_features
# ------------------------------------------------------------


def get_project_root() -> Path:
    """Return thesis project root based on this file location."""
    return Path(__file__).resolve().parents[2]


def load_inputs(
    project_root: Path, *, silver_path=None, db_path=None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load silver parquet + required sqlite tables."""
    round_path = silver_path if silver_path is not None else project_root / "data/silver/round_team_level.parquet"
    if db_path is None:
        db_path = project_root / "data/raw/valorant_pro_matches_full_data/valorant.sqlite"

    round_df = pd.read_parquet(round_path)

    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        # map-level info used for target construction
        games_target_df = pd.read_sql(
            """
            SELECT GameID, MatchID, Map, Winner
            FROM Games
            """,
            conn,
        )

        # match table used to build TeamID -> TeamName mapping
        matches_df = pd.read_sql(
            """
            SELECT MatchID, Team1, Team2, Team1ID, Team2ID
            FROM Matches
            """,
            conn,
        )

        # map side info used for side-based map bias
        games_side_df = pd.read_sql(
            """
            SELECT GameID,
                   Team1_SideFirstHalf, Team2_SideFirstHalf
            FROM Games
            """,
            conn,
        )
    finally:
        conn.close()

    return round_df, games_target_df, matches_df, games_side_df


def build_team_map(matches_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a mapping from TeamID to TeamName because
    round_df stores teams as numeric IDs,
    while the Games table stores the winner as a team name (string).
    """
    team1_map = matches_df[["Team1ID", "Team1"]].rename(
        columns={"Team1ID": "TeamID", "Team1": "TeamName"}
    )

    team2_map = matches_df[["Team2ID", "Team2"]].rename(
        columns={"Team2ID": "TeamID", "Team2": "TeamName"}
    )

    team_map = pd.concat([team1_map, team2_map], ignore_index=True).drop_duplicates()
    return team_map


def join_core_context(
    round_df: pd.DataFrame,
    games_target_df: pd.DataFrame,
    team_map: pd.DataFrame,
) -> pd.DataFrame:
    """Join map context and readable team names."""
    merged_df = round_df.merge(games_target_df, on="GameID", how="left")
    merged_df = merged_df.rename(columns={"Winner": "MapWinner"})

    # join readable team name
    merged_df = merged_df.merge(
        team_map,
        left_on="Team",
        right_on="TeamID",
        how="left",
    )
    merged_df = merged_df.rename(columns={"TeamName": "TeamName_str"})

    # join readable opponent name
    merged_df = merged_df.merge(
        team_map.rename(columns={"TeamID": "Opponent", "TeamName": "OpponentName_str"}),
        on="Opponent",
        how="left",
    )

    return merged_df


def fix_target_and_duplicates(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix target corruption caused by TeamID / TeamName string mismatch
    and remove duplicate rows safely.
    """
    print("checking duplicate rows on (GameID, Round, Team)...")
    duplicate_count = merged_df.duplicated(subset=["GameID", "Round", "Team"], keep=False).sum()
    print("duplicate rows involved:", duplicate_count)

    print("building winner lookup using readable team names...")
    winner_lookup = (
        merged_df.loc[merged_df["TeamName_str"] == merged_df["MapWinner"], ["GameID", "Team"]]
        .drop_duplicates()
        .rename(columns={"Team": "WinnerTeamID"})
    )

    print("winner lookup shape:", winner_lookup.shape)

    print("validating winner lookup...")
    winner_check = winner_lookup.groupby("GameID")["WinnerTeamID"].nunique().value_counts()
    print(winner_check)

    # rebuild target using WinnerTeamID
    merged_df = merged_df.drop(columns=["WinnerTeamID"], errors="ignore")
    merged_df = merged_df.merge(winner_lookup, on="GameID", how="left")
    merged_df["Target"] = (merged_df["Team"] == merged_df["WinnerTeamID"]).astype(int)

    # verify conflicting targets removed
    conflict_check = (
        merged_df.groupby(["GameID", "Round", "Team"])["Target"]
        .nunique()
        .reset_index(name="target_unique_count")
    )
    conflicts = conflict_check[conflict_check["target_unique_count"] > 1]
    print("number of conflicting groups:", conflicts.shape[0])

    # now duplicates are just redundant copies, so remove safely
    before_rows = merged_df.shape[0]
    merged_df = merged_df.drop_duplicates(subset=["GameID", "Round", "Team"]).copy()
    after_rows = merged_df.shape[0]

    print("rows before:", before_rows)
    print("rows after :", after_rows)
    print("rows removed:", before_rows - after_rows)
    print(
        "remaining duplicate count:",
        merged_df.duplicated(subset=["GameID", "Round", "Team"]).sum(),
    )

    return merged_df


def add_economy_and_buy_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Create economy and buy-power features."""
    merged_df["EconomyAdv"] = merged_df["TeamBank"] - merged_df["OppBank"]
    merged_df["EconomyRatio"] = merged_df["TeamBank"] / (merged_df["OppBank"] + 1)

    buy_rank = {
        "eco": 1,
        "semi-eco": 2,
        "semi-buy": 3,
        "full-buy": 4,
    }

    merged_df["TeamBuy"] = merged_df["TeamBuy"].astype(str).str.strip().str.lower()
    merged_df["OppBuy"] = merged_df["OppBuy"].astype(str).str.strip().str.lower()

    merged_df["TeamBuyNum"] = merged_df["TeamBuy"].map(buy_rank).fillna(0)
    merged_df["OppBuyNum"] = merged_df["OppBuy"].map(buy_rank).fillna(0)

    merged_df["BuyAdvantage"] = merged_df["TeamBuyNum"] - merged_df["OppBuyNum"]
    merged_df["BuyAdvRatio"] = merged_df["TeamBuyNum"] / (merged_df["OppBuyNum"] + 1)

    return merged_df


def add_round_progress_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Create simple round/score state features."""
    merged_df["RoundProgress"] = (merged_df["Round"] / 24).clip(upper=1.75)
    merged_df["TotalScore"] = merged_df["TeamScore"] + merged_df["OppScore"]
    merged_df["IsLeading"] = (merged_df["ScoreDiff"] > 0).astype(int)
    merged_df["IsTied"] = (merged_df["ScoreDiff"] == 0).astype(int)
    return merged_df


def add_momentum_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Create previous-round momentum features."""
    merged_df["TeamWonRound"] = (merged_df["RoundWinner"] == merged_df["TeamName_str"]).astype(int)

    merged_df = merged_df.sort_values(["GameID", "Team", "Round"]).copy()
    merged_df["PrevRoundWin"] = (
        merged_df.groupby(["GameID", "Team"])["TeamWonRound"]
        .shift(1)
        .fillna(0)
        .astype(int)
    )
    return merged_df


def get_team_side(row: pd.Series) -> str:
    """Determine whether the team is attacking or defending in the current round."""
    team1_side_first_half = str(row["Team1_SideFirstHalf"]).strip().lower()
    team2_side_first_half = str(row["Team2_SideFirstHalf"]).strip().lower()

    # first half
    if row["Round"] <= 12:
        if row["Team"] == row["Team1ID"]:
            return team1_side_first_half
        return team2_side_first_half

    # second half: swap sides
    if row["Team"] == row["Team1ID"]:
        return "defense" if team1_side_first_half == "attack" else "attack"
    return "defense" if team2_side_first_half == "attack" else "attack"


def add_side_based_map_bias(merged_df: pd.DataFrame, games_side_df: pd.DataFrame) -> pd.DataFrame:
    """Compute attack-vs-defense bias per map."""
    merged_df = merged_df.merge(games_side_df, on="GameID", how="left")

    merged_df["TeamSide"] = merged_df.apply(get_team_side, axis=1)

    side_winrate = (
        merged_df.groupby(["Map", "TeamSide"])["TeamWonRound"]
        .mean()
        .reset_index()
    )

    side_pivot = side_winrate.pivot(
        index="Map",
        columns="TeamSide",
        values="TeamWonRound",
    ).reset_index()

    if "attack" not in side_pivot.columns:
        side_pivot["attack"] = 0.5
    if "defense" not in side_pivot.columns:
        side_pivot["defense"] = 0.5

    side_pivot["MapSideBias"] = side_pivot["attack"] - side_pivot["defense"]

    merged_df = merged_df.merge(
        side_pivot[["Map", "MapSideBias"]],
        on="Map",
        how="left",
    )

    return merged_df


def add_team_map_bias(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Compute team-vs-opponent map strength feature."""
    team_map_wr = (
        merged_df.groupby(["TeamName_str", "Map"])["Target"]
        .mean()
        .reset_index()
    )
    team_map_wr.columns = ["TeamName_str", "Map", "TeamMapWR"]

    merged_df = merged_df.merge(
        team_map_wr,
        on=["TeamName_str", "Map"],
        how="left",
    )

    opp_map_wr = (
        merged_df.groupby(["OpponentName_str", "Map"])["Target"]
        .mean()
        .reset_index()
    )
    opp_map_wr.columns = ["OpponentName_str", "Map", "OppMapWR"]

    merged_df = merged_df.merge(
        opp_map_wr,
        on=["OpponentName_str", "Map"],
        how="left",
    )

    merged_df["TeamMapBias"] = merged_df["TeamMapWR"] - merged_df["OppMapWR"]
    return merged_df


def cleanup_columns(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Drop helper columns that are redundant after feature creation."""
    drop_cols = [
        "TeamID",
        "WinnerTeamID",
        "TeamWonRound",
    ]

    existing_drop_cols = [c for c in drop_cols if c in merged_df.columns]
    if existing_drop_cols:
        merged_df = merged_df.drop(columns=existing_drop_cols)

    return merged_df


def save_gold(merged_df: pd.DataFrame, project_root: Path, *, output_path=None) -> Path:
    """Save final feature dataset to gold layer."""
    if output_path is None:
        output_path = project_root / "data/gold/round_team_features.parquet"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_parquet(output_path, index=False)
    return output_path


def main(*, silver_path=None, db_path=None, output_path=None) -> None:
    project_root = get_project_root()

    print("loading silver dataset and sqlite tables...")
    round_df, games_target_df, matches_df, games_side_df = load_inputs(
        project_root, silver_path=silver_path, db_path=db_path
    )

    print("building TeamID -> TeamName mapping...")
    team_map = build_team_map(matches_df)

    print("joining map/team context...")
    merged_df = join_core_context(round_df, games_target_df, team_map)

    print("fixing target mismatch and removing duplicate conflicts...")
    merged_df = fix_target_and_duplicates(merged_df)

    print("creating economy and buy features...")
    merged_df = add_economy_and_buy_features(merged_df)

    print("creating round progress features...")
    merged_df = add_round_progress_features(merged_df)

    print("creating momentum features...")
    merged_df = add_momentum_features(merged_df)

    print("creating side-based map bias...")
    merged_df = add_side_based_map_bias(merged_df, games_side_df)

    print("creating team-based map bias...")
    merged_df = add_team_map_bias(merged_df)

    print("cleaning helper columns...")
    merged_df = cleanup_columns(merged_df)

    print("saving gold dataset...")
    output_path = save_gold(merged_df, project_root, output_path=output_path)

    print(f"done. gold dataset saved to: {output_path}")
    print(f"final shape: {merged_df.shape}")
    print("target distribution:")
    print(merged_df["Target"].value_counts(normalize=True))


if __name__ == "__main__":
    main()