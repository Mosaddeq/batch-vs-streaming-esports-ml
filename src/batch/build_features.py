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
# - create the final target variable
# - create economy, buy, momentum, and map bias features
# - save the final ml-ready dataset to the gold layer
#
# run from thesis root with:
# python -m src.batch.build_features
# ------------------------------------------------------------


def get_project_root() -> Path:
    """Return thesis project root based on this file location."""
    return Path(__file__).resolve().parents[2]


def load_inputs(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load silver parquet + required sqlite tables."""
    round_path = project_root / "data" / "silver" / "round_team_level.parquet"
    db_path = project_root / "data" / "raw" / "valorant_pro_matches_full_data" / "valorant.sqlite"

    round_df = pd.read_parquet(round_path)

    conn = sqlite3.connect(db_path)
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
    # covert teamID = team1 to teamID = team name as dataset has teamID in round_df
    # and team name in games_df (winner column)
    # build TeamID = TeamName map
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
    """Join map context, team names, and create target."""
    # Merge round-level data with game-level data using GameID
    # to bring in map context (Map) and final outcome (Winner)
    merged_df = round_df.merge(games_target_df, on="GameID", how="left")
    merged_df = merged_df.rename(columns={"Winner": "MapWinner"})

    # now join with team_map to get team names for each teamID in round_df
    merged_df = merged_df.merge(
        team_map,
        left_on="Team",
        right_on="TeamID",
        how="left",
    )

    # team name column is now TeamName, but to avoid confusion with the original Team column,
    # we rename it to TeamName_str
    merged_df = merged_df.rename(columns={"TeamName": "TeamName_str"})

    # add opponent readable name as well
    merged_df = merged_df.merge(
        team_map.rename(columns={"TeamID": "Opponent", "TeamName": "OpponentName_str"}),
        on="Opponent",
        how="left",
    )

    # Create binary target variable:
    # 1 if the team in this row eventually wins the map
    # 0 otherwise
    merged_df["Target"] = (merged_df["TeamName_str"] == merged_df["MapWinner"]).astype(int)

    return merged_df


def add_economy_and_buy_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Create economy and buy-power features."""
    # EconomyAdv tells us whether the team is economically stronger
    # or weaker than the opponent at that moment.
    # Positive value  -> team has more credits
    # Negative value  -> opponent has more credits
    # Zero            -> both teams have equal credits
    merged_df["EconomyAdv"] = merged_df["TeamBank"] - merged_df["OppBank"]

    # We add +1 in the denominator to avoid division by zero
    # in case OppBank is missing or zero in rare situations.
    merged_df["EconomyRatio"] = merged_df["TeamBank"] / (merged_df["OppBank"] + 1)

    # MAP BUY TYPES TO NUMERIC STRENGTH
    buy_rank = {
        "eco": 1,
        "semi-eco": 2,
        "semi-buy": 3,
        "full-buy": 4,
    }

    # standardize buy text before mapping so small formatting differences do not break the feature
    merged_df["TeamBuy"] = merged_df["TeamBuy"].astype(str).str.strip().str.lower()
    merged_df["OppBuy"] = merged_df["OppBuy"].astype(str).str.strip().str.lower()

    # CONVERT TEAM BUY TYPE INTO NUMERIC FORM
    # .map() replaces each buy label with its numeric strength.
    # .fillna(0) is added as a safety step:
    # If the dataset contains any unexpected or missing buy label,
    # it will become 0 instead of NaN.
    merged_df["TeamBuyNum"] = merged_df["TeamBuy"].map(buy_rank).fillna(0)
    merged_df["OppBuyNum"] = merged_df["OppBuy"].map(buy_rank).fillna(0)

    # BUY ADVANTAGE (DIFFERENCE)
    # This captures the absolute buy strength gap.
    # Formula:
    # BuyAdvantage = TeamBuyNum - OppBuyNum
    merged_df["BuyAdvantage"] = merged_df["TeamBuyNum"] - merged_df["OppBuyNum"]

    # capture relative strength of the buy compared to the opponent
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
    # TeamWonRound = did the team win the current round?
    merged_df["TeamWonRound"] = (merged_df["RoundWinner"] == merged_df["TeamName_str"]).astype(int)

    # momentum feature: did the team win the previous round?
    # notebook version compared RoundWinner with numeric Team id, which could be wrong if RoundWinner is text.
    # here we compute it from TeamWonRound and shift within each game/team sequence.
    merged_df = merged_df.sort_values(["GameID", "Team", "Round"]).copy()
    merged_df["PrevRoundWin"] = (
        merged_df.groupby(["GameID", "Team"])["TeamWonRound"].shift(1).fillna(0).astype(int)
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
    # Bring side info from Games table
    merged_df = merged_df.merge(games_side_df, on="GameID", how="left")

    # Determine team side per round
    merged_df["TeamSide"] = merged_df.apply(get_team_side, axis=1)

    # compute side-based map bias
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

    # if a map is missing one side label for any reason, fill with 0.5 to keep it neutral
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
    # TeamMapBias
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

    # opponent map winrate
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
        "TeamID",  # helper from team name mapping merge
        "TeamWonRound",  # helper column used to build momentum and side bias
    ]

    existing_drop_cols = [c for c in drop_cols if c in merged_df.columns]
    if existing_drop_cols:
        merged_df = merged_df.drop(columns=existing_drop_cols)

    return merged_df


def save_gold(merged_df: pd.DataFrame, project_root: Path) -> Path:
    """Save final feature dataset to gold layer."""
    gold_dir = project_root / "data" / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)

    output_path = gold_dir / "round_team_features.parquet"
    merged_df.to_parquet(output_path, index=False)
    return output_path


def main() -> None:
    project_root = get_project_root()

    print("loading silver dataset and sqlite tables...")
    round_df, games_target_df, matches_df, games_side_df = load_inputs(project_root)

    print("building TeamID -> TeamName mapping...")
    team_map = build_team_map(matches_df)

    print("joining map/team context and creating target...")
    merged_df = join_core_context(round_df, games_target_df, team_map)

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
    output_path = save_gold(merged_df, project_root)

    print(f"done. gold dataset saved to: {output_path}")
    print(f"final shape: {merged_df.shape}")
    print("target distribution:")
    print(merged_df["Target"].value_counts(normalize=True))


if __name__ == "__main__":
    main()