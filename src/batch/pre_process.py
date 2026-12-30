import ast
import pandas as pd
from pathlib import Path

DEFAULT_SILVER = Path(__file__).resolve().parents[2] / "data/silver/round_team_level.parquet"
SILVER_KEY = ["GameID", "Round", "Team"]


def validate_silver(df: pd.DataFrame) -> None:
    """Reject empty or ambiguous team-round records before Gold processing."""
    if df.empty:
        raise ValueError("Silver dataset is empty")
    required = set(SILVER_KEY) | {
        "Team1ID", "Team2ID", "Opponent", "TeamScore", "OppScore", "ScoreDiff",
        "TeamBank", "OppBank", "TeamBuy", "OppBuy", "RoundWinner",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Silver missing required columns: {sorted(missing)}")
    if df[SILVER_KEY].isna().any().any():
        raise ValueError(f"Silver contains null keys: {SILVER_KEY}")
    if df.duplicated(SILVER_KEY).any():
        raise ValueError(f"Silver contains duplicate keys: {SILVER_KEY}")


# this function preprocesses the raw rounds dataframe
# it parses roundhistory, removes missing rows, flattens round data,
# and creates team-perspective rows for modelling
def preprocess(rounds_df, output_path=DEFAULT_SILVER):

    print("running preprocessing...")

    # the RoundHistory column contains strings that look like python dictionaries
    # we convert them into real python objects
    def safe_parse(x):
        try:
            return ast.literal_eval(x)
        except:
            return None

    # convert string roundhistory into python dictionary
    rounds_df["RoundHistory"] = rounds_df["RoundHistory"].apply(safe_parse)

    print("round history column parsed successfully")

    # keep only rows where RoundHistory exists
    # if parsing failed or value was missing, it becomes None
    rounds_clean = rounds_df.dropna(subset=["RoundHistory"]).copy()

    print("original rows:", len(rounds_df))
    print("rows after removing missing roundhistory:", len(rounds_clean))
    print("removed rows:", len(rounds_df) - len(rounds_clean))

    # store each round as one row
    rows = []

    # loop through each game
    for _, row in rounds_clean.iterrows():

        game_id = row["GameID"]
        team1_id = row["Team1ID"]
        team2_id = row["Team2ID"]
        history = row["RoundHistory"]

        # skip if history is not a dictionary
        if not isinstance(history, dict):
            continue

        # loop through each round in that game
        for round_num, data in history.items():

            round_row = {
                "GameID": game_id,
                "Team1ID": team1_id,
                "Team2ID": team2_id,
                "Round": int(round_num),
            }

            # add all round fields
            if isinstance(data, dict):
                round_row.update(data)

            # save this round
            rows.append(round_row)

    # convert flattened rows into dataframe
    round_level = pd.DataFrame(rows)

    print("flattening complete and round-level dataframe created successfully")

    # split ScoreAfterRound into two numeric columns
    round_level[["Team1Score", "Team2Score"]] = (
        round_level["ScoreAfterRound"]
        .astype(str)
        .str.split("-", expand=True)
        .astype(int)
    )

    print("scoreafterround split into team1score and team2score successfully")

    # create score difference from original team1 vs team2 angle
    round_level["ScoreDifference"] = round_level["Team1Score"] - round_level["Team2Score"]

    # create team 1 perspective dataframe
    team1_view = round_level.copy()

    team1_view["Team"] = team1_view["Team1ID"]
    team1_view["Opponent"] = team1_view["Team2ID"]

    team1_view["TeamScore"] = team1_view["Team1Score"]
    team1_view["OppScore"] = team1_view["Team2Score"]

    team1_view["TeamBank"] = team1_view["Team1Bank"]
    team1_view["OppBank"] = team1_view["Team2Bank"]

    team1_view["TeamBuy"] = team1_view["Team1BuyType"]
    team1_view["OppBuy"] = team1_view["Team2BuyType"]

    # create team 2 perspective dataframe
    team2_view = round_level.copy()

    team2_view["Team"] = team2_view["Team2ID"]
    team2_view["Opponent"] = team2_view["Team1ID"]

    team2_view["TeamScore"] = team2_view["Team2Score"]
    team2_view["OppScore"] = team2_view["Team1Score"]

    team2_view["TeamBank"] = team2_view["Team2Bank"]
    team2_view["OppBank"] = team2_view["Team1Bank"]

    team2_view["TeamBuy"] = team2_view["Team2BuyType"]
    team2_view["OppBuy"] = team2_view["Team1BuyType"]

    # recompute score difference from each team's own perspective
    team1_view["ScoreDiff"] = team1_view["TeamScore"] - team1_view["OppScore"]
    team2_view["ScoreDiff"] = team2_view["TeamScore"] - team2_view["OppScore"]

    

    # combine both perspectives into one dataframe
    round_team_level = pd.concat([team1_view, team2_view], ignore_index=True)
    
    ##remove extreme bank values to reduce noise and focus on more common scenarios
    round_team_level = round_team_level[
        (round_team_level["TeamBank"] <= 50000) &
        (round_team_level["OppBank"] <= 50000)
    ].copy()

    print("team perspective dataframe created successfully")
    print("final rows:", len(round_team_level))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    round_team_level.to_parquet(output_path, index=False)

    print("processed dataset saved successfully")
    print("saved to:", output_path)

    # return the final processed dataframe
    return round_team_level

    


if __name__ == "__main__":
    from src.batch.download_dataset import download_dataset
    from src.batch.extract_sqlite import extract_sqlite

    # step 1
    # check if the dataset exists locally, if not download it
    download_dataset()

    # step 2
    # extract the Game_Rounds table from sqlite
    rounds_df = extract_sqlite()

    # quick check to confirm extraction worked
    print("type after extract:", type(rounds_df))

    # step 3
    # preprocess the extracted dataframe
    rounds_df = preprocess(rounds_df)

    print("preprocessing complete")
    #print(rounds_df.head())