import ast

# import functions from the other pipeline scripts
# download_dataset -> ensures dataset exists locally
# extract_sqlite -> loads the sqlite table into a pandas dataframe
from download_dataset import download_dataset
from extract_sqlite import extract_sqlite


# this function performs preprocessing on the dataframe returned by extract_sqlite
# it takes the dataframe as input, modifies it, and returns the cleaned dataframe
def preprocess(rounds_df):

    print("running preprocessing...")

    # the RoundHistory column currently contains strings that look like python lists/dictionaries
    # example: "{1: {'RoundWinner': 'BJOR', 'ScoreAfterRound': ...}}"
    # we need to convert these string representations into real python objects

    def safe_parse(x):
        # try to safely convert the string into a python object
        try:
            return ast.literal_eval(x)

        # if parsing fails (bad format, missing value etc) return None instead of crashing
        except:
            return None

    # apply the parsing function to every row in the RoundHistory column
    # this converts the column from strings → python dictionaries
    rounds_df["RoundHistory"] = rounds_df["RoundHistory"].apply(safe_parse)

    print("roundhistory column parsed successfully")

    # return the modified dataframe so the next pipeline stage can use it
    return rounds_df


if __name__ == "__main__":

    # step 1
    # check if the dataset exists locally, if not download it from kaggle
    download_dataset()

    # step 2
    # extract the Game_Rounds table from the sqlite database
    # extract_sqlite returns a pandas dataframe which we store in rounds_df
    rounds_df = extract_sqlite()

    # quick check to confirm extraction worked and the variable is a dataframe
    print("type after extract:", type(rounds_df))

    # step 3
    # pass the dataframe into the preprocessing function
    # the returned cleaned dataframe overwrites the previous rounds_df variable
    rounds_df = preprocess(rounds_df)