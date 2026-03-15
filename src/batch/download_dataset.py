# this script downloads the valorant dataset from kagglehub
# if the dataset already exists in data/raw, it will skip downloading
# the goal is to make the pipeline safe to run multiple times


from pathlib import Path
import shutil
import kagglehub


def download_dataset():

    # find the project root folder automatically
    # extract_sqlite.py is inside src/batch so parents[2] goes back to thesis/
    project_root = Path(__file__).resolve().parents[2]

    # folder where we store raw datasets in the project
    raw_dir = project_root / "data/raw/valorant_pro_matches_full_data"

    # create the folder if it does not exist
    raw_dir.mkdir(parents=True, exist_ok=True)

    # check if the main database file already exists
    # if it exists we assume dataset already downloaded
    db_file = raw_dir / "valorant.sqlite"

    if db_file.exists():
        print("dataset already exists, skipping download")
        print("dataset location:", raw_dir)
        return

    print("dataset not found, downloading from kaggle...")

    # download dataset using kagglehub
    # kagglehub stores the dataset in its own cache directory
    downloaded_path = Path(
        kagglehub.dataset_download("visualize25/valorant-pro-matches-full-data")
    )

    # copy the downloaded files into our project data/raw folder
    # this keeps all thesis data inside the project structure
    for item in downloaded_path.iterdir():

        target = raw_dir / item.name

        # if the item is a folder, copy the entire folder
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)

        # if the item is a file, copy the file
        else:
            shutil.copy2(item, target)

    print("download finished")
    print("source location:", downloaded_path)
    print("files copied to:", raw_dir.resolve())


# this runs the function when we execute the script directly
if __name__ == "__main__":
    download_dataset()