# Download Kaggle dataset, then copy it into data/raw

from pathlib import Path
import shutil
import kagglehub

# Folder where we want the raw files in the project
raw_dir = Path("data/raw/valorant_pro_matches_full_data")
raw_dir.mkdir(parents=True, exist_ok=True)

# Download dataset to KaggleHub cache
downloaded_path = Path(
    kagglehub.dataset_download("visualize25/valorant-pro-matches-full-data")
)

# Copy all downloaded files into data/raw
for item in downloaded_path.iterdir():
    target = raw_dir / item.name

    if item.is_dir():
        shutil.copytree(item, target, dirs_exist_ok=True)
    else:
        shutil.copy2(item, target)

print("Download finished")
print("Source:", downloaded_path)
print("Copied to:", raw_dir.resolve())