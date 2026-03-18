###example of how to run .py modules

##run .py files directly 

cd ~/thesis
source .venv/bin/activate
python src/batch/pre_process.py


#alternate way to run files
cd ~/thesis
source .venv/bin/activate
python -m src.batch.pre_process //as by -m python sees src as package.batch as subpackage and .py file as a module

##pyhon expects 
from src.batch.download_dataset import download_dataset 
