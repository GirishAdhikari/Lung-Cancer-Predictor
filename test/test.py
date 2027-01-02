import sys
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT/"src"))

# import functions
from src.preprocess import pipeline
# import model
from src.models.logistic_regression import LogisticRegression
from src.evaluate import accuracy

DATA_PATH = PROJECT_ROOT/"data/raw_data.csv"

MODEL_PATH = PROJECT_ROOT/"models/logistic_regression.pkl"

model = joblib.load(MODEL_PATH)
_,_,X_test,y_test = pipeline(DATA_PATH,model)

print(f"The accuracy of the model is {accuracy(model,X_test,y_test)}%")