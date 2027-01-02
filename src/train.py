import sys
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

import joblib

# import functions
from src.preprocess import pipeline

# import model
from src.models.logistic_regression import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT/"data/raw_data.csv"

MODEL_PATH = PROJECT_ROOT/"models/logistic_regression.pkl"

model = LogisticRegression(iterations = 6000)

X_train,y_train,_,_ = pipeline(DATA_PATH,model)

J_history = model.fit(X_train,y_train)

joblib.dump(model, MODEL_PATH)
print("Model trained succesfully!")