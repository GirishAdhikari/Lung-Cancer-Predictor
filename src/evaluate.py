import sys
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# import functions
from preprocess import pipeline
# import model
from models.logistic_regression import LogisticRegression

DATA_PATH = PROJECT_ROOT/"data"/"raw_data.csv"
MODEL_PATH = PROJECT_ROOT/"models/logistic_regression.pkl"

def accuracy(model,X_test,y_test):
    y_pred,_ = model.predict(X_test)
    m = y_pred.shape[0]
    correct = 0

    for i in range(m):
        if y_pred[i] == y_test[i]:
            correct += 1
    accuracy_score = (correct/m) * 100

    return accuracy_score