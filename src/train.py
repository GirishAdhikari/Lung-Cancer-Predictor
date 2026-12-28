import sys
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

import joblib

# import functions
from preprocess import load_data, process_data, split_data, split_features_target, normalize_age, create_matrix

# import model
from models import logistic_regression

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT/"data/raw_data.csv"

MODEL_PATH = PROJECT_ROOT/"models/logistic_regression.pkl"

model = logistic_regression.LogisticRegression(iterations = 6000)

df = load_data(DATA_PATH)
df2 = process_data(df)
df_train,df_test = split_data(df2)

X_train_df, y_train_df = split_features_target(df_train)
X_train_norm, model.age_mean, model.age_std = normalize_age(X_train_df)

X_train, y_train = create_matrix(X_train_norm,y_train_df)

J_history = model.fit(X_train,y_train)

joblib.dump(model, MODEL_PATH)