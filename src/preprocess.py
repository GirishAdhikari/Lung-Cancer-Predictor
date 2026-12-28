import numpy as np
import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def process_data(df): # pass dataframe object
    processed_df = df

    processed_df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_") # turn columns to lowercase, strip whitespace, and replace spaces with _
    processed_df = df.replace({
    2:1, # columns are stored as 2 as True and 1 as False, turn that to 1 as True and 0 as False for consistency
    1:0
    })

    processed_df.gender = df.gender.replace({
    "M" : 1,
    "F" : 0
    })

    processed_df.lung_cancer = df.lung_cancer.replace({
    "YES":1,
    "NO":0
    })
    processed_df[["gender","lung_cancer"]] = processed_df[["gender","lung_cancer"]].astype(int)

    return processed_df

def split_data(df):
    
    np.random.seed(42)
    
    train_portion = 0.8 # 80% train 20% test
    m = df.shape[0]

    n_train = int(train_portion * m)

    # shuffle to remove pre-existing order
    idx = np.arange(m)
    np.random.shuffle(idx)
    
    df_train = df.iloc[idx[:n_train]].reset_index(drop=True)
    df_test = df.iloc[idx[n_train:]].reset_index(drop=True)

    return df_train,df_test

def split_features_target(df):
    X = df.drop("lung_cancer",axis=1)
    y = df["lung_cancer"]

    return X,y

def normalize_age(X, mean_v = None, std_v = None, columns = ["age"]):
    if mean_v == None:
        mean_v = X[columns].mean()
    if std_v == None:
        std_v = X[columns].std()

    X = X.copy()

    X[columns] = (X[columns]-mean_v)/std_v

    return X, mean_v, std_v

def create_matrix(X_df,y_df):

    X = X_df.to_numpy()
    y = y_df.to_numpy()

    return X,y