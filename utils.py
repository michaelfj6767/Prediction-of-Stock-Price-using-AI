"""
utils.py — Feature & target engineering.

The functions here are used by BOTH train_model.py AND app.py, to ensure that feature calculations are always 
consistent between training and prediction."
"""
import numpy as np
import pandas as pd

# Lists of fiture that is used by the model
FITUR = ["ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_lag10",
         "ma5", "ma20", "vol10", "rsi"]


def buat_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """Terima DataFrame berkolom 'Close', kembalikan + kolom-kolom fitur teknikal."""
    df = df.copy()

    df["return"] = df["Close"].pct_change()  

    for lag in [1, 2, 3, 5, 10]:
        df[f"ret_lag{lag}"] = df["return"].shift(lag)  

    df["ma5"] = df["Close"].rolling(5).mean() / df["Close"] - 1   
    df["ma20"] = df["Close"].rolling(20).mean() / df["Close"] - 1 

    df["vol10"] = df["return"].rolling(10).std()  

    delta = df["Close"].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100 / (1 + up / dn)

    return df


def buat_target(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan kolom 'target' = 1 jika harga BESOK naik, 0 jika tidak."""
    df = df.copy()

    df["target"] = (df["Close"].pct_change().shift(-1) > 0).astype(int)  

    return df
