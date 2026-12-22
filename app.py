from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


from utils import buat_fitur, buat_target, FITUR

MODEL_PATH = Path("model_saham.joblib")
DATA_PATH = Path("saham_contoh.csv")

st.set_page_config(page_title="Prediksi Arah Saham", page_icon="📈", layout="centered")


@st.cache_data(show_spinner=False)
def ambil_data(ticker: str):
    try:
        import yfinance as yf
        df = yf.download(ticker, start="2020-01-01", auto_adjust=True, progress=False)
        if len(df) > 50:
            df = df.reset_index()[["Date", "Close"]]
            df.columns = ["Date", "Close"]
            return df, "yfinance"
    except Exception:
        pass
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    return df, "contoh"
st.title("📈 Prediksi Arah Harga Saham")


@st.cache_resource(show_spinner="Menyiapkan model...")
def get_model():
    df_train = pd.read_csv(DATA_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    df_train = buat_target(buat_fitur(df_train)).dropna().reset_index(drop=True)
    n = int(len(df_train) * 0.8)
    X_tr = df_train[FITUR].iloc[:n]
    y_tr = df_train["target"].astype(int).iloc[:n]
    return RandomForestClassifier(n_estimators=200, random_state=0).fit(X_tr, y_tr)

if not DATA_PATH.exists():
    st.error("File saham_contoh.csv tidak ditemukan.")
    st.stop()

model = get_model()


ticker = st.text_input("Kode saham (contoh: BBCA.JK, TLKM.JK, AAPL)", value="BBCA.JK")
df, sumber = ambil_data(ticker)
if sumber == "contoh":
    st.info("Memakai data contoh (offline). Di Streamlit Cloud, data nyata otomatis via yfinance.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 Backtest", "ℹ️ Tentang"])

# Part 1 : Predicting
with tab1:
    st.subheader(f"Prediksi hari berikutnya — {ticker}")
    feat = buat_fitur(df).dropna().reset_index(drop=True)
    X_terbaru = feat[FITUR].iloc[[-1]]       
    proba = model.predict_proba(X_terbaru)[0] 
    arah = "NAIK" if proba[1] >= 0.5 else "TURUN"
    yakin = float(max(proba))
  

    c1, c2 = st.columns(2)
    if arah == "NAIK":
        c1.success(f"### 📈 {arah}")
    elif arah == "TURUN":
        c1.error(f"### 📉 {arah}")
    else:
        c1.write("### (lengkapi TODO 2)")
    c2.metric("Keyakinan model", f"{yakin*100:.1f}%")

    # tail may be adjusted according to the amount of days shown
    st.line_chart(df.set_index("Date")["Close"].tail(120))

# Part 2 : Backtesting
with tab2:
    st.subheader("Backtest — strategi model vs beli & tahan")

    d = buat_target(buat_fitur(df)).dropna().reset_index(drop=True)
    n = int(len(d) * 0.8)
    proba = model.predict_proba(d[FITUR].iloc[n:])[:, 1]
    signal = (proba >= 0.5).astype(int)
    ret = d["Close"].pct_change().shift(-1).iloc[n:].values
    biaya = 0.001
    trades = np.abs(np.diff(np.concatenate([[0], signal])))
    strat = signal * ret - trades * biaya
    eq = pd.DataFrame({
        "Beli & tahan": np.cumprod(1 + np.nan_to_num(ret)),
        "Strategi model (-biaya)": np.cumprod(1 + np.nan_to_num(strat)),
        })
    st.line_chart(eq)
    st.info("Lengkapi TODO 4 (Pertemuan 5) untuk menampilkan backtest.")

#Warning
with tab3:
    st.markdown(
        """
       How it works: price → technical features (returns, MA, RSI) → Random Forest
        predicts direction (up/down), trained with a chronological split.

        Accuracy is typically only ~50–53% — stock prices are very hard to predict.
        The value of this project lies in **proper methodology**, not high accuracy.

        ⚠️ Educational purposes only, take it with a pinch of salt
        """
    )
