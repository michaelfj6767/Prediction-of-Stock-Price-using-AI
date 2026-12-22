# 📈 Stock Direction Predictor (Prediksi Arah Harga Saham)

An end-to-end machine learning web application built with **Python**, **scikit-learn**, and **Streamlit** that predicts next-day stock price direction (`NAIK` / `TURUN`) using leak-free technical indicators and evaluates strategy performance via realistic backtesting.

**[🔗 Live Demo on Streamlit Cloud] : https://prediction-of-stock-price-using-ai-ddei4etbc39mu97fwslppd.streamlit.app/**

---

## 🎯 Project Overview

Financial time-series forecasting is notoriously noisy, and many beginner ML projects fall into the trap of **data leakage**—producing unrealistic 99% accuracy scores that fail in real life. 

This project focuses on **sound machine learning methodology**:
- **Strict Chronological Splitting:** Trained on the first 80% of historical data and evaluated out-of-sample on the remaining 20% (no random shuffling).
- **Scale-Invariant Technical Features:** Uses percentage returns, relative moving averages, rolling volatility, and RSI rather than raw stock prices so the model generalizes across different tickers (e.g., `BBCA.JK`, `TLKM.JK`, `AAPL`).
- **Realistic Backtesting:** Compares the model's trading signals against a standard Buy & Hold benchmark while factoring in a **0.1% (`0.001`) transaction fee** per trade.
- **Shared Feature Pipeline:** Centralizes feature and target engineering in `utils.py` to guarantee zero training-serving skew between model training and live inference.

---

## 🛠️ Tech Stack

- **Frontend & Deployment:** Streamlit, Streamlit Community Cloud
- **Machine Learning:** scikit-learn (`RandomForestClassifier`)
- **Data Processing & Market Data:** pandas, NumPy, yfinance

---

## 📂 Project Structure

```text
├── app.py               # Main Streamlit web application (Prediction, Backtest, About tabs)
├── utils.py             # Shared technical feature & target engineering pipeline
├── train_model.py       # Offline training script and baseline evaluation
├── saham_contoh.csv     # Fallback dataset for offline mode and initial training
└── requirements.txt     # Python dependencies for deployment
```

---

## 🧠 Feature Engineering (`utils.py`)

All features are computed strictly from past and current closing prices (`Close`):

| Feature | Description |
| :--- | :--- |
| `ret_lag1` – `ret_lag10` | Historical daily percentage returns lagged by 1, 2, 3, 5, and 10 days |
| `ma5`, `ma20` | Relative distance between the 5-day / 20-day Simple Moving Average and current price |
| `vol10` | 10-day rolling standard deviation of daily returns (short-term volatility) |
| `rsi` | 14-day Relative Strength Index (momentum indicator) |

---

## 🚀 Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd prediction-of-stock-price-using-ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   *(Optional)* To inspect standalone training metrics against a naive baseline:
   ```bash
   python train_model.py
   ```

---

## ⚠️ Disclaimer

This project was built for **educational and portfolio purposes only**. Stock markets are influenced by macroeconomic events, news, and sentiment not captured by price-action indicators alone. Typical directional accuracy sits around **50%–53%**—do not use this tool for real financial or trading decisions.
