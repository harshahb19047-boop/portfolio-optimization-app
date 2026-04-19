import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

st.title("📊 Portfolio Optimization Dashboard")

# Load data
prices = pd.read_csv("cleaned_stock_prices.csv")
prices['Date'] = pd.to_datetime(prices['Date'], dayfirst=True)
prices.set_index('Date', inplace=True)

st.subheader("📂 Dataset Preview")
st.write(prices.head())

# Returns
returns = prices.pct_change().dropna()

TRADING_DAYS = 252
RF_RATE = 0.065

ann_return = returns.mean() * TRADING_DAYS
ann_risk = returns.std() * np.sqrt(TRADING_DAYS)
sharpe = (ann_return - RF_RATE) / ann_risk

summary = pd.DataFrame({
    "Stock": prices.columns,
    "Return (%)": ann_return.values * 100,
    "Risk (%)": ann_risk.values * 100,
    "Sharpe Ratio": sharpe.values
}).round(2)

st.subheader("📊 Risk–Return Summary")
st.write(summary.sort_values("Sharpe Ratio", ascending=False))

# Graph 1
st.subheader("📈 Price Trends")

normalized_prices = prices / prices.iloc[0] * 100

fig1, ax1 = plt.subplots()

for col in normalized_prices.columns:
    ax1.plot(normalized_prices.index, normalized_prices[col], label=col)

ax1.legend()
st.pyplot(fig1)

# Graph 2
st.subheader("📉 Risk vs Return")

fig2, ax2 = plt.subplots()

ax2.scatter(summary["Risk (%)"], summary["Return (%)"])

for i, txt in enumerate(summary["Stock"]):
    ax2.annotate(txt, (summary["Risk (%)"][i], summary["Return (%)"][i]))

st.pyplot(fig2)

# Portfolio Optimization
cov_matrix = returns.cov() * TRADING_DAYS
n = len(prices.columns)

def portfolio_performance(weights):
    port_return = weights @ ann_return.values
    port_risk = np.sqrt(weights @ cov_matrix.values @ weights)
    sharpe_ratio = (port_return - RF_RATE) / port_risk
    return port_return, port_risk, sharpe_ratio

constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = tuple((0.05, 0.40) for _ in range(n))
w0 = np.array([1/n] * n)

result = minimize(
    fun=lambda w: -portfolio_performance(w)[2],
    x0=w0,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

weights = result.x

st.subheader("🏆 Optimal Portfolio")

weights_df = pd.DataFrame({
    "Stock": prices.columns,
    "Weight (%)": weights * 100
}).round(2)

st.write(weights_df.sort_values("Weight (%)", ascending=False))