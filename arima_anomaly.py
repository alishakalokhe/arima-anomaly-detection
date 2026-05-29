import yfinance as yf
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Download stock data
df = yf.download("AAPL",
                 start="2023-01-01",
                 end="2024-01-01")

# Select Close column correctly
data = df["Close"].squeeze()

# Train ARIMA model
model = ARIMA(data, order=(2,1,2))
model_fit = model.fit()

# Predictions
predictions = model_fit.predict(
    start=1,
    end=len(data)-1
)

# Actual values
actual = data[1:]

# Residuals
residuals = actual - predictions

# Threshold
threshold = 2 * residuals.std()

# Detect anomalies
anomalies = abs(residuals) > threshold

# Plot
plt.figure(figsize=(14,6))

plt.plot(data.index,
         data,
         label="Original Data")

plt.scatter(
    actual.index[anomalies],
    actual[anomalies],
    label="Anomaly"
)

plt.title("ARIMA Anomaly Detection")
plt.legend()
plt.show()

print("Total anomalies found:",
      anomalies.sum())