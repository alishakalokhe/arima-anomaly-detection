# ARIMA Anomaly Detection

A machine learning project for detecting anomalies in time-series data using the **ARIMA (AutoRegressive Integrated Moving Average)** forecasting model.

## Project Overview

This project uses an **ARIMA-based time-series forecasting approach** to identify abnormal patterns in sequential data. The model predicts expected values from historical trends and compares them with actual observations to detect anomalies.

Anomalies are identified using **residual analysis**, where large deviations between predicted and actual values are flagged as abnormal behavior.

## Features

* Time-series forecasting using **ARIMA**
* Residual-based anomaly detection
* Stock market data retrieval using **Yahoo Finance**
* Statistical thresholding for abnormal trend detection
* Data visualization using **Matplotlib**

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Statsmodels
* Scikit-learn
* yFinance

## Project Workflow

1. Fetch historical stock market data
2. Preprocess time-series data
3. Train ARIMA forecasting model
4. Predict future/expected values
5. Compute residuals (actual − predicted)
6. Detect anomalies using thresholding
7. Visualize abnormal patterns on a graph

## Installation

Clone the repository:

```bash
git clone https://github.com/alishakalokhe/arima-anomaly-detection.git
```

Navigate to project folder:

```bash
cd arima-anomaly-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python arima_anomaly.py
```

## Output

The model highlights anomalies in the time-series dataset using visualization techniques.

Example Output:

(Add your graph screenshot here as `output.png`)

```md
![Output](output.png)
```

## Future Improvements

* Hyperparameter tuning for ARIMA `(p, d, q)`
* Real-time anomaly detection
* Interactive dashboard using Streamlit
* Support for multiple datasets
* Enhanced forecasting accuracy

## Learning Outcomes

Through this project, the following concepts were explored:

* Time-series forecasting
* ARIMA model implementation
* Residual analysis
* Statistical anomaly detection
* Data visualization

## Repository Structure

```txt
arima-anomaly-detection/
│── arima_anomaly.py
│── requirements.txt
│── README.md
│── output.png
│── .gitignore
```

## Author

**Alisha Kalokhe**
B.Tech CSE | AI/ML Enthusiast
