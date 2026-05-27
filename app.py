import streamlit as st
import plotly.express as px
from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="Random Forest Regression",
    layout="wide"
)

st.title("House Price Prediction using Random Forest Regression")

# Sidebar Hyperparameters
st.sidebar.header("Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    10, 500, 100
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1, 30, 10
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2, 20, 2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1, 10, 1
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1, 0.5, 0.2
)

# Load Data
X_train, X_test, y_train, y_test = load_data(test_size)

# Train
model, y_pred, mse, r2 = train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    n_estimators,
    max_depth,
    min_samples_split,
    min_samples_leaf
)

# Metrics
st.subheader("Model Performance")

st.success(f"Mean Squared Error: {mse:.2f}")
st.success(f"R² Score: {r2:.4f}")

# Actual vs Predicted
fig1 = px.scatter(
    x=y_test,
    y=y_pred,
    title="Actual vs Predicted Prices"
)

st.plotly_chart(fig1)

# Trees vs R²
scores = []

for n in range(10, 301, 20):
    _, _, _, score = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        n,
        max_depth,
        min_samples_split,
        min_samples_leaf
    )
    scores.append(score)

fig2 = px.line(
    x=list(range(10, 301, 20)),
    y=scores,
    title="Number of Trees vs R² Score"
)

st.plotly_chart(fig2)

# Prediction Error Distribution
errors = y_test - y_pred

fig3 = px.histogram(
    errors,
    title="Prediction Error Distribution"
)

st.plotly_chart(fig3)