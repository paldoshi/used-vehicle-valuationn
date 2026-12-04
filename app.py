
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Used Vehicle Valuation",
    layout="wide"
)

# Load model
model = joblib.load("best_car_price_model.pkl")

# Load dataset for dropdown options
data = pd.read_csv("Car_Dekho_Dataset.csv")

# Dashboard heading
st.title("🚗 Used Vehicle Valuation System")

st.write(
    "Estimate the market price of a pre-owned vehicle "
    "using Machine Learning."
)

st.divider()

# Input section
st.subheader("Enter Vehicle Details")

col1, col2 = st.columns(2)

with col1:

    current_year = datetime.now().year

    year = st.number_input(
        "Manufacturing Year",
        min_value=1980,
        max_value=current_year,
        value=2020
    )

    km = st.number_input(
        "Kilometres Driven",
        min_value=0,
        max_value=500000,
        value=50000
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["petrol", "diesel", "cng", "lpg", "electric"]
    )

    transmission = st.selectbox(
        "Transmission",
        ["manual", "automatic"]
    )

    brand_list = sorted(
        data["oem"].dropna().astype(str).unique()
    )

    brand = st.selectbox(
        "Car Brand",
        brand_list
    )

with col2:

    model_list = sorted(
        data["model"].dropna().astype(str).unique()
    )

    car_model = st.selectbox(
        "Car Model",
        model_list
    )

    owner = st.selectbox(
        "Ownership",
        ["first", "second", "third", "fourth", "fifth"]
    )

    body = st.selectbox(
        "Body Type",
        sorted(data["body"].dropna().astype(str).unique())
    )

    city = st.selectbox(
        "City",
        sorted(data["City"].dropna().astype(str).unique())
    )

    seats = st.selectbox(
        "Number of Seats",
        [2, 4, 5, 6, 7, 8, 9, 10]
    )

st.divider()

# Prediction button
if st.button("Predict Vehicle Price", type="primary"):

    car_age = current_year - year

    km_per_year = km / max(car_age, 1)

    # Prepare input data
    input_data = pd.DataFrame([{
        "car_age": car_age,
        "km": km,
        "fuel": fuel,
        "transmission": transmission,
        "oem": brand,
        "model": car_model,
        "owner_type": owner,
        "body": body,
        "City": city,
        "Seats": seats,
        "km_per_year": km_per_year
    }])

    # Predict price
    predicted_price = model.predict(input_data)[0]

    # Display result
    st.success("Vehicle Price Estimated Successfully!")

    st.metric(
        label="Estimated Used Car Price",
        value=f"₹ {predicted_price:,.0f}"
    )

    st.info(
        "This is an estimated market value, "
        "not a guaranteed selling price."
    )

st.divider()

st.caption(
    "Used Vehicle Valuation System | "
    "Machine Learning Regression Project"
)
