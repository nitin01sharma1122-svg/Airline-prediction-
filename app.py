import streamlit as st
import numpy as np
import pickle

st.set_page_config(page_title="Flight Satisfaction Prediction", layout="wide")

# Load model
with open("lgbm_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("✈️ Flight Satisfaction Prediction")
st.write("Get an instant prediction of flight satisfaction based on various factors.")

# ---------- Column Layout ----------
st.subheader("Flight Information")
col1, col2, col3 = st.columns(3)

arrival_delay = col1.number_input("Arrival Delay (minutes)", 0.0)
departure_delay = col2.number_input("Departure Delay (minutes)", 0.0)
flight_distance = col3.number_input("Flight Distance (km)", 0.0)

# ---------- Service Ratings ----------
st.subheader("Service Ratings")
col4, col5, col6 = st.columns(3)

wifi = col4.selectbox("Inflight Wifi Service", ["Very Poor","Poor","Average","Good","Excellent"])
online_boarding = col5.selectbox("Online Boarding", ["Very Poor","Poor","Average","Good","Excellent"])
ease_online = col6.selectbox("Ease of Online Booking", ["Very Poor","Poor","Average","Good","Excellent"])

col7, col8, col9 = st.columns(3)

seat_comfort = col7.selectbox("Seat Comfort", ["Very Poor","Poor","Average","Good","Excellent"])
entertainment = col8.selectbox("Inflight Entertainment", ["Very Poor","Poor","Average","Good","Excellent"])

# ---------- Travel Info ----------
st.subheader("Additional Travel Information")
col10, col11 = st.columns(2)
travel_class = col10.selectbox("Class", ["Eco","Eco Plus","Business"])
travel_type = col11.selectbox("Type of Travel", ["Business travel","Personal Travel"])

# ---------- Convert to Feature Vector ----------
rating_map = {
    "Very Poor": 0,
    "Poor": 1,
    "Average": 2,
    "Good": 3,
    "Excellent": 4
}

feature_vector = np.array([[
    arrival_delay + departure_delay,    # Delay Ratio
    rating_map[online_boarding],
    rating_map[wifi],
    0 if travel_class=="Eco" else 1 if travel_class=="Eco Plus" else 2,
    0 if travel_type=="Personal Travel" else 1,
    rating_map[entertainment],
    flight_distance,
    rating_map[seat_comfort],
    0,  # Leg room service not used now (optional)
    0,  # On-board service
    0,  # Cleanliness
    rating_map[ease_online]
]])

# ---------- Predict Button ----------
if st.button("Predict Satisfaction"):
    result = model.predict(feature_vector)[0]

    if result == 1:
        st.success("✔ Prediction: Satisfied")
    else:
        st.error("✘ Prediction: Not Satisfied")
