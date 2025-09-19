import streamlit as st
import pickle
import numpy as np

st.title("Credit Card Fraud Detection (3 Feature Version)")

# Load trained model
model = pickle.load(open('fraud_model.pkl', 'rb'))

st.subheader("Enter Transaction Details")

# Input fields
v1 = st.number_input("V1", value=0.0)
v2 = st.number_input("V2", value=0.0)
amount = st.number_input("Amount", min_value=0.0, value=0.0)

if st.button("Predict"):
    # Prepare input
    input_data = np.array([[v1, v2, amount]])
    
    # Predict
    prediction = model.predict(input_data)
    
    # Show result
    if prediction[0] == 1:
        st.error("⚠️ Prediction: Fraud")
    else:
        st.success("✅ Prediction: Legitimate")
