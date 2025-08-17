import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import pickle

# ----------------------------
# Load Encoders and Model
# ----------------------------
# Load label encoder for Gender
with open("label_encoder.pkl", "rb") as f:
    label_encoder_gender = pickle.load(f)

# Load one-hot encoder for Geography
with open("one_hot_encoder.pkl", "rb") as f:
    onehot_encoder_geo = pickle.load(f)

# Load trained model
model = tf.keras.models.load_model("model.h5")

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("Customer Churn Prediction")

# User inputs
geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])  
gender = st.selectbox('Gender', label_encoder_gender.classes_)  
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# ----------------------------
# Preprocess input
# ----------------------------
# Encode Gender
gender_encoded = label_encoder_gender.transform([gender])[0]

# Create base input dataframe
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [gender_encoded],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

# Merge data
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict"):
    prediction = model.predict(input_data)
    prediction_proba = prediction[0][0]  
    
    st.write(f"Churn Probability: {prediction_proba:.2f}")
    if prediction_proba > 0.5:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")
