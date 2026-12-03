#!/usr/bin/env python
# coding: utf-8

"""
Expresso Churn Connect (Streamlit + scikit-learn).

Predicts customer churn for Expresso, a telecoms provider in Mauritania and
Senegal, using a trained random-forest model over client behaviour variables
(tenure, recharge frequency, revenue, ARPU segment and more). The trained
model file and header image are loaded from local paths below and are not
included in this repo; the app code is shared as written, for review.

Built as a project in my GoMyCode Data Scientist Bootcamp (2024).
"""

# In[2]:
#give the app a name
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

#import the streamlit library
import pandas as pd
import streamlit as st
import pickle
from PIL import Image

# Load the trained model
model = pickle.load(open("C:\\Users\\ADANNA\\Expresso_churn_dataset.pkl", 'rb'))  # Ensure this is the trained model

# Set title
st.title("EXPRESSO CHURN CONNECT")

# Import and display the image
image = Image.open("C:\\Users\\ADANNA\\Downloads\\customer_churn.png")
st.image(image, width=500)
st.text("Expresso is an African telecommunications services company that provides telecommunication services in two African markets:\nMauritania and Senegal. The data describes 2.5 million Expresso clients with more than 15 behaviour variables in order to predict the clients' churn probability.")

# Input features with consistent types
REGION = st.number_input("REGION", min_value=0, max_value=100, step=1, format="%d")  # Integers
TENURE = st.number_input("TENURE", min_value=0, max_value=500, step=1, format="%d")  # Integers
MONTANT = st.number_input("MONTANT", min_value=0.0, max_value=40000.0, step=0.1)  # Floats
FREQUENCE_RECH = st.number_input("FREQUENCE_RECH", min_value=0.0, max_value=30.0, step=1.0)  # Floats
REVENUE = st.number_input("REVENUE", min_value=0.0, max_value=10000.0, step=1.0)  # Floats
ARPU_SEGMENT = st.number_input("ARPU_SEGMENT", min_value=0.0, max_value=100000.0, step=1.0)  # Floats
FREQUENCE = st.number_input("FREQUENCE", min_value=0.0, max_value=50.0, step=1.0)  # Floats
DATA_VOLUME = st.number_input("DATA_VOLUME", min_value=0.0, max_value=70000.0, step=1.0)  # Floats
ON_NET = st.number_input("ON_NET", min_value=0.0, max_value=3000.0, step=1.0)  # Floats
ORANGE = st.number_input("ORANGE", min_value=0.0, max_value=2000.0, step=1.0)  # Floats
TIGO = st.number_input("TIGO", min_value=0.0, max_value=1000.0, step=1.0)  # Floats
MRG = st.number_input("MRG", min_value=0, max_value=10, step=1, format="%d")  # Integers
REGULARITY = st.number_input("REGULARITY", min_value=0, max_value=500, step=1, format="%d")  # Integers
TOP_PACK = st.number_input("TOP_PACK", min_value=0, max_value=1000, step=1, format="%d")  # Integers
FREQ_TOP_PACK = st.number_input("FREQ_TOP_PACK", min_value=0.0, max_value=100.0, step=1.0)  # Floats
CHURN = st.number_input("CHURN", min_value=0, max_value=100, step=1, format="%d")  # Integers

# Once inputs are provided, make a prediction
if st.button("Predict"):
    input_data = pd.DataFrame({
        'REGION': [REGION],
        'TENURE': [TENURE],
        'MONTANT': [MONTANT],
        'FREQUENCE_RECH': [FREQUENCE_RECH],
        'REVENUE': [REVENUE],
        'ARPU_SEGMENT': [ARPU_SEGMENT],
        'FREQUENCE': [FREQUENCE],
        'DATA_VOLUME': [DATA_VOLUME],
        'ON_NET': [ON_NET],
        'ORANGE': [ORANGE],
        'TIGO': [TIGO],
        'MRG': [MRG],
        'REGULARITY': [REGULARITY],
        'TOP_PACK': [TOP_PACK],
        'FREQ_TOP_PACK': [FREQ_TOP_PACK],
        'CHURN': [CHURN]
    })

    # Make a prediction using the loaded model
    prediction = model.predict(input_data)

    # Display the result
    if prediction == 1:
        st.write("The customer is likely to churn.")
    else:
        st.write("The customer is not likely to churn.")



