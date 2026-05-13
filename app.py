import streamlit as st
import pandas as pd
import numpy as np

# sklearn libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# page title
st.set_page_config(page_title="Medical Insurance Prediction", layout="centered")

# title
st.title("Medical Insurance Cost Prediction using SVM Regression")
st.write("This application predicts medical insurance charges.")

# load dataset
df = pd.read_csv("insurance.csv")

# show dataset
st.subheader("Dataset")
st.dataframe(df.head())

# encoding categorical columns
le = LabelEncoder()

df['sex'] = le.fit_transform(df['sex'])
df['smoker'] = le.fit_transform(df['smoker'])
df['region'] = le.fit_transform(df['region'])

# features and target
X = df.drop('charges', axis=1)
y = df['charges']

# scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# create SVR model
svr_model = SVR(
    kernel='rbf',
    C=100,
    gamma=0.1,
    epsilon=0.1
)

# train model
svr_model.fit(X_train, y_train)

# prediction
y_pred = svr_model.predict(X_test)

# evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# display metrics
st.subheader("Model Performance")

st.write(f"MAE : {mae:.2f}")
st.write(f"MSE : {mse:.2f}")
st.write(f"R2 Score : {r2:.2f}")

# user input section
st.subheader("Enter Patient Details")

age = st.number_input("Age", min_value=18, max_value=100, value=25)

sex = st.selectbox(
    "Gender",
    ["male", "female"]
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=50.0,
    value=25.0
)

children = st.number_input(
    "Children",
    min_value=0,
    max_value=10,
    value=0
)

smoker = st.selectbox(
    "Smoker",
    ["yes", "no"]
)

region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# encode inputs
sex = 1 if sex == "male" else 0
smoker = 1 if smoker == "yes" else 0

region_mapping = {
    "southwest": 3,
    "southeast": 2,
    "northwest": 1,
    "northeast": 0
}

region = region_mapping[region]

# prediction button
if st.button("Predict Insurance Cost"):

    # input array
    input_data = np.array([
        [age, sex, bmi, children, smoker, region]
    ])

    # scaling
    input_data_scaled = scaler.transform(input_data)

    # prediction
    prediction = svr_model.predict(input_data_scaled)

    # output
    st.success(
        f"Predicted Insurance Cost: ${prediction[0]:,.2f}"
    )