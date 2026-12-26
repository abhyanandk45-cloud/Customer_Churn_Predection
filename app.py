import pandas as pd
import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title='Chrun Predection App',layout='centered')
st.title('Churn predection Analaysis')
st.write('Enter the inputs to see thier proablity of [Churn:1] or likey to [stay:0]')

@st.cache_resource
def load_model():
    return joblib.load('Churn_prediction_Model.joblib')

model=load_model()



# let us verticaly split the inputs so that there will be 2 verical inputs columns and one expander intead of a long list

with st.form("churn_form"):
    c1, c2 = st.columns(2)

    with c1:
        gender = st.selectbox("gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("SeniorCitizen", [0, 1])
        Partner = st.selectbox("Partner", ["No", "Yes"])
        Dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("tenure (months)", 0, 72, 12)
        
        MonthlyCharges = st.number_input("MonthlyCharges", 18.25, 118.75, 70.35, step=0.50)
        TotalCharges = st.number_input(
                    "TotalCharges", 0.0, 8684.80, float(tenure * MonthlyCharges), step=10.0
                )

    with c2:
        MultipleLines = st.selectbox("MultipleLines", ["No", "No phone service", "Yes"])
        InternetService = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("OnlineSecurity", ["No", "No internet service", "Yes"])
        OnlineBackup = st.selectbox("OnlineBackup", ["No", "No internet service", "Yes"])
        DeviceProtection = st.selectbox("DeviceProtection", ["No", "No internet service", "Yes"])
        TechSupport = st.selectbox("TechSupport", ["No", "No internet service", "Yes"])

    with st.expander('Other Expander'):
        StreamingTV = st.selectbox("StreamingTV", ["No", "No internet service", "Yes"])
        StreamingMovies = st.selectbox("StreamingMovies", ["No", "No internet service", "Yes"])
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("PaperlessBilling", ["No", "Yes"])
        PhoneService = st.selectbox("PhoneService", ["No", "Yes"])
        PaymentMethod = st.selectbox(
            "PaymentMethod",
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check",
            ],
        )

    submitted=st.form_submit_button('Predict_Churn')

if submitted:

    inputs=pd.DataFrame([
            {
                "gender": gender,
                "SeniorCitizen": SeniorCitizen,
                "Partner": Partner,
                "Dependents": Dependents,
                "tenure": tenure,
                "PhoneService": PhoneService,
                "MultipleLines": MultipleLines,
                "InternetService": InternetService,
                "OnlineSecurity": OnlineSecurity,
                "OnlineBackup": OnlineBackup,
                "DeviceProtection": DeviceProtection,
                "TechSupport": TechSupport,
                "StreamingTV": StreamingTV,
                "StreamingMovies": StreamingMovies,
                "Contract": Contract,
                "PaperlessBilling": PaperlessBilling,
                "PaymentMethod": PaymentMethod,
                "MonthlyCharges": MonthlyCharges,
                "TotalCharges": TotalCharges,
            }
        ]
    )

    predection=model.predict(inputs)[0]
    proablity=model.predict_proba(inputs)[0][1]

    if predection==1:
        st.error(f'Customer is likey to CHURN[1]***Proablity:{proablity:0.1%}')
    else:
        st.success(f'Customer is likey to stay[0] with proablity of :{proablity:0.1%}')




       




