# Customer_Churn_Predection
"End-to-end machine learning pipeline to predict customer churn and surface retention drivers." Business-focused: Identify likely churning users early to prioritize targeted retention campaigns and reduce revenue loss.


# Telco Customer Churn Prediction App

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn or stay, deployed as an interactive web application using **Streamlit Community Cloud**.

**Live App:** [Customer Churn Prediction App](https://customer-churn-predection-abhyanand-app.streamlit.app/)

---

## Project Overview

Customer retention is far more cost-effective than customer acquisition. This project uses the **IBM Telco Customer Churn dataset** to analyze customer behavior, train a churn prediction model, and serve real-time predictions with churn probabilities through a clean web interface.

### Key Features
- **Interactive Prediction Form:** Enter customer demographics, contract details, subscribed services, and billing info using organized columns and an expandable section.
- **Real-Time Churn Probability:** Outputs both the predicted class (`Churn: 1` / `Stay: 0`) and the model's churn probability percentage.
- **Fast Loading:** Uses `@st.cache_resource` to cache the trained `.joblib` model across reruns.
- **Exploratory Analysis & Modeling Notebook:** Includes full EDA, visualization, data cleaning, and model training in `Churn_Predection.ipynb`.

---

## Dataset Summary

- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 rows × 21 columns
- **Target (`Churn`):**
  - `No`: 5,174 customers (73.46%)
  - `Yes`: 1,869 customers (26.54%)
- **Key Preprocessing Note:** `TotalCharges` contains 11 blank/non-numeric entries stored as strings and is converted with `pd.to_numeric(..., errors="coerce")` during cleaning.

---

## Project Structure

```text
├── app.py                          # Streamlit web application
├── Churn_Predection.ipynb          # EDA, preprocessing & model training notebook
├── Churn_prediction_Model.joblib   # Saved machine learning model
├── requirements.txt                # Python dependencies
├── .gitignore                      # Ignored files/folders
└── README.md                       # Project documentation
