# SESSION 7 - Mini Project - End-to-End App
# Tasks
# 1.
# <p>Create 'train_gym_model.py' with `np.random.seed(42)` that saves 'gym_members.csv' (600 rows: age 18 to 60, visits_per_week 0 to 7, months_active 1 to 36, monthly_fee_inr 800, 1200 or 1800), with churned = 1 when a random draw is below 1/(1+exp(-(2.5 - 0.9*visits_per_week - 0.04*months_active))). Train `LogisticRegression(max_iter=1000)` on a stratified 80/20 split (`random_state=42`), print churn precision, recall, F1 and the confusion matrix, and save 'gym_churn_model.joblib'.</p>
# 2.
# <p>Build 'gym_churn_app/app.py' with the sidebar holding a number_input for age, sliders for visits_per_week and months_active, and a selectbox for monthly_fee_inr. The main page loads the model with `@st.cache_resource` and shows `predict_proba` churn risk as a percentage in `st.metric`, with `st.success` below 30% and `st.error` otherwise. Constraint: Use only these four numeric features.</p>
# 3.
# <p>Add a clean layout: call `st.set_page_config(layout='wide')`, and use `st.tabs` named 'Check a member' and 'Gym overview'. In the overview tab, use two `st.columns` for a Plotly bar of churn rate by monthly_fee_inr and a Plotly histogram of visits_per_week coloured by churned, both with titles and axis labels. Load the CSV with `@st.cache_data`.</p>
# 4.
# <p>Test and ship. Write 'run_tests.py' asserting churn probability above 0.60 for 0 visits and 1 month, and below 0.20 for 6 visits and 24 months. Load all files through `Path(__file__).parent`, add 'requirements.txt', push to a public GitHub repo 'gym_churn_app', deploy on Streamlit Community Cloud and put the live URL in 'README.md'. Hint: Re-save the model in an environment built from your requirements file.</p>

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix

folder = Path(__file__).parent

st.set_page_config(
    page_title="Gym Churn Prediction",
    layout="wide"
)

@st.cache_resource
def train_model():

    np.random.seed(42)

    n = 600

    df = pd.DataFrame({
        "age": np.random.randint(18, 61, n),
        "visits_per_week": np.random.randint(0, 8, n),
        "months_active": np.random.randint(1, 37, n),
        "monthly_fee_inr": np.random.choice(
            [800, 1200, 1800], n
        )
    })

    probability = 1 / (1 + np.exp(-(
        2.5
        - 0.9 * df["visits_per_week"]
        - 0.04 * df["months_active"]
    )))

    df["churned"] = (
        np.random.random(n) < probability
    ).astype(int)

    df.to_csv(
        folder / "gym_members.csv",
        index=False
    )

    print(df.head())
    print(df.shape)
    df.info()
    print(df.describe())
    print(df.isnull().sum())

    X = df.drop("churned", axis=1)
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nModel Evaluation")

    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(
        model,
        folder / "gym_churn_model.joblib"
    )

    print("Model Saved Successfully")

    return model


train_model()

@st.cache_resource
def load_model():
    return joblib.load(
        folder / "gym_churn_model.joblib"
    )


try:
    model = load_model()

except FileNotFoundError:
    st.error("Model File Not Found")
    st.stop()

with st.sidebar:

    st.header("Member Details")

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=60,
        value=25
    )

    visits_per_week = st.slider(
        "Visits Per Week",
        0, 7, 3
    )

    months_active = st.slider(
        "Months Active",
        1, 36, 12
    )

    monthly_fee_inr = st.selectbox(
        "Monthly Fee (INR)",
        [800, 1200, 1800]
    )

@st.cache_data
def get_data():
    return pd.read_csv(
        folder / "gym_members.csv"
    )


df = get_data()

st.title("Gym Member Churn Prediction")

tab1, tab2 = st.tabs([
    "Check a member",
    "Gym overview"
])

with tab1:

    st.header("Check Member Churn Risk")

    input_data = pd.DataFrame({
        "age": [age],
        "visits_per_week": [visits_per_week],
        "months_active": [months_active],
        "monthly_fee_inr": [monthly_fee_inr]
    })

    st.subheader("Member Information")

    st.table(input_data)

    if st.button("Predict Churn Risk"):

        probability = model.predict_proba(
            input_data
        )[0][1]

        st.metric(
            "Churn Risk",
            f"{probability * 100:.2f}%"
        )

        if probability < 0.30:
            st.success("Low Churn Risk")

        else:
            st.error("High Churn Risk")


with tab2:

    st.header("Gym Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Members",
        len(df)
    )

    col2.metric(
        "Churned Members",
        int(df["churned"].sum())
    )

    col3.metric(
        "Churn Rate",
        f"{df['churned'].mean() * 100:.2f}%"
    )

    churn_rate = df.groupby(
        "monthly_fee_inr"
    )["churned"].mean().reset_index()

    churn_rate["churn_rate"] = (
        churn_rate["churned"] * 100
    )

    churn_rate["monthly_fee_inr"] = (
        churn_rate["monthly_fee_inr"].astype(str)
    )

    chart_data = df.copy()

    chart_data["churned"] = chart_data["churned"].map({
        0: "Active",
        1: "Churned"
    })

    col1, col2 = st.columns(2)


    with col1:

        fig1 = px.bar(
            churn_rate,
            x="monthly_fee_inr",
            y="churn_rate",
            color="monthly_fee_inr",
            title="Churn Rate by Monthly Fee",
            labels={
                "monthly_fee_inr": "Monthly Fee (INR)",
                "churn_rate": "Churn Rate (%)"
            }
        )

        st.plotly_chart(fig1, use_container_width=True)

    with col2:

        fig2 = px.histogram(
            chart_data,
            x="visits_per_week",
            color="churned",
            nbins=8,
            title="Weekly Visits by Churn Status",
            labels={
                "visits_per_week": "Visits Per Week",
                "churned": "Churn Status"
            }
        )

        fig2.update_yaxes(
            title_text="Number of Members"
        )

        st.plotly_chart(fig2, use_container_width=True)

    # Display Dataset

    st.subheader("Gym Members Dataset")

    st.dataframe(df, use_container_width=True)


@st.cache_data
def run_tests():

    test_model = joblib.load(
        folder / "gym_churn_model.joblib"
    )

    high_risk = pd.DataFrame({
        "age": [25],
        "visits_per_week": [0],
        "months_active": [1],
        "monthly_fee_inr": [1200]
    })

    high_probability = test_model.predict_proba(
        high_risk
    )[0][1]

    print(f"High Risk Probability: {high_probability:.2%}")

    assert high_probability > 0.60, "High Risk Test Failed"

    print("Test 1 Passed")

    low_risk = pd.DataFrame({
        "age": [25],
        "visits_per_week": [6],
        "months_active": [24],
        "monthly_fee_inr": [1200]
    })

    low_probability = test_model.predict_proba(
        low_risk
    )[0][1]

    print(f"Low Risk Probability: {low_probability:.2%}")

    assert low_probability < 0.20, "Low Risk Test Failed"

    print("Test 2 Passed")

    print("\nAll Tests Passed Successfully")

    return True


run_tests()