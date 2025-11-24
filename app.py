import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go


df = pd.read_csv("smart_home_energy_consumption_large.csv")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.image("smarthome.png", width=200)

st.title("🏠Smart Home Energy Consumption Dashboard🔋⚡")
st.markdown("## 💡 Overview")
st.markdown(
    "##### The dashboard allows you to analyse and predict the energy consumption based on data collected in 2023\n\n"
)

df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])
df.drop(columns=["Time", "Date"], inplace=True)
df["datetime"] = pd.to_datetime(df["datetime"])  # replace 'Datetime' with your column name
df["Month"] = df["datetime"].dt.month

tab1, tab2 = st.tabs(["Energy Analysis", "Prediction"])

with tab1:
    st.markdown(
        "The size of a household can greatly influence its energy consumption 🔋. Different households tend to use certain appliances 🔌 more frequently than others, and this is reflected in the total energy usage recorded for each appliance in each household."
    )

    household_size = st.number_input("Select a household size", min_value=1, max_value=5, value=1)
    df1 = df[df["Household Size"] == household_size]

    monthly_df = df1.groupby("Month")[["Outdoor Temperature (°C)", "Energy Consumption (kWh)"]].mean().reset_index()
    monthly_df["MonthName"] = monthly_df["Month"].map(
        {
            1: "Jan",
            2: "Feb",
            3: "Mar",
            4: "Apr",
            5: "May",
            6: "Jun",
            7: "Jul",
            8: "Aug",
            9: "Sep",
            10: "Oct",
            11: "Nov",
            12: "Dec",
        }
    )
    fig_line = px.line(
        monthly_df,
        x="MonthName",
        y=["Outdoor Temperature (°C)", "Energy Consumption (kWh)"],
        markers=True,
        title=f"Average Monthly Temperature vs Energy Consumption for a {household_size} Person(s) Household in 2023",
        labels={"value": "Energy Consumption (kWh)", "MonthName": "Month", "variable": "Metric"},
    )
    st.plotly_chart(fig_line, use_container_width=True)

    app_total = df1.groupby("Appliance Type")["Energy Consumption (kWh)"].sum().reset_index()

    app_pie = px.pie(
        app_total,
        names="Appliance Type",
        values="Energy Consumption (kWh)",
        title=f"Total Energy Consumption for Each Appliance in {household_size} Person(s) Household in 2023",
        hole=0.3,
    )
    st.plotly_chart(app_pie, use_container_width=True)

with tab2:
    st.markdown(
        "The sidebar on the left 👈 is used to predict energy consumption by inputting the specified features. Features such as household size and outdoor temperature play a significant role in determining the energy consumption of each appliance."
    )

    le_season = LabelEncoder()
    le_appliance = LabelEncoder()
    df["Season"] = le_season.fit_transform(df["Season"])
    df["Appliance Type"] = le_appliance.fit_transform(df["Appliance Type"])

    X = df[["Appliance Type", "Outdoor Temperature (°C)", "Season", "Household Size"]]
    y = df["Energy Consumption (kWh)"]

    @st.cache_resource
    def train_model():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=45)
        cat_model = CatBoostRegressor(
            iterations=500,
            learning_rate=0.3,
            depth=6,
            eval_metric="R2",
            random_seed=42,
            verbose=0,
        )
        cat_model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=200)
        return cat_model

    cat_model = train_model()

    st.sidebar.header("Input Features for Predicted Energy Consumption")
    st.sidebar.info('Find predictions on the "Prediction"  tab')
    appliances = st.sidebar.multiselect("Appliance Type (select one or more)", le_appliance.classes_)
    season = st.sidebar.selectbox("Season", le_season.classes_)
    temp = st.sidebar.slider("Outdoor Temperature (°C)", min_value=-20, max_value=50, value=0)
    household = st.sidebar.number_input("Household Size", min_value=1, max_value=10, value=1)

    if st.sidebar.button("Predict Energy Consumption"):
        if len(appliances) == 0:
            st.warning("Please select at least one appliance.")
        else:
            predictions = {}
            # Encode season once
            season_encoded = le_season.transform([season])[0]

            # Loop through each selected appliance
            for app in appliances:
                # Encode appliance
                app_encoded = le_appliance.transform([app])[0]
                # Prepare input for model
                input_features = np.array([[app_encoded, temp, season_encoded, household]])
                # Predict
                pred = cat_model.predict(input_features)[0]
                predictions[app] = pred

            # Display predictions
            st.markdown("### 🔌 Predicted Energy Consumption")
            for app_name, pred_value in predictions.items():
                st.markdown(f"**{app_name}: {pred_value:.2f} kWh**")

            pred_df = pd.DataFrame(
                {"Appliance": list(predictions.keys()), "Energy Consumption (kWh)": list(predictions.values())}
            )

            fig = px.bar(
                pred_df,
                x="Appliance",
                y="Energy Consumption (kWh)",
                color="Energy Consumption (kWh)",
                color_continuous_scale="Viridis",
                title="Predicted Energy Consumption per Appliance",
            )

            st.plotly_chart(fig, use_container_width=True)
            st.balloons()
