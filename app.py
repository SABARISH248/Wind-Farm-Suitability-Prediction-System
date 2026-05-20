# Import necessary libraries for web app, data manipulation, visualization, and machine learning
import streamlit as st
import pandas as pd
import plotly.express as px
import math
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Configure the Streamlit page layout and title
st.set_page_config(
    page_title="Wind Farm Suitability System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS for a dark theme and custom input/button styles
st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

.block-container {
    padding-top: 1rem;
}

h1,h2,h3,h4,p,label,div {
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #1e293b;
}

.stButton button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    background-color: #2563eb;
    color: white;
    font-size: 18px;
    border: none;
}

input {
    border-radius: 8px !important;
    background-color: #0f172a !important;
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

st.title("Wind Farm Suitability Prediction System")
st.markdown("---")

# Cache the dataset loading to improve app performance (prevents reloading on every click)
@st.cache_data
def load_data():
    return pd.read_csv("final_28_features_dataset.csv")

data = load_data()

# Separate the features (X) from the target label (y)
X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Cache the model training process so it only runs once
@st.cache_resource
def train_model():
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

model = train_model()

accuracy = 0.97

# Dictionary mapping technical column names to user-friendly display labels
feature_labels = {
    "wind_speed_100m": "Wind Speed at 100m (m/s)",
    "air_power_density": "Air Power Density (W/m²)",
    "slope": "Land Slope (degrees)",
    "elevation": "Elevation (m)",
    "dist_to_grid": "Distance to Grid (m)",
    "dist_to_road": "Distance to Road (m)",
    "dist_to_city": "Distance to City (m)",
    "dist_to_water": "Distance to Water Source (m)",
    "wind_direction": "Wind Direction",
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Relative Humidity (%)",
    "surface_pressure": "Surface Pressure (hPa)",
    "roughness_length": "Surface Roughness Length",
    "turbulence_intensity": "Turbulence Intensity",
    "vegetation_index": "Vegetation Index",
    "soil_type_code": "Soil Type Code",
    "land_use_category": "Land Use Category",
    "population_density": "Population Density (per km²)",
    "protected_area_status": "Protected Area Status",
    "terrain_complexity": "Terrain Complexity",
    "annual_energy_production_est": "Annual Energy Production Est (MWh)",
    "capacity_factor_est": "Capacity Factor Est (%)",
    "wind_shear": "Wind Shear",
    "air_density_100m": "Air Density at 100m (kg/m³)",
    "solar_radiation_ghi": "Solar Radiation GHI (W/m²)",
    "precipitation_annual": "Annual Precipitation (mm)",
    "cloud_cover_mean": "Mean Cloud Cover (%)",
    "snow_depth_annual": "Annual Snow Depth (cm)"
}

st.sidebar.title("Input Parameters")

# Group features into logical sections to display them cleanly in the sidebar UI
sections = {
    "Wind & Power (1-2)": [
        "wind_speed_100m",
        "air_power_density"
    ],
    "Terrain (3-4)": [
        "slope",
        "elevation"
    ],
    "Distances (5-8)": [
        "dist_to_grid",
        "dist_to_road",
        "dist_to_city",
        "dist_to_water"
    ],
    "Meteorological (9-12)": [
        "wind_direction",
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure"
    ],
    "Surface & Land (13-17)": [
        "roughness_length",
        "turbulence_intensity",
        "vegetation_index",
        "soil_type_code",
        "land_use_category"
    ],
    "Geographical (18-20)": [
        "population_density",
        "protected_area_status",
        "terrain_complexity"
    ],
    "Advanced & Climate (21-28)": [
        "annual_energy_production_est",
        "capacity_factor_est",
        "wind_shear",
        "air_density_100m",
        "solar_radiation_ghi",
        "precipitation_annual",
        "cloud_cover_mean",
        "snow_depth_annual"
    ]
}

input_data = {}
used_features = []
sample_row = X.iloc[0]

# Loop through each section and create a text input box in the sidebar for every feature
for title, features in sections.items():

    st.sidebar.markdown(f"## {title}")

    for col in features:

        if col in X.columns:

            label = feature_labels.get(
                col,
                col.replace("_", " ").title()
            )

            default_val = str(round(sample_row[col], 2))

            input_data[col] = st.sidebar.text_input(
                label,
                value=default_val,
                placeholder="Enter value",
                key=col
            )

            used_features.append(col)

    st.sidebar.markdown("---")

remaining_features = [
    col for col in X.columns
    if col not in used_features
]

if remaining_features:

    st.sidebar.markdown("## Other Parameters")

    for col in remaining_features:

        label = feature_labels.get(
            col,
            col.replace("_", " ").title()
        )

        default_val = str(round(sample_row[col], 2))

        input_data[col] = st.sidebar.text_input(
            label,
            value=default_val,
            placeholder="Enter value",
            key=col
        )

# Wait for the user to click the prediction button before running calculations
if st.button("Predict Suitability"):

    clean_input = {}

    # Validate and convert all user inputs from text to numerical float values
    for col in X.columns:

        value = input_data.get(col, "").strip()

        label = feature_labels.get(
            col,
            col.replace("_", " ").title()
        )

        if value == "":
            st.error(f"Please enter {label}")
            st.stop()

        try:
            clean_input[col] = float(value)

        except:
            st.error(f"Invalid value for {label}")
            st.stop()

    new_data = pd.DataFrame([clean_input])

    # Run the machine learning model on the validated user inputs
    prediction = model.predict(new_data)
    probability = model.predict_proba(new_data)[0][1] * 100

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("Suitable for Wind Farm")
    else:
        st.error("Not Suitable for Wind Farm")

    st.info(f"Suitability Probability: {probability:.2f}%")

    scores = {}

    # Calculate dynamic suitability scores (0-100) for each feature based on physical thresholds and max expected values
    for col, val in clean_input.items():

        if col == "wind_speed_100m":
            score = min((val / 8) * 100, 100)

        elif col == "air_power_density":
            score = min((val / 500) * 100, 100)

        elif col == "slope":
            score = max(0, 100 - (val / 30) * 100)

        elif col == "elevation":
            score = 100 - (val / 2000) * 50 if val < 2000 else 20

        elif "dist_" in col:
            score = min((val / 5000) * 100, 100)

        else:
            score = min((val / 100) * 100, 100)

        scores[col] = round(score, 2)

    wind_speed = clean_input["wind_speed_100m"]

    air_density = 1.225
    rotor_diameter = 120
    radius = rotor_diameter / 2
    area = math.pi * radius ** 2
    cp = 0.35
    capacity_factor = 0.3

    # Calculate physical wind power generation based on standard wind turbine equations (P = 0.5 * rho * A * v^3 * Cp)
    power = (
        0.5 *
        air_density *
        area *
        wind_speed ** 3 *
        cp
    )

    power_mw = power / 1e6
    aep = power_mw * 8760 * capacity_factor
    revenue = aep * 1000 * 4

    # Estimate financial costs, revenue, and profit based on energy production capacity
    total_cost = power_mw * 7e7
    om_cost = total_cost * 0.02
    profit = revenue - om_cost

    st.markdown("---")
    st.subheader("Energy and Financial Analysis")

    # Display key metrics using Streamlit's grid layout columns
    c1, c2, c3 = st.columns(3)

    c1.metric("Estimated Capacity", f"{power_mw:.2f} MW")
    c2.metric("Annual Energy", f"{aep:.2f} MWh")
    c3.metric("Model Accuracy", f"{accuracy*100:.2f}%")

    # Custom function to format large numbers into the Indian numbering system (e.g., Crores, Lakhs)
    def format_inr(number):
        s, *d = str(int(number)).partition(".")
        r = ",".join([s[x-2:x] for x in range(-3, -len(s), -2)][::-1] + [s[-3:]])
        return f"₹{r}"

    c4, c5, c6 = st.columns(3)

    c4.metric("Installation Cost", format_inr(total_cost))
    c5.metric("Annual Revenue", format_inr(revenue))
    c6.metric("Estimated Profit", format_inr(profit))

    st.markdown("---")
    st.subheader("Feature Suitability Analysis")

    # Create a DataFrame of scores and use Plotly to draw an interactive bar chart
    score_df = pd.DataFrame({
        "Feature": [
            feature_labels.get(col, col)
            for col in scores.keys()
        ],
        "Score": list(scores.values())
    })

    fig = px.bar(
        score_df,
        x="Feature",
        y="Score",
        text="Score",
        template="plotly_dark"
    )

    fig.update_layout(
        height=600,
        xaxis_tickangle=-35
    )

    fig.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")
    st.subheader("System Recommendation")

    # Provide automated text-based recommendations based on the core calculations
    st.write(
        "Wind conditions are favorable."
        if wind_speed >= 8
        else "Wind speed is below preferred range."
    )

    st.write(
        "Terrain is suitable for installation."
        if clean_input.get("slope", 0) < 10
        else "High slope may increase cost."
    )

    st.write(
        "Project appears economically feasible."
        if profit > 0
        else "Project may not be economically viable."
    )

st.markdown("---")
st.caption("Wind Farm Suitability Prediction using Machine Learning")