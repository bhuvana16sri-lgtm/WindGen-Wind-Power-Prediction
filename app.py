
import os
import json
import base64
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
import numpy as np
import pandas as pd
import joblib

try:
    import tensorflow as tf
except Exception as exc:
    tf = None
    TF_IMPORT_ERROR = exc
else:
    TF_IMPORT_ERROR = None


# ==========================================================
# WINDGEN - WIND POWER PREDICTION SYSTEM
# ==========================================================

st.set_page_config(
    page_title="WindGen | Wind Power Prediction",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(BASE_DIR, "assets")
MODEL_DIR = os.path.join(BASE_DIR, "trained_models")

MODEL_FILE = os.path.join(MODEL_DIR, "lstm_model.keras")
PREPROCESS_FILE = os.path.join(MODEL_DIR, "lstm_preprocessing.pkl")
METRICS_FILE = os.path.join(MODEL_DIR, "lstm_model_results.json")

HEADER_IMAGE = os.path.join(ASSET_DIR, "wind_farm_header.png")
TURBINE_IMAGE = os.path.join(ASSET_DIR, "prediction_turbine.png")
CITY_IMAGE = os.path.join(ASSET_DIR, "green_city.png")

PLANT_CAPACITY_MW = 2.0
TIMEZONE_NAME = "Asia/Kolkata"

WEATHER_COLUMNS = [
    "temperature_2m",
    "relativehumidity_2m",
    "dewpoint_2m",
    "windspeed_10m",
    "windspeed_100m",
    "winddirection_10m",
    "winddirection_100m",
    "windgusts_10m"
]

API_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "wind_direction_100m",
    "wind_gusts_10m"
]

API_TO_MODEL = dict(zip(API_VARIABLES, WEATHER_COLUMNS))

LABELS = {
    "temperature_2m": ("Temperature", "°C"),
    "relativehumidity_2m": ("Humidity", "%"),
    "dewpoint_2m": ("Dew point", "°C"),
    "windspeed_10m": ("Wind speed at 10 m", "m/s"),
    "windspeed_100m": ("Wind speed at 100 m", "m/s"),
    "winddirection_10m": ("Wind direction at 10 m", "°"),
    "winddirection_100m": ("Wind direction at 100 m", "°"),
    "windgusts_10m": ("Wind gust", "m/s")
}


# ==========================================================
# IMAGE LOADING
# ==========================================================

def image_base64(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


header_b64 = image_base64(HEADER_IMAGE)
turbine_b64 = image_base64(TURBINE_IMAGE)
city_b64 = image_base64(CITY_IMAGE)

header_background = (
    f"url('data:image/png;base64,{header_b64}')"
    if header_b64 else "none"
)

turbine_background = (
    f"url('data:image/png;base64,{turbine_b64}')"
    if turbine_b64 else "none"
)

city_background = (
    f"url('data:image/png;base64,{city_b64}')"
    if city_b64 else "none"
)


# ==========================================================
# DASHBOARD DESIGN
# ==========================================================

st.markdown(f"""
<style>

:root {{
    --forest: #102D28;
    --dark-teal: #173F38;
    --teal: #1D6659;
    --mint: #27C6AD;
    --light-bg: #F1F6F3;
}}

.stApp {{
    background: var(--light-bg);
    color: #173A34;
}}

[data-testid="stSidebar"] {{
    background: var(--forest);
}}

[data-testid="stSidebar"] * {{
    color: #F4FFFC !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    padding: 10px;
    border-radius: 9px;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: var(--dark-teal);
}}

.block-container {{
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    max-width: 1500px;
}}

h1, h2, h3 {{
    color: #173F38;
}}

.wg-hero {{
    background:
        linear-gradient(90deg, rgba(10,37,31,.94), rgba(10,37,31,.35)),
        {header_background};
    background-size: cover;
    background-position: center;
    border-radius: 18px;
    padding: 28px 32px;
    min-height: 210px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    margin-bottom: 20px;
}}

.wg-hero h1 {{
    color: white !important;
    font-size: 2.5rem;
    margin: 8px 0;
}}

.wg-hero p {{
    color: #E0F4ED;
    font-size: 1rem;
    margin: 0;
}}

.wg-pill {{
    color: #B8F7E9;
    background: rgba(39,198,173,.15);
    border: 1px solid rgba(39,198,173,.6);
    border-radius: 30px;
    padding: 6px 12px;
    font-size: .75rem;
    width: fit-content;
}}

.wg-output {{
    background:
        linear-gradient(100deg, rgba(13,48,42,.98), rgba(20,75,65,.80)),
        {turbine_background};
    background-size: cover;
    background-position: right center;
    border-radius: 18px;
    padding: 25px;
    min-height: 185px;
    color: white;
}}

.wg-output .k {{
    color: #B9DCD3;
    font-size: .9rem;
}}

.wg-output .v {{
    color: #35D8BD;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 10px 0;
}}

.wg-output .s {{
    color: #E2F3EF;
    font-size: .82rem;
}}

.wg-card {{
    background: white;
    border: 1px solid #DFEAE5;
    border-radius: 14px;
    padding: 17px;
    min-height: 112px;
    box-shadow: 0 3px 12px rgba(16,45,40,.04);
}}

.wg-card .k {{
    color: #6A837B;
    font-size: .84rem;
    margin-bottom: 8px;
}}

.wg-card .v {{
    color: #173F38;
    font-size: 1.5rem;
    font-weight: 750;
}}

.wg-card .s {{
    color: #84968F;
    font-size: .78rem;
    margin-top: 5px;
}}

.wg-section {{
    color: #173F38;
    font-size: 1.15rem;
    font-weight: 750;
    margin: 18px 0 12px 0;
}}

.wg-city {{
    background-image: {city_background};
    background-size: contain;
    background-repeat: no-repeat;
    background-position: right center;
    min-height: 140px;
}}

.stButton > button {{
    background: #24B99F;
    color: #102D28;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}}

.stButton > button:hover {{
    background: #1D9F89;
    color: white;
}}

div[data-testid="stMetric"] {{
    background: white;
    border: 1px solid #DFEAE5;
    border-radius: 13px;
    padding: 14px;
}}

div[data-testid="stExpander"] {{
    background: white;
    border-radius: 12px;
}}

.wg-note {{
    color: #71877F;
    font-size: .8rem;
}}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL LOADING
# ==========================================================

@st.cache_resource
def load_model_and_preprocessing():
    if tf is None:
        raise RuntimeError(
            f"TensorFlow could not be imported: {TF_IMPORT_ERROR}"
        )

    model = tf.keras.models.load_model(MODEL_FILE)
    preprocessing = joblib.load(PREPROCESS_FILE)

    return model, preprocessing


def validate_preprocessing(preprocessing):
    if not isinstance(preprocessing, dict):
        raise ValueError("Invalid preprocessing file.")

    weather_scaler = preprocessing.get("weather_scaler")
    power_scaler = preprocessing.get("power_scaler")
    features = list(preprocessing.get("features", []))
    window_size = int(preprocessing.get("window_size", 0))

    if weather_scaler is None or power_scaler is None:
        raise ValueError("Weather scaler or power scaler is missing.")

    if len(features) != 8 or set(features) != set(WEATHER_COLUMNS):
        raise ValueError(f"Unexpected feature list: {features}")

    if window_size != 12:
        raise ValueError(
            f"Expected 12-hour input window, received {window_size}."
        )

    return weather_scaler, power_scaler, features, window_size


def predict_power(weather_window, model, weather_scaler,
                  power_scaler, features):

    ordered_data = weather_window[features].astype(float)

    scaled_data = weather_scaler.transform(ordered_data)

    model_input = np.asarray(
        [scaled_data],
        dtype=np.float32
    )

    scaled_prediction = float(
        model.predict(model_input, verbose=0).reshape(-1)[0]
    )

    prediction_pu = float(
        power_scaler.inverse_transform(
            np.array([[scaled_prediction]])
        )[0, 0]
    )

    return prediction_pu


# ==========================================================
# LIVE WEATHER API
# ==========================================================

@st.cache_data(ttl=900)
def geocode_location(location_text):

    query = urllib.parse.urlencode({
        "name": location_text,
        "count": 1,
        "language": "en",
        "format": "json"
    })

    url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + query
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WindGen-Student-Prototype/1.0"}
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))

    results = data.get("results") or []

    if not results:
        raise ValueError("City not found. Enter another city name.")

    item = results[0]

    location_label = ", ".join(
        x for x in [
            item.get("name"),
            item.get("admin1"),
            item.get("country")
        ] if x
    )

    return (
        float(item["latitude"]),
        float(item["longitude"]),
        location_label
    )


@st.cache_data(ttl=900)
def fetch_weather(latitude, longitude):

    parameters = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(API_VARIABLES),
        "past_days": 2,
        "forecast_days": 1,
        "wind_speed_unit": "ms",
        "timezone": TIMEZONE_NAME
    }

    url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(parameters)
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WindGen-Student-Prototype/1.0"}
    )

    with urllib.request.urlopen(request, timeout=25) as response:
        payload = json.loads(response.read().decode("utf-8"))

    hourly = payload.get("hourly", {})

    if not hourly.get("time"):
        raise ValueError("No hourly weather data received.")

    data = pd.DataFrame({
        "time": pd.to_datetime(hourly["time"])
    })

    for api_column, model_column in API_TO_MODEL.items():

        if api_column not in hourly:
            raise ValueError(
                f"Weather response is missing {api_column}."
            )

        data[model_column] = hourly[api_column]

    data = data.dropna(
        subset=WEATHER_COLUMNS
    ).sort_values("time").drop_duplicates("time")

    return data.reset_index(drop=True)


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.markdown(
    "<div style='font-size:1.8rem;font-weight:850;'>🌬️ WINDGEN</div>",
    unsafe_allow_html=True
)

st.sidebar.caption("WIND POWER PREDICTION SYSTEM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Prediction",
        "Energy Management",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**REFERENCE PLANT**")
st.sidebar.markdown(
    f"""
    <div style='font-size:1.7rem;font-weight:800;color:#35D8BD !important'>
        {PLANT_CAPACITY_MW:.1f} MW
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.caption("Installed capacity assumption")
st.sidebar.caption("LSTM-based wind power prediction")


# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="wg-hero">
    <div class="wg-pill">WIND POWER PREDICTION &amp; ENERGY MANAGEMENT</div>
    <h1>WindGen</h1>
    <p>Weather-based wind power prediction and energy management</p>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# CHECK REQUIRED FILES AND LOAD MODEL
# ==========================================================

required_files = [
    MODEL_FILE,
    PREPROCESS_FILE
]

missing_files = [
    os.path.basename(path)
    for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error(
        "Required model files are missing: "
        + ", ".join(missing_files)
    )
    st.stop()

try:
    model, preprocessing = load_model_and_preprocessing()

    weather_scaler, power_scaler, features, window_size = (
        validate_preprocessing(preprocessing)
    )

except Exception as exc:
    st.error("Could not load the LSTM model or preprocessing files.")
    st.exception(exc)
    st.stop()


# ==========================================================
# LOAD MODEL METRICS
# ==========================================================

metrics = {}

if os.path.exists(METRICS_FILE):
    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as file:
            metrics_json = json.load(file)

        metrics = metrics_json.get("LSTM", metrics_json)

    except Exception:
        metrics = {}


# ==========================================================
# WEATHER INPUT
# ==========================================================

st.markdown(
    '<div class="wg-section">Weather input source</div>',
    unsafe_allow_html=True
)

mode = st.radio(
    "Select input mode",
    ["Live Weather", "Manual Input"],
    horizontal=True
)

weather_window = None
latest_weather = None
prediction_pu = None
location_label = "Manual input"
forecast_time = None


# ---------------- LIVE WEATHER ----------------

if mode == "Live Weather":

    location_text = st.text_input(
        "Enter city name",
        placeholder="Example: Visakhapatnam"
    )

    refresh = st.button("Fetch Live Weather", type="primary")

    if refresh:

        if not location_text.strip():
            st.warning("Please enter a city name.")

        else:
            try:
                with st.spinner("Fetching weather data..."):

                    geocode_location.clear()
                    fetch_weather.clear()

                    latitude, longitude, location_label = (
                        geocode_location(location_text.strip())
                    )

                    all_weather = fetch_weather(
                        latitude,
                        longitude
                    )

                    now_local = datetime.now(
                        ZoneInfo(TIMEZONE_NAME)
                    ).replace(
                        tzinfo=None,
                        minute=0,
                        second=0,
                        microsecond=0
                    )

                    eligible = all_weather[
                        all_weather["time"] <= pd.Timestamp(now_local)
                    ]

                    if len(eligible) < window_size:
                        raise ValueError(
                            "Not enough complete hourly weather records."
                        )

                    weather_window = eligible.tail(window_size).copy()

                    latest_time = weather_window["time"].iloc[-1]

                    forecast_time = (
                        latest_time + pd.Timedelta(hours=1)
                    )

                    prediction_pu = predict_power(
                        weather_window,
                        model,
                        weather_scaler,
                        power_scaler,
                        features
                    )

                    latest_weather = weather_window.iloc[-1]

                    st.session_state["prediction_pu"] = prediction_pu
                    st.session_state["weather_window"] = weather_window
                    st.session_state["latest_weather"] = latest_weather
                    st.session_state["location_label"] = location_label
                    st.session_state["forecast_time"] = forecast_time
                    st.session_state["input_mode"] = mode

                    st.success(
                        f"Weather data fetched successfully for {location_label}."
                    )

            except Exception as exc:
                st.error(f"Unable to fetch weather data: {exc}")

    if (
        "prediction_pu" in st.session_state
        and st.session_state.get("input_mode") == mode
    ):
        prediction_pu = st.session_state["prediction_pu"]
        weather_window = st.session_state["weather_window"]
        latest_weather = st.session_state["latest_weather"]
        location_label = st.session_state["location_label"]
        forecast_time = st.session_state["forecast_time"]


# ---------------- MANUAL INPUT ----------------

else:

    st.info(
        "Enter one set of weather conditions. "
        "The application repeats these values to form a simulated "
        "12-hour input window. This is not measured historical data."
    )

    with st.form("manual_weather_form"):

        col1, col2 = st.columns(2)

        with col1:
            temperature = st.number_input(
                "Temperature (°C)", value=25.0
            )

            humidity = st.number_input(
                "Relative humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=60.0
            )

            dewpoint = st.number_input(
                "Dew point (°C)", value=16.0
            )

            wind10 = st.number_input(
                "Wind speed at 10 m (m/s)", value=5.0
            )

        with col2:
            wind100 = st.number_input(
                "Wind speed at 100 m (m/s)", value=7.0
            )

            direction10 = st.number_input(
                "Wind direction at 10 m (°)",
                min_value=0.0,
                max_value=360.0,
                value=180.0
            )

            direction100 = st.number_input(
                "Wind direction at 100 m (°)",
                min_value=0.0,
                max_value=360.0,
                value=180.0
            )

            gust = st.number_input(
                "Wind gust at 10 m (m/s)", value=8.0
            )

        submit_manual = st.form_submit_button(
            "Run LSTM Prediction"
        )

    if submit_manual:

        manual_values = {
            "temperature_2m": temperature,
            "relativehumidity_2m": humidity,
            "dewpoint_2m": dewpoint,
            "windspeed_10m": wind10,
            "windspeed_100m": wind100,
            "winddirection_10m": direction10,
            "winddirection_100m": direction100,
            "windgusts_10m": gust
        }

        try:
            one_record = pd.DataFrame([manual_values])

            weather_window = pd.concat(
                [one_record] * window_size,
                ignore_index=True
            )

            prediction_pu = predict_power(
                weather_window,
                model,
                weather_scaler,
                power_scaler,
                features
            )

            latest_weather = weather_window.iloc[-1]

            st.session_state["prediction_pu"] = prediction_pu
            st.session_state["weather_window"] = weather_window
            st.session_state["latest_weather"] = latest_weather
            st.session_state["location_label"] = "Manual weather input"
            st.session_state["forecast_time"] = None
            st.session_state["input_mode"] = mode

            st.success("Prediction completed successfully.")

        except Exception as exc:
            st.error(f"Manual prediction failed: {exc}")

    if (
        "prediction_pu" in st.session_state
        and st.session_state.get("input_mode") == mode
    ):
        prediction_pu = st.session_state["prediction_pu"]
        weather_window = st.session_state["weather_window"]
        latest_weather = st.session_state["latest_weather"]
        location_label = "Manual weather input"
        forecast_time = None


# ==========================================================
# DISPLAY RESULTS
# ==========================================================

if prediction_pu is None:

    st.info(
        "Fetch live weather or enter manual weather values "
        "to generate a wind power prediction."
    )

    st.stop()


# Convert per-unit output into MW only when within valid range.

prediction_valid = 0.0 <= prediction_pu <= 1.0

if prediction_valid:
    predicted_power_mw = prediction_pu * PLANT_CAPACITY_MW
    predicted_power_kw = predicted_power_mw * 1000
else:
    predicted_power_mw = None
    predicted_power_kw = None


if forecast_time is not None:
    forecast_label = forecast_time.strftime(
        "%d %b %Y, %H:%M IST"
    )
else:
    forecast_label = "Simulated next hourly step"


# ==========================================================
# PREDICTION PANEL
# ==========================================================

st.markdown(
    '<div class="wg-section">Wind power prediction</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.5, 1])

with left:

    if prediction_valid:

        st.markdown(f"""
        <div class="wg-output">
            <div class="k">PREDICTED POWER GENERATION</div>
            <div class="v">{predicted_power_mw:.3f} MW</div>
            <div class="s">{predicted_power_kw:,.1f} kW</div>
            <div class="s">Forecast: {forecast_label}</div>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.error(
            f"The model predicted {prediction_pu:.4f} p.u., "
            "which is outside the expected 0–1 range. "
            "MW conversion is not displayed."
        )


with right:

    st.markdown(f"""
    <div class="wg-card">
        <div class="k">Installed capacity</div>
        <div class="v">{PLANT_CAPACITY_MW:.2f} MW</div>
        <div class="s">Reference plant capacity</div>
    </div>
    <br>
    <div class="wg-card">
        <div class="k">Model input window</div>
        <div class="v">12 hours</div>
        <div class="s">8 weather parameters per hour</div>
    </div>
    """, unsafe_allow_html=True)


st.caption(
    f"Model output: {prediction_pu:.4f} p.u. "
    "MW conversion uses the assumed 2 MW reference capacity."
)


# ==========================================================
# DASHBOARD PAGE
# ==========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="wg-section">Current weather conditions</div>',
        unsafe_allow_html=True
    )

    weather_cards = [
        ("windspeed_100m", "Wind speed at 100 m"),
        ("temperature_2m", "Temperature"),
        ("relativehumidity_2m", "Humidity"),
        ("winddirection_100m", "Wind direction")
    ]

    columns = st.columns(4)

    for column, (key, label) in zip(columns, weather_cards):

        value = float(latest_weather[key])
        unit = LABELS[key][1]

        if unit in ["°C", "%"]:
            formatted = f"{value:.1f} {unit}"
        else:
            formatted = f"{value:.1f} {unit}"

        column.markdown(f"""
        <div class="wg-card">
            <div class="k">{label}</div>
            <div class="v">{formatted}</div>
            <div class="s">Latest weather input</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="wg-section">Energy management overview</div>',
        unsafe_allow_html=True
    )

    if prediction_valid:

        demand_mw = st.number_input(
            "Estimated demand (MW)",
            min_value=0.0,
            max_value=PLANT_CAPACITY_MW,
            value=1.0,
            step=0.1,
            key="dashboard_demand"
        )

        balance = predicted_power_mw - demand_mw

        e1, e2, e3 = st.columns(3)

        e1.metric(
            "Generation",
            f"{predicted_power_mw:.3f} MW"
        )

        e2.metric(
            "Demand",
            f"{demand_mw:.3f} MW"
        )

        e3.metric(
            "Power balance",
            f"{abs(balance):.3f} MW",
            "Surplus" if balance > 0.001
            else "Deficit" if balance < -0.001
            else "Balanced"
        )

        if balance > 0.001:
            st.success(
                f"Surplus generation available: {balance:.3f} MW."
            )
        elif balance < -0.001:
            st.warning(
                f"Generation deficit: {abs(balance):.3f} MW."
            )
        else:
            st.info("Generation and demand are balanced.")

    else:
        st.warning(
            "Energy management calculation is unavailable because "
            "the predicted output is outside the expected range."
        )

    st.markdown('<div class="wg-city"></div>', unsafe_allow_html=True)


# ==========================================================
# PREDICTION DETAILS PAGE
# ==========================================================

elif page == "Prediction":

    st.markdown(
        '<div class="wg-section">Prediction details</div>',
        unsafe_allow_html=True
    )

    st.metric(
        "Predicted output (per-unit)",
        f"{prediction_pu:.5f}"
    )

    if prediction_valid:
        st.metric(
            "Predicted output (MW)",
            f"{predicted_power_mw:.4f} MW"
        )

    st.write(
        "The LSTM model uses 12 hourly records containing "
        "eight weather parameters."
    )

    weather_table = pd.DataFrame([
        {
            "Weather parameter": LABELS[key][0],
            "Latest value": float(latest_weather[key]),
            "Unit": LABELS[key][1]
        }
        for key in WEATHER_COLUMNS
    ])

    st.dataframe(
        weather_table,
        use_container_width=True,
        hide_index=True
    )

    with st.expander("View model input records"):

        display_data = weather_window.copy()

        if "time" in display_data.columns:
            display_data = display_data.rename(
                columns={"time": "Timestamp"}
            )
        else:
            display_data.insert(
                0,
                "Hour",
                range(1, len(display_data) + 1)
            )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )


# ==========================================================
# ENERGY MANAGEMENT PAGE
# ==========================================================

elif page == "Energy Management":

    st.markdown(
        '<div class="wg-section">Energy management</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "The following is an illustrative energy-management "
        "simulation based on predicted generation and entered demand."
    )

    if prediction_valid:

        demand = st.number_input(
            "Enter estimated demand (MW)",
            min_value=0.0,
            max_value=PLANT_CAPACITY_MW,
            value=1.0,
            step=0.1,
            key="energy_demand"
        )

        battery_capacity = st.number_input(
            "Battery capacity (MWh)",
            min_value=0.0,
            value=1.0,
            step=0.1
        )

        soc = st.slider(
            "Battery state of charge (%)",
            min_value=0,
            max_value=100,
            value=40
        )

        max_charge = st.number_input(
            "Maximum charging power (MW)",
            min_value=0.0,
            max_value=PLANT_CAPACITY_MW,
            value=0.5,
            step=0.1
        )

        generation = predicted_power_mw
        balance = generation - demand

        a, b, c = st.columns(3)

        a.metric("Generation", f"{generation:.3f} MW")
        b.metric("Demand", f"{demand:.3f} MW")

        c.metric(
            "Power balance",
            f"{abs(balance):.3f} MW",
            "Surplus" if balance > 0.001
            else "Deficit" if balance < -0.001
            else "Balanced"
        )

        if balance > 0.001:

            available_battery = (
                battery_capacity * (1 - soc / 100)
            )

            charge_power = min(
                balance,
                max_charge,
                available_battery
            )

            stored_energy = charge_power

            if battery_capacity > 0:
                projected_soc = min(
                    100.0,
                    soc + (
                        stored_energy / battery_capacity * 100
                    )
                )
            else:
                projected_soc = float(soc)

            st.success(
                f"Surplus available: {balance:.3f} MW. "
                f"Suggested action: charge the battery with "
                f"{charge_power:.3f} MW."
            )

            x, y, z = st.columns(3)

            x.metric(
                "Charging power",
                f"{charge_power:.3f} MW"
            )

            y.metric(
                "Energy stored in 1 hour",
                f"{stored_energy:.3f} MWh"
            )

            z.metric(
                "Projected battery SOC",
                f"{projected_soc:.1f}%"
            )

            remaining = balance - charge_power

            if remaining > 0.001:
                st.info(
                    f"Remaining surplus: {remaining:.3f} MW."
                )

        elif balance < -0.001:

            st.warning(
                f"Generation deficit: {abs(balance):.3f} MW. "
                "Suggested action: review demand and available "
                "reserve supply."
            )

        else:

            st.success(
                "Generation and demand are balanced."
            )

    else:

        st.warning(
            "Energy management is unavailable because the "
            "predicted power is outside the expected per-unit range."
        )

    st.caption(
        "Battery calculations are illustrative, assume a one-hour "
        "interval and idealised 100% charging efficiency. "
        "No physical battery, grid meter, SCADA or control system "
        "is connected."
    )


# ==========================================================
# MODEL INFORMATION PAGE
# ==========================================================

elif page == "Model Information":

    st.markdown(
        '<div class="wg-section">Model information</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    **Model:** Long Short-Term Memory (LSTM)

    **Input:** 12 consecutive hourly weather records

    **Features:** 8 weather parameters

    **Output:** Wind power in per-unit (p.u.)

    **Reference plant capacity:** 2 MW
    """)

    st.markdown("**Weather features used by the model**")

    for key in WEATHER_COLUMNS:
        st.write("- " + LABELS[key][0])

    st.markdown("**Model performance metrics**")

    if metrics:

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "R²",
            f"{float(metrics.get('R2', 0)):.4f}"
        )

        m2.metric(
            "MAE",
            f"{float(metrics.get('MAE', 0)):.4f}"
        )

        m3.metric(
            "RMSE",
            f"{float(metrics.get('RMSE', 0)):.4f}"
        )

        m4.metric(
            "MSE",
            f"{float(metrics.get('MSE', 0)):.4f}"
        )

        st.caption(
            "R² is a statistical evaluation metric, not an accuracy percentage."
        )

    else:
        st.info("Saved model performance metrics were not found.")


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#71877F;font-size:.8rem;">
        WINDGEN · WIND POWER PREDICTION SYSTEM<br>
        Academic prototype · Not connected to a physical wind plant
    </div>
    """,
    unsafe_allow_html=True
)
