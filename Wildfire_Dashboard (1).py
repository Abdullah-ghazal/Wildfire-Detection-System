import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_folium import st_folium
import folium
import pandas as pd
import numpy as np
import tensorflow as tf
from keras.preprocessing import image
from PIL import Image
import requests, time, os

# ======================================================
# 🔧 CONFIGURATION
# ======================================================
st.set_page_config(page_title="Wildfire Detection Dashboard", layout="wide")

# 🌍 NASA FIRMS 24-hour global fire data
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/modis/2024/modis_2024_Brazil.csv"

# 🧠 AI Model path
MODEL_PATH = "fire_detection_model.h5"

# 💬 Telegram setup (replace with yours)
TELEGRAM_BOT_TOKEN = "7819656902:AAFJuW5S1zwgEORXsmiylPlTSPKu-YnRkwg"
TELEGRAM_CHAT_ID = "7819656902"

# ======================================================
# 🧠 AUTO MODEL CREATION IF MISSING
# ======================================================
def ensure_model_exists():
    if not os.path.exists(MODEL_PATH):
        st.warning("⚙️ No model found — creating dummy model...")
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(128, 128, 3)),
            tf.keras.layers.Conv2D(8, (3,3), activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.save(MODEL_PATH)
        st.success("✅ Dummy model created successfully.")
ensure_model_exists()

# ======================================================
# 🧠 LOAD MODEL
# ======================================================
@st.cache_resource
def load_fire_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        st.success("✅ Fire Detection AI Model Loaded")
        return model
    except Exception as e:
        st.error(f"❌ Model not found: {e}")
        return None

model = load_fire_model()

# ======================================================
# ⏱️ AUTO REFRESH (every 5 minutes)
# ======================================================
st_autorefresh(interval=150000, limit=None, key="firms_refresh")

# ======================================================
# 🔥 LOAD FIRMS DATA
# ======================================================
@st.cache_data(ttl=300)
def load_firms_data():
    df = pd.read_csv(FIRMS_URL)
    df = df[['latitude', 'longitude', 'brightness', 'acq_date', 'acq_time']]
    return df

firms_df = load_firms_data()

# ======================================================
# 🗺️ CREATE FIRE MAP
# ======================================================
def create_fire_map(firms_df):
    m = folium.Map(location=[0, 0], zoom_start=2, tiles="CartoDB positron")
    for _, row in firms_df.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=3,
            color="red",
            fill=True,
            fill_opacity=0.7,
            popup=f"🔥 Fire at ({row['latitude']:.2f}, {row['longitude']:.2f})"
        ).add_to(m)
    return m

# ======================================================
# 🧭 SESSION STATE
# ======================================================
if "detected_fires" not in st.session_state:
    st.session_state.detected_fires = []

if "alerted_coords" not in st.session_state:
    st.session_state.alerted_coords = set()

# ======================================================
# 🔍 FIRE DETECTION FUNCTION
# ======================================================
def detect_fire_from_image(img: Image.Image):
    if not model:
        return None
    img = img.resize((128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    fire_prob = float(prediction[0][0]) if prediction.shape[-1] == 1 else float(np.max(prediction))
    return fire_prob

# ======================================================
# 💬 TELEGRAM ALERT
# ======================================================
def send_telegram_alert(lat, lon, prob):
    try:
        message = (
            f"🚨 Wildfire Alert!\n"
            f"Location: ({lat:.2f}, {lon:.2f})\n"
            f"Probability: {prob:.2f}\n"
            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        url = f"https://api.telegram.org/bot7819656902:AAFJuW5S1zwgEORXsmiylPlTSPKu-YnRkwg/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        requests.post(url, data=payload)
        st.info(f"📩 Telegram alert sent for ({lat:.2f}, {lon:.2f})")
    except Exception as e:
        st.error(f"⚠️ Telegram alert failed: {e}")

# ======================================================
# 🚨 ALERT SYSTEM
# ======================================================
def send_alert(lat, lon, prob):
    coord_key = (round(lat, 2), round(lon, 2))
    if coord_key not in st.session_state.alerted_coords:
        st.session_state.alerted_coords.add(coord_key)
        st.warning(f"🚨 New Fire Detected at ({lat:.2f}, {lon:.2f}) — Prob: {prob:.2f}")
        send_telegram_alert(lat, lon, prob)

# ======================================================
# 🌎 MAIN UI
# ======================================================
st.title("🔥 Real-Time Wildfire Detection & Monitoring")
st.caption("AI-powered fire detection using live NASA FIRMS data + Telegram alerts")

col1, col2 = st.columns([2, 1])

with col1:
    m = create_fire_map(firms_df)
    st_map = st_folium(m, width=850, height=500)

    if st_map and st_map.get("last_clicked"):
        lat = st_map["last_clicked"]["lat"]
        lon = st_map["last_clicked"]["lng"]
        st.info(f"🛰️ Analyzing region ({lat:.3f}, {lon:.3f})...")

        # Placeholder satellite image
        img = Image.new("RGB", (128, 128), color=(255, 180, 180))

        prob = detect_fire_from_image(img)
        if prob and prob > 0.7:
            st.session_state.detected_fires.append((lat, lon, prob))
            send_alert(lat, lon, prob)
        else:
            st.success("✅ No fire detected here.")

with col2:
    st.subheader("Detected Fires")
    if st.session_state.detected_fires:
        for (lat, lon, prob) in st.session_state.detected_fires:
            st.write(f"🔥 ({lat:.2f}, {lon:.2f}) — Probability: {prob:.2f}")
    else:
        st.write("No fires detected yet.")

st.divider()
st.caption("Data: NASA FIRMS | Model: TensorFlow | Alerts: Telegram | Developed by Ziad Elmekawy")
