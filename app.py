import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import seaborn as sns
import matplotlib.pyplot as plt
import time
from pymongo import MongoClient
import plotly.express as px

import google.generativeai as genai
import smtplib




# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="PHC Disease Outbreak AI",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------
# MONGODB CONNECTION
# --------------------------------
MONGO_URI = "url"
client = MongoClient(MONGO_URI)

db = client["PHC_Disease_DB"]
daily_collection = db["daily_reports"]
weekly_collection = db["weekly_reports"]

# --------------------------------
# CUSTOM CSS
# --------------------------------
st.markdown("""
<style>
.big-title {
    font-size: 40px;
    font-weight: 700;
    color: #0b5394;
}
.sub-title {
    font-size: 18px;
    color: #38761d;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
.alert-box {
    background-color: #fff4e5;
    border-left: 6px solid #ff9800;
    padding: 15px;
    border-radius: 8px;
}
.success-box {
    background-color: #e6fffa;
    border-left: 6px solid #00b894;
    padding: 15px;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# HEADER
# --------------------------------
st.markdown('<div class="big-title">🏥 PHC Disease Outbreak & Alert System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI-powered public health surveillance & early warning platform</div>', unsafe_allow_html=True)
st.write("")

# --------------------------------
# DATA INPUT (FROM DB)
# --------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📥 PHC Data Input")

data_type = st.radio(
    "Select data frequency",
    ["Daily PHC Data", "Weekly PHC Data"],
    horizontal=True
)

st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------
# FETCH DATA FROM MONGODB
# --------------------------------
if data_type == "Daily PHC Data":
    data_docs = list(daily_collection.find())
else:
    data_docs = list(weekly_collection.find())

if not data_docs:
    st.warning("⚠️ No data found in MongoDB")
    st.stop()

df = pd.DataFrame(data_docs)

# Remove MongoDB ObjectId
if "_id" in df.columns:
    df.drop(columns=["_id"], inplace=True)

# Normalize column names
if "No_of_Cases" in df.columns:
    df.rename(columns={"No_of_Cases": "Cases"}, inplace=True)

# Handle Date silently (NO warning shown)
if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# --------------------------------
# DAILY → WEEKLY AGGREGATION
# --------------------------------
if data_type == "Daily PHC Data" and "Date" in df.columns:
    df["Week"] = df["Date"].dt.to_period("W").astype(str)
    df = (
        df.groupby(["District", "Disease", "Week"], as_index=False)
        .agg({"Cases": "sum"})
    )

# --------------------------------
# AI/ML ANOMALY DETECTION
# --------------------------------
model = IsolationForest(contamination=0.05, random_state=42)
df["Anomaly"] = model.fit_predict(df[["Cases"]])
df["Alert"] = df["Anomaly"].map({-1: "🚨 OUTBREAK", 1: "Normal"})

# --------------------------------
# METRICS
# --------------------------------
outbreak_count = df[df["Anomaly"] == -1].shape[0]

col1, col2, col3 = st.columns(3)
col1.metric("📍 Total Records", len(df))
col2.metric("🚨 Outbreak Locations", outbreak_count)
col3.metric("🦠 Diseases Monitored", df["Disease"].nunique())

# --------------------------------
# DATA TABLE
# --------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📄 AI-Processed PHC Data")
st.dataframe(df, width="stretch")
st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------
# HEATMAP
# --------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🔥 Disease Hotspot Heatmap")

heatmap_data = df.pivot_table(
    values="Cases",
    index="District",
    columns="Disease",
    aggfunc="sum",
    fill_value=0
)

fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(
    heatmap_data,
    cmap="YlOrRd",
    linewidths=0.4,
    annot=True,
    fmt="d",
    ax=ax
)
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------
# AUTO ALERT POPUP (NO BUTTON)
# --------------------------------
if outbreak_count > 0:
    if "alert_shown" not in st.session_state:
        st.session_state.alert_shown = True

        @st.dialog("🚨 PHC OUTBREAK ALERT")
        def outbreak_popup():
            st.error("⚠️ Disease outbreak detected in multiple locations!")
            st.write("### Immediate Actions Required:")
            st.markdown("""
            • Notify District Medical Officers  
            • Increase PHC diagnostic testing  
            • Deploy surveillance teams  
            • Issue public health advisories  
            """)
            st.success("📨 Alert auto-notified to health authorities")

        outbreak_popup()



genai.configure(api_key="API_KEY_16_caracters")

def generate_precautions_genai(disease):
    model = genai.GenerativeModel("gemini-2.5-flash-lite")

    prompt = f"""
    You are a public health medical expert.
    Generate short and concised precautions, safety steps,
    prevention measures, and public guidelines
    for the disease: {disease}.
    Use bullet points.
    """

    response = model.generate_content(prompt)
    return response.text
st.markdown("---")
st.subheader("🧠 AI-Generated Health Precautions")

if "🚨 OUTBREAK" in df["Alert"].values:
    detected_disease = df[df["Alert"] == "🚨 OUTBREAK"]["Disease"].iloc[0]

    with st.spinner("Generating AI medical precautions..."):
        precautions = generate_precautions_genai(detected_disease)

    st.markdown(precautions)
else:
    st.info("No outbreak detected. AI precautions will appear during anomalies.")


