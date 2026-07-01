# app.py - Bengaluru House Price Prediction App

import os
import joblib
import pandas as pd
import streamlit as st

# ==========================
# Page Configuration
# ==========================
st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Bengaluru House Price Prediction")
st.markdown("""
Predict the estimated price of a house in Bengaluru based on its features.
""")

# ==========================
# Load Models
# ==========================
@st.cache_resource
def load_models():
    """
    Loads all required model files.
    Supports both:
    models/
    models/all_models/
    """

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    possible_dirs = [
        os.path.join(BASE_DIR, "models"),
        os.path.join(BASE_DIR, "models", "all_models")
    ]

    model_dir = None

    for directory in possible_dirs:
        if os.path.exists(directory):
            model_dir = directory
            break

    if model_dir is None:
        st.error("❌ Model folder not found.")
        st.stop()

    try:
        model = joblib.load(os.path.join(model_dir, "house_price_model.pkl"))
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        label_encoders = joblib.load(os.path.join(model_dir, "label_encoders.pkl"))
        feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))

        return model, scaler, label_encoders, feature_names

    except Exception as e:
        st.error(f"❌ Error loading model files:\n\n{e}")
        st.stop()


model, scaler, label_encoders, feature_names = load_models()

# ==========================
# User Inputs
# ==========================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Property Details")

    area_type = st.selectbox(
        "Area Type",
        list(label_encoders["area_type"].classes_)
    )

    location = st.selectbox(
        "Location",
        list(label_encoders["location"].classes_)
    )

    bhk = st.number_input(
        "BHK",
        min_value=1,
        max_value=15,
        value=2
    )

    total_sqft = st.number_input(
        "Total Sqft",
        min_value=300,
        max_value=50000,
        value=1200
    )

with col2:

    st.subheader("Additional Details")

    bath = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=15,
        value=2
    )

    balcony = st.number_input(
        "Balconies",
        min_value=0,
        max_value=5,
        value=1
    )

    availability = st.selectbox(
        "Availability",
        ["Ready To Move", "Not Ready"]
    )

    society = st.text_input(
        "Society (Optional)",
        ""
    )

# ==========================
# Prediction
# ==========================

if st.button("🏠 Predict Price", use_container_width=True):

    try:

        is_ready_to_move = 1 if availability == "Ready To Move" else 0

        # Handle Society
        if society.strip() == "":
            society = "Unknown"

        if society not in label_encoders["society"].classes_:
            society = "Unknown"

        input_data = {
            "bhk": bhk,
            "total_sqft": total_sqft,
            "bath": bath,
            "balcony": balcony,
            "is_ready_to_move": is_ready_to_move,
            "area_type_encoded": label_encoders["area_type"].transform([area_type])[0],
            "location_encoded": label_encoders["location"].transform([location])[0],
            "society_encoded": label_encoders["society"].transform([society])[0],
        }

        input_df = pd.DataFrame([input_data])

        # Arrange columns exactly as during training
        input_df = input_df[feature_names]

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)[0]

        st.success("### 🎉 Prediction Completed")

        st.metric(
            "Estimated Price",
            f"₹ {prediction:.2f} Lakhs"
        )

        st.metric(
            "Equivalent Amount",
            f"₹ {prediction*100000:,.0f}"
        )

        st.divider()

        st.subheader("Input Summary")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.write(f"**Area Type:** {area_type}")
            st.write(f"**Location:** {location}")
            st.write(f"**BHK:** {bhk}")

        with c2:
            st.write(f"**Sqft:** {total_sqft}")
            st.write(f"**Bathrooms:** {bath}")
            st.write(f"**Balconies:** {balcony}")

        with c3:
            st.write(f"**Availability:** {availability}")
            st.write(f"**Society:** {society}")

    except Exception as e:
        st.error(f"Prediction Error:\n\n{e}")

# ==========================
# Sidebar
# ==========================

with st.sidebar:

    st.header("📊 About")

    st.write("""
This application predicts Bengaluru house prices using a Machine Learning model trained on the Bengaluru Housing Dataset.
""")

    st.header("Model")

    st.write("""
- Random Forest Regressor
- 8 Features
- Scaled Inputs
- Label Encoding
""")

    st.header("Features Used")

    st.write("""
- Area Type
- Location
- BHK
- Total Sqft
- Bathrooms
- Balconies
- Availability
- Society
""")

    st.header("Tips")

    st.info("""
✔ Provide accurate square footage.

✔ Choose the correct location.

✔ Ready-to-Move properties generally have higher prices.
""")

# ==========================
# Footer
# ==========================

st.divider()

st.markdown(
    "<center>Made with ❤️ using Streamlit</center>",
    unsafe_allow_html=True
)
