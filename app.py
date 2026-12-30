
from pathlib import Path
import sys

import streamlit as st
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

sys.path.append(str(BASE_DIR / "src"))

from predict import predict_price, MODEL_FILES


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Skincare Price Predictor",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM UI DESIGN
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #101116;
    color: #F3F3F3;
    font-family: 'Manrope', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #17191F;
    border-right: 1px solid #292B34;
}

[data-testid="stDeployButton"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    color: #A3A5AE;
    font-size: 15px;
    margin-bottom: 30px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #F5A45D;
    margin-top: 15px;
    margin-bottom: 15px;
}

div[data-testid="stForm"] {
    background-color: #191B22;
    border: 1px solid #30323B;
    padding: 25px;
    border-radius: 15px;
}

div[data-testid="stMetric"] {
    background-color: #1C1E26;
    border: 1px solid #343640;
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #F5A45D;
    font-family: 'DM Mono', monospace;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #F5A45D;
    color: #151515;
    border: none;
    border-radius: 9px;
    font-weight: 800;
    height: 48px;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #FFB978;
    color: #151515;
    border: none;
}

.stTextInput input,
.stNumberInput input {
    background-color: #22242D;
    color: white;
}

hr {
    border-color: #30323B;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("## ✨ SkinPredict")

st.sidebar.markdown(
    "### Product Price Intelligence"
)

st.sidebar.divider()

selected_model = st.sidebar.selectbox(
    "Select Regression Model",
    list(MODEL_FILES.keys()),
    index=0
)

st.sidebar.divider()

st.sidebar.markdown("### Available Models")

for model_name in MODEL_FILES:
    st.sidebar.write("•", model_name)

st.sidebar.divider()

st.sidebar.caption(
    "Skincare Product Price Prediction System"
)


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Skincare Price Predictor ✨</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict the estimated price of a skincare product '
    'using machine learning regression models.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# PRODUCT INPUT FORM
# --------------------------------------------------

st.markdown(
    '<div class="section-title">01 / Product Information</div>',
    unsafe_allow_html=True
)

input_data = {}

with st.form("prediction_form"):

    st.markdown("#### Product Details")

    col1, col2 = st.columns(2)

    with col1:

        input_data["brand_name"] = st.text_input(
            "Brand Name",
            placeholder="Enter brand name"
        ).strip()

        input_data["tertiary_category"] = st.text_input(
            "Tertiary Category",
            placeholder="e.g. Face Moisturizer"
        ).strip()

    with col2:

        input_data["secondary_category"] = st.text_input(
            "Secondary Category",
            placeholder="e.g. Moisturizers"
        ).strip()

        input_data["size_value"] = st.number_input(
            "Product Size",
            min_value=0.1,
            value=50.0,
            step=1.0
        )

    st.divider()

    predict_button = st.form_submit_button(
        "Predict Product Price →"
    )


# --------------------------------------------------
# DISPLAY PREDICTION
# --------------------------------------------------

if predict_button:

    # Check required text fields
    if not all([
        input_data["brand_name"],
        input_data["secondary_category"],
        input_data["tertiary_category"]
    ]):

        st.warning("Please enter all product details.")

    else:

        try:

            # Get predicted price
            predicted_price = predict_price(
                input_data,
                selected_model
            )

            st.markdown("---")

            st.markdown(
                '<div class="section-title">'
                '02 / Prediction Result'
                '</div>',
                unsafe_allow_html=True
            )

            st.success("Price prediction completed!")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Estimated Product Price",
                    f"${predicted_price:,.2f}"
                )

            with result_col2:

                st.metric(
                    "Selected Model",
                    selected_model
                )

            st.markdown("#### Product Summary")

            summary_df = pd.DataFrame(
                list(input_data.items()),
                columns=["Feature", "Input Value"]
            )

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "The predicted price is an estimate based on "
                "the selected trained regression model."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")
