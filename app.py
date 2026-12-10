import pickle
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stMetric {
        background-color: #161b22;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #066f24;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

# Define appropriate Streamlit components and valid categories based on Telco Churn schema
FEATURE_CONFIG = {
    "gender": {"type": "select", "options": ["Male", "Female"], "default": "Female"},
    "SeniorCitizen": {"type": "select", "options": [0, 1], "default": 0},
    "Partner": {"type": "select", "options": ["Yes", "No"], "default": "No"},
    "Dependents": {"type": "select", "options": ["Yes", "No"], "default": "No"},
    "tenure": {"type": "slider", "min": 0, "max": 72, "default": 29, "step": 1},
    "PhoneService": {"type": "select", "options": ["Yes", "No"], "default": "Yes"},
    "MultipleLines": {
        "type": "select",
        "options": ["No", "Yes", "No phone service"],
        "default": "No",
    },
    "InternetService": {
        "type": "select",
        "options": ["DSL", "Fiber optic", "No"],
        "default": "Fiber optic",
    },
    "OnlineSecurity": {
        "type": "select",
        "options": ["No", "Yes", "No internet service"],
        "default": "No",
    },
    "OnlineBackup": {
        "type": "select",
        "options": ["No", "Yes", "No internet service"],
        "default": "No",
    },
    "DeviceProtection": {
        "type": "select",
        "options": ["No", "Yes", "No internet service"],
        "default": "No",
    },
    "TechSupport": {
        "type": "select",
        "options": ["No", "Yes", "No internet service"],
        "default": "No",
    },
    "StreamingTV": {
        "type": "select",
        "options": ["No", "Yes", "No internet service"],
        "default": "No",
    },
    "StreamingMovies": {
        "type": "select",
        "options": ["No", "Yes", "No internet service"],
        "default": "No",
    },
    "Contract": {
        "type": "select",
        "options": ["Month-to-month", "One year", "Two year"],
        "default": "Month-to-month",
    },
    "PaperlessBilling": {"type": "select", "options": ["Yes", "No"], "default": "Yes"},
    "PaymentMethod": {
        "type": "select",
        "options": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        "default": "Electronic check",
    },
    "MonthlyCharges": {
        "type": "number",
        "min": 0.0,
        "max": 200.0,
        "default": 70.35,
        "step": 0.5,
    },
    "TotalCharges": {
        "type": "number",
        "min": 0.0,
        "max": 10000.0,
        "default": 1397.47,
        "step": 10.0,
    },
}

st.title("Customer Churn Predictor")
st.caption("Configure customer demographics, services, and billing details below.")

with st.form("prediction_form"):
    input_values = {}
    cols = st.columns(2)

    for idx, feat in enumerate(FEATURE_COLS):
        col = cols[idx % 2]
        cfg = FEATURE_CONFIG[feat]

        if cfg["type"] == "select":
            default_idx = cfg["options"].index(cfg["default"])
            input_values[feat] = col.selectbox(
                label=feat,
                options=cfg["options"],
                index=default_idx,
                format_func=lambda x: "Yes" if x == 1 else ("No" if x == 0 else str(x))
                if feat == "SeniorCitizen"
                else str(x),
            )
        elif cfg["type"] == "slider":
            input_values[feat] = col.slider(
                label=feat,
                min_value=cfg["min"],
                max_value=cfg["max"],
                value=cfg["default"],
                step=cfg["step"],
            )
        elif cfg["type"] == "number":
            input_values[feat] = col.number_input(
                label=feat,
                min_value=float(cfg["min"]),
                max_value=float(cfg["max"]),
                value=float(cfg["default"]),
                step=float(cfg["step"]),
                format="%.2f",
            )
    
    submit_btn = st.form_submit_button("Predict", type="primary")

if submit_btn:
  input_df = pd.DataFrame([input_values])[FEATURE_COLS]
  model_filename = "Telco_Customer_Churn_Prediction/Churn_Prediction.pkl"

  try:
    with open(model_filename, "rb") as file:
      loaded_pipeline = pickle.load(file)

    ohe = loaded_pipeline["OneHotEncoder"]
    scaler = loaded_pipeline["StandardScaler"]
    vc = loaded_pipeline["VC"]

    ohe_cols = list(getattr(ohe, "feature_names_in_", FEATURE_COLS))
    num_cols = [c for c in FEATURE_COLS if c not in ohe_cols]
    encoded_arr = ohe.transform(input_df[ohe_cols])
    encoded_df = pd.DataFrame(
        encoded_arr,
        columns=ohe.get_feature_names_out(ohe_cols),
        index=input_df.index,
    )

    # Matches training order: non-categorical columns first, then one-hot encoded columns
    combined_df = pd.concat([input_df[num_cols], encoded_df], axis=1)

    if hasattr(scaler, "feature_names_in_"):
      combined_df = combined_df[list(scaler.feature_names_in_)]

    scaled_data = scaler.transform(combined_df)
    prediction_code = vc.predict(scaled_data)[0]
    prediction = "Churn (Yes)" if prediction_code == 1 else "Retain (No)"

    st.success(f"Prediction Result: **{prediction}**")

  except FileNotFoundError:
    st.error(f"Model file `{model_filename}` not found in the app directory.")
    st.info(
        "Please place your trained pipeline pickle file in the root folder"
        " alongside `app.py`."
    )
    st.stop()
  except Exception as e:
    st.error(f"An error occurred during prediction: {e}")
    st.stop()