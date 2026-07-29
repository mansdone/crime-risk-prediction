import pathlib

import joblib
import numpy as np
import streamlit as st


st.set_page_config(
    page_title="Crime Risk Prediction",
    page_icon="🚔",
    layout="wide",
)


def load_artifacts():
    """Load model and scaler with fallback for legacy model filename."""
    scaler_path = pathlib.Path("scaler.pkl")
    if not scaler_path.exists():
        return None, None

    scaler = joblib.load(scaler_path)

    model_path = pathlib.Path("model.pkl")
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        model = joblib.load("crime_model.pkl")

    return model, scaler


model, scaler = load_artifacts()

if model is None or scaler is None:
    st.warning(
        "Model files not found. Add scaler.pkl and either model.pkl or crime_model.pkl "
        "to this project folder to enable predictions."
    )

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=DM+Serif+Display:ital@0;1&display=swap');

:root {
    --bg-1: #f4efe2;
    --bg-2: #dce8e3;
    --accent-1: #0f766e;
    --accent-2: #be123c;
    --ink: #1f2937;
    --muted: #4b5563;
    --card: rgba(255, 255, 255, 0.76);
    --card-border: rgba(15, 118, 110, 0.18);
}

.stApp {
    background:
        radial-gradient(60rem 35rem at 5% 0%, rgba(15, 118, 110, 0.18), transparent 55%),
        radial-gradient(55rem 40rem at 95% 10%, rgba(190, 18, 60, 0.16), transparent 55%),
        linear-gradient(120deg, var(--bg-1), var(--bg-2));
    color: var(--ink);
    font-family: 'Space Grotesk', sans-serif;
}

h1, h2, h3 {
    font-family: 'DM Serif Display', serif !important;
    color: #111827;
    letter-spacing: 0.2px;
}

.hero {
    padding: 1.4rem 1.4rem 1rem 1.4rem;
    border: 1px solid var(--card-border);
    border-radius: 22px;
    background: linear-gradient(145deg, rgba(255,255,255,0.82), rgba(255,255,255,0.65));
    backdrop-filter: blur(8px);
    box-shadow: 0 18px 45px rgba(17, 24, 39, 0.12);
    animation: slide-in 700ms ease-out;
}

.subtext {
    color: var(--muted);
    line-height: 1.6;
    margin-top: -0.3rem;
}

.result-card {
    margin-top: 1rem;
    padding: 1rem 1.1rem;
    border-radius: 14px;
    border: 1px solid rgba(15, 118, 110, 0.2);
    background: rgba(255, 255, 255, 0.84);
}

div[data-testid='stNumberInput'] > div {
    background: rgba(255, 255, 255, 0.7);
    border-radius: 12px;
    border: 1px solid rgba(15, 118, 110, 0.12);
}

.stButton > button {
    width: 100%;
    border: none;
    border-radius: 999px;
    padding: 0.72rem 1rem;
    font-weight: 700;
    color: white;
    background: linear-gradient(90deg, var(--accent-1), #0d9488);
    box-shadow: 0 10px 25px rgba(15, 118, 110, 0.3);
    transition: all 220ms ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 30px rgba(15, 118, 110, 0.4);
}

@keyframes slide-in {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 780px) {
    .hero {
        padding: 1rem;
        border-radius: 16px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class='hero'>
    <h1>Crime Risk Prediction Dashboard</h1>
    <p class='subtext'>
        Enter state-level socio-economic indicators to estimate whether the area trends toward
        low, medium, or high crime risk.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([1.2, 1], gap="large")

with left:
    st.subheader("Input Indicators")
    c1, c2 = st.columns(2)

    with c1:
        unemployment = st.number_input(
            "Unemployment Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=12.0,
            step=0.1,
            help="Estimated unemployment percentage for the state.",
        )
        overall_literacy = st.number_input(
            "Overall Literacy (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=0.1,
        )

    with c2:
        male_literacy = st.number_input(
            "Male Literacy (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=0.1,
        )
        female_literacy = st.number_input(
            "Female Literacy (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1,
        )

    predict_clicked = st.button("Predict Crime Risk")

with right:
    st.subheader("How It Interprets Risk")
    st.info(
        "This model predicts a class where 0 = Low, 1 = Medium, and 2 = High risk. "
        "Predictions are based on the 4 socio-economic features entered on the left."
    )
    st.caption("Tip: Keep literacy and unemployment values realistic for your target state.")

if predict_clicked and model is not None and scaler is not None:
    features = np.array(
        [[unemployment, overall_literacy, male_literacy, female_literacy]]
    )
    scaled_features = scaler.transform(features)
    prediction = int(model.predict(scaled_features)[0])

    labels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
    tones = {
        0: ("success", "Stable pattern detected with relatively lower risk."),
        1: ("warning", "Caution zone: indicators suggest moderate risk."),
        2: ("error", "Alert: indicators align with higher crime risk."),
    }

    tone, message = tones.get(prediction, ("warning", "Unknown class returned by model."))

    st.markdown("<div class='result-card'>", unsafe_allow_html=True)
    st.subheader(f"Prediction: {labels.get(prediction, 'Unknown')}")
    if tone == "success":
        st.success(message)
    elif tone == "error":
        st.error(message)
    else:
        st.warning(message)
    st.markdown("</div>", unsafe_allow_html=True)
elif predict_clicked:
    st.error(
        "Prediction unavailable because model artifacts are missing. "
        "Export the files from your notebook first."
    )