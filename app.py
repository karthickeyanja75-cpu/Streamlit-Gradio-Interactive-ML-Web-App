from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"
NAMES = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]
# feature: (label, min, max, default, step, help)
INPUTS = {
    "alcohol": ("Alcohol (%)", 11.0, 15.0, 13.7, 0.1, "Alcohol by volume"),
    "flavanoids": ("Flavanoids", 0.3, 5.1, 3.0, 0.1, "Plant compounds that affect taste"),
    "color_intensity": ("Colour intensity", 1.2, 13.0, 5.5, 0.1, "How deep the colour is"),
    "hue": ("Hue", 0.4, 1.8, 1.06, 0.01, "Shade of the colour"),
    "proline": ("Proline (mg/L)", 270, 1700, 1100, 10, "An amino acid found in grapes"),
}

st.set_page_config(page_title="Wine Cultivar Predictor", page_icon="🍷")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Which grape cultivar made this wine?")
st.write("Move the sliders to match a wine's lab measurements. "
         "The prediction updates as you go.")

try:
    bundle = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Run `python train.py`, then reload.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Run `python train.py` again "
             "with the package versions in requirements.txt.")
    st.stop()

values = {}
left, right = st.columns(2)
for i, name in enumerate(bundle["features"]):
    label, low, high, default, step, hint = INPUTS[name]
    with left if i % 2 == 0 else right:
        values[name] = st.slider(label, low, high, default, step, help=hint)

row = pd.DataFrame([values], columns=bundle["features"])
probs = bundle["model"].predict_proba(row)[0]
best = int(probs.argmax())

st.subheader("Prediction")
st.metric(NAMES[best], f"{probs[best]:.0%}", help="Model probability")
if probs[best] < 0.6:
    st.warning("The model is unsure about this combination of measurements.")

st.bar_chart(pd.DataFrame({"Probability": probs}, index=NAMES),
             color="#8e2444", horizontal=True)

st.caption(
    f"A random forest trained on the UCI Wine dataset (178 wines from one region "
    f"of Italy, three cultivars). Test accuracy: {bundle['accuracy']:.0%}. "
    "This is an educational example, not advice."
)
