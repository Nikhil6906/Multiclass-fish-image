import os
import warnings
import logging

# -----------------------------
# SUPPRESS ALL WARNINGS BEFORE IMPORTING TENSORFLOW
# -----------------------------
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF info/warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN messages
warnings.filterwarnings("ignore")  # Ignore Python warnings
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import tensorflow as tf
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
model_path = r"D:\GUVI PROJECTS\Multiclass-Fish-Image-Classification-main\images.cv_jzk6llhf18tm3k0kyttxz\best_fish_model.keras"
model = tf.keras.models.load_model(model_path, compile=True)


# -----------------------------
# CLASS NAMES
# -----------------------------
class_names = [
    'animal_fish', 'animal_fish_bass', 'fish_sea_food_black_sea_sprat',
    'fish_sea_food_gilt_head_bream', 'fish_sea_food_hourse_mackerel',
    'fish_sea_food_red_mullet', 'fish_sea_food_red_sea_bream',
    'fish_sea_food_sea_bass', 'fish_sea_food_shrimp',
    'fish_sea_food_striped_red_mullet', 'fish_sea_food_trout'
]

# -----------------------------
# STREAMLIT CONFIG
# -----------------------------
st.set_page_config(page_title="🐟 Fish Classifier", layout="centered", page_icon="🐠")
st.title("🐠 Fish Classification App")
st.markdown("Upload an image of a fish, and the model will predict its category with **confidence visualization** 📊")

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict(image):
    # Preprocessing
    img = image.resize((224, 224)).convert("RGB")
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    preds = model.predict(img_array, verbose=0)

    # Ensure softmax
    probs = tf.nn.softmax(preds[0]).numpy()

    # Get highest probability class
    idx = np.argmax(probs)
    predicted_class = class_names[idx]
    confidence = probs[idx] * 100

    return predicted_class, confidence, probs

# -----------------------------
# FILE UPLOADER
# -----------------------------
uploaded_file = st.file_uploader("📤 Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    # FIXED: Updated to new Streamlit API
    st.image(image, caption="📷 Uploaded Image", use_container_width=True)

    st.markdown("### 🧠 Classifying...")
    predicted_class, confidence, scores = predict(image)

    # Display results
    st.success(f"✅ **Predicted Category:** {predicted_class}")
    st.info(f"📊 **Confidence:** {confidence:.2f}%")

    # Prepare confidence chart
    scores = np.array(scores, dtype=float)
    names = class_names if len(scores) == len(class_names) else [f"class_{i}" for i in range(len(scores))]

    df = pd.DataFrame({
        "Fish Category": names,
        "Confidence (%)": [float(s) * 100 for s in scores]
    }).sort_values("Confidence (%)", ascending=True)

    # Plotly visualization
    fig = px.bar(
        df,
        x="Confidence (%)",
        y="Fish Category",
        orientation="h",
        color="Confidence (%)",
        color_continuous_scale="teal",
        text_auto=".2f",
        title="Model Confidence per Class"
    )

    fig.update_layout(
        title_font_size=18,
        title_x=0.5,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
    )

    st.plotly_chart(fig, use_container_width=True)
    st.caption("💡 Tip: Higher bar = more confidence.")

else:
    st.info("👆 Upload a fish image (JPG/PNG) to begin classification.")
