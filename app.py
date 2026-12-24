import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

INFO = {
    "Gir": ("Cattle", "Dairy breed from the Gir region of Gujarat."),
    "Sahiwal": ("Cattle", "Dairy breed associated with the Punjab region."),
    "Red_Sindhi": ("Cattle", "Red dairy breed that originated in Sindh."),
    "Murrah": ("Buffalo", "High milk yielding breed from Haryana."),
    "Jaffarabadi": ("Buffalo", "Large, heavy breed from Gujarat."),
}

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("breed_model.keras")
    with open("classes.json") as f:
        return model, json.load(f)

st.title("Indian cattle and buffalo breed recognition")
file = st.file_uploader("Upload a photo of one animal", type=["jpg", "jpeg", "png"])

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image)
    model, classes = load_model()
    x = np.array(image.resize((224, 224)), dtype="float32")[None]
    probs = model.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))

    if probs[best] < 0.6:
        st.warning("Not sure. Try a clearer side view of one of the 5 breeds.")
    else:
        name = classes[best]
        animal, about = INFO[name]
        st.success(f"{name.replace('_', ' ')} ({animal})")
        st.write(f"Confidence: {probs[best]:.0%}")
        st.write(about)
