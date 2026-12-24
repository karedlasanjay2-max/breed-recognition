import json
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Pashu Pehchan | Breed recognition", page_icon="🐃", layout="wide")

# name: (type, region, features to look for, test recall)
INFO = {
    "Gir": ("Cattle", "Gujarat", "Domed forehead, long drooping ears, curved horns.", 0.77),
    "Sahiwal": ("Cattle", "Punjab region", "Reddish-brown coat, loose skin, short horns.", 0.60),
    "Red_Sindhi": ("Cattle", "Sindh", "Deep red coat, compact body, thick horns.", 0.61),
    "Murrah": ("Buffalo", "Haryana", "Jet black body, tightly curled horns.", 0.85),
    "Jaffarabadi": ("Buffalo", "Gujarat", "Very large body, heavy head, drooping horns.", 0.80),
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3 {font-family:'Inter',sans-serif;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1120px; padding-top:3.5rem;}
.hero {background:linear-gradient(120deg,#0b3d2e,#11664b); padding:2.2rem 2.5rem; border-radius:16px;
       margin-bottom:1.5rem; animation:rise .5s ease-out;}
.hero h1 {color:#fff; font-size:2.2rem; font-weight:700; margin:0; padding:0;}
.stApp .hero p {color:#d7ebe2; font-size:1.05rem; margin:.5rem 0 0;}
.chips span {display:inline-block; margin:1.1rem .5rem 0 0; padding:.25rem .8rem; border-radius:99px;
             border:1px solid rgba(255,255,255,.35); color:#fff; font-size:.85rem;}
.result {background:#fff; border:1px solid #dbe4df; border-left:6px solid #d98e04; border-radius:12px;
         padding:1.2rem 1.5rem; margin-bottom:1rem; box-shadow:0 6px 20px rgba(11,61,46,.08);
         animation:rise .4s ease-out;}
.result h2 {margin:0; padding:0; color:#0b3d2e;}
.bar {background:#e3e9e6; border-radius:8px; height:8px; margin:.3rem 0 .9rem;}
.bar div {background:#11664b; border-radius:8px; height:8px; animation:grow .8s ease-out;}
[data-testid="stMetric"] {background:#fff; border:1px solid #dbe4df; border-radius:12px; padding:1rem;}
@keyframes rise {from{opacity:0; transform:translateY(8px)}}
@keyframes grow {from{width:0}}
@media (prefers-reduced-motion:reduce) {* {animation:none !important;}}
</style>
<div class="hero"><h1>Pashu Pehchan</h1>
<p>Breed recognition for Indian cattle and buffaloes, from a single photo.</p>
<div class="chips"><span>5 breeds</span><span>MobileNetV2</span><span>73% test accuracy</span></div></div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model("breed_model.keras")
    with open("classes.json") as f:
        return model, json.load(f)

def nice(name):
    return name.replace("_", " ")

with st.sidebar:
    st.header("Supported breeds")
    for name, (animal, *_) in INFO.items():
        st.write(f"**{nice(name)}**, {animal.lower()}")
    st.divider()
    threshold = st.slider("Minimum confidence to name a breed", 0.40, 0.90, 0.60, 0.05)

identify, guide, about = st.tabs(["Identify", "Breed guide", "About the model"])

with identify:
    left, right = st.columns(2, gap="large")
    with left:
        source = st.radio("Photo source", ["Upload a file", "Use camera"], horizontal=True)
        if source == "Upload a file":
            file = st.file_uploader("Photo of one animal", type=["jpg", "jpeg", "png"])
        else:
            file = st.camera_input("Photo of one animal")
        image = None
        if file:
            try:
                image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
                st.image(image, width="stretch")
            except Exception:
                st.error("This file could not be read. Try a different JPG or PNG.")
    with right:
        if image is None:
            st.subheader("Your result appears here")
            st.write("For a good result, photograph one animal in daylight, "
                     "with its head, horns and body visible.")
        else:
            model, classes = load_model()
            x = np.array(image.resize((224, 224)), dtype="float32")[None]
            with st.spinner("Checking the photo..."):
                probs = model.predict(x, verbose=0)[0]
            order = np.argsort(probs)[::-1]
            best = classes[order[0]]
            score = float(probs[order[0]])
            sure = score >= threshold
            if sure:
                animal, region, features, _ = INFO[best]
                st.markdown(f'<div class="result"><h2>{nice(best)}</h2>{animal} from {region}. '
                            f'Confidence {score:.0%}</div>', unsafe_allow_html=True)
                st.write(f"**Features to check:** {features}")
            else:
                st.warning("Not sure. Try a clearer side view of one of the 5 supported breeds.")
            st.write("**Closest matches**")
            for i in order[:3]:
                st.markdown(f'{nice(classes[i])}: {probs[i]:.0%}<div class="bar">'
                            f'<div style="width:{probs[i]*100:.0f}%"></div></div>',
                            unsafe_allow_html=True)
            report = "Breed recognition result\n" + (
                f"Prediction: {nice(best)}\n" if sure else "Prediction: not sure\n")
            report += "".join(f"{nice(classes[i])}: {probs[i]:.1%}\n" for i in order)
            st.download_button("Download result", report, "breed_result.txt")

with guide:
    for name, (animal, region, features, _) in INFO.items():
        with st.expander(f"{nice(name)} ({animal.lower()}, {region})"):
            st.write(features)

with about:
    a, b, c = st.columns(3)
    a.metric("Test accuracy", "73%")
    b.metric("Breeds", "5")
    c.metric("Test photos", "297")
    st.write("MobileNetV2 with transfer learning and fine-tuning.")
    st.write("**Share of test photos correctly identified, by breed**")
    st.table([{"Breed": nice(n), "Correct": f"{v[3]:.0%}"} for n, v in INFO.items()])
    st.caption("Results are a guide, not a certification. Unsupported breeds "
               "and other animals can be wrongly matched.")
