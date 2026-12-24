import json
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Pashu Pehchan | Breed recognition", page_icon="🐃", layout="wide", initial_sidebar_state="collapsed")

# name: (type, region, features to look for, test recall)
INFO = {
    "Gir": ("Cattle", "Gujarat", "Domed forehead, long drooping ears, curved horns.", 0.77),
    "Sahiwal": ("Cattle", "Punjab region", "Reddish-brown coat, loose skin, short horns.", 0.60),
    "Red_Sindhi": ("Cattle", "Sindh", "Deep red coat, compact body, thick horns.", 0.61),
    "Murrah": ("Buffalo", "Haryana", "Jet black body, tightly curled horns.", 0.85),
    "Jaffarabadi": ("Buffalo", "Gujarat", "Very large body, heavy head, drooping horns.", 0.80),
}

@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model("breed_model.keras")
    with open("classes.json") as f:
        return model, json.load(f)

def nice(name):
    return name.replace("_", " ")

def html(x):
    st.markdown(x, unsafe_allow_html=True)

html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
html {scroll-behavior:smooth;}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp a {font-family:'Plus Jakarta Sans',sans-serif;}
header, footer, [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.block-container {max-width:1140px; padding:1rem 1.5rem 2rem;}
.nav {display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; padding:.6rem 0 1.2rem;}
.logo {font-weight:800; font-size:1.35rem; color:#0b3d2e;}
.nav a {margin-left:1.6rem; color:#17231e !important; text-decoration:none; font-weight:500;}
.nav a:hover {color:#d98e04 !important;}
.hero {background:radial-gradient(circle at 85% 20%,#1c8a64,#0b3d2e 60%); border-radius:24px;
       padding:4.5rem 3.5rem; animation:rise .6s ease-out;}
.hero h1 {color:#fff; font-size:clamp(2.1rem,5vw,3.5rem); font-weight:800; line-height:1.1; max-width:13em; padding:0;}
.stApp .hero p {color:#d7ebe2; font-size:1.15rem; max-width:34em; margin:1.2rem 0 2rem;}
.cta {background:#f2a71b; color:#17231e !important; padding:.9rem 1.8rem; border-radius:10px;
      font-weight:700; text-decoration:none; display:inline-block;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:1rem;}
.card {background:#fff; border:1px solid #dbe4df; border-radius:16px; padding:1.4rem; transition:transform .2s, box-shadow .2s;}
.card:hover {transform:translateY(-4px); box-shadow:0 12px 28px rgba(11,61,46,.12);}
.card b {display:block; font-size:1.15rem; color:#0b3d2e; margin-bottom:.4rem;}
.card small {color:#8a5a00; font-weight:700;}
.title {font-size:1.9rem; font-weight:800; color:#0b3d2e; margin:3.5rem 0 1.2rem; scroll-margin-top:1rem;}
.result {background:#fff; border:1px solid #dbe4df; border-left:6px solid #d98e04; border-radius:12px; padding:1.2rem 1.5rem; margin-bottom:1rem;}
.result h2 {margin:0; padding:0; color:#0b3d2e;}
.bar {background:#e3e9e6; border-radius:8px; height:8px; margin:.3rem 0 .9rem;}
.bar div {background:#11664b; border-radius:8px; height:8px; animation:grow .8s ease-out;}
.foot {border-top:1px solid #dbe4df; margin-top:4rem; padding-top:1.5rem; color:#55655e; text-align:center;}
@keyframes rise {from{opacity:0; transform:translateY(14px)}}
@keyframes grow {from{width:0}}
@media (max-width:600px) {.hero {padding:2.5rem 1.5rem;} .nav a {margin:0 1rem 0 0;}}
@media (prefers-reduced-motion:reduce) {* {animation:none !important; transition:none !important;}}
</style>
<div class="nav"><div class="logo">🐃 Pashu Pehchan</div>
<div><a href="#identify">Identify</a><a href="#how">How it works</a><a href="#breeds">Breeds</a></div></div>
<div class="hero"><h1>Know the breed from a single photo</h1>
<p>AI-based recognition for Indian cattle and buffaloes. Upload a picture and see the closest matching breed in seconds.</p>
<a class="cta" href="#identify">Identify a breed</a></div>
<div class="title" id="identify">Identify a breed</div>""")

threshold = 0.60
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

def cards(items):
    html('<div class="grid">' + "".join(f'<div class="card">{i}</div>' for i in items) + "</div>")

html('<div class="title" id="how">How it works</div>')
cards(["<b>1. Upload</b>Add a clear photo of one animal, or use your camera.",
       "<b>2. Analyse</b>A MobileNetV2 model studies the image.",
       "<b>3. Result</b>See the breed, confidence and closest matches."])

html('<div class="title" id="breeds">Supported breeds</div>')
cards([f"<b>{nice(n)}</b><small>{v[0]} · {v[1]}</small><br>{v[2]}" for n, v in INFO.items()])

html('<div class="title">Model performance</div>')
cards(["<b>73%</b>Overall test accuracy", "<b>297</b>Test photos"] +
      [f"<b>{v[3]:.0%}</b>{nice(n)} photos correct" for n, v in INFO.items()])

html('<div class="foot">Pashu Pehchan · B.Tech AI &amp; DS capstone project<br>'
     'Results are a guide, not a certification.</div>')
import json
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Pashu Pehchan | Breed recognition", page_icon="🐃", layout="wide", initial_sidebar_state="collapsed")

# name: (type, region, features to look for, test recall)
INFO = {
    "Gir": ("Cattle", "Gujarat", "Domed forehead, long drooping ears, curved horns.", 0.77),
    "Sahiwal": ("Cattle", "Punjab region", "Reddish-brown coat, loose skin, short horns.", 0.60),
    "Red_Sindhi": ("Cattle", "Sindh", "Deep red coat, compact body, thick horns.", 0.61),
    "Murrah": ("Buffalo", "Haryana", "Jet black body, tightly curled horns.", 0.85),
    "Jaffarabadi": ("Buffalo", "Gujarat", "Very large body, heavy head, drooping horns.", 0.80),
}

@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model("breed_model.keras")
    with open("classes.json") as f:
        return model, json.load(f)

def nice(name):
    return name.replace("_", " ")

def html(x):
    st.markdown(x, unsafe_allow_html=True)

html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
html {scroll-behavior:smooth;}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp a {font-family:'Plus Jakarta Sans',sans-serif;}
header, footer, [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.block-container {max-width:1140px; padding:1rem 1.5rem 2rem;}
.nav {display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; padding:.6rem 0 1.2rem;}
.logo {font-weight:800; font-size:1.35rem; color:#0b3d2e;}
.nav a {margin-left:1.6rem; color:#17231e !important; text-decoration:none; font-weight:500;}
.nav a:hover {color:#d98e04 !important;}
.hero {background:radial-gradient(circle at 85% 20%,#1c8a64,#0b3d2e 60%); border-radius:24px;
       padding:4.5rem 3.5rem; animation:rise .6s ease-out;}
.hero h1 {color:#fff; font-size:clamp(2.1rem,5vw,3.5rem); font-weight:800; line-height:1.1; max-width:13em; padding:0;}
.stApp .hero p {color:#d7ebe2; font-size:1.15rem; max-width:34em; margin:1.2rem 0 2rem;}
.cta {background:#f2a71b; color:#17231e !important; padding:.9rem 1.8rem; border-radius:10px;
      font-weight:700; text-decoration:none; display:inline-block;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:1rem;}
.card {background:#fff; border:1px solid #dbe4df; border-radius:16px; padding:1.4rem; transition:transform .2s, box-shadow .2s;}
.card:hover {transform:translateY(-4px); box-shadow:0 12px 28px rgba(11,61,46,.12);}
.card b {display:block; font-size:1.15rem; color:#0b3d2e; margin-bottom:.4rem;}
.card small {color:#8a5a00; font-weight:700;}
.title {font-size:1.9rem; font-weight:800; color:#0b3d2e; margin:3.5rem 0 1.2rem; scroll-margin-top:1rem;}
.result {background:#fff; border:1px solid #dbe4df; border-left:6px solid #d98e04; border-radius:12px; padding:1.2rem 1.5rem; margin-bottom:1rem;}
.result h2 {margin:0; padding:0; color:#0b3d2e;}
.bar {background:#e3e9e6; border-radius:8px; height:8px; margin:.3rem 0 .9rem;}
.bar div {background:#11664b; border-radius:8px; height:8px; animation:grow .8s ease-out;}
.foot {border-top:1px solid #dbe4df; margin-top:4rem; padding-top:1.5rem; color:#55655e; text-align:center;}
@keyframes rise {from{opacity:0; transform:translateY(14px)}}
@keyframes grow {from{width:0}}
@media (max-width:600px) {.hero {padding:2.5rem 1.5rem;} .nav a {margin:0 1rem 0 0;}}
@media (prefers-reduced-motion:reduce) {* {animation:none !important; transition:none !important;}}
</style>
<div class="nav"><div class="logo">🐃 Pashu Pehchan</div>
<div><a href="#identify">Identify</a><a href="#how">How it works</a><a href="#breeds">Breeds</a></div></div>
<div class="hero"><h1>Know the breed from a single photo</h1>
<p>AI-based recognition for Indian cattle and buffaloes. Upload a picture and see the closest matching breed in seconds.</p>
<a class="cta" href="#identify">Identify a breed</a></div>
<div class="title" id="identify">Identify a breed</div>""")

threshold = 0.60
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

def cards(items):
    html('<div class="grid">' + "".join(f'<div class="card">{i}</div>' for i in items) + "</div>")

html('<div class="title" id="how">How it works</div>')
cards(["<b>1. Upload</b>Add a clear photo of one animal, or use your camera.",
       "<b>2. Analyse</b>A MobileNetV2 model studies the image.",
       "<b>3. Result</b>See the breed, confidence and closest matches."])

html('<div class="title" id="breeds">Supported breeds</div>')
cards([f"<b>{nice(n)}</b><small>{v[0]} · {v[1]}</small><br>{v[2]}" for n, v in INFO.items()])

html('<div class="title">Model performance</div>')
cards(["<b>73%</b>Overall test accuracy", "<b>297</b>Test photos"] +
      [f"<b>{v[3]:.0%}</b>{nice(n)} photos correct" for n, v in INFO.items()])

html('<div class="foot">Pashu Pehchan · B.Tech AI &amp; DS capstone project<br>'
     'Results are a guide, not a certification.</div>')
