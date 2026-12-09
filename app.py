"""
app.py — Brain Tumor MRI Classification — Streamlit Web Application
──────────────────────────────────────────────────────────────────
Run with:  streamlit run app.py
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model

# ──────────────────────────────────────────────────────────────
# Page Config — must be first Streamlit call
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Custom CSS — premium dark theme
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0d0f1a 0%, #111827 60%, #0d1f2d 100%);
        color: #e2e8f0;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #0d1f2d 100%);
        border-right: 1px solid #1e3a4f;
    }
    .header-banner {
        background: linear-gradient(135deg, #1a3a5c 0%, #0e2d4a 50%, #1a1a3e 100%);
        border: 1px solid #2563eb33;
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 28px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(37, 99, 235, 0.15);
    }
    .header-banner h1 {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 8px 0;
        line-height: 1.2;
    }
    .header-banner p { color: #94a3b8; font-size: 1.05rem; margin: 0; }
    .card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: border-color 0.3s ease;
    }
    .card:hover { border-color: rgba(96, 165, 250, 0.3); }
    .result-box {
        border-radius: 14px;
        padding: 28px;
        text-align: center;
        margin: 16px 0;
        font-weight: 700;
        animation: fadeIn 0.5s ease;
    }
    .result-tumor   { background: linear-gradient(135deg, #7f1d1d33, #991b1b22); border: 2px solid #ef4444; color: #fca5a5; }
    .result-notumor { background: linear-gradient(135deg, #14532d33, #15803d22); border: 2px solid #22c55e; color: #86efac; }
    .result-box .label { font-size: 2rem; margin: 8px 0; }
    .result-box .conf  { font-size: 1.1rem; color: #cbd5e1; }
    .conf-bar-wrap  { margin: 6px 0; }
    .conf-bar-label { display: flex; justify-content: space-between; font-size: 0.88rem; color: #94a3b8; margin-bottom: 4px; }
    .conf-bar-outer { background: rgba(255,255,255,0.07); border-radius: 999px; height: 10px; overflow: hidden; }
    .conf-bar-inner { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #3b82f6, #8b5cf6); transition: width 0.8s ease; }
    .conf-bar-inner.top { background: linear-gradient(90deg, #22c55e, #3b82f6); }
    .tumor-info { border-radius: 10px; padding: 14px 18px; margin: 8px 0; border-left: 4px solid; font-size: 0.92rem; line-height: 1.6; }
    .t-glioma    { border-color: #ef4444; background: #7f1d1d18; }
    .t-mening    { border-color: #f97316; background: #7c2d1218; }
    .t-pituitary { border-color: #a855f7; background: #4a1d9618; }
    .t-notumor   { border-color: #22c55e; background: #14532d18; }
    .model-badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-top: 4px; }
    .badge-cnn      { background: #1e40af33; color: #93c5fd; border: 1px solid #1e40af; }
    .badge-transfer { background: #5b21b633; color: #c4b5fd; border: 1px solid #5b21b6; }
    [data-testid="stFileUploader"] {
        border: 2px dashed #2563eb55 !important;
        border-radius: 14px !important;
        background: rgba(37, 99, 235, 0.05) !important;
        padding: 8px !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        color: white; border: none;
        border-radius: 10px; padding: 10px 28px;
        font-weight: 600; font-size: 0.95rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.87; }
    h2, h3 { color: #e2e8f0 !important; }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .footer {
        text-align: center; color: #475569;
        font-size: 0.82rem; padding: 20px 0 8px;
        border-top: 1px solid #1e293b; margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# Constants & Helpers
# ──────────────────────────────────────────────────────────────
MODEL_PATHS = {
    "Transfer Learning (MobileNetV2) — Recommended": os.path.join("models", "transfer_model.h5"),
    "Custom CNN (From Scratch)":                      os.path.join("models", "custom_cnn.h5"),
}


def get_class_names():
    """
    Detect class names in the exact alphabetical order Keras
    flow_from_directory uses during training. Falls back to
    known default if the data folder is not present.
    """
    train_dir = os.path.join('data', 'Training')
    if os.path.exists(train_dir):
        classes = sorted([
            d for d in os.listdir(train_dir)
            if os.path.isdir(os.path.join(train_dir, d))
        ])
        if classes:
            return classes
    return ["glioma", "meningioma", "notumor", "pituitary"]   # alphabetical fallback


CLASS_NAMES = get_class_names()

TUMOR_INFO = {
    "glioma": {
        "css": "t-glioma", "icon": "🔴", "full": "Glioma",
        "desc": (
            "Gliomas arise from glial cells in the brain or spine. "
            "They are the most common type of primary brain tumors and range from "
            "slow-growing (Grade I) to highly aggressive (Grade IV, Glioblastoma)."
        ),
    },
    "meningioma": {
        "css": "t-mening", "icon": "🟠", "full": "Meningioma",
        "desc": (
            "Meningiomas grow from the meninges — the membranes surrounding the brain "
            "and spinal cord. Most are benign and slow-growing, but their location can "
            "cause significant symptoms."
        ),
    },
    "pituitary": {
        "css": "t-pituitary", "icon": "🟣", "full": "Pituitary Tumor",
        "desc": (
            "Pituitary tumors develop in the pituitary gland at the base of the brain. "
            "Most are benign (adenomas) and can affect hormone production, causing a "
            "range of systemic symptoms."
        ),
    },
    "notumor": {
        "css": "t-notumor", "icon": "🟢", "full": "No Tumor Detected",
        "desc": (
            "The MRI scan does not show evidence of a brain tumor. "
            "Normal brain tissue patterns are present."
        ),
    },
}

IMG_SIZE = (224, 224)


@st.cache_resource(show_spinner=False)
def load_cached_model(path):
    """Load and cache a Keras model from disk."""
    return load_model(path)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize to 224×224, convert to RGB, normalize to [0,1], add batch dim."""
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)


def render_confidence_bars(probs: np.ndarray, class_names: list, top_idx: int) -> str:
    """Build HTML confidence bar rows for each class."""
    html = ""
    for i, (name, prob) in enumerate(zip(class_names, probs)):
        pct       = prob * 100
        bar_class = "conf-bar-inner top" if i == top_idx else "conf-bar-inner"
        info      = TUMOR_INFO.get(name, {"icon": "❓", "full": name})
        html += f"""
        <div class="conf-bar-wrap">
            <div class="conf-bar-label">
                <span>{info['icon']} {info['full']}</span>
                <span><b>{pct:.2f}%</b></span>
            </div>
            <div class="conf-bar-outer">
                <div class="{bar_class}" style="width:{pct:.1f}%"></div>
            </div>
        </div>"""
    return html


# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Brain Tumor Classifier")
    st.markdown("---")

    st.markdown("### ⚙️ Model Selection")
    selected_model_name = st.selectbox(
        "Choose a model:",
        list(MODEL_PATHS.keys()),
        help="Transfer Learning (MobileNetV2) generally achieves higher accuracy.",
    )

    model_path  = MODEL_PATHS[selected_model_name]
    badge_class = "badge-transfer" if "Transfer" in selected_model_name else "badge-cnn"
    badge_text  = "Pre-trained"    if "Transfer" in selected_model_name else "Custom"
    st.markdown(f'<span class="model-badge {badge_class}">{badge_text}</span>', unsafe_allow_html=True)

    if os.path.exists(model_path):
        st.success("✅ Model file found")
    else:
        st.error(f"❌ Model not found:\n`{model_path}`\n\nRun `python train.py` first.")

    st.markdown("---")
    st.markdown("### 🏥 Tumor Classes")
    for cls, info in TUMOR_INFO.items():
        st.markdown(
            f'<div class="tumor-info {info["css"]}">'
            f'<b>{info["icon"]} {info["full"]}</b><br>'
            f'<span style="color:#94a3b8;font-size:0.85rem">{info["desc"][:80]}...</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown(
        '<div style="color:#475569;font-size:0.78rem">'
        '⚠️ This tool is for research and educational purposes only. '
        'Not a substitute for professional medical advice.'
        '</div>',
        unsafe_allow_html=True
    )

# ──────────────────────────────────────────────────────────────
# Main Page
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <h1>🧠 Brain Tumor MRI Classification</h1>
    <p>AI-powered deep learning tool for classifying brain MRI scans into tumor types</p>
</div>
""", unsafe_allow_html=True)

# ── Training-in-progress warning ──
if not os.path.exists(os.path.join("models", "transfer_model.h5")) or \
   not os.path.exists(os.path.join("models", "custom_cnn.h5")):
    st.warning("⚠️ One or more model files are missing. Run `python train.py` first.")

col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📤 Upload MRI Image")
    uploaded_file = st.file_uploader(
        "Drag and drop or click to upload a brain MRI image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded MRI Scan", use_column_width=True)
        st.markdown(
            f'<div style="color:#64748b;font-size:0.82rem;margin-top:4px">'
            f'📁 {uploaded_file.name} &nbsp;|&nbsp; '
            f'📐 {image.size[0]} × {image.size[1]} px'
            f'</div>',
            unsafe_allow_html=True
        )

with col_result:
    st.markdown("### 🔬 Prediction Result")

    if uploaded_file is None:
        st.markdown("""
        <div class="card" style="text-align:center; padding:48px 24px; color:#475569;">
            <div style="font-size:3rem; margin-bottom:12px;">🩺</div>
            <div style="font-size:1.1rem; font-weight:600; margin-bottom:8px;">
                No Image Uploaded
            </div>
            <div style="font-size:0.9rem;">
                Upload a brain MRI scan on the left to get a prediction.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        if not os.path.exists(model_path):
            st.error(
                f"Cannot run prediction: model not found at `{model_path}`. "
                "Run `python train.py` to train the models first."
            )
        else:
            with st.spinner("🔄 Analyzing MRI scan..."):
                try:
                    model     = load_cached_model(model_path)
                    img_array = preprocess_image(image)
                    probs     = model.predict(img_array, verbose=0)[0]
                    top_idx   = int(np.argmax(probs))
                    top_class = CLASS_NAMES[top_idx]
                    top_conf  = float(probs[top_idx])
                    info      = TUMOR_INFO[top_class]

                    # Pre-compute formatted values to avoid f-string SyntaxError
                    conf_pct    = "{:.1f}".format(top_conf * 100)
                    icon_label  = info['icon'] + " " + info['full']

                    # ── Low-confidence warning ──
                    if top_conf < 0.50:
                        st.warning(
                            "⚠️ **Low confidence prediction** — the model is uncertain. "
                            "This usually means the model is still training or needs retraining. "
                            "Wait for `python train.py` to finish, then restart the app."
                        )

                    # ── Result Box ──
                    result_css = "result-notumor" if top_class == "notumor" else "result-tumor"
                    result_html = (
                        f'<div class="result-box {result_css}">'
                        f'<div style="font-size:1rem;letter-spacing:0.05em;text-transform:uppercase;opacity:0.7;">Diagnosis</div>'
                        f'<div class="label">{icon_label}</div>'
                        f'<div class="conf">Confidence: <b>{conf_pct}%</b></div>'
                        f'</div>'
                    )
                    st.markdown(result_html, unsafe_allow_html=True)

                    # ── Confidence Bars ──
                    st.markdown("#### 📊 Class Probabilities")
                    st.markdown(
                        render_confidence_bars(probs, CLASS_NAMES, top_idx),
                        unsafe_allow_html=True
                    )

                    # ── Debug expander ──
                    with st.expander("🔍 Raw Scores (debug)"):
                        for i, (cls, p) in enumerate(zip(CLASS_NAMES, probs)):
                            marker   = " <- predicted" if i == top_idx else ""
                            cls_pad  = cls.ljust(15)
                            p_str    = "{:.6f}".format(p)
                            st.text(f"[{i}] {cls_pad} {p_str}{marker}")
                        st.caption(
                            "Class order (alphabetical from data/Training): " + str(CLASS_NAMES) + "\n"
                            "Model input shape: " + str(model.input_shape)
                        )

                    # ── Tumor Information ──
                    st.markdown("#### 📖 About This Finding")
                    st.markdown(
                        f'<div class="tumor-info {info["css"]}">'
                        f'<b>{info["icon"]} {info["full"]}</b><br><br>'
                        f'{info["desc"]}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    # ── Footer meta ──
                    st.markdown(
                        f'<div style="color:#475569;font-size:0.8rem;margin-top:8px;">'
                        f'🤖 Model: {selected_model_name} &nbsp;|&nbsp; '
                        f'Classes: {CLASS_NAMES}</div>',
                        unsafe_allow_html=True
                    )

                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")

# ──────────────────────────────────────────────────────────────
# Tumor Type Reference Cards
# ──────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🏥 Tumor Type Reference")

info_cols = st.columns(4)
for col, (cls, info) in zip(info_cols, TUMOR_INFO.items()):
    with col:
        st.markdown(
            f'<div class="card" style="min-height:160px;">'
            f'<div style="font-size:1.8rem; margin-bottom:8px">{info["icon"]}</div>'
            f'<div style="font-weight:700; font-size:1rem; margin-bottom:8px;">{info["full"]}</div>'
            f'<div style="color:#94a3b8; font-size:0.82rem; line-height:1.6">{info["desc"]}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

# ──────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🧠 Brain Tumor MRI Classifier &nbsp;|&nbsp;
    Built with TensorFlow, Keras &amp; Streamlit &nbsp;|&nbsp;
    For educational &amp; research use only
</div>
""", unsafe_allow_html=True)
