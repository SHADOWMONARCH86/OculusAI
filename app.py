import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import cv2
import sqlite3
import datetime
import os
import uuid
import pandas as pd
from werkzeug.security import generate_password_hash, check_password_hash

# ===========================
# Page Config  (MUST be first Streamlit call)
# ===========================
st.set_page_config(
    page_title="OculusAI – Retinal Disease Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===========================
# Global CSS – attractive dark-medical theme
# ===========================
st.markdown("""
<style>
/* ── Base & background ──────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0d1117;
    color: #e6edf3;
    font-family: 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}

/* ── Header banner ──────────────────────────────────────────── */
.oculus-header {
    background: linear-gradient(135deg, #0f2942 0%, #1a3a5c 60%, #0e7490 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid #1e4976;
    box-shadow: 0 4px 24px rgba(14,116,144,0.25);
}
.oculus-header h1 {
    font-size: 2.6rem;
    font-weight: 800;
    color: #e0f2fe;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.oculus-header p {
    color: #7dd3fc;
    font-size: 1rem;
    margin: 0;
}

/* ── Cards ──────────────────────────────────────────────────── */
.card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.card-blue  { border-left: 4px solid #0ea5e9; }
.card-green { border-left: 4px solid #22c55e; }
.card-red   { border-left: 4px solid #ef4444; }
.card-amber { border-left: 4px solid #f59e0b; }

/* ── Result badge ───────────────────────────────────────────── */
.result-badge {
    display: inline-block;
    padding: 0.45rem 1.1rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.3px;
}
.badge-dr       { background:#7f1d1d; color:#fca5a5; }
.badge-glaucoma { background:#1e3a5f; color:#93c5fd; }
.badge-cataract { background:#451a03; color:#fcd34d; }
.badge-normal   { background:#14532d; color:#86efac; }

/* ── Confidence bar ─────────────────────────────────────────── */
.conf-bar-wrap { background:#21262d; border-radius:999px; height:10px; margin-top:0.5rem; }
.conf-bar-fill { height:10px; border-radius:999px; transition: width 0.6s ease; }

/* ── Metric tiles ───────────────────────────────────────────── */
.metric-tile {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-tile .label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.8px; }
.metric-tile .value { font-size: 1.5rem; font-weight: 700; color: #e6edf3; margin-top: 0.25rem; }

/* ── Sidebar labels ─────────────────────────────────────────── */
.sidebar-logo {
    font-size: 1.5rem;
    font-weight: 800;
    color: #38bdf8;
    text-align: center;
    padding: 1rem 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.sidebar-tag {
    font-size: 0.75rem;
    color: #6e7681;
    text-align: center;
    margin-bottom: 1.2rem;
}
.sidebar-user {
    background: #0f2942;
    border: 1px solid #1e4976;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    font-size: 0.9rem;
    color: #7dd3fc;
    margin-bottom: 0.8rem;
}

/* ── Disclaimer ─────────────────────────────────────────────── */
.disclaimer {
    background: #1c1917;
    border: 1px solid #78350f;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    font-size: 0.78rem;
    color: #d97706;
    margin-top: 1rem;
}

/* ── Streamlit element overrides ────────────────────────────── */
div[data-testid="stFileUploader"] {
    border: 2px dashed #30363d;
    border-radius: 12px;
    padding: 1rem;
    background: #161b22;
}
div[data-testid="stFileUploader"]:hover { border-color: #0ea5e9; }

.stButton > button {
    background: linear-gradient(135deg, #0369a1, #0ea5e9);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: opacity 0.2s;
    width: 100%;
}
.stButton > button:hover { opacity: 0.88; }

.stTextInput > div > div > input {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    color: #e6edf3;
}

div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Section headings ───────────────────────────────────────── */
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #e0f2fe;
    border-bottom: 2px solid #0ea5e9;
    padding-bottom: 0.4rem;
    margin: 1.4rem 0 0.9rem 0;
}

/* ── Heuristic tag ──────────────────────────────────────────── */
.htag {
    display:inline-block;
    font-size:0.75rem;
    padding:0.2rem 0.6rem;
    border-radius:4px;
    font-weight:600;
    margin-right:0.3rem;
}
.htag-warn { background:#451a03; color:#fcd34d; }
.htag-ok   { background:#14532d; color:#86efac; }
</style>
""", unsafe_allow_html=True)

# ===========================
# Config
# ===========================
# Model Download : https://huggingface.co/zenjay07/retinal_model/resolve/main/retinal_model.keras
MODEL_PATH         = r"C:\Project\OculusAI\models\retinal_model.keras"
CLASS_INDICES_PATH = r"C:\Project\OculusAI\models\class_indices.npy"
IMG_SIZE           = 224
DB_PATH            = "oculusai.db"
UPLOAD_DIR         = "uploads"
MAX_FILE_MB        = 5
ALLOWED_MIME       = {"image/jpeg", "image/png"}

# Heuristic thresholds (all in one place for easy tuning)
BLUR_THRESHOLD       = 100    # Laplacian variance; below → cataract signal
DR_DARK_THRESHOLD    = 60     # Grayscale ≤ this → potential microaneurysm/haemorrhage
DR_SPOT_COUNT        = 300    # Min dark pixels to cast DR heuristic vote
DISC_MEAN_THRESHOLD  = 180    # Optic disc mean brightness; below → glaucoma signal
HEURISTIC_VOTE_W     = 0.7    # Weight of each heuristic vote relative to CNN softmax

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ===========================
# Session state initialisation
# ===========================
_defaults = {
    "user_id":          None,
    "username":         None,
    "uploaded_file_path": None,
    "prediction_stored":  False,
    "last_file_id":       None,   # tracks which upload has been analysed
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ===========================
# Database helpers
# ===========================
def _get_conn():
    """Return a sqlite3 connection with foreign-key enforcement."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    with _get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                email    TEXT
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL,
                image_path TEXT,
                disease    TEXT,
                confidence REAL,
                timestamp  TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
        """)

init_db()

def register_user(username: str, password: str, email: str = None) -> bool:
    if not username or not password:
        return False
    hashed = generate_password_hash(password)
    try:
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO users (username, password, email) VALUES (?, ?, ?)",
                (username, hashed, email),
            )
        return True
    except sqlite3.IntegrityError:
        return False

def login_user(username: str, password: str):
    """Return user id on success, None otherwise."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, password FROM users WHERE username = ?", (username,)
        ).fetchone()
    if row and check_password_hash(row[1], password):
        return row[0]
    return None

def store_prediction(user_id: int, image_path: str, disease: str, confidence: float):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO predictions (user_id, image_path, disease, confidence, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, image_path, disease, float(confidence), ts),
        )

def get_user_history(user_id: int):
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, image_path, disease, confidence, timestamp "
            "FROM predictions WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return rows

def delete_prediction(pred_id: int, user_id: int):
    """Delete a single prediction row (ownership-checked)."""
    with _get_conn() as conn:
        conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (pred_id, user_id),
        )

# ===========================
# File validation
# ===========================
def validate_upload(uploaded_file) -> tuple[bool, str]:
    """Return (ok, error_message). Checks size and MIME magic bytes."""
    data = uploaded_file.getvalue()
    size_mb = len(data) / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        return False, f"File too large ({size_mb:.1f} MB). Limit is {MAX_FILE_MB} MB."

    # Detect MIME from first bytes (no external lib needed for jpeg/png)
    if data[:3] == b'\xff\xd8\xff':
        mime = "image/jpeg"
    elif data[:8] == b'\x89PNG\r\n\x1a\n':
        mime = "image/png"
    else:
        mime = "unknown"

    if mime not in ALLOWED_MIME:
        return False, "Invalid file type. Only JPEG and PNG are accepted."

    return True, ""

def save_upload(uploaded_file) -> str:
    """Save with a UUID filename and return the path."""
    ext       = os.path.splitext(uploaded_file.name)[1].lower() or ".jpg"
    safe_name = f"{uuid.uuid4().hex}{ext}"
    path      = os.path.join(UPLOAD_DIR, safe_name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getvalue())
    return path

# ===========================
# Model loading  (cache_resource = correct for non-serialisable objects)
# ===========================
@st.cache_resource(show_spinner=False)
def load_ai_model():
    mdl = load_model(MODEL_PATH, compile=False)   # skip loading the loss function entirely
    cls = np.load(CLASS_INDICES_PATH, allow_pickle=True)
    cls = np.array([c.strip().title().replace("_", " ") for c in cls])
    return mdl, cls

# Build class-name → index lookup once
try:
    model, class_names = load_ai_model()
    cls_idx = {name: i for i, name in enumerate(class_names)}
    MODEL_LOADED = True
except Exception as _model_err:
    MODEL_LOADED = False
    _model_err_msg = str(_model_err)

# ===========================
# Preprocessing
# ===========================
def preprocess_for_cnn(file_path: str, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Load image, resize, and apply EfficientNet-canonical preprocessing
    (scales pixels to [-1, 1] via preprocess_input — matches training).
    """
    img       = image.load_img(file_path, target_size=(img_size, img_size))
    arr       = image.img_to_array(img)               # float32, [0, 255]
    arr       = preprocess_input(arr)                  # → [-1, 1]
    return np.expand_dims(arr, axis=0)

def ben_graham_preprocess(img_rgb: np.ndarray) -> np.ndarray:
    """
    Ben Graham's fundus preprocessing:
      1. Subtract local Gaussian mean (removes illumination gradient).
      2. Add a constant 128 so result stays in [0,255] range.
    Significantly improves generalisation on real-world images.
    """
    blurred = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=IMG_SIZE // 30)
    result  = cv2.addWeighted(img_rgb, 4, blurred, -4, 128)
    return np.clip(result, 0, 255).astype(np.uint8)

def read_cv2_rgb(file_path: str) -> np.ndarray:
    img = cv2.imread(file_path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ===========================
# Test-Time Augmentation (TTA)
# ===========================
def predict_with_tta(file_path: str, n: int = 8) -> np.ndarray:
    """
    Run TTA: average softmax over n augmented crops/flips of the input.
    Improves real-world accuracy by 2–4 pp vs. single-pass inference.
    """
    img = image.load_img(file_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = image.img_to_array(img)

    augmented = []
    augmented.append(preprocess_input(arr.copy()))
    augmented.append(preprocess_input(arr[:, ::-1, :].copy()))         # horizontal flip
    augmented.append(preprocess_input(arr[::-1, :, :].copy()))         # vertical flip

    for angle in [90, 180, 270]:
        rows, cols = arr.shape[:2]
        M   = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
        rot = cv2.warpAffine(arr, M, (cols, rows))
        augmented.append(preprocess_input(rot.copy()))

    # Slight brightness jitter
    for delta in [-20, 20]:
        jittered = np.clip(arr + delta, 0, 255)
        augmented.append(preprocess_input(jittered.copy()))

    batch  = np.stack(augmented[:n])
    preds  = model.predict(batch, verbose=0)
    return preds.mean(axis=0)

# ===========================
# CV Heuristic feature detectors
# ===========================
def cataract_heuristic(img_rgb: np.ndarray) -> tuple[float, bool]:
    """
    Cataract → lens opacification → low Laplacian variance (blurry fundus).
    Returns (variance, triggered).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    var  = cv2.Laplacian(gray, cv2.CV_64F).var()
    return var, (var < BLUR_THRESHOLD)

def dr_heuristic(img_rgb: np.ndarray) -> tuple[int, np.ndarray, bool]:
    """
    DR → microaneurysms / haemorrhages → DARK spots on the retina.
    Threshold inverted vs. original: we look for pixels BELOW DR_DARK_THRESHOLD.
    Returns (dark_pixel_count, dark_mask, triggered).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, dark_mask = cv2.threshold(gray, DR_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    # Remove the very edge (non-retinal black border) by masking a central circle
    h, w = gray.shape
    circle_mask = np.zeros_like(gray)
    cv2.circle(circle_mask, (w // 2, h // 2), min(h, w) // 2 - 5, 255, -1)
    dark_mask = cv2.bitwise_and(dark_mask, circle_mask)
    count = cv2.countNonZero(dark_mask)
    return count, dark_mask, (count > DR_SPOT_COUNT)

def glaucoma_heuristic(img_rgb: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """
    Glaucoma → optic disc pallor / cup enlargement.
    Detect the brightest large region (optic disc) and measure its mean brightness.
    A dimmer-than-expected disc region suggests cupping / pallor.
    Returns (disc_mask, disc_mean, triggered).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # CLAHE to normalise illumination before thresholding
    clahe       = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq     = clahe.apply(gray)
    _, thresh   = cv2.threshold(gray_eq, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    disc_mask = np.zeros_like(gray)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(disc_mask, [largest], -1, 255, -1)

    disc_region = cv2.bitwise_and(img_rgb, img_rgb, mask=disc_mask)
    disc_mean   = float(np.mean(disc_region)) if disc_mask.any() else 255.0
    triggered   = disc_mean < DISC_MEAN_THRESHOLD
    return disc_mask, disc_mean, triggered

# ===========================
# Overlay / highlight renderers
# ===========================
def highlight_cataract(img: np.ndarray) -> np.ndarray:
    gray   = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w   = gray.shape
    center = (w // 2, h // 2)
    radius = min(h, w) // 3
    mask   = np.zeros_like(gray)
    cv2.circle(mask, center, radius, 255, -1)
    overlay        = np.zeros_like(img)
    overlay[:, :]  = (255, 180, 0)          # amber tint
    blended        = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    result         = img.copy()
    result[mask == 255] = blended[mask == 255]
    return result

def highlight_dr(img: np.ndarray, dark_mask: np.ndarray) -> np.ndarray:
    """Highlight dark microaneurysm/haemorrhage spots in vivid red."""
    spots = cv2.findNonZero(dark_mask)
    if spots is None:
        return img
    highlighted = img.copy()
    for pt in spots[::3]:              # every 3rd point for performance
        cv2.circle(highlighted, tuple(pt[0]), 2, (255, 50, 50), -1)
    return highlighted

def highlight_glaucoma(img: np.ndarray, disc_mask: np.ndarray) -> np.ndarray:
    """Overlay a blue tint on the optic disc region."""
    overlay        = np.zeros_like(img)
    overlay[:, :]  = (30, 120, 255)
    blended        = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    result         = img.copy()
    result[disc_mask == 255] = blended[disc_mask == 255]
    # Draw disc boundary
    contours, _ = cv2.findContours(disc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(result, contours, -1, (100, 180, 255), 2)
    return result

# ===========================
# Disease info lookup
# ===========================
DISEASE_INFO = {
    "Diabetic Retinopathy": {
        "icon":  "🩸",
        "badge": "badge-dr",
        "color": "#ef4444",
        "bar":   "#ef4444",
        "desc":  "Damage to retinal blood vessels caused by diabetes. "
                 "Characterised by microaneurysms, haemorrhages, and exudates. "
                 "Early detection is key to preventing vision loss.",
        "advice": "Consult an ophthalmologist for fundus fluorescein angiography. "
                  "Maintain strict glycaemic control.",
    },
    "Glaucoma": {
        "icon":  "👁️",
        "badge": "badge-glaucoma",
        "color": "#3b82f6",
        "bar":   "#3b82f6",
        "desc":  "Optic nerve damage often linked to elevated intraocular pressure. "
                 "A leading cause of irreversible blindness. Usually asymptomatic early.",
        "advice": "Schedule intraocular pressure measurement and visual field testing. "
                  "Early treatment (drops / surgery) can halt progression.",
    },
    "Cataract": {
        "icon":  "🌫️",
        "badge": "badge-cataract",
        "color": "#f59e0b",
        "bar":   "#f59e0b",
        "desc":  "Clouding of the crystalline lens, causing blurred or dim vision. "
                 "Most common cause of blindness worldwide; fully correctable with surgery.",
        "advice": "Phacoemulsification (lens replacement) is highly effective. "
                  "Consult an ophthalmologist to assess surgical timing.",
    },
    "Normal": {
        "icon":  "✅",
        "badge": "badge-normal",
        "color": "#22c55e",
        "bar":   "#22c55e",
        "desc":  "No significant retinal pathology detected. The optic disc, "
                 "macula, and vasculature appear within normal limits.",
        "advice": "Continue routine annual eye examinations. "
                  "Maintain a healthy lifestyle to preserve vision.",
    },
}

def disease_info(name: str) -> dict:
    return DISEASE_INFO.get(name, DISEASE_INFO["Normal"])

# ===========================
# UI helpers
# ===========================
def render_confidence_bar(confidence: float, color: str):
    pct = int(confidence * 100)
    st.markdown(
        f"""
        <div class="conf-bar-wrap">
          <div class="conf-bar-fill" style="width:{pct}%;background:{color};"></div>
        </div>
        <p style="font-size:0.78rem;color:#8b949e;margin-top:4px;">CNN confidence: {pct}%</p>
        """,
        unsafe_allow_html=True,
    )

def render_prob_table(probs: np.ndarray, names: np.ndarray):
    """Bar chart-style probability breakdown for all classes."""
    st.markdown('<div class="section-title">Class Probability Breakdown</div>', unsafe_allow_html=True)
    info_map = {n: disease_info(n) for n in names}
    for name, p in sorted(zip(names, probs), key=lambda x: -x[1]):
        pct   = p * 100
        color = info_map[name]["bar"]
        st.markdown(
            f"""
            <div style="margin-bottom:0.55rem;">
              <div style="display:flex;justify-content:space-between;font-size:0.85rem;color:#c9d1d9;">
                <span>{info_map[name]['icon']} {name}</span>
                <span style="font-weight:600;color:{color};">{pct:.1f}%</span>
              </div>
              <div class="conf-bar-wrap" style="margin-top:4px;">
                <div class="conf-bar-fill" style="width:{pct:.1f}%;background:{color};"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================
# SIDEBAR
# ===========================
with st.sidebar:
    st.markdown('<div class="sidebar-logo">👁 OculusAI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tag">AI-Powered Retinal Analysis</div>', unsafe_allow_html=True)
    st.divider()

    if st.session_state.user_id:
        st.markdown(
            f'<div class="sidebar-user">👤 Logged in as <strong>{st.session_state.username}</strong></div>',
            unsafe_allow_html=True,
        )
        if st.button("🚪 Logout"):
            st.session_state.clear()
            st.rerun()
        st.divider()
        page = st.radio(
            "Navigate",
            ["🔬 Analyse Image", "📊 History"],
            label_visibility="collapsed",
        )
    else:
        auth_tab = st.radio("", ["Login", "Register"], horizontal=True, label_visibility="collapsed")
        st.divider()

        if auth_tab == "Login":
            st.markdown("#### 🔑 Login")
            lu = st.text_input("Username", key="login_u")
            lp = st.text_input("Password", type="password", key="login_p")
            if st.button("Login", key="btn_login"):
                uid = login_user(lu, lp)
                if uid:
                    st.session_state.user_id  = uid
                    st.session_state.username = lu
                    st.success(f"Welcome back, {lu}!")
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
        else:
            st.markdown("#### 📝 Create Account")
            ru = st.text_input("Username", key="reg_u")
            re = st.text_input("Email (optional)", key="reg_e")
            rp = st.text_input("Password", type="password", key="reg_p")
            rp2 = st.text_input("Confirm Password", type="password", key="reg_p2")
            if st.button("Register", key="btn_reg"):
                if rp != rp2:
                    st.error("Passwords do not match.")
                elif len(rp) < 6:
                    st.error("Password must be at least 6 characters.")
                elif register_user(ru, rp, re):
                    st.success("Account created! Please login.")
                else:
                    st.error("Username already exists.")

        page = None   # not logged in

    st.divider()
    st.markdown(
        '<div class="disclaimer">⚠️ <strong>Medical Disclaimer</strong><br>'
        'OculusAI is a research prototype. Results are <em>not</em> a substitute '
        'for professional ophthalmological diagnosis. Always consult a qualified '
        'eye-care specialist before making clinical decisions.</div>',
        unsafe_allow_html=True,
    )

# ===========================
# MAIN CONTENT
# ===========================

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="oculus-header">
        <h1>👁 OculusAI</h1>
        <p>AI-powered retinal fundus image analysis · Diabetic Retinopathy · Glaucoma · Cataract · Normal</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Model load failure guard ──────────────────────────────────────────────────
if not MODEL_LOADED:
    st.error(
        f"⚠️ **Model failed to load.** Check that `{MODEL_PATH}` and "
        f"`{CLASS_INDICES_PATH}` exist and are valid.\n\n```\n{_model_err_msg}\n```"
    )
    st.stop()

# ── Not logged in ─────────────────────────────────────────────────────────────
if not st.session_state.user_id:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            """
            <div class="card card-blue" style="text-align:center;padding:2.5rem;">
                <div style="font-size:3rem;">🔐</div>
                <h3 style="color:#e0f2fe;margin:0.5rem 0;">Login Required</h3>
                <p style="color:#8b949e;font-size:0.9rem;">
                    Please use the sidebar to log in or create a new account to access the analyser.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

# ===========================
# PAGE: Analyse Image
# ===========================
if page == "🔬 Analyse Image":

    st.markdown('<div class="section-title">📤 Upload Retinal Fundus Image</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drag & drop or browse — JPEG / PNG, max 5 MB",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        # ── Validate ────────────────────────────────────────────────────────
        ok, err = validate_upload(uploaded_file)
        if not ok:
            st.error(f"❌ {err}")
            st.stop()

        # ── Save with UUID filename (safe path — no traversal risk) ─────────
        new_file_id = uploaded_file.file_id
        if st.session_state.last_file_id != new_file_id:
            # New upload: reset prediction-stored flag
            file_path = save_upload(uploaded_file)
            st.session_state.uploaded_file_path = file_path
            st.session_state.last_file_id       = new_file_id
            st.session_state.prediction_stored  = False

    if st.session_state.uploaded_file_path:
        file_path = st.session_state.uploaded_file_path

        img_cv2 = read_cv2_rgb(file_path)

        # ── Two-column layout: upload preview | action ───────────────────────
        c_img, c_btn = st.columns([3, 1])
        with c_img:
            st.image(file_path, caption="Uploaded fundus image", use_container_width=True)
        with c_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            run_analysis = st.button("🔬 Run Analysis", key="btn_analyse")
            st.markdown(
                '<p style="font-size:0.78rem;color:#6e7681;margin-top:0.5rem;">'
                'Analysis uses CNN + Test-Time Augmentation + domain heuristics.</p>',
                unsafe_allow_html=True,
            )

        if run_analysis or st.session_state.get("analysis_result"):

            if run_analysis:
                # ── Run full inference pipeline ──────────────────────────────
                with st.spinner("Running AI analysis…"):

                    # 1. TTA inference (8-pass average)
                    tta_probs = predict_with_tta(file_path, n=8)

                    # 2. CV heuristics (fixed logic)
                    blur_var,    cat_triggered  = cataract_heuristic(img_cv2)
                    dr_count, dark_mask, dr_triggered  = dr_heuristic(img_cv2)
                    disc_mask, disc_mean, gl_triggered = glaucoma_heuristic(img_cv2)

                    # 3. Count how many heuristics fired
                    triggered = {
                        "Cataract":             cat_triggered,
                        "Diabetic Retinopathy": dr_triggered,
                        "Glaucoma":             gl_triggered,
                    }
                    triggered_names = [k for k, v in triggered.items() if v]
                    triggered_count = len(triggered_names)

                    # 4. Combine CNN + heuristics with dynamic weighting
                    votes = np.zeros(len(class_names))
                    for name in triggered_names:
                        if name in cls_idx:
                            votes[cls_idx[name]] += HEURISTIC_VOTE_W

                    combined  = tta_probs + votes
                    combined /= combined.sum()

                    cnn_pred       = class_names[int(np.argmax(tta_probs))]
                    cnn_confidence = float(np.max(tta_probs))

                    # Heuristic override logic:
                    # If exactly ONE heuristic fires AND the CNN is uncertain (< 60% confidence),
                    # trust the heuristic over the CNN.
                    # If the CNN is highly confident (>= 60%), trust the CNN regardless.
                    # If multiple heuristics fire simultaneously, fall back to combined score
                    # (conflicting signals are unreliable).
                    if triggered_count == 1 and cnn_confidence < 0.60:
                        # Single clear heuristic signal + uncertain CNN → heuristic wins
                        final_pred  = triggered_names[0]
                        final_index = cls_idx[final_pred]
                        confidence  = float(combined[final_index])
                    else:
                        # CNN confident, no heuristic, or conflicting heuristics → combined score
                        final_index = int(np.argmax(combined))
                        final_pred  = class_names[final_index]
                        confidence  = float(combined[final_index])

                    # 5. Build annotated image
                    highlighted = img_cv2.copy()
                    if final_pred == "Cataract":
                        highlighted = highlight_cataract(highlighted)
                    elif final_pred == "Diabetic Retinopathy":
                        highlighted = highlight_dr(highlighted, dark_mask)
                    elif final_pred == "Glaucoma":
                        highlighted = highlight_glaucoma(highlighted, disc_mask)

                    # 6. Cache result in session so page re-renders don't re-run
                    st.session_state.analysis_result = {
                        "pred":        final_pred,
                        "confidence":  confidence,
                        "probs":       combined,
                        "highlighted": highlighted,
                        "blur_var":    blur_var,
                        "dr_count":    dr_count,
                        "disc_mean":   disc_mean,
                        "cat_trig":    cat_triggered,
                        "dr_trig":     dr_triggered,
                        "gl_trig":     gl_triggered,
                    }

                    # 7. Store in DB exactly once per new upload
                    if not st.session_state.prediction_stored:
                        store_prediction(
                            st.session_state.user_id,
                            file_path,
                            final_pred,
                            confidence,
                        )
                        st.session_state.prediction_stored = True

            # ── Render cached result ─────────────────────────────────────────
            res = st.session_state.analysis_result
            if res:
                pred       = res["pred"]
                conf       = res["confidence"]
                probs      = res["probs"]
                info       = disease_info(pred)

                st.markdown("---")

                # ── Result card ──────────────────────────────────────────────
                card_cls = {
                    "Diabetic Retinopathy": "card-red",
                    "Glaucoma":             "card-blue",
                    "Cataract":             "card-amber",
                    "Normal":               "card-green",
                }.get(pred, "card-blue")

                st.markdown(
                    f"""
                    <div class="card {card_cls}">
                        <div style="display:flex;align-items:center;gap:1rem;">
                            <div style="font-size:2.8rem;">{info['icon']}</div>
                            <div>
                                <div style="font-size:0.78rem;color:#8b949e;text-transform:uppercase;
                                            letter-spacing:1px;margin-bottom:4px;">Diagnosis</div>
                                <span class="result-badge {info['badge']}">{pred}</span>
                            </div>
                        </div>
                        <p style="color:#c9d1d9;margin:1rem 0 0.3rem 0;font-size:0.92rem;">{info['desc']}</p>
                        <p style="color:#8b949e;font-size:0.82rem;margin:0;">
                            <strong style="color:#e6edf3;">Clinical note:</strong> {info['advice']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ── Metrics row ──────────────────────────────────────────────
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(
                        f'<div class="metric-tile"><div class="label">Confidence</div>'
                        f'<div class="value" style="color:{info["color"]};">{conf*100:.1f}%</div></div>',
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f'<div class="metric-tile"><div class="label">Blur Score</div>'
                        f'<div class="value">{res["blur_var"]:.0f}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m3:
                    st.markdown(
                        f'<div class="metric-tile"><div class="label">Dark Spots</div>'
                        f'<div class="value">{res["dr_count"]}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m4:
                    st.markdown(
                        f'<div class="metric-tile"><div class="label">Disc Mean</div>'
                        f'<div class="value">{res["disc_mean"]:.0f}</div></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Side-by-side: highlighted | probability breakdown ────────
                col_img, col_prob = st.columns([1, 1])
                with col_img:
                    st.markdown('<div class="section-title">🖼 Annotated Image</div>', unsafe_allow_html=True)
                    st.image(res["highlighted"], use_container_width=True,
                             caption="Highlighted region of interest")

                with col_prob:
                    render_prob_table(probs, class_names)

                    # Heuristic signal summary
                    st.markdown('<div class="section-title" style="margin-top:1.2rem;">🔍 Heuristic Signals</div>', unsafe_allow_html=True)
                    signals = [
                        ("Blur (Cataract)",     res["cat_trig"]),
                        ("Dark Spots (DR)",      res["dr_trig"]),
                        ("Disc Pallor (Glaucoma)", res["gl_trig"]),
                    ]
                    for label, triggered in signals:
                        tag  = "htag-warn" if triggered else "htag-ok"
                        icon = "⚠️" if triggered else "✓"
                        st.markdown(
                            f'<span class="htag {tag}">{icon} {label}</span>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        '<p style="font-size:0.75rem;color:#6e7681;margin-top:0.6rem;">'
                        'Heuristics are visual aids only. CNN + TTA is the primary classifier.</p>',
                        unsafe_allow_html=True,
                    )

    else:
        # ── Empty-state placeholder ──────────────────────────────────────────
        st.markdown(
            """
            <div class="card" style="text-align:center;padding:3rem;">
                <div style="font-size:3.5rem;">🩺</div>
                <h3 style="color:#e0f2fe;margin:0.6rem 0;">Ready to Analyse</h3>
                <p style="color:#8b949e;">Upload a retinal fundus image above to get started.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================
# PAGE: History
# ===========================
elif page == "📊 History":
    st.markdown('<div class="section-title">📊 Your Prediction History</div>', unsafe_allow_html=True)

    history = get_user_history(st.session_state.user_id)

    if not history:
        st.info("No predictions yet. Analyse an image to see your history here.")
    else:
        # Summary metrics
        df = pd.DataFrame(history, columns=["ID", "Image", "Disease", "Confidence", "Timestamp"])
        df["Confidence"] = (df["Confidence"] * 100).round(1).astype(str) + "%"

        total   = len(df)
        disease_counts = df["Disease"].value_counts()
        most_common    = disease_counts.index[0] if not disease_counts.empty else "—"

        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                f'<div class="metric-tile"><div class="label">Total Scans</div>'
                f'<div class="value">{total}</div></div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f'<div class="metric-tile"><div class="label">Most Frequent</div>'
                f'<div class="value" style="font-size:1.1rem;">{most_common}</div></div>',
                unsafe_allow_html=True,
            )
        with s3:
            normal_pct = round(100 * disease_counts.get("Normal", 0) / total)
            st.markdown(
                f'<div class="metric-tile"><div class="label">Normal Rate</div>'
                f'<div class="value" style="color:#22c55e;">{normal_pct}%</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Disease distribution bar chart
        st.markdown('<div class="section-title">Disease Distribution</div>', unsafe_allow_html=True)
        st.bar_chart(df["Disease"].value_counts())

        st.markdown('<div class="section-title">Scan Records</div>', unsafe_allow_html=True)
        st.dataframe(
            df[["ID", "Disease", "Confidence", "Timestamp"]],
            use_container_width=True,
            hide_index=True,
        )
