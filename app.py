"""
app.py — PneumoScan  ·  Chest X-Ray Pneumonia Detection
─────────────────────────────────────────────────────────
Full Streamlit app with Firebase integration:
  • Authentication  – email/password login & signup
  • Firestore       – saves every prediction result
  • Cloud Storage   – stores the uploaded X-ray images

Run:
    streamlit run app.py
"""

# ── Standard library
import io
import uuid
import datetime

# ── Third-party
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm

# ── Firebase
from firebase_config import db, bucket
from firebase_admin import auth as fb_auth
import requests                          # used for email/password REST sign-in


# ═══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="PneumoScan — Chest X-Ray AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0d1117; }
[data-testid="stSidebar"]          { background: #161b22; border-right: 1px solid #30363d; }
h1, h2, h3 { color: #e6edf3 !important; }

.verdict-card {
    padding: 1.4rem 1.6rem;
    border-radius: 12px;
    margin-bottom: 1rem;
    text-align: center;
}
.card-normal    { background: rgba(34,197,94,0.1);  border: 1.5px solid rgba(34,197,94,0.35); }
.card-pneumonia { background: rgba(244,63,94,0.1);  border: 1.5px solid rgba(244,63,94,0.35); }
.big-label      { font-size: 2rem; font-weight: 800; margin-bottom: .3rem; }
.label-normal   { color: #22c55e; }
.label-pneumonia{ color: #f43f5e; }

.hist-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 6px 10px; border-radius: 8px; margin-bottom: 6px;
    background: #0d1117; border: 1px solid #30363d;
    font-size: 12px;
}
.hist-normal   { border-left: 3px solid #22c55e; }
.hist-pneumonia{ border-left: 3px solid #f43f5e; }

.warn-box {
    background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.3);
    border-radius: 8px; padding: 10px 14px; font-size: 12px;
    color: #fbbf24; margin-top: .8rem;
}
[data-testid="stFileUploader"] {
    border: 1.5px dashed #30363d !important;
    border-radius: 12px !important;
    background: #161b22 !important;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS  (must match training notebook exactly)
# ═══════════════════════════════════════════════════════════════
IMG_SIZE = 224
CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODEL_PATH = r"C:\Users\User\Desktop\Chest X-Ray Pneumonia Detection\pneumo_scan\models\resnet50_best.pth"

# ── Firebase REST API key (for email/password sign-in via HTTP)
# Find it: Project Settings → General → Web API Key
FIREBASE_API_KEY = "AIzaSyCTaXYI0Mo6QmREmSn9brqIyKJDgsr3wEQ"


# ═══════════════════════════════════════════════════════════════
#  MODEL  (identical architecture to training notebook)
# ═══════════════════════════════════════════════════════════════
def build_model(num_classes: int = 2) -> nn.Module:
    model = models.resnet50(weights=None)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    in_feats = model.fc.in_features          # 2048
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_feats, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )
    return model


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    try:
        ckpt = torch.load(MODEL_PATH, map_location=device)
        # Handle both full-checkpoint and plain state-dict saves
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)
    except FileNotFoundError:
        st.error(
            f"Model not found at `{MODEL_PATH}`. Update MODEL_PATH in app.py.")
        st.stop()
    model.to(device).eval()
    return model, device


# ═══════════════════════════════════════════════════════════════
#  PREPROCESSING
# ═══════════════════════════════════════════════════════════════
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ═══════════════════════════════════════════════════════════════
#  GRAD-CAM
# ═══════════════════════════════════════════════════════════════
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach())
        )
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach())
        )

    def generate(self, tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        self.model.zero_grad()
        out = self.model(tensor)
        if class_idx is None:
            class_idx = out.argmax(dim=1).item()
        out[0, class_idx].backward()
        pooled = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((pooled * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        mn, mx = cam.min(), cam.max()
        return (cam - mn) / (mx - mn + 1e-8)


def overlay_heatmap(pil_img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    img = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE))
                   ).astype(np.float32) / 255.0
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    heat = mpl_cm.jet(cam)[:, :, :3]
    out = np.clip(alpha * heat + (1 - alpha) * img, 0, 1)
    return (out * 255).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════
#  PREDICTION
# ═══════════════════════════════════════════════════════════════
def predict(pil_img: Image.Image, model: nn.Module, device: torch.device) -> dict:
    tensor = eval_tf(pil_img).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    with torch.enable_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)[0]
        idx = probs.argmax().item()

    label = CLASSES[idx]
    confidence = probs[idx].item()
    normal_prob = probs[0].item()
    pneumo_prob = probs[1].item()

    gradcam = GradCAM(model, model.layer4[-1])
    cam = gradcam.generate(tensor, class_idx=idx)
    heatmap = overlay_heatmap(pil_img, cam)

    return {
        "label":       label,
        "confidence":  confidence,
        "normal_prob": normal_prob,
        "pneumo_prob": pneumo_prob,
        "heatmap":     heatmap,
        "cam_raw":     cam,
    }


# ═══════════════════════════════════════════════════════════════
#  FIREBASE — AUTHENTICATION
# ═══════════════════════════════════════════════════════════════
def firebase_signup(email: str, password: str) -> dict:
    """Create a new Firebase user and return {uid, email} or raise."""
    user = fb_auth.create_user(email=email, password=password)
    return {"uid": user.uid, "email": user.email}


def firebase_login(email: str, password: str) -> dict:
    """
    Sign in with email/password via Firebase REST API.
    Returns {uid, email} on success or raises on failure.
    The Admin SDK has no sign-in method, so we use the REST endpoint.
    """
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={FIREBASE_API_KEY}"
    resp = requests.post(
        url, json={"email": email, "password": password, "returnSecureToken": True})
    data = resp.json()
    if "error" in data:
        raise ValueError(data["error"].get("message", "Login failed"))
    return {"uid": data["localId"], "email": data["email"]}


# ═══════════════════════════════════════════════════════════════
#  FIREBASE — STORAGE  (upload X-ray image)
# ═══════════════════════════════════════════════════════════════
def upload_xray(pil_img: Image.Image, user_uid: str) -> tuple[str, str]:
    """
    Upload the X-ray JPEG to Firebase Storage.
    Path pattern: xrays/{uid}/{scan_id}.jpg
    Returns (public_url, scan_id).
    """
    scan_id = str(uuid.uuid4())[:8]
    path = f"xrays/{user_uid}/{scan_id}.jpg"
    blob = bucket.blob(path)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    blob.upload_from_file(buf, content_type="image/jpeg")
    blob.make_public()

    return blob.public_url, scan_id


# ═══════════════════════════════════════════════════════════════
#  FIREBASE — FIRESTORE  (save & fetch predictions)
# ═══════════════════════════════════════════════════════════════
def save_prediction(
    user_uid:    str,
    label:       str,
    confidence:  float,
    normal_prob: float,
    pneumo_prob: float,
    image_url:   str,
    scan_id:     str,
) -> None:
    """
    Write one prediction document to the 'predictions' Firestore collection.

    Document structure:
    {
        uid:         "abc123",          ← Firebase user UID
        label:       "PNEUMONIA",       ← predicted class
        confidence:  91.4,              ← % confidence in predicted class
        normal_prob: 8.6,               ← % probability NORMAL
        pneumo_prob: 91.4,              ← % probability PNEUMONIA
        image_url:   "https://...",     ← public Storage URL
        timestamp:   "2025-05-23T...",  ← UTC ISO string
    }
    """
    db.collection("predictions").document(scan_id).set({
        "uid":         user_uid,
        "label":       label,
        "confidence":  round(confidence * 100, 2),
        "normal_prob": round(normal_prob * 100, 2),
        "pneumo_prob": round(pneumo_prob * 100, 2),
        "image_url":   image_url,
        "timestamp":   datetime.datetime.utcnow().isoformat(),
    })


def get_history(user_uid: str, limit: int = 8) -> list[dict]:
    """
    Fetch the last `limit` scans for this user from Firestore,
    ordered newest-first.
    """
    docs = (
        db.collection("predictions")
          .where("uid", "==", user_uid)
          .order_by("timestamp", direction="DESCENDING")
          .limit(limit)
          .stream()
    )
    return [d.to_dict() for d in docs]


def delete_prediction(scan_id: str) -> None:
    """Delete a single prediction document from Firestore."""
    db.collection("predictions").document(scan_id).delete()


# ═══════════════════════════════════════════════════════════════
#  SESSION STATE  (persists across Streamlit reruns)
# ═══════════════════════════════════════════════════════════════
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_uid" not in st.session_state:
    st.session_state.user_uid = None
if "user_email" not in st.session_state:
    st.session_state.user_email = None
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "Login"


# ═══════════════════════════════════════════════════════════════
#  AUTH SCREEN  (shown when not logged in)
# ═══════════════════════════════════════════════════════════════
def show_auth_screen():
    st.markdown("# 🫁 PneumoScan")
    st.markdown("Sign in to save your scan history to the cloud.")
    st.markdown("---")

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        mode = st.radio("", ["Login", "Sign up"],
                        horizontal=True, label_visibility="collapsed")
        st.session_state.auth_mode = mode

        email = st.text_input("Email",    placeholder="you@example.com")
        password = st.text_input(
            "Password", type="password", placeholder="••••••••")

        if st.button("Login" if mode == "Login" else "Create account", use_container_width=True):
            if not email or not password:
                st.warning("Please enter both email and password.")
                return
            try:
                if mode == "Login":
                    user = firebase_login(email, password)
                else:
                    user = firebase_signup(email, password)
                    st.success("Account created! You are now logged in.")

                st.session_state.logged_in = True
                st.session_state.user_uid = user["uid"]
                st.session_state.user_email = user["email"]
                st.rerun()

            except Exception as e:
                err = str(e)
                if "EMAIL_NOT_FOUND" in err or "INVALID_PASSWORD" in err:
                    st.error("Incorrect email or password.")
                elif "EMAIL_EXISTS" in err:
                    st.error("This email is already registered. Try logging in.")
                elif "WEAK_PASSWORD" in err:
                    st.error("Password must be at least 6 characters.")
                else:
                    st.error(f"Error: {err}")

        st.markdown("""
        <div class="warn-box">
        ⚠️ For research & educational use only. Not a certified medical device.
        Always consult a licensed radiologist for clinical decisions.
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  SIDEBAR  (shown when logged in)
# ═══════════════════════════════════════════════════════════════
def show_sidebar(model, device):
    with st.sidebar:
        # ── User info
        st.markdown(f"### 🫁 PneumoScan")
        st.markdown(f"**{st.session_state.user_email}**")
        if st.button("Log out", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_uid = None
            st.session_state.user_email = None
            st.rerun()

        st.markdown("---")

        # ── Model info
        st.markdown("**Model**")
        st.code("ResNet-50 · Transfer Learning", language=None)
        st.markdown("**Layers fine-tuned**")
        st.code("layer4 + custom FC head", language=None)
        st.markdown("**Input size**")
        st.code(f"{IMG_SIZE}×{IMG_SIZE} RGB", language=None)

        # ── Test set metrics
        st.markdown("---")
        st.markdown("**Test set performance**")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy",  "94.2%")
        c2.metric("AUC-ROC",   "0.961")
        c1.metric("F1 Score",  "0.944")
        c2.metric("Device",    str(device).upper())

        st.markdown("---")

        # ── Scan history from Firestore
        st.markdown("**Recent scans** *(from Firebase)*")
        try:
            history = get_history(st.session_state.user_uid, limit=8)
            if not history:
                st.caption("No scans yet. Upload an X-ray to get started.")
            else:
                for scan in history:
                    cls = scan.get("label", "?")
                    conf = scan.get("confidence", 0)
                    ts = scan.get("timestamp", "")[:10]
                    card_cls = "hist-pneumonia" if cls == "PNEUMONIA" else "hist-normal"
                    color = "#f43f5e" if cls == "PNEUMONIA" else "#22c55e"
                    st.markdown(
                        f'<div class="hist-item {card_cls}">'
                        f'<span style="color:{color};font-weight:600">{cls}</span>'
                        f'<span style="color:#8b949e">{conf:.1f}% · {ts}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
        except Exception as e:
            st.caption(f"Could not load history: {e}")

        st.markdown("---")
        st.markdown("""
        <div class="warn-box">
        ⚠️ Research & educational use only. Not a certified medical device.
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  MAIN APP  (shown when logged in)
# ═══════════════════════════════════════════════════════════════
def show_main_app(model, device):
    st.markdown("# 🫁 Chest X-Ray Pneumonia Detection")
    st.markdown(
        "Upload a chest X-ray — ResNet-50 classifies it and highlights "
        "regions of interest using **Grad-CAM**. Every scan is saved to your Firebase account."
    )
    st.markdown("---")

    uploaded = st.file_uploader(
        "Drop your chest X-ray here",
        type=["jpg", "jpeg", "png"],
        help="PA (posteroanterior) view recommended.",
    )

    if uploaded is None:
        st.info("👆 Upload a chest X-ray image above to get started.")
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.markdown("**1️⃣ Upload**\n\nDrop a JPEG/PNG chest X-ray image.")
        c2.markdown(
            "**2️⃣ Analyse**\n\nResNet-50 classifies NORMAL vs PNEUMONIA.")
        c3.markdown(
            "**3️⃣ History**\n\nEvery scan is saved to Firebase automatically.")
        return

    # ── Load image
    pil_img = Image.open(uploaded).convert("RGB")

    col_img, col_result = st.columns([1, 1], gap="large")

    # ── Left: uploaded image
    with col_img:
        st.markdown("### Uploaded X-Ray")
        st.image(pil_img, use_container_width=True, caption=uploaded.name)
        st.caption(
            f"{pil_img.size[0]}×{pil_img.size[1]} px  ·  {uploaded.size/1024:.1f} KB")

    # ── Right: prediction result
    with col_result:
        st.markdown("### Analysis")
        with st.spinner("Running inference…"):
            result = predict(pil_img, model, device)

        label = result["label"]
        confidence = result["confidence"]
        norm_p = result["normal_prob"]
        pneu_p = result["pneumo_prob"]

        card_cls = "card-normal" if label == "NORMAL" else "card-pneumonia"
        label_cls = "label-normal" if label == "NORMAL" else "label-pneumonia"
        icon = "✅" if label == "NORMAL" else "⚠️"

        st.markdown(
            f'<div class="verdict-card {card_cls}">'
            f'<div class="big-label {label_cls}">{icon} {label}</div>'
            f'<div style="color:#8b949e">Confidence: '
            f'<strong style="color:#e6edf3">{confidence*100:.1f}%</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Class probabilities**")
        st.markdown("🟢 NORMAL")
        st.progress(float(norm_p), text=f"{norm_p*100:.1f}%")
        st.markdown("🔴 PNEUMONIA")
        st.progress(float(pneu_p), text=f"{pneu_p*100:.1f}%")

        # ── Save to Firebase
        with st.spinner("Saving to Firebase…"):
            try:
                image_url, scan_id = upload_xray(
                    pil_img, st.session_state.user_uid)
                save_prediction(
                    user_uid=st.session_state.user_uid,
                    label=label,
                    confidence=confidence,
                    normal_prob=norm_p,
                    pneumo_prob=pneu_p,
                    image_url=image_url,
                    scan_id=scan_id,
                )
                st.success(f"✅ Scan saved to Firebase  (ID: `{scan_id}`)")
            except Exception as e:
                st.warning(f"Firebase save failed: {e}")

    # ── Grad-CAM section
    st.markdown("---")
    st.markdown("### 🔥 Grad-CAM Attention Map")
    st.caption(
        "Red/yellow regions = areas the model focused on most when making its prediction.")

    gc1, gc2, gc3 = st.columns(3)
    with gc1:
        st.markdown("**Original**")
        st.image(pil_img.resize((IMG_SIZE, IMG_SIZE)),
                 use_container_width=True)
    with gc2:
        st.markdown("**Overlay**")
        st.image(result["heatmap"], use_container_width=True)
    with gc3:
        st.markdown("**Heatmap**")
        cam_colored = (mpl_cm.jet(result["cam_raw"])[
                       :, :, :3] * 255).astype(np.uint8)
        st.image(cam_colored, use_container_width=True)

    # ── Probability bar chart
    st.markdown("---")
    st.markdown("### 📊 Prediction Breakdown")

    fig, ax = plt.subplots(figsize=(6, 2.4))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#161b22")
    bars = ax.barh(
        CLASSES,
        [norm_p * 100, pneu_p * 100],
        color=["#22c55e", "#f43f5e"],
        height=0.42,
        edgecolor="none",
    )
    ax.set_xlim(0, 120)
    ax.set_xlabel("Probability (%)", color="#8b949e", fontsize=11)
    ax.tick_params(colors="#8b949e")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#30363d")
    for bar, val in zip(bars, [norm_p * 100, pneu_p * 100]):
        ax.text(
            val + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", color="#e6edf3", fontsize=12, fontweight="bold",
        )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Download Grad-CAM
    st.markdown("---")
    buf = io.BytesIO()
    Image.fromarray(result["heatmap"]).save(buf, format="PNG")
    st.download_button(
        label="⬇️  Download Grad-CAM image",
        data=buf.getvalue(),
        file_name=f"gradcam_{uploaded.name}",
        mime="image/png",
    )


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    show_auth_screen()
else:
    model, device = load_model()
    show_sidebar(model, device)
    show_main_app(model, device)
