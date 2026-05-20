import streamlit as st
import torch
import numpy as np
import json
import os
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageClassification
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import time

# ── Config ──────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(_HERE, "checkpoint-2312")
STATE_PATH  = os.path.join(_HERE, "checkpoint-2312", "trainer_state.json")
CLASS_NAMES = ["fractured", "not fractured"]
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BEST_METRICS = {
    "AUC":       0.6811,
    "Accuracy":  0.6514,
    "F1":        0.7266,
    "Recall":    0.7805,
    "Precision": 0.6796,
}

# ── Model loading ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Chargement du modèle ResNet-50…")
def load_model():
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_PATH, ignore_mismatched_sizes=True, local_files_only=True
    )
    return model.eval().to(DEVICE)

# ── Preprocessing ────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def to_display_np(img_tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    arr  = img_tensor.permute(1, 2, 0).numpy() * std + mean
    return arr.clip(0, 1).astype(np.float32)

def to_gray_np(img_tensor):
    rgb = to_display_np(img_tensor)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return gray

# ── Inference ────────────────────────────────────────────────────────────────
def run_inference(model, img_tensor):
    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(DEVICE)).logits
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return int(np.argmax(probs)), probs

# ── EigenCAM ─────────────────────────────────────────────────────────────────
def get_last_conv(model):
    last = None
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            last = layer
    return last

class _ModelWrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        return self.m(x).logits

def run_eigencam(model, img_tensor, img_np_rgb):
    wrapper = _ModelWrapper(model)
    with EigenCAM(model=wrapper, target_layers=[get_last_conv(model)]) as cam:
        heatmap = cam(input_tensor=img_tensor.unsqueeze(0).to(DEVICE))[0]
    return show_cam_on_image(img_np_rgb, heatmap, use_rgb=True)

# ── Training history ─────────────────────────────────────────────────────────
@st.cache_data
def load_training_history():
    with open(STATE_PATH, encoding="utf-8") as f:
        state = json.load(f)
    logs = state.get("log_history", [])
    train_loss = [(e["epoch"], e["loss"])       for e in logs if "loss" in e and "eval_loss" not in e]
    eval_loss  = [(e["epoch"], e["eval_loss"])  for e in logs if "eval_loss" in e]
    eval_auc   = [(e["epoch"], e["eval_auc"])   for e in logs if "eval_auc" in e]
    eval_acc   = [(e["epoch"], e["eval_accuracy"]) for e in logs if "eval_accuracy" in e]
    return train_loss, eval_loss, eval_auc, eval_acc

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []   # list of {"name", "label", "conf", "timestamp"}

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Détecteur de fractures osseuses",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🦴 Détecteur de fractures")
    st.caption("Radiologie d'urgence — aide au diagnostic")

    st.markdown("---")
    st.subheader("Performances du modèle")
    st.caption("Évaluation sur le jeu de validation (epoch 4)")

    col_a, col_b = st.columns(2)
    col_a.metric("AUC",      f"{BEST_METRICS['AUC']:.3f}")
    col_b.metric("Accuracy", f"{BEST_METRICS['Accuracy']:.1%}")
    col_a.metric("Recall",   f"{BEST_METRICS['Recall']:.1%}")
    col_b.metric("F1",       f"{BEST_METRICS['F1']:.3f}")

    st.markdown("---")
    st.subheader("Paramètres d'analyse")
    threshold = st.slider(
        "Seuil de détection fracture",
        min_value=0.30, max_value=0.90, value=0.50, step=0.05,
        help="Si P(fracturée) ≥ seuil → verdict FRACTURE. Baisser le seuil = plus sensible (moins de faux négatifs, plus de faux positifs).",
    )
    show_cam = st.checkbox("Afficher EigenCAM", value=True)

    st.markdown("---")
    st.subheader("Infos techniques")
    st.markdown(
        "**Modèle** : ResNet-50 (HuggingFace)  \n"
        "**Fine-tuning** : Transfer learning, backbone gelé  \n"
        "**Entrainement** : 4 epochs, lr=2e-5  \n"
        "**Classes** : `fractured` (0) / `not fractured` (1)  \n"
        f"**Device** : `{DEVICE}`"
    )

    st.markdown("---")
    st.subheader("Historique de session")
    if st.session_state.history:
        for entry in reversed(st.session_state.history[-8:]):
            icon = "🔴" if entry["label"] == "fractured" else "🟢"
            st.markdown(f"{icon} **{entry['name']}** — {entry['conf']:.0%}  \n`{entry['timestamp']}`")
    else:
        st.caption("Aucune image analysée pour l'instant.")

    st.markdown("---")
    st.error(
        "⚠️ **DISCLAIMER MÉDICAL**\n\n"
        "Prototype pédagogique uniquement. Ne remplace pas le diagnostic d'un radiologue qualifié."
    )

# ══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT — TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_analyse, tab_model = st.tabs(["🔬 Analyse", "📈 À propos du modèle"])

# ─────────────────────────────────────────────────────
# TAB 1 — ANALYSE
# ─────────────────────────────────────────────────────
with tab_analyse:
    st.header("Analyse de radiographie")

    uploaded = st.file_uploader(
        "Déposer une radiographie (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        help="Image en niveaux de gris ou couleur — elle sera automatiquement convertie.",
    )

    if uploaded:
        img        = Image.open(uploaded).convert("RGB")
        img_tensor = transform(img)
        img_np_rgb = to_display_np(img_tensor)
        img_gray   = to_gray_np(img_tensor)

        model = load_model()

        t0 = time.perf_counter()
        with st.spinner("Analyse en cours…"):
            pred, probs = run_inference(model, img_tensor)
            overlay     = run_eigencam(model, img_tensor, img_np_rgb) if show_cam else None
        elapsed = time.perf_counter() - t0

        # Appliquer le seuil personnalisé
        if probs[0] >= threshold:
            verdict = "fractured"
            verdict_idx = 0
        else:
            verdict = "not fractured"
            verdict_idx = 1

        conf = probs[verdict_idx]
        is_fracture = (verdict == "fractured")

        # ── Résultat principal ──────────────────────────────────────────────
        st.markdown("---")
        if is_fracture:
            st.error(f"### 🔴 FRACTURE DÉTECTÉE\nConfiance : **{conf:.1%}**")
        else:
            st.success(f"### 🟢 AUCUNE FRACTURE DÉTECTÉE\nConfiance : **{conf:.1%}**")

        if conf < 0.65:
            st.warning(
                f"⚠️ La confiance du modèle est faible ({conf:.1%}). "
                "Une relecture par un radiologue est fortement recommandée."
            )

        # ── Images ─────────────────────────────────────────────────────────
        if show_cam and overlay is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Radiographie (niveaux de gris)")
                st.image(img_gray, use_container_width=True, clamp=True, channels="GRAY")
            with col2:
                st.subheader("Zones analysées — EigenCAM")
                st.image(overlay, use_container_width=True, clamp=True)
        else:
            st.subheader("Radiographie (niveaux de gris)")
            st.image(img_gray, use_container_width=True, clamp=True, channels="GRAY")

        # ── Distribution des probabilités ──────────────────────────────────
        st.markdown("---")
        st.subheader("Distribution des probabilités")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.metric("P(fractured)",     f"{probs[0]:.1%}")
            st.progress(float(probs[0]))
        with col_p2:
            st.metric("P(not fractured)", f"{probs[1]:.1%}")
            st.progress(float(probs[1]))

        st.caption(f"Seuil appliqué : {threshold:.0%} — Temps d'inférence : {elapsed*1000:.0f} ms — Device : {DEVICE}")

        # ── Sauvegarder dans l'historique ───────────────────────────────────
        st.session_state.history.append({
            "name":      uploaded.name,
            "label":     verdict,
            "conf":      conf,
            "timestamp": time.strftime("%H:%M:%S"),
        })

    else:
        st.info("Déposez une image à gauche pour lancer l'analyse.")

# ─────────────────────────────────────────────────────
# TAB 2 — À PROPOS DU MODÈLE
# ─────────────────────────────────────────────────────
with tab_model:
    st.header("Performances & courbes d'entraînement")

    # Métriques résumées
    st.subheader("Résultats finaux (validation, epoch 4)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("AUC",       f"{BEST_METRICS['AUC']:.4f}")
    c2.metric("Accuracy",  f"{BEST_METRICS['Accuracy']:.4f}")
    c3.metric("F1",        f"{BEST_METRICS['F1']:.4f}")
    c4.metric("Recall",    f"{BEST_METRICS['Recall']:.4f}")
    c5.metric("Precision", f"{BEST_METRICS['Precision']:.4f}")

    st.markdown("---")

    try:
        train_loss, eval_loss, eval_auc, eval_acc = load_training_history()

        # Courbe Loss
        st.subheader("Loss par epoch")
        import pandas as pd

        train_df = pd.DataFrame(train_loss, columns=["step_epoch", "Train Loss"])
        eval_df  = pd.DataFrame(eval_loss,  columns=["Epoch", "Val Loss"])

        # On aligne sur les epochs entières pour le graphique
        tl_ep = [(round(e), v) for e, v in train_loss]
        tl_agg = {}
        for ep, v in tl_ep:
            tl_agg.setdefault(ep, []).append(v)
        tl_mean = [(ep, np.mean(vals)) for ep, vals in sorted(tl_agg.items())]

        loss_data = pd.DataFrame({
            "Epoch":      [e for e, _ in eval_loss],
            "Train Loss": [v for _, v in tl_mean[:len(eval_loss)]],
            "Val Loss":   [v for _, v in eval_loss],
        }).set_index("Epoch")
        st.line_chart(loss_data)

        # Courbe AUC
        st.subheader("AUC (validation) par epoch")
        auc_data = pd.DataFrame({
            "Epoch": [e for e, _ in eval_auc],
            "AUC":   [v for _, v in eval_auc],
        }).set_index("Epoch")
        st.line_chart(auc_data)

        # Courbe Accuracy
        st.subheader("Accuracy (validation) par epoch")
        acc_data = pd.DataFrame({
            "Epoch":    [e for e, _ in eval_acc],
            "Accuracy": [v for _, v in eval_acc],
        }).set_index("Epoch")
        st.line_chart(acc_data)

    except Exception as e:
        st.warning(f"Impossible de charger l'historique d'entraînement : {e}")

    st.markdown("---")
    st.subheader("Architecture & choix de modélisation")
    st.markdown("""
| Aspect | Choix |
|--------|-------|
| **Backbone** | ResNet-50 pré-entraîné ImageNet |
| **Strategy** | Transfer learning — backbone gelé, seule la tête est entraînée |
| **Paramètres entraînés** | ~4 000 (tête de classification) |
| **Paramètres gelés** | ~23 millions (backbone) |
| **Optimizer** | AdamW, lr = 2e-5 |
| **Scheduler** | Linear warmup |
| **Batch size** | 16 |
| **Epochs** | 5 (meilleur modèle à epoch 4) |
| **Métrique de sélection** | AUC (favorise le ranking, important en médical) |
| **Explicabilité** | EigenCAM sur la dernière couche Conv2d |
| **Preprocessing** | Resize 224×224, Grayscale→3 canaux, Normalize ImageNet |
| **Augmentations** | RandomHorizontalFlip, RandomRotation(±10°), ColorJitter |
    """)

    st.subheader("Limites")
    st.info(
        "**AUC = 0.68** — le modèle est au-dessus du hasard mais reste insuffisant pour un usage clinique réel. "
        "Pistes d'amélioration : dégeler les dernières couches du backbone, augmenter le dataset, "
        "utiliser un modèle plus grand (ResNet-101, EfficientNet), ou appliquer un class weighting."
    )
