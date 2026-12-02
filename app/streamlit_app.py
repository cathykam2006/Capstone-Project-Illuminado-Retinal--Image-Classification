"""Iluminado - Retinal Disease Screening (Streamlit demo).

Run from the repo root:  streamlit run app/streamlit_app.py

Runs the trained models with the lightweight TensorFlow Lite runtime (ai-edge-litert)
instead of full TensorFlow, which keeps memory well inside free-hosting limits.
The .tflite files are made from the trained Keras models by scripts/convert_tflite.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_DIR = ROOT / "models"
SAMPLE_DIR = Path(__file__).resolve().parent / "samples"

from iluminado.data import preprocess_image  # noqa: E402  (same preprocessing as training)

MAX_UPLOAD_MB = 20            # also set in .streamlit/config.toml (server.maxUploadSize)
MAX_SIDE_PX = 2048            # larger photos are shrunk first; the model only sees 384 x 384
Image.MAX_IMAGE_PIXELS = 50_000_000   # refuse absurdly large images (about 7000 x 7000)
DISEASE_NAMES = {"DR": "Diabetic retinopathy", "MH": "Media haze", "ODC": "Optic disc cupping"}

st.set_page_config(page_title="Iluminado - Retinal Disease Screening", page_icon=":material/visibility:", layout="wide",
                   initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Loading models…")
def load_model(task: str):
    """Return (config, TFLite signature runner) or (None, None) if this task isn't deployed."""
    cfg_path = MODEL_DIR / f"{task}_ensemble.json"
    if not cfg_path.exists():
        return None, None
    cfg = json.loads(cfg_path.read_text())
    tflite = MODEL_DIR / cfg.get("tflite", "")
    if not cfg.get("tflite") or not tflite.exists():
        return None, None
    from ai_edge_litert.interpreter import Interpreter

    runner = Interpreter(model_path=str(tflite), num_threads=2).get_signature_runner()
    return cfg, runner


def run(runner, img: np.ndarray):
    """Probabilities (n,) and heatmaps (h, w, n) for one 0-255 image."""
    out = runner(image=img[None].astype(np.float32))
    probs = next(v for v in out.values() if v.ndim == 2)[0]
    cams = next(v for v in out.values() if v.ndim == 4)[0]
    return probs, cams


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a heatmap (red = most influential) onto the image."""
    import matplotlib

    cam = np.asarray(Image.fromarray(cam.astype(np.float32)).resize(img.shape[1::-1], Image.BILINEAR))
    cam = cam / (cam.max() + 1e-8)
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    return np.clip((1 - alpha) * img + alpha * heat, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------- page
# Design tokens
NAVY, NAVY2, TEAL, TEAL_LT = "#0B1C26", "#0F3442", "#0E7C86", "#5CC8C2"
INK, MUTE, LINE, SURFACE, ALERT, OK = "#14212B", "#5B6873", "#E1E7EC", "#F6F8FA", "#B42318", "#067647"

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp [data-baseweb="select"] div {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: #FBFCFD; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1200px; padding: 1.75rem 1.5rem 3rem; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDeployButton"], [data-testid="stAppDeployButton"], [data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {{ display: none; }}

/* ---------- hero band ---------- */
.hero {{ position: relative; overflow: hidden; border-radius: 20px; padding: 34px 36px 30px; color: #fff;
        background: radial-gradient(520px 320px at 92% 10%, #1B6E78 0%, transparent 60%),
                    radial-gradient(380px 260px at 78% 120%, #7A3A1A55 0%, transparent 70%),
                    linear-gradient(135deg, {NAVY} 0%, {NAVY2} 100%); }}
.hero .ring {{ position: absolute; right: -60px; top: -60px; width: 300px; height: 300px; border-radius: 50%;
              border: 1px solid #ffffff14; box-shadow: 0 0 0 40px #ffffff07, 0 0 0 80px #ffffff05; pointer-events: none; }}
.hero .tag {{ display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 600; letter-spacing: .08em;
             text-transform: uppercase; color: {TEAL_LT}; background: #5CC8C214; border: 1px solid #5CC8C240;
             border-radius: 999px; padding: 5px 12px; }}
.stApp .hero h1 {{ color: #fff !important; font-size: clamp(26px, 4vw, 44px) !important; font-weight: 800; letter-spacing: -.02em; line-height: 1.08;
           margin: 16px 0 8px; padding: 0; }}
.stApp .hero h1 [data-heading-text] {{ color: #fff !important; }}
.stApp .hero h1 [data-heading-text] > span {{ color: #9FB3BF !important; font-weight: 600; }}
.hero [data-testid="stHeaderActionElements"], .sec [data-testid="stHeaderActionElements"] {{ display: none; }}
.stApp .hero p.sub {{ color: #C4D1D9; font-size: 17px !important; line-height: 1.55; max-width: 62ch; margin: 0; }}
.stApp .hero p.by {{ color: #8FA3AF; font-size: 14px !important; margin: 14px 0 0; }}
.hero .by b {{ color: #E6EEF2; font-weight: 600; }}
.stats {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 26px; max-width: 760px; }}
.stat {{ background: #ffffff0D; border: 1px solid #ffffff1F; border-radius: 14px; padding: 14px 16px; }}
.stat b {{ display: block; font-size: 28px; font-weight: 700; letter-spacing: -.01em; color: #fff; font-variant-numeric: tabular-nums; }}
.stat span {{ font-size: 13px; color: #A9BBC6; line-height: 1.35; display: block; margin-top: 2px; }}
@media (max-width: 640px) {{ .hero {{ padding: 24px 18px 20px; }} .stats {{ gap: 8px; margin-top: 20px; }}
  .stat {{ padding: 10px 10px; }} .stat b {{ font-size: 21px; }} .stat span {{ font-size: 11.5px; }} .stat span br {{ display: none; }}
  .stApp .hero p.sub {{ font-size: 15.5px !important; }}
  .cond-h {{ flex-direction: column; align-items: flex-start; gap: 2px; }}
  .verdict .pct {{ font-size: 42px; }}
  .st-key-source [data-testid="stRadioOption"] {{ padding: 8px 6px; }}
  .st-key-panel_in, .st-key-panel_out {{ padding: 18px 16px 14px; }} }}

/* ---------- panels ---------- */
.st-key-panel_in, .st-key-panel_out {{ background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 22px 22px 18px;
    box-shadow: 0 1px 2px #14212B0A, 0 8px 24px #14212B0A; }}
.ph {{ display: flex; align-items: center; gap: 10px; margin: 0 0 14px; }}
.ph .n {{ width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; font-size: 13px; font-weight: 700;
         background: #E6F4F4; color: {TEAL}; flex: none; }}
.ph h3 {{ font-size: 18px; font-weight: 700; margin: 0; padding: 0; color: {INK}; letter-spacing: -.01em; }}
.ph small {{ margin-left: auto; color: {MUTE}; font-size: 13px; }}
.st-key-source [role="radiogroup"] {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0; width: 100%; background: #EEF2F5;
    border-radius: 11px; padding: 4px; }}
.st-key-source [data-testid="stRadioOption"] {{ margin: 0; padding: 8px 12px; border-radius: 8px; min-height: 40px; display: flex;
    align-items: center; justify-content: center; cursor: pointer; }}
.st-key-source [role="radiogroup"] > div {{ display: flex; }}
.st-key-source [data-testid="stRadioOption"] {{ flex: 1; }}
.st-key-source [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
.st-key-source [data-testid="stRadioOption"][data-selected="true"] {{ background: #fff; box-shadow: 0 1px 3px #14212B26; }}
.st-key-source [data-testid="stRadioOption"] p {{ font-weight: 500; font-size: 14px; }}
.st-key-source [data-testid="stRadioOption"][data-selected="true"] p {{ color: {INK}; font-weight: 700; }}
.st-key-source [data-testid="stRadioOption"][data-focus-visible="true"] {{ outline: 2px solid {TEAL}; }}
.st-key-source [data-testid="stWidgetLabel"] {{ display: none; }}
[data-testid="stImage"] img {{ border-radius: 14px; background: #000; }}
[data-testid="stImageCaption"], [data-testid="caption"] {{ color: {MUTE}; }}
.heatkey {{ margin: 2px 0 0; font-size: 12px; color: {MUTE}; }}
.heatkey .grad {{ height: 6px; border-radius: 3px; margin: 2px 0 3px;
    background: linear-gradient(90deg, #00007F, #0000FF, #00FFFF, #7FFF7F, #FFFF00, #FF7F00, #FF0000, #7F0000); }}
.heatkey .ends {{ display: flex; justify-content: space-between; }}

/* ---------- drag-and-drop area ---------- */
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] {{
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; text-align: center;
  min-height: 250px; padding: 30px 20px; border: 2px dashed #8CCFCB; border-radius: 16px; background: #F3FAFA;
  cursor: pointer; transition: border-color .15s, background-color .15s, box-shadow .15s; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"]::before {{
  content: "Drag and drop a fundus photo here"; display: block; padding-top: 70px; font-size: 17px; font-weight: 700;
  color: {INK}; background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' fill='none'%3E%3Ccircle cx='24' cy='24' r='23' fill='%23E3F3F3'/%3E%3Cpath d='M24 31V17m0 0-6 6m6-6 6 6' stroke='%230E7C86' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3Cpath d='M15 33h18' stroke='%230E7C86' stroke-width='2.6' stroke-linecap='round'/%3E%3C/svg%3E") center top / 58px 58px no-repeat; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span::before {{
  content: "or"; display: block; font-size: 13px; color: {MUTE}; margin-bottom: 8px; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span > button {{
  background: {TEAL}; color: #fff; border-color: {TEAL}; border-radius: 10px; min-height: 42px; padding: 0 18px; font-weight: 600; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span > button p,
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span > button [data-testid="stIconMaterial"] {{ color: #fff; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span > button:hover {{ background: #0B6870; border-color: #0B6870; }}
/* the whole area opens the file picker: stretch the Upload button's hit area over the zone */
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] {{ position: relative; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span > button,
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span {{ position: static; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"] > span > button::after {{ content: ""; position: absolute; inset: 0; border-radius: 16px; }}
/* once a photo is in: a compact zone that still accepts a new photo by drag and drop */
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"]) {{ min-height: 0; padding: 18px 16px; cursor: default; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::before {{ content: "Drop a new photo here to replace it";
  padding-top: 0; background: none; font-size: 14px; font-weight: 600; color: {MUTE}; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzoneInstructions"] {{ margin: 2px 0 0; color: {MUTE}; font-size: 13px; }}
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"]:hover,
.st-key-fundus_upload [data-testid="stFileUploaderDropzone"]:focus-within {{
  border-color: {TEAL}; border-style: solid; background: #E9F6F6; box-shadow: 0 0 0 4px #0E7C861A; }}
.st-key-fundus_upload [data-testid="stWidgetLabel"] p {{ font-weight: 600; }}
@media (max-width: 640px) {{ .st-key-fundus_upload [data-testid="stFileUploaderDropzone"] {{ min-height: 210px; }}
  .st-key-fundus_upload [data-testid="stFileUploaderDropzone"]::before {{ content: "Drop a fundus photo here"; }} }}

/* ---------- results ---------- */
.empty {{ text-align: center; padding: 48px 18px; color: {MUTE}; border: 1.5px dashed {LINE}; border-radius: 14px; background: {SURFACE}; }}
.empty svg {{ color: #9AAAB5; margin-bottom: 8px; }}
.empty b {{ display: block; color: {INK}; font-size: 16px; margin-bottom: 4px; }}
.verdict {{ border-radius: 16px; padding: 18px 20px; border: 1px solid; }}
.verdict.hi {{ background: #FEF6F5; border-color: #F7C9C4; }}
.verdict.lo {{ background: #F1FAF5; border-color: #B7E4C8; }}
.verdict .row1 {{ display: flex; align-items: center; gap: 10px; }}
.verdict .ic {{ width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; flex: none; color: #fff; }}
.verdict.hi .ic {{ background: {ALERT}; }} .verdict.lo .ic {{ background: {OK}; }}
.verdict .t {{ font-weight: 700; font-size: 17px; color: {INK}; line-height: 1.25; }}
.verdict .row2 {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; margin-top: 16px; }}
.verdict .lab {{ font-size: 13px; color: {MUTE}; font-weight: 500; }}
.verdict .pct {{ font-size: 52px; line-height: .95; font-weight: 800; letter-spacing: -.03em; color: {INK}; font-variant-numeric: tabular-nums; }}
.stApp .verdict p.msg {{ margin: 12px 0 0; font-size: 14px !important; line-height: 1.55; color: #33424D; }}
.meter {{ position: relative; height: 10px; border-radius: 5px; background: #14212B14; margin: 14px 0 6px; }}
.meter .fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 5px; background: {TEAL}; }}
.meter.hi .fill {{ background: {ALERT}; }}
.meter .th {{ position: absolute; top: -4px; bottom: -4px; width: 2px; background: {INK}; border-radius: 1px; }}
.scale {{ position: relative; height: 1.3em; font-size: 12px; color: {MUTE}; }}
.scale span {{ position: absolute; top: 0; white-space: nowrap; }}
.scale .s0 {{ left: 0; }} .scale .s1 {{ right: 0; }}
.scale .sth {{ transform: translateX(-50%); color: {INK}; font-weight: 600; }}
.cond-h {{ display: flex; align-items: baseline; justify-content: space-between; margin: 22px 0 4px; }}
.cond-h h4 {{ font-size: 15px; font-weight: 700; margin: 0; padding: 0; color: {INK}; }}
.cond-h small {{ color: {MUTE}; font-size: 12px; }}
.cond {{ padding: 12px 0 10px; border-top: 1px solid {LINE}; }}
.cond .top {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}
.cond .nm {{ font-weight: 600; color: {INK}; font-size: 15px; }}
.cond .nm small {{ color: {MUTE}; font-weight: 500; margin-left: 4px; }}
.cond .rt {{ display: flex; align-items: center; gap: 10px; }}
.cond .pc {{ font-weight: 700; font-size: 18px; min-width: 3ch; text-align: right; font-variant-numeric: tabular-nums; color: {INK}; }}
.cond .meter {{ height: 6px; margin: 10px 0 4px; }}
.badge {{ display: inline-flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600; padding: 3px 9px;
         border-radius: 999px; white-space: nowrap; }}
.badge.hi {{ color: {ALERT}; background: #FEF3F2; border: 1px solid #FECDCA; }}
.badge.lo {{ color: {OK}; background: #ECFDF3; border: 1px solid #ABEFC6; }}
.stApp p.fine {{ font-size: 12.5px !important; color: {MUTE}; line-height: 1.5; margin: 10px 0 0; }}

/* ---------- about ---------- */
.sec {{ display: flex; align-items: baseline; gap: 14px; margin: 44px 0 14px; }}
.stApp .sec h2, .stApp .sec h2 [data-heading-text] {{ font-size: 26px !important; line-height: 1.2; font-weight: 800 !important; letter-spacing: -.02em; margin: 0; padding: 0; color: {INK}; }}
.sec span {{ color: {MUTE}; font-size: 14px; }}
.st-key-about_a, .st-key-about_b, .st-key-about_c {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px;
    padding: 20px 22px 8px; height: 100%; }}
.st-key-about_a h5, .st-key-about_b h5, .st-key-about_c h5 {{ font-size: 16px; font-weight: 700; color: {INK}; }}
.st-key-about_a p, .st-key-about_b p, .st-key-about_c p, .st-key-about_a li, .st-key-about_b li, .st-key-about_c li {{
    font-size: 14.5px; line-height: 1.6; color: #33424D; }}
.notice {{ display: flex; gap: 10px; align-items: flex-start; font-size: 13.5px; color: {MUTE}; background: {SURFACE};
          border: 1px solid {LINE}; border-radius: 12px; padding: 12px 16px; margin-top: 28px; }}
.notice svg {{ flex: none; margin-top: 2px; }}
</style>""", unsafe_allow_html=True)

SVG = lambda body, size=18, sw=2: (f"<svg width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
                                   f"stroke-width='{sw}' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{body}</svg>")
ICON = {
    "eye": SVG("<path d='M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z'/><circle cx='12' cy='12' r='3'/>", 15),
    "flag": SVG("<path d='M4 22V4'/><path d='M4 4h13l-2 4 2 4H4'/>", 18, 2.2),
    "check": SVG("<path d='M20 6 9 17l-5-5'/>", 18, 2.4),
    "flag_s": SVG("<path d='M4 22V4'/><path d='M4 4h13l-2 4 2 4H4'/>", 12, 2.4),
    "check_s": SVG("<path d='M20 6 9 17l-5-5'/>", 12, 2.6),
    "scan": SVG("<path d='M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2'/>"
                "<circle cx='12' cy='12' r='3.5'/>", 40, 1.6),
    "info": SVG("<circle cx='12' cy='12' r='10'/><path d='M12 16v-4M12 8h.01'/>", 16),
}


def meter(p: float, threshold: float, label: str) -> str:
    """Probability bar with the screening threshold marked (readable without colour alone)."""
    p = min(max(p, 0.0), 1.0)
    return (f"<div class='meter{' hi' if p >= threshold else ''}' role='img' aria-label='{label}: {p:.0%}, "
            f"screening threshold {threshold:.0%}'><div class='fill' style='width:{p * 100:.1f}%'></div>"
            f"<div class='th' style='left:calc({threshold * 100:.1f}% - 1px)'></div></div>"
            f"<div class='scale'><span class='s0'>0%</span><span class='sth' style='left:clamp(4.5rem, {threshold * 100:.1f}%, "
            f"calc(100% - 4.5rem))'>Threshold {threshold:.0%}</span><span class='s1'>100%</span></div>")


bin_cfg, bin_model = load_model("binary")
ml_cfg, ml_model = load_model("multilabel")

# ---- hero
stats = []
if bin_cfg:
    stats.append(f"<div class='stat'><b>{bin_cfg['test_auc']:.3f}</b><span>Test AUC, disease risk<br>EfficientNet-B0</span></div>")
if ml_cfg:
    stats.append(f"<div class='stat'><b>{ml_cfg['test_macro_auc']:.3f}</b><span>Test macro AUC, three conditions<br>(DR / MH / ODC)</span></div>")
stats.append("<div class='stat'><b>3,200</b><span>Public training images<br>RFMiD, three fundus cameras</span></div>")
st.markdown(
    "<div class='hero'><div class='ring'></div>"
    f"<span class='tag'>{ICON['eye']}Research prototype · Retinal screening</span>"
    "<h1>Iluminado <span>- Retinal Disease Screening</span></h1>"
    "<p class='sub'>Reads a retinal fundus photograph, estimates the probability of retinal disease and of three specific "
    "conditions, and shows which part of the retina drove the prediction.</p>"
    "<p class='by'>Created by <b>Cathy Kam</b></p>"
    f"<div class='stats'>{''.join(stats)}</div></div>",
    unsafe_allow_html=True,
)

if bin_model is None and ml_model is None:
    st.error("No models found in `models/`. Run `python scripts/convert_tflite.py` after exporting the trained models.")
    st.stop()

st.write("")
left, right = st.columns([1, 1.05], gap="large")
panel_in = left.container(key="panel_in")
panel_out = right.container(key="panel_out")
panel_out.markdown("<div class='ph'><span class='n'>2</span><h3>Screening result</h3></div>", unsafe_allow_html=True)
result_slot = panel_out.empty()
result_slot.markdown(f"<div class='empty'>{ICON['scan']}<b>No image yet</b>Choose a sample or upload a fundus photo "
                     "to see the screening result here.</div>", unsafe_allow_html=True)

# The project story sits below the tool. It is drawn now, into a slot placed below the panels,
# so it still shows when the app stops early to wait for an upload.
with st.container():
    st.markdown("<div class='sec'><h2>About the project</h2><span>Why it exists and how it was built</span></div>",
                unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3, gap="medium")
    with a1.container(key="about_a"):
        st.markdown("""
    ##### What this dashboard is for
    Iluminado reads a **retinal fundus photograph** (a picture of the back of the eye) and estimates:
    - the **probability that the eye shows signs of retinal disease**, and
    - whether it shows signs of three specific conditions: **diabetic retinopathy**, **media haze** and **optic disc cupping**.
    
    A heatmap shows **which part of the retina drove the prediction**, so the result can be checked rather than taken on trust.
    """)
    with a2.container(key="about_b"):
        st.markdown("""
    ##### What I want to achieve
    The WHO estimates that at least 1 billion people live with vision impairment that could have been prevented or has yet to be addressed, often because there are too few eye specialists. Fundus photos can be taken by trained non-specialists with portable cameras. My goal is a **low-cost first screening step** that helps decide **who should see an ophthalmologist first**, so scarce specialist time goes to the people who need it most. I also wanted it to be **honest about its limits**: every number on this page comes from images the model never saw during training.
    """)
    with a3.container(key="about_c"):
        st.markdown("##### About the models")
        if bin_cfg:
            st.markdown(f"**Disease risk:** EfficientNet-B0, test AUC {bin_cfg['test_auc']:.3f}. "
                        f"Threshold set for {bin_cfg['threshold_rule']}.")
        if ml_cfg:
            st.markdown(f"**Disease type (DR / MH / ODC):** EfficientNet-B0, test macro AUC {ml_cfg['test_macro_auc']:.3f}.")
        st.markdown("Data: [RFMiD](https://www.mdpi.com/2306-5729/6/2/14), three fundus cameras, 2009-2020.")
        st.markdown("##### Uploads")
        st.markdown(f"- **One image at a time**, up to **{MAX_UPLOAD_MB} MB**\n"
                    "- Formats: JPG, PNG or TIFF\n"
                    f"- Larger photos are shrunk to {MAX_SIDE_PX} px on the longest side before analysis\n"
                    "- Images are processed in memory only and are **not saved**")
    
    st.markdown(f"<div class='notice'>{ICON['info']}<span>Research prototype trained on 3,200 public images (RFMiD); "
                "not clinically validated or a medical device.</span></div>", unsafe_allow_html=True)

with panel_in:
    st.markdown("<div class='ph'><span class='n'>1</span><h3>Choose an image</h3></div>", unsafe_allow_html=True)
    samples = sorted(SAMPLE_DIR.glob("*.jpg")) if SAMPLE_DIR.exists() else []
    source = st.radio("Image", ["Try a sample image", "Upload my own"] if samples else ["Upload my own"], horizontal=True,
                      key="source")

    if source == "Try a sample image":
        label = lambda p: p.stem.rsplit("_test", 1)[0].replace("_", " ").capitalize() + f" (test image {p.stem.rsplit('_test', 1)[-1]})"
        choice = st.selectbox("Sample from the RFMiD test set (not used in training)", samples, format_func=label)
        raw = Image.open(choice).convert("RGB")
        st.caption("Sample images: RFMiD test set (Pachade et al., 2021). The label in the name is the experts' diagnosis.")
    else:
        st.info(f"**Upload limit: one image, up to {MAX_UPLOAD_MB} MB** (JPG, PNG or TIFF). "
                "Please upload a retinal fundus photograph; other kinds of photos will still get a score, but it will be meaningless.")
        uploaded = st.file_uploader(f"Upload a retinal fundus photograph (max {MAX_UPLOAD_MB} MB)",
                                    type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=False,
                                    key="fundus_upload")
        if uploaded is None:
            st.stop()
        if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"That file is {uploaded.size / 1024 / 1024:.1f} MB. The limit is {MAX_UPLOAD_MB} MB; please upload a smaller image.")
            st.stop()
        try:
            raw = Image.open(uploaded)
            raw.draft("RGB", (MAX_SIDE_PX, MAX_SIDE_PX))      # fast, low-memory decoding for large JPEGs
            raw = raw.convert("RGB")
        except Image.DecompressionBombError:
            st.error("That image has too many pixels to process safely. Please upload a smaller version (under about 7000 x 7000 px).")
            st.stop()
        except (UnidentifiedImageError, OSError):
            st.error("That file couldn't be read as an image. Please upload a JPG, PNG or TIFF.")
            st.stop()

    raw.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
    size = (bin_cfg or ml_cfg)["img_size"]
    img = preprocess_image(raw, size)
    show_cam = st.toggle("Show where the model looked (heatmap)", value=True)

    col1, col2 = st.columns(2)
    col1.image(img.astype("uint8"), caption="Cropped and resized input", width="stretch")

with result_slot.container():
    if bin_model is not None:
        probs, cams = run(bin_model, img)
        p = float(probs[0])
        if show_cam:
            col2.image(overlay(img, cams[..., 0]), caption="Heatmap: red = most influential for the disease-risk score", width="stretch")
            col2.markdown("<div class='heatkey' aria-hidden='true'><div class='grad'></div>"
                          "<div class='ends'><span>Less influence</span><span>More influence</span></div></div>",
                          unsafe_allow_html=True)
        th = bin_cfg["threshold"]
        if p >= th:
            kind, icon, title = "hi", ICON["flag"], "Flagged for review"
            msg = (f"<b>Above the screening threshold ({th:.0%}).</b> In a screening setting this image would be flagged "
                   "for review by an ophthalmologist.")
        else:
            kind, icon, title = "lo", ICON["check"], "Below the screening threshold"
            msg = (f"<b>Below the screening threshold ({th:.0%}).</b> No disease pattern detected by the model. "
                   "This does not rule out eye disease.")
        st.markdown(
            f"<div class='verdict {kind}' role='status'><div class='row1'><span class='ic'>{icon}</span>"
            f"<span class='t'>{title}</span></div>"
            f"<div class='row2'><div><div class='lab'>Disease risk</div><div class='lab'>Estimated probability of retinal disease</div></div>"
            f"<div class='pct'>{p:.0%}</div></div>"
            f"{meter(p, th, 'Estimated probability of retinal disease')}<p class='msg'>{msg}</p></div>",
            unsafe_allow_html=True)

    if ml_model is not None:
        probs, _ = run(ml_model, img)
        rows = []
        for j, (label, pj) in enumerate(zip(ml_cfg["labels"], probs)):
            pj, th = float(pj), ml_cfg["thresholds"][j]
            badge = (f"<span class='badge hi'>{ICON['flag_s']}Above threshold</span>" if pj >= th
                     else f"<span class='badge lo'>{ICON['check_s']}Below threshold</span>")
            name = DISEASE_NAMES.get(label, label)
            rows.append(f"<div class='cond'><div class='top'><span class='nm'>{name}<small>{label}</small></span>"
                        f"<span class='rt'>{badge}<span class='pc'>{pj:.0%}</span></span></div>{meter(pj, th, name)}</div>")
        st.markdown("<div class='cond-h'><h4>Specific conditions</h4>"
                    "<small>Each condition is assessed independently; an eye can have more than one.</small></div>"
                    + "".join(rows)
                    + "<p class='fine'>The model only checks these three conditions; RFMiD labels 45, so other diseases are "
                      "not assessed here.</p>", unsafe_allow_html=True)

