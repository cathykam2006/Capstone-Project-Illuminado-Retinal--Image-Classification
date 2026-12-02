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

st.set_page_config(page_title="Iluminado - Retinal Disease Screening", page_icon=":material/visibility:", layout="centered")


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
TEAL, INK, MUTE, LINE, SURFACE, ALERT = "#0E7C86", "#18242E", "#56636E", "#DCE3E8", "#F5F8FA", "#B42318"
st.markdown(f"""<style>
[data-testid="stMainBlockContainer"] {{ padding-top: 3.6rem; max-width: 820px; }}
.eyebrow {{ display: inline-flex; align-items: center; gap: 8px; font-size: .78rem; font-weight: 700;
           letter-spacing: .08em; text-transform: uppercase; color: {TEAL}; margin: 0 0 .35rem; }}
.hero h1 {{ font-size: clamp(1.6rem, 5vw, 2.4rem); line-height: 1.1; margin: 0; padding: 0; color: {INK}; letter-spacing: -.01em; }}
.hero .by {{ color: {MUTE}; margin: .35rem 0 .9rem; font-size: 1rem; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: .4rem; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; font-size: .84rem; font-weight: 600; color: {INK};
        background: {SURFACE}; border: 1px solid {LINE}; border-radius: 999px; padding: 4px 12px 4px 9px; }}
.chip svg {{ color: {TEAL}; flex: none; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px !important; }}
.st-key-intro_a, .st-key-intro_b {{ height: 100%; }}
h5 {{ color: {INK}; }}
.section {{ font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: {TEAL}; margin: 2rem 0 .1rem; }}
/* image source picker as a segmented control */
.st-key-source [role="radiogroup"] {{ display: inline-grid; grid-auto-flow: column; gap: 0; background: #E8EEF2;
    border-radius: 10px; padding: 3px; }}
.st-key-source [data-testid="stRadioOption"] {{ margin: 0; padding: 8px 16px; border-radius: 8px; min-height: 40px;
    display: flex; align-items: center; cursor: pointer; }}
.st-key-source [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
.st-key-source [data-testid="stRadioOption"][data-selected="true"] {{ background: #fff; box-shadow: 0 1px 3px #18242E26; }}
.st-key-source [data-testid="stRadioOption"][data-selected="true"] p {{ color: {TEAL}; font-weight: 700; }}
.st-key-source [data-testid="stRadioOption"][data-focus-visible="true"] {{ outline: 2px solid {TEAL}; }}
[data-testid="stImage"] img {{ border-radius: 12px; }}
.heatkey {{ margin: -.3rem 0 0; font-size: .8rem; color: {MUTE}; }}
.heatkey .grad {{ height: 8px; border-radius: 4px; margin: 4px 0 2px;
    background: linear-gradient(90deg, #00007F, #0000FF, #00FFFF, #7FFF7F, #FFFF00, #FF7F00, #FF0000, #7F0000); }}
.heatkey .ends {{ display: flex; justify-content: space-between; }}
/* result cards */
.result {{ border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; margin: .4rem 0 .6rem; background: #fff; }}
.result .top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; }}
.result .lbl {{ font-weight: 600; color: {INK}; }}
.result .lbl small {{ color: {MUTE}; font-weight: 500; }}
.result .pct {{ font-size: 2.6rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; color: {INK}; }}
.result.cond .pct {{ font-size: 1.5rem; }}
.meter {{ position: relative; height: 12px; border-radius: 6px; background: #E8EEF2; margin: 12px 0 6px; }}
.meter .fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 6px; background: {TEAL}; }}
.meter.hi .fill {{ background: {ALERT}; }}
.meter .th {{ position: absolute; top: -5px; bottom: -5px; width: 2px; background: {INK}; border-radius: 1px; }}
.meter .th::after {{ content: ""; position: absolute; top: -5px; left: -4px; border: 5px solid transparent; border-top-color: {INK}; }}
.scale {{ position: relative; height: 1.3em; font-size: .8rem; color: {MUTE}; }}
.scale span {{ position: absolute; top: 0; white-space: nowrap; }}
.scale .s0 {{ left: 0; }} .scale .s1 {{ right: 0; }}
.scale .sth {{ transform: translateX(-50%); color: {INK}; font-weight: 600; }}
.badge {{ display: inline-flex; align-items: center; gap: 5px; font-size: .8rem; font-weight: 700; padding: 3px 10px;
         border-radius: 999px; white-space: nowrap; }}
.badge.hi {{ color: {ALERT}; background: #FEF3F2; border: 1px solid #FECDCA; }}
.badge.lo {{ color: #067647; background: #ECFDF3; border: 1px solid #ABEFC6; }}
.notice {{ display: flex; gap: 10px; align-items: flex-start; font-size: .88rem; color: {MUTE}; background: {SURFACE};
          border: 1px solid {LINE}; border-radius: 12px; padding: 12px 14px; }}
.notice svg {{ flex: none; margin-top: 2px; color: {MUTE}; }}
section[data-testid="stSidebar"] h2 {{ font-size: 1.05rem; }}
[data-testid="stDeployButton"] {{ display: none; }}
</style>""", unsafe_allow_html=True)

ICON = {
    "eye": "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><path d='M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z'/><circle cx='12' cy='12' r='3'/></svg>",
    "lock": "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><rect x='4' y='11' width='16' height='10' rx='2'/><path d='M8 11V7a4 4 0 0 1 8 0v4'/></svg>",
    "map": "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><circle cx='12' cy='12' r='9'/><circle cx='12' cy='12' r='4'/><circle cx='12' cy='12' r='.5' fill='currentColor'/></svg>",
    "check": "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><path d='M20 6 9 17l-5-5'/></svg>",
    "flag": "<svg width='13' height='13' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><path d='M4 22V4'/><path d='M4 4h13l-2 4 2 4H4'/></svg>",
    "info": "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><circle cx='12' cy='12' r='10'/><path d='M12 16v-4M12 8h.01'/></svg>",
}


def meter(p: float, threshold: float, label: str) -> str:
    """Probability bar with the screening threshold marked, readable without colour alone."""
    p = min(max(p, 0.0), 1.0)
    hi = p >= threshold
    return (f"<div class='meter{' hi' if hi else ''}' role='img' aria-label='{label}: {p:.0%}, "
            f"screening threshold {threshold:.0%}'><div class='fill' style='width:{p * 100:.1f}%'></div>"
            f"<div class='th' style='left:calc({threshold * 100:.1f}% - 1px)'></div></div>"
            f"<div class='scale'><span class='s0'>0%</span><span class='sth' style='left:clamp(5.5rem, {threshold * 100:.1f}%, calc(100% - 5.5rem))'>"
            f"Threshold {threshold:.0%}</span><span class='s1'>100%</span></div>")


st.markdown(
    "<div class='hero'><p class='eyebrow'>" + ICON["eye"] + "Research prototype · Retinal screening</p>"
    "<h1>Iluminado - Retinal Disease Screening</h1>"
    "<p class='by'>Created by Cathy Kam</p>"
    "<div class='chips'>"
    f"<span class='chip'>{ICON['map']}Heatmap shows where the model looked</span>"
    f"<span class='chip'>{ICON['check']}Scored on images it never trained on</span>"
    f"<span class='chip'>{ICON['lock']}Images are not saved</span>"
    "</div></div>",
    unsafe_allow_html=True,
)

intro_a, intro_b = st.columns(2)
with intro_a.container(border=True, key="intro_a"):
    st.markdown("""
##### What this dashboard is for
Iluminado reads a **retinal fundus photograph** (a picture of the back of the eye) and estimates:
- the **probability that the eye shows signs of retinal disease**, and
- whether it shows signs of three specific conditions: **diabetic retinopathy**, **media haze** and **optic disc cupping**.

A heatmap shows **which part of the retina drove the prediction**, so the result can be checked rather than taken on trust.
""")
with intro_b.container(border=True, key="intro_b"):
    st.markdown("""
##### What I want to achieve
The WHO estimates that at least 1 billion people live with vision impairment that could have been prevented or has yet to be addressed, often because there are too few eye specialists. Fundus photos can be taken by trained non-specialists with portable cameras. My goal is a **low-cost first screening step** that helps decide **who should see an ophthalmologist first**, so scarce specialist time goes to the people who need it most. I also wanted it to be **honest about its limits**: every number below comes from images the model never saw during training.
""")

bin_cfg, bin_model = load_model("binary")
ml_cfg, ml_model = load_model("multilabel")

if bin_model is None and ml_model is None:
    st.error("No models found in `models/`. Run `python scripts/convert_tflite.py` after exporting the trained models.")
    st.stop()

with st.sidebar:
    st.header("About the models")
    if bin_cfg:
        st.markdown(f"**Disease risk:** EfficientNet-B0, test AUC {bin_cfg['test_auc']:.3f}. "
                    f"Threshold set for {bin_cfg['threshold_rule']}.")
    if ml_cfg:
        st.markdown(f"**Disease type (DR / MH / ODC):** EfficientNet-B0, test macro AUC {ml_cfg['test_macro_auc']:.3f}.")
    st.markdown("Data: [RFMiD](https://www.mdpi.com/2306-5729/6/2/14), three fundus cameras, 2009-2020.")
    st.header("Uploads")
    st.markdown(f"- **One image at a time**, up to **{MAX_UPLOAD_MB} MB**\n"
                "- Formats: JPG, PNG or TIFF\n"
                f"- Larger photos are shrunk to {MAX_SIDE_PX} px on the longest side before analysis\n"
                "- Images are processed in memory only and are **not saved**")

st.markdown("<p class='section'>Try it</p>", unsafe_allow_html=True)
st.subheader("Screen an image")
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
                                type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=False)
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

if bin_model is not None:
    probs, cams = run(bin_model, img)
    p = float(probs[0])
    if show_cam:
        col2.image(overlay(img, cams[..., 0]), caption="Heatmap: red = most influential for the disease-risk score", width="stretch")
        col2.markdown("<div class='heatkey' aria-hidden='true'><div class='grad'></div>"
                      "<div class='ends'><span>Less influence</span><span>More influence</span></div></div>",
                      unsafe_allow_html=True)
    st.markdown("<p class='section'>Results</p>", unsafe_allow_html=True)
    st.subheader("Disease risk")
    hi = p >= bin_cfg["threshold"]
    badge = (f"<span class='badge hi'>{ICON['flag']}Flag for review</span>" if hi
             else f"<span class='badge lo'>{ICON['check']}Below threshold</span>")
    st.markdown(f"<div class='result'><div class='top'><span class='lbl'>Estimated probability of retinal disease</span>"
                f"{badge}</div><div class='pct'>{p:.0%}</div>"
                f"{meter(p, bin_cfg['threshold'], 'Estimated probability of retinal disease')}</div>",
                unsafe_allow_html=True)
    if hi:
        st.error(f"**Above the screening threshold ({bin_cfg['threshold']:.0%}).** In a screening setting this image would be flagged for review by an ophthalmologist.")
    else:
        st.success(f"**Below the screening threshold ({bin_cfg['threshold']:.0%}).** No disease pattern detected by the model. This does not rule out eye disease.")

if ml_model is not None:
    probs, _ = run(ml_model, img)
    st.subheader("Specific conditions")
    st.caption("Each condition is assessed independently; an eye can have more than one.")
    for j, (label, pj) in enumerate(zip(ml_cfg["labels"], probs)):
        pj, th = float(pj), ml_cfg["thresholds"][j]
        badge = (f"<span class='badge hi'>{ICON['flag']}Above threshold</span>" if pj >= th
                 else f"<span class='badge lo'>{ICON['check']}Below threshold</span>")
        name = DISEASE_NAMES.get(label, label)
        st.markdown(f"<div class='result cond'><div class='top'><span class='lbl'>{name} <small>({label})</small></span>"
                    f"<span style='display:flex;gap:10px;align-items:center'>{badge}<span class='pct'>{pj:.0%}</span></span></div>"
                    f"{meter(pj, th, name)}</div>", unsafe_allow_html=True)
    st.caption("The model only checks these three conditions; RFMiD labels 45, so other diseases are not assessed here.")

st.divider()
st.markdown(f"<div class='notice'>{ICON['info']}<span>Research prototype trained on 3,200 public images (RFMiD); "
            "not clinically validated or a medical device.</span></div>", unsafe_allow_html=True)
