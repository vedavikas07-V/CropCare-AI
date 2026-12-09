"""CropCare AI — Streamlit crop image analysis demo."""
from datetime import datetime
import json
import csv
import hashlib
import io
import shutil
import sqlite3
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import streamlit as st
import pandas as pd
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).parent
DB = ROOT / "database" / "history.sqlite"
RESNET_MODEL_URL = "https://huggingface.co/onnxmodelzoo/resnet18-v1-7/resolve/main/resnet18-v1-7.onnx"
RESNET_MODEL_SHA256 = "4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c"
try:
    from deployment_mode import SESSION_HISTORY
except ImportError:
    SESSION_HISTORY = False
LANGUAGES = ["English", "తెలుగు", "हिन्दी", "தமிழ்"]
PAGES = ["Home", "Crop Diagnosis", "Segmentation and Severity", "Multilingual Advisory", "Diagnosis History", "About Project"]
CROP_LABELS = {
    "Tomato": "Tomato",
    "Potato": "Potato",
    "Pepper,_bell": "Bell pepper",
    "Corn": "Corn",
    "Rice": "Rice",
}

ADVISORY = json.loads((ROOT / "advisory" / "disease_advisory.json").read_text(encoding="utf-8"))
ADVISORY.update(json.loads((ROOT / "advisory" / "tomato_advisory.json").read_text(encoding="utf-8")))

st.set_page_config(page_title="CropCare AI", page_icon="🌱", layout="wide")
st.markdown("""
<style>
.stApp { background: #f4fff7 !important; color: #142b1b !important; }
.block-container { max-width: 1280px; padding-top: 1.5rem; padding-bottom: 3rem; }
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] p { color: #183522 !important; font-size: 1rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #103d21 !important; font-weight: 750 !important; }
[data-testid="stSidebar"] { background: #e2ffed !important; border-right: 2px solid #b7efc9; }
[data-testid="stSidebar"] * { color: #123b23 !important; }
.hero { padding: 1.45rem 1.7rem; border-radius: 20px; background: linear-gradient(110deg,#a8f0bd,#b8f3f0 58%,#fff1a8); border: 1px solid #85dba4; margin-bottom: .8rem; box-shadow: 0 5px 18px #11552b12; }
.hero h1 { color: #103d21 !important; letter-spacing: -.03em; margin-bottom: .25rem; }
.hero p { color: #183e28 !important; margin-bottom: .2rem; font-size: 1.08rem; font-weight: 550; }
[data-testid="stMetric"] { background: #fff !important; border: 2px solid #bfe8cb; padding: 14px 16px; border-radius: 14px; box-shadow: 0 3px 12px #15572b0b; }
[data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *, [data-testid="stMetricDelta"] * { color: #153923 !important; }
div.stButton > button, div.stDownloadButton > button { border-radius: 11px; min-height: 2.8rem; background: #0b9348 !important; border: 1px solid #08773a !important; color: #fff !important; font-weight: 700; }
div.stButton > button *, div.stDownloadButton > button * { color: #fff !important; }
div.stButton > button:hover, div.stDownloadButton > button:hover { background: #08773a !important; border-color: #065c2c !important; }
[data-testid="stTabs"] button { font-weight: 700; color: #173c26 !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #08773a !important; border-bottom-color: #0b9348 !important; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] { background: #fff !important; color: #142b1b !important; border-color: #83c99a !important; }
[data-baseweb="select"] *, [data-baseweb="input"] input { color: #142b1b !important; }
[data-testid="stFileUploader"] section { background: #fff !important; border: 2px dashed #54b879 !important; border-radius: 14px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] li { color: #18291d !important; }
[data-testid="stDataFrame"] { background: #fff; }
@media (max-width: 700px) { .block-container { padding: 1rem .8rem 2rem; } .hero { padding: 1rem; } .hero h1 { font-size: 1.9rem; } }
</style>
""", unsafe_allow_html=True)


def init_db():
    if SESSION_HISTORY:
        return
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY, created_at TEXT, filename TEXT, crop TEXT,
            disease TEXT, confidence REAL, area REAL, method TEXT)""")


@st.cache_resource
def load_hog_bundle():
    import joblib
    path = ROOT / "models" / "checkpoints" / "hog_svm.joblib"
    return joblib.load(path) if path.is_file() else None


@st.cache_resource
def _load_resnet_bundle(model_path, model_stamp, model_size, classifier_path, classifier_stamp, classifier_size):
    import joblib
    net = cv2.dnn.readNetFromONNX(model_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    return net, joblib.load(classifier_path)


def resolve_resnet_model_path():
    """Use the bundled weights locally or fetch the pinned public ONNX weights in cloud."""
    bundled_path = ROOT / "models" / "checkpoints" / "resnet18-v1-7.onnx"
    if bundled_path.is_file():
        return bundled_path

    cache_path = Path(tempfile.gettempdir()) / "cropcare-resnet18-v1-7.onnx"
    if cache_path.is_file() and cache_path.stat().st_size == 46_820_737:
        return cache_path

    partial_path = cache_path.with_suffix(".onnx.download")
    request = Request(RESNET_MODEL_URL, headers={"User-Agent": "CropCare-AI/1.0"})
    try:
        with urlopen(request, timeout=180) as response, partial_path.open("wb") as destination:
            shutil.copyfileobj(response, destination)
        digest = hashlib.sha256(partial_path.read_bytes()).hexdigest()
        if digest != RESNET_MODEL_SHA256:
            partial_path.unlink(missing_ok=True)
            raise RuntimeError("Downloaded ResNet18 weights failed the SHA-256 integrity check.")
        partial_path.replace(cache_path)
        return cache_path
    except Exception as exc:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(
            "The pretrained ResNet18 weights could not be downloaded. Check the app's network access and retry."
        ) from exc


def load_resnet_bundle():
    """Reload the cached model whenever either checkpoint file changes on disk."""
    classifier_path = ROOT / "models" / "checkpoints" / "resnet18_multicrop_classifier.joblib"
    if not classifier_path.is_file():
        return None
    model_path = resolve_resnet_model_path()
    model_stat = model_path.stat()
    classifier_stat = classifier_path.stat()
    return _load_resnet_bundle(
        str(model_path), model_stat.st_mtime_ns, model_stat.st_size,
        str(classifier_path), classifier_stat.st_mtime_ns, classifier_stat.st_size,
    )


def save_history(filename, crop, disease, score, area, method):
    record = (datetime.now().isoformat(timespec="seconds"), filename, crop, disease, score, area, method)
    if SESSION_HISTORY:
        history = st.session_state.setdefault("diagnosis_history", [])
        history.insert(0, record)
        del history[500:]
        return
    with sqlite3.connect(DB) as conn:
        conn.execute(
            "INSERT INTO diagnoses(created_at,filename,crop,disease,confidence,area,method) VALUES(?,?,?,?,?,?,?)",
            record,
        )


def read_history():
    if SESSION_HISTORY:
        return list(st.session_state.get("diagnosis_history", []))
    with sqlite3.connect(DB) as conn:
        return conn.execute("SELECT created_at,filename,crop,disease,confidence,area,method FROM diagnoses ORDER BY id DESC LIMIT 500").fetchall()


def prepare(upload):
    try:
        original = Image.open(upload).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("We couldn’t read that image. Upload a valid JPG, JPEG, or PNG.") from exc
    rgb = np.asarray(original)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return original, resized, resized.astype(np.float32) / 255.0


def segment(rgb):
    """Color-threshold demonstration, not validated disease segmentation."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    leaf = cv2.inRange(hsv, np.array([25, 25, 20]), np.array([100, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_OPEN, kernel)
    suspect = cv2.inRange(hsv, np.array([5, 35, 20]), np.array([35, 255, 230]))
    suspect = cv2.bitwise_and(suspect, cv2.dilate(leaf, kernel, iterations=2))
    leaf_area = cv2.countNonZero(leaf)
    affected = cv2.countNonZero(suspect)
    percent = 100 * affected / leaf_area if leaf_area else None
    overlay = rgb.copy()
    overlay[suspect > 0] = [240, 55, 45]
    return leaf, overlay, percent


def label_text(label):
    if not label:
        return "Uncertain"
    if "___" not in label:
        return label.replace("_", " ")
    crop, condition = label.split("___", 1)
    crop = CROP_LABELS.get(crop, crop.replace("_", " ").replace(",", ""))
    return f"{crop} — {condition.replace('_', ' ')}"


def crop_for_label(label):
    prefix = label.split("___", 1)[0]
    return CROP_LABELS.get(prefix, prefix.replace("_", " ").replace(",", ""))


def supported_crops():
    resnet = load_resnet_bundle()
    if resnet is not None:
        names = resnet[1]["class_names"]
    else:
        hog = load_hog_bundle()
        names = hog["class_names"] if hog is not None else []
    present = {crop_for_label(name) for name in names if "___" in name}
    order = ["Tomato", "Potato", "Bell pepper", "Corn", "Rice"]
    return [name for name in order if name in present] + sorted(present.difference(order))


def disease_advisory(disease, language):
    if not disease:
        return ADVISORY["general"][language]
    if disease in ADVISORY and language in ADVISORY[disease]:
        return ADVISORY[disease][language]
    advice = dict(ADVISORY["general"][language])
    match = label_text(disease)
    messages = {
        "English": (f"The model’s closest match is {match}. This label is experimental and does not confirm the cause of the symptoms.", "No label-specific treatment guidance is available for this model category. Ask a local agricultural extension service to confirm the problem."),
        "తెలుగు": (f"మోడల్‌కు అత్యంత దగ్గరగా కనిపించిన వర్గం: {match}. ఇది ప్రయోగాత్మక ఫలితం మాత్రమే; లక్షణాల కారణాన్ని నిర్ధారించదు.", "ఈ మోడల్ వర్గానికి ప్రత్యేక చికిత్సా సూచనలు లేవు. సమస్యను నిర్ధారించడానికి స్థానిక వ్యవసాయ విస్తరణ అధికారిని సంప్రదించండి."),
        "हिन्दी": (f"मॉडल का सबसे निकट अनुमान: {match}। यह प्रयोगात्मक परिणाम है और लक्षणों के कारण की पुष्टि नहीं करता।", "इस मॉडल वर्ग के लिए विशेष उपचार सलाह उपलब्ध नहीं है। पुष्टि के लिए स्थानीय कृषि विस्तार सेवा से संपर्क करें।"),
        "தமிழ்": (f"மாதிரியின் மிக நெருக்கமான வகை: {match}. இது பரிசோதனை முடிவு மட்டுமே; அறிகுறிகளின் காரணத்தை உறுதி செய்யாது.", "இந்த மாதிரி வகைக்கு தனிப்பட்ட சிகிச்சை வழிகாட்டல் இல்லை. பிரச்சினையை உறுதி செய்ய உள்ளூர் வேளாண் விரிவாக்க சேவையை அணுகவும்."),
    }
    advice["symptoms"], advice["treatment"] = messages[language]
    advice["source"] = "Experimental public crop image model label; consult local agricultural extension for diagnosis."
    return advice


def available_advisory_topics():
    resnet = load_resnet_bundle()
    if resnet is not None:
        return ["general", *resnet[1]["class_names"]]
    bundle = load_hog_bundle()
    if bundle is not None:
        return ["general", *bundle["class_names"]]
    return list(ADVISORY)


def show_advisory(advice):
    columns = st.columns(2)
    fields = [("Symptoms", "symptoms"), ("Prevention", "prevention"), ("Treatment guidance", "treatment"), ("Safety warning", "safety")]
    for column, (title, key) in zip([columns[0], columns[1], columns[0], columns[1]], fields):
        with column:
            st.markdown(f"**{title}**")
            st.write(advice[key])
    st.caption("Source: " + advice["source"])


def resnet_embedding(rgb, net):
    image = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    blob = ((image - mean) / std).transpose(2, 0, 1)[None, ...]
    net.setInput(blob)
    return net.forward("resnetv15_pool1_fwd").reshape(1, -1)


def normalized_scores(values):
    values = np.asarray(values, dtype=np.float64)
    values = values - values.max()
    scores = np.exp(values)
    return scores / scores.sum()


def ensure_crop_recognizer(bundle):
    """Recover a crop head from stored multi-crop training embeddings in older checkpoints."""
    required = ("crop_classifier", "crop_names", "crop_centroids", "crop_distance_thresholds", "crop_confidence_threshold")
    if all(key in bundle for key in required):
        return bundle, False

    names = bundle.get("class_names")
    features = bundle.get("support_embeddings")
    labels = bundle.get("support_labels")
    if names is None or features is None or labels is None:
        raise RuntimeError(
            "The installed checkpoint predates crop recognition and does not contain the training features needed to recover it. "
            "Install the updated resnet18_multicrop_classifier.joblib checkpoint and restart CropCare."
        )

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if features.ndim != 2 or len(features) != len(labels) or not len(features):
        raise RuntimeError("The saved checkpoint has invalid training features, so its crop recognizer cannot be recovered.")

    from models.linear_classifier import LinearClassifier

    crop_names = sorted({name.split("___", 1)[0] for name in names if "___" in name})
    crop_to_id = {name: index for index, name in enumerate(crop_names)}
    class_to_crop = np.asarray([crop_to_id[name.split("___", 1)[0]] for name in names], dtype=np.int64)
    if labels.min() < 0 or labels.max() >= len(class_to_crop):
        raise RuntimeError("The saved checkpoint labels do not match its crop classes.")
    crop_labels = class_to_crop[labels]
    crop_classifier = LinearClassifier().fit(features, crop_labels, len(crop_names))
    crop_centroids = np.stack([features[crop_labels == crop_id].mean(axis=0) for crop_id in range(len(crop_names))])
    crop_distance_thresholds = np.asarray([
        max(float(np.quantile(np.linalg.norm(features[crop_labels == crop_id] - crop_centroids[crop_id], axis=1), .99)), 1e-6)
        for crop_id in range(len(crop_names))
    ], dtype=np.float32)

    recovered = dict(bundle)
    recovered.update({
        "crop_classifier": crop_classifier,
        "crop_names": crop_names,
        "crop_centroids": crop_centroids.astype(np.float32),
        "crop_distance_thresholds": crop_distance_thresholds,
        "crop_confidence_threshold": 0.50,
        "crop_head_source": "recovered from legacy multi-crop checkpoint",
    })
    return recovered, True


def detect_crop(rgb):
    resnet = load_resnet_bundle()
    if resnet is None:
        raise FileNotFoundError("The trained crop recognition model is not installed.")
    net, bundle = resnet
    bundle, recovered_crop_head = ensure_crop_recognizer(bundle)

    raw = resnet_embedding(rgb, net)
    embedding = bundle["scaler"].transform(raw).astype(np.float32)[0]
    logits = bundle["crop_classifier"].decision_function(embedding.reshape(1, -1))[0]
    scores = normalized_scores(logits)
    index = int(np.argmax(logits))
    crop_key = bundle["crop_names"][index]
    distance = np.linalg.norm(embedding - bundle["crop_centroids"][index])
    score = float(scores[index])
    recognized = score >= bundle["crop_confidence_threshold"] and distance <= bundle["crop_distance_thresholds"][index]
    return {
        "crop": crop_for_label(crop_key + "___"),
        "recognized": bool(recognized),
        "score": score,
        "scores": scores,
        "crop_names": bundle["crop_names"],
        "embedding": embedding,
        "distance": float(distance),
        "recovered_crop_head": recovered_crop_head,
    }


def run_classifier(rgb, normalized, selected_crop, embedding=None):
    resnet = load_resnet_bundle()
    if resnet is not None:
        net, bundle = resnet
        method_choice = st.radio(
            "Prediction method",
            ["Recommended ResNet18 classifier", "Few-shot ResNet18 prototypes"],
            horizontal=True,
            help="The recommended classifier had stronger held-out results. Few-shot mode is available for comparison.",
        )
        if embedding is None:
            raw = resnet_embedding(rgb, net)
            embedding = bundle["scaler"].transform(raw).astype(np.float32)[0]
        names = bundle["class_names"]
        class_ids = np.asarray([i for i, name in enumerate(names) if crop_for_label(name) == selected_crop], dtype=int)
        if not len(class_ids):
            raise ValueError(f"No trained {selected_crop} classes are installed.")
        if method_choice == "Recommended ResNet18 classifier":
            decision = bundle["classifier"].decision_function(embedding.reshape(1, -1))[0]
            crop_decision = decision[class_ids]
            scores = normalized_scores(crop_decision)
            local_index = int(np.argmax(crop_decision))
            index = int(class_ids[local_index])
            distance = np.linalg.norm(embedding - bundle["class_centroids"][index])
            if distance > bundle["distance_thresholds"][index]:
                return None, float(scores[local_index]), scores, [names[i] for i in class_ids], "ResNet18 uncertain / outside training range", None
            return names[index], float(scores[local_index]), scores, [names[i] for i in class_ids], "ResNet18 + trained linear classifier", None

        shot = st.select_slider("Support examples per class", [1, 5, 10], value=5)
        support, labels = bundle["support_embeddings"], bundle["support_labels"]
        centers = []
        for class_id in class_ids:
            pool = support[labels == class_id]
            if len(pool) < shot:
                raise ValueError(f"Not enough support images for {names[class_id]}.")
            centers.append(pool[:shot].mean(axis=0))
        distances = np.linalg.norm(np.stack(centers) - embedding[None, :], axis=1)
        scores = normalized_scores(-distances / (np.std(distances) + 1e-6))
        local_index = int(np.argmin(distances))
        index = int(class_ids[local_index])
        distance = np.linalg.norm(embedding - bundle["class_centroids"][index])
        if distance > bundle["distance_thresholds"][index]:
            return None, float(scores[local_index]), scores, [names[i] for i in class_ids], f"ResNet18 prototypes {shot}-shot; uncertain", None
        return names[index], float(scores[local_index]), scores, [names[i] for i in class_ids], f"ResNet18 prototypes {shot}-shot", None

    bundle = load_hog_bundle()
    if bundle is None:
        raise FileNotFoundError("No trained classifier checkpoint was found in models/checkpoints.")
    from models.hog_classifier import classify
    disease, score, scores = classify(rgb, bundle)
    names = bundle["class_names"]
    class_ids = [i for i, name in enumerate(names) if crop_for_label(name) == selected_crop]
    if not class_ids:
        raise ValueError(f"The backup classifier does not support {selected_crop}.")
    local_scores = np.asarray(scores)[class_ids]
    local_scores = local_scores / max(local_scores.sum(), 1e-9)
    index = int(np.argmax(local_scores))
    return names[class_ids[index]], float(local_scores[index]), local_scores, [names[i] for i in class_ids], "HOG fallback classifier", None


def show_prediction(disease, score, scores, class_names, comparison):
    metric, info = st.columns([1, 2])
    with metric:
        st.metric("Result", label_text(disease) if disease else "Uncertain")
        st.metric("Relative class score", f"{score:.1%}")
    with info:
        if disease is None:
            st.error("This image does not match the recognized crop’s training examples closely enough. No disease label was assigned.")
        st.caption("Scores compare this image with the recognized crop’s supported labels. They are not calibrated disease probabilities.")
        chart_data = pd.DataFrame({"Crop class": [label_text(x) for x in class_names], "Relative class score": [float(x) for x in scores]})
        st.bar_chart(chart_data, x="Crop class", y="Relative class score", horizontal=True)
        if comparison:
            st.caption(f"Supervised HOG + linear SVM comparison: **{label_text(comparison[0])}** (decision score {comparison[1]:.1%}, not calibrated).")
    st.warning("Experimental result from small public image samples. Confirm symptoms with a local agricultural expert.")


def show_segmentation(rgb):
    leaf, overlay, area = segment(rgb)
    left, right = st.columns(2)
    left.image(overlay, caption="Suspected color regions in red (experimental)", width="stretch")
    right.image(leaf, caption="Approximate leaf mask", width="stretch")
    if area is None:
        st.info("Could not isolate a plausible leaf area in this image; estimate unavailable.")
        severity = None
    else:
        severity = "Low" if area < 5 else "Moderate" if area < 15 else "High"
        x, y = st.columns(2)
        x.metric("Approximate affected area", f"{area:.1f}%")
        y.metric("Image estimate category", severity)
        st.caption("This color-based estimate is not validated lesion segmentation or disease severity. Lighting, leaf color, and background can change it.")
    return area


def show_upload_page(page, language):
    selected_crop = None
    if page == "Crop Diagnosis":
        crop_mode = st.radio(
            "How do you want to identify the crop?",
            ["Select crop manually", "Automatic plant recognition"],
            horizontal=True,
            key="crop_identification_mode",
            help="Manual selection follows the earlier workflow. Automatic mode checks the image against the crop recognizer first.",
        )
        if crop_mode == "Select crop manually":
            crop_options = supported_crops()
            if not crop_options:
                st.error("No crop labels are available. Check that the trained model checkpoint is installed.")
                return
            selected_crop = st.selectbox("Choose the crop shown in your photo", crop_options, key="selected_crop")
            st.caption("Disease screening will use labels for the crop you choose. Photos outside its training examples are reported as uncertain.")
        uploaded = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"], key="diagnosis_upload")
    else:
        crop_mode = None
        st.write("Inspect an experimental leaf mask and approximate affected area. No trained U-Net checkpoint is available.")
        uploaded = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"], key="severity_upload")
    if not uploaded:
        return
    try:
        original, resized, normalized = prepare(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        return

    first, second = st.columns(2)
    first.image(original, caption="Original image", width="stretch")
    second.image(resized, caption="RGB image resized to 224 × 224", width="stretch")
    st.caption("Image validated and normalized to floating point values from 0 to 1.")

    disease, score, method, area = None, None, "Crop not recognized", None
    if page == "Crop Diagnosis":
        detection = None
        if crop_mode == "Automatic plant recognition":
            st.subheader("Automatic plant recognition")
            try:
                detection = detect_crop(resized)
                if detection["recognized"]:
                    selected_crop = detection["crop"]
                    st.success(f"Leaf recognized as **{selected_crop}**. Crop match score: {detection['score']:.1%}.")
                    st.caption("Disease screening will use labels from this crop only. The match score is relative, not a calibrated probability.")
                else:
                    candidate = detection["crop"]
                    st.error(f"This leaf did not pass the crop match checks. Closest supported crop: **{candidate}**. Disease classification was stopped.")
                    st.caption(f"Crop match score: {detection['score']:.1%}; the image must pass both the score and image-distance checks.")
                if detection.get("recovered_crop_head"):
                    st.info("Crop recognition was restored from this older checkpoint’s saved training examples. Restart the app after installing the updated checkpoint for the calibrated crop match thresholds.")
            except Exception as exc:
                method = "Crop recognition unavailable"
                selected_crop = None
                st.error(f"Crop recognition could not run: {exc}")
        else:
            st.subheader(f"Crop selected: {selected_crop}")
            st.success(f"Disease screening is set to **{selected_crop}** and will show only its trained labels.")

        diagnosis_tab, area_tab, advisory_tab = st.tabs(["🩺 Crop condition", "🍃 Affected area", "📖 Advisory"])
        with diagnosis_tab:
            if selected_crop:
                st.subheader(f"{selected_crop} crop condition screening")
                try:
                    disease, score, scores, class_names, method, comparison = run_classifier(
                        resized, normalized, selected_crop, detection["embedding"] if detection is not None and detection["recognized"] else None
                    )
                    show_prediction(disease, score, scores, class_names, comparison)
                except Exception as exc:
                    st.error(f"The disease classifier could not run: {exc}")
            else:
                st.info("No disease result was generated because the leaf did not match a supported crop.")
        with area_tab:
            st.subheader("Segmentation and severity estimate")
            area = show_segmentation(resized)
        with advisory_tab:
            st.subheader("Guidance for this result")
            if disease:
                show_advisory(disease_advisory(disease, language))
            else:
                st.info("Crop-specific guidance is unavailable because the leaf was not recognized or no disease label was assigned.")
                show_advisory(ADVISORY["general"][language])
    else:
        area = show_segmentation(resized)

    if st.button("Save analysis to history", type="primary", key=f"save_{page}"):
        if disease:
            crop = crop_for_label(disease)
        elif page == "Crop Diagnosis" and selected_crop:
            crop = selected_crop
        elif page == "Crop Diagnosis":
            crop = "Other/unknown"
        else:
            crop = "Unspecified"
        save_history(uploaded.name, crop, disease or "Uncertain / not classified", score, area, method)
        st.success("Analysis saved to history.")


def main():
    init_db()
    try:
        resnet = load_resnet_bundle()
    except Exception as exc:
        st.error(f"The crop model could not load: {exc}")
        return
    crops = supported_crops()
    if resnet is not None:
        class_names = resnet[1]["class_names"]
    else:
        hog = load_hog_bundle()
        class_names = hog["class_names"] if hog is not None else []
    class_counts = {}
    for name in class_names:
        crop = crop_for_label(name)
        class_counts[crop] = class_counts.get(crop, 0) + 1
    with st.sidebar:
        st.title("🌱 CropCare AI")
        page = st.radio("Navigate", PAGES)
        language = st.selectbox("Advisory language", LANGUAGES)
        st.divider()
        st.caption(f"{len(crops)} supported crops · {len(class_names)} labels")

    st.markdown('<div class="hero"><h1>CropCare AI</h1><p>Automatic crop recognition and disease screening with multilingual advisory</p></div>', unsafe_allow_html=True)
    st.write("")

    if page == "Home":
        st.subheader("Recognize the plant before checking its condition")
        st.write("Upload a leaf photo. CropCare checks whether it matches a supported crop before it screens for disease.")
        a, b, c = st.columns(3)
        a.metric("Supported crops", len(crops))
        b.metric("Supported labels", len(class_names))
        c.metric("Image size", "224 × 224")
        st.write("**Supported crops:** " + ", ".join(crops) + ".")
        st.info("Crop recognition runs first. If the leaf does not pass the crop match score and image-distance checks, disease screening stops and no disease label is assigned.")
        st.markdown("**Start here**\n\n1. Open **Crop Diagnosis** and upload a clear leaf photo.\n2. Review the recognized crop or the not-recognized message.\n3. If recognized, review its condition result, area estimate, and advisory.")
    elif page in ("Crop Diagnosis", "Segmentation and Severity"):
        show_upload_page(page, language)
    elif page == "Multilingual Advisory":
        name = st.selectbox("Advisory topic", available_advisory_topics())
        st.subheader(label_text(name))
        show_advisory(disease_advisory(name, language))
    elif page == "Diagnosis History":
        rows = read_history()
        if SESSION_HISTORY:
            st.caption("History is kept only in this browser session, is not shared with other visitors, and clears when the session ends.")
        if rows:
            headers = ["Date", "File", "Crop", "Disease", "Model score", "Approx. area %", "Method"]
            st.dataframe([dict(zip(headers, row)) for row in rows], width="stretch", hide_index=True)
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(headers)
            writer.writerows(rows)
            st.download_button("Download history as CSV", data=output.getvalue(), file_name="cropcare_history.csv", mime="text/csv")
        else:
            st.info("No saved analyses yet. Save an analysis from Crop Diagnosis or Segmentation and Severity to see it here.")
    else:
        st.subheader("About this application")
        st.write("CropCare AI uses an ImageNet-pretrained ResNet18 feature extractor with a trained crop recognizer and crop-specific disease classifier. Disease screening stops when crop recognition fails its score or image-distance checks.")
        st.write("Supported labels by crop: " + ", ".join(f"{crop}: {count}" for crop, count in class_counts.items()) + ".")
        st.markdown("Training image sources: [PlantVillage dataset (CC0-1.0)](https://huggingface.co/datasets/DScomp380/plant_village) and [Paddy Doctor rice dataset (CC BY 4.0)](https://github.com/ai-agriculture-circuits-and-systems/paddy_disease_classification).")
        st.caption("Paddy Doctor attribution: Petchiammal et al. (2022), IEEE DataPort, DOI 10.21227/hz4v-af08. The local training set uses up to 100 images per label from each included class.")
        st.write("The current area visualization is experimental OpenCV color processing. A trained U-Net model is not installed. Do not use this demo as a substitute for local agricultural diagnosis.")


main()
