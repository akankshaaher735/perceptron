"""
Perceptra AI - Machine Learning Web Application
------------------------------------------------
Loads the existing, already-trained `perceptron2.pkl` model (no retraining)
and predicts whether a student profile is "Placed" or "Not Placed".

What the model file contains (inspected, not assumed):
  * Model type : scikit-learn Perceptron (binary classifier), saved with scikit-learn 1.6.1
  * Inputs     : 8 numeric features, in this order:
                 education_level, cgpa, internships, projects,
                 programming_languages, certifications, experience_years, skills_score
  * Classes    : 1 = Placed, 0 = Not Placed
  * No encoder / scaler / pipeline is stored in the file, so values are sent
    to the model exactly as numbers. The only categorical column
    (education_level) is shown as names in the UI and converted to its
    number by EDUCATION_LEVELS below.
  * A Perceptron has no predict_proba(), so NO confidence percentage is shown.

!! IMPORTANT - check EDUCATION_LEVELS (section 1) !!
The model file does not store which number means which education level.
Edit that list so every "code" is the number used for that education level
when the model was trained.

Run locally :  python app.py
Render start:  gunicorn app:app
"""

import json
import logging
import math
import os
import pickle
import warnings

import numpy as np
from flask import Flask, Response, jsonify, request

# --------------------------------------------------------------------------
# 1. Configuration  (edit here if your training data used different values)
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "perceptron2.pkl")

# Categorical column: what the user SEES (name) -> what the model RECEIVES (code).
# >>> Please confirm these codes match your training data. <<<
EDUCATION_LEVELS = [
    {"id": "high_school", "name": "High School", "icon": "🏫", "code": 0},
    {"id": "diploma", "name": "Diploma", "icon": "📘", "code": 1},
    {"id": "bachelors", "name": "Bachelor's", "icon": "🎓", "code": 2},
    {"id": "masters", "name": "Master's", "icon": "📚", "code": 3},
    {"id": "phd", "name": "PhD", "icon": "🔬", "code": 4},
]

# Input fields, in the order they are shown. "key" MUST match the model's feature name.
#   kind "category" -> shown as choices      kind "int" -> whole numbers
#   kind "float"    -> decimals allowed
FIELDS = [
    {"key": "education_level", "label": "Education Level", "icon": "🎓", "section": "Education",
     "kind": "category", "options": EDUCATION_LEVELS},
    {"key": "cgpa", "label": "CGPA", "icon": "📈", "section": "Academics",
     "kind": "float", "min": 0, "max": 10, "step": 0.01, "slider_step": 0.1},
    {"key": "internships", "label": "Internships", "icon": "💼", "section": "Experience",
     "kind": "int", "min": 0, "max": 5, "step": 1, "slider_step": 1},
    {"key": "projects", "label": "Projects", "icon": "🛠️", "section": "Experience",
     "kind": "int", "min": 0, "max": 10, "step": 1, "slider_step": 1},
    {"key": "experience_years", "label": "Experience (years)", "icon": "⏳", "section": "Experience",
     "kind": "float", "min": 0, "max": 5, "step": 0.1, "slider_step": 0.5},
    {"key": "programming_languages", "label": "Programming Languages", "icon": "💻", "section": "Skills",
     "kind": "int", "min": 0, "max": 5, "step": 1, "slider_step": 1},
    {"key": "certifications", "label": "Certifications", "icon": "🏅", "section": "Skills",
     "kind": "int", "min": 0, "max": 10, "step": 1, "slider_step": 1},
    {"key": "skills_score", "label": "Skills Score", "icon": "🧠", "section": "Skills",
     "kind": "float", "min": 2, "max": 38.5, "step": 0.1, "slider_step": 0.5},
]
FIELD_BY_KEY = {f["key"]: f for f in FIELDS}

# Meaningful names for the model's numeric output classes.
CLASS_INFO = {
    1: {"key": "placed", "name": "Placed"},
    0: {"key": "not_placed", "name": "Not Placed"},
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("perceptra")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024   # requests are tiny

# --------------------------------------------------------------------------
# 2. Model loading (safe: the app still starts if the file is missing/broken)
# --------------------------------------------------------------------------
model = None
model_error = None                                   # friendly reason if loading fails
feature_order = [f["key"] for f in FIELDS]


def load_model():
    """Load perceptron2.pkl with pickle and check it matches our input fields."""
    global model, model_error, feature_order

    if not os.path.exists(MODEL_PATH):
        model_error = "The model file 'perceptron2.pkl' was not found on the server."
        log.error(model_error)
        return

    try:
        with open(MODEL_PATH, "rb") as file:
            loaded = pickle.load(file)
    except Exception as exc:  # noqa: BLE001 - catch any loading problem
        model_error = "The model file could not be loaded. It may be corrupted or incompatible."
        log.error("Model loading failed: %s", exc)
        return

    if not hasattr(loaded, "predict"):
        model_error = "The loaded file is not a valid prediction model."
        log.error(model_error)
        return

    # Use the exact feature order the model was trained with.
    names = getattr(loaded, "feature_names_in_", None)
    if names is not None:
        names = [str(n) for n in names]
        if sorted(names) != sorted(FIELD_BY_KEY):
            model_error = "The model's input features do not match this application."
            log.error("Model features %s do not match expected %s", names, list(FIELD_BY_KEY))
            return
        feature_order = names
    elif getattr(loaded, "n_features_in_", len(FIELDS)) != len(FIELDS):
        model_error = "The model's number of input features does not match this application."
        log.error(model_error)
        return

    model = loaded
    log.info("Model loaded: %s | features=%s | classes=%s",
             type(model).__name__, feature_order, list(getattr(model, "classes_", [])))


load_model()

# --------------------------------------------------------------------------
# 3. Input validation
# --------------------------------------------------------------------------


def parse_number(raw, field):
    """Validate one numeric field. Raises ValueError with a friendly message."""
    label, low, high = field["label"], field["min"], field["max"]
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        raise ValueError(f"Please enter {label}.")
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a number.")
    try:
        if isinstance(raw, str):
            raw = raw.strip().replace(",", ".")      # allow "8,5" as 8.5
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a valid number.") from None
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{label} must be a valid number.")
    if value < low or value > high:
        raise ValueError(f"{label} must be between {low:g} and {high:g}.")
    if field["kind"] == "int" and not float(value).is_integer():
        raise ValueError(f"{label} must be a whole number.")
    return int(value) if field["kind"] == "int" else value


def parse_category(raw, field):
    """Validate a categorical field and return the matching option."""
    label = field["label"]
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        raise ValueError(f"Please choose {label}.")
    if not isinstance(raw, str):
        raise ValueError(f"{label} is not valid. Please choose one of the options.")
    for option in field["options"]:
        if raw.strip() == option["id"]:
            return option
    raise ValueError(f"{label} is not valid. Please choose one of the options.")


def extract_inputs(payload):
    """Validate every field. Returns {key: value-or-option}."""
    values = {}
    for field in FIELDS:
        raw = payload.get(field["key"])
        if field["kind"] == "category":
            values[field["key"]] = parse_category(raw, field)
        else:
            values[field["key"]] = parse_number(raw, field)
    return values


# --------------------------------------------------------------------------
# 4. Prediction
# --------------------------------------------------------------------------


def predict(values):
    """Run the loaded model on validated values and return a result dict."""
    row = []
    for name in feature_order:                         # the model's own order
        value = values[name]
        row.append(value["code"] if FIELD_BY_KEY[name]["kind"] == "category" else value)
    features = np.array([row], dtype=float)

    with warnings.catch_warnings():
        # The model was trained on named columns; we pass a plain array in the
        # same order, so this harmless scikit-learn notice is silenced.
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        raw_label = model.predict(features)[0]

    try:
        label = int(raw_label)
    except (TypeError, ValueError):
        label = raw_label

    info = CLASS_INFO.get(label)
    if info is None:       # a class we were not told about -> show it honestly
        info = {"key": "unknown", "name": f"Class {label}"}

    # "Your input" recap shown on the result card (category shown by NAME).
    recap = []
    for field in FIELDS:
        value = values[field["key"]]
        if field["kind"] == "category":
            shown = f'{value["icon"]} {value["name"]}'
        else:
            shown = f'{value:g} / {field["max"]:g}'
        recap.append({"label": field["label"], "icon": field["icon"], "value": shown})

    return {"category": info["name"], "category_key": info["key"], "inputs": recap}


# --------------------------------------------------------------------------
# 5. Routes & error handling
# --------------------------------------------------------------------------
@app.route("/")
def home():
    # Send the field setup to the page (the model codes are never sent).
    public_fields = []
    for f in FIELDS:
        item = {k: v for k, v in f.items() if k != "options"}
        if f["kind"] == "category":
            item["options"] = [{"id": o["id"], "name": o["name"], "icon": o["icon"]} for o in f["options"]]
        public_fields.append(item)
    page = PAGE.replace("/*__CONFIG__*/null", json.dumps(public_fields))
    return Response(page, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict_route():
    if model is None:
        return jsonify({"error": f"{model_error or 'The model is not available.'} Please try again later."}), 503

    payload = request.get_json(silent=True)
    if payload is None and request.form:
        payload = request.form.to_dict()
    if not isinstance(payload, dict):
        return jsonify({"error": "Unexpected input format. Please fill in the form and try again."}), 400

    try:
        values = extract_inputs(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        return jsonify(predict(values))
    except Exception as exc:  # noqa: BLE001
        log.exception("Prediction failed: %s", exc)
        return jsonify({"error": "Sorry, the prediction could not be completed. Please try again."}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok" if model is not None else "model_unavailable", "app": "Perceptra AI"})


def friendly_error(message, code):
    """Friendly JSON error (Python tracebacks are never shown to users)."""
    return jsonify({"error": message}), code


@app.errorhandler(404)
def not_found(_):
    return friendly_error("That page does not exist. Please go back to the home page.", 404)


@app.errorhandler(405)
def not_allowed(_):
    return friendly_error("That action is not allowed here.", 405)


@app.errorhandler(413)
def too_large(_):
    return friendly_error("The submitted data is too large.", 413)


@app.errorhandler(Exception)
def server_error(exc):
    code = getattr(exc, "code", 500)
    if not isinstance(code, int) or code < 400:
        code = 500
    if code >= 500:
        log.exception("Unhandled server error: %s", exc)
        return friendly_error("Something went wrong on our side. Please try again in a moment.", 500)
    return friendly_error("The request could not be processed.", code)


# --------------------------------------------------------------------------
# 6. Front-end (single page: HTML + CSS + JavaScript)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Perceptra AI - Placement Prediction</title>
<meta name="description" content="Perceptra AI predicts placement outcome from education, CGPA, experience and skills using a trained Perceptron model.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%8C%BF%3C/text%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Fraunces:opsz,wght@9..144,700;9..144,800&display=swap" rel="stylesheet">
<style>
:root{
  --sage:#7B9268;       /* deep sage green: buttons & headings */
  --leaf:#9CB687;       /* soft pastel green: accents */
  --sun:#F2F098;        /* pastel yellow: glow & gradients */
  --cream:#FBF9CA;      /* creamy yellow: background & cards */
  --ink:#33402b;
  --ink-soft:#5f7050;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  font-family:'Nunito',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  color:var(--ink);min-height:100vh;position:relative;overflow-x:hidden;
  background:linear-gradient(135deg,#FBF9CA 0%,#F2F098 28%,#FBF9CA 52%,#9CB687 100%);
  background-size:300% 300%;animation:bgFlow 20s ease infinite;
}
@keyframes bgFlow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

/* ---------- decorative layer ---------- */
.nature{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.orb{position:absolute;border-radius:50%;filter:blur(55px);opacity:.55;animation:drift 16s ease-in-out infinite}
.o1{width:360px;height:360px;background:#F2F098;top:-110px;right:-90px}
.o2{width:320px;height:320px;background:#9CB687;bottom:-110px;left:-80px;animation-delay:-6s}
.o3{width:240px;height:240px;background:#FBF9CA;top:45%;left:60%;animation-delay:-10s}
@keyframes drift{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(34px,-36px) scale(1.1)}}
.leaf{position:absolute;top:-60px;opacity:0;animation:fall linear infinite}
@keyframes fall{
  0%{transform:translateY(0) translateX(0) rotate(0);opacity:0}
  10%{opacity:.85}
  50%{transform:translateY(55vh) translateX(40px) rotate(180deg)}
  90%{opacity:.7}
  100%{transform:translateY(115vh) translateX(-30px) rotate(360deg);opacity:0}
}
.fly{position:absolute;width:var(--s);height:var(--s);border-radius:50%;background:#F2F098;
  box-shadow:0 0 12px 4px rgba(242,240,152,.95),0 0 26px 8px rgba(156,182,135,.55);
  animation:flicker var(--d) ease-in-out infinite,wander var(--w) ease-in-out infinite;animation-delay:var(--dl)}
@keyframes flicker{0%,100%{opacity:.25}50%{opacity:1}}
@keyframes wander{0%,100%{translate:0 0}25%{translate:30px -22px}50%{translate:-14px -48px}75%{translate:-34px -18px}}

/* ---------- layout ---------- */
.wrap{position:relative;z-index:1;max-width:900px;margin:0 auto;padding:34px 18px 56px}
header{text-align:center;margin-bottom:26px}
.mascot{width:96px;height:96px;object-fit:contain;filter:drop-shadow(0 8px 16px rgba(123,146,104,.5));animation:bob 3.2s ease-in-out infinite}
.mascot-fb{display:none;font-size:74px;animation:bob 3.2s ease-in-out infinite}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
h1{
  font-family:'Fraunces',Georgia,serif;font-weight:800;line-height:1.1;
  font-size:clamp(2.4rem,8vw,4.2rem);color:var(--sage);margin-top:4px;
  text-shadow:0 2px 0 rgba(251,249,202,.9),0 0 22px rgba(242,240,152,.95),0 6px 26px rgba(123,146,104,.35);
}
h1 span{background:linear-gradient(90deg,#7B9268,#9CB687,#7B9268);background-size:200% auto;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 4s linear infinite;text-shadow:none;filter:drop-shadow(0 0 12px rgba(242,240,152,.95))}
@keyframes shine{to{background-position:200% center}}
.tagline{margin-top:10px;font-size:clamp(.95rem,2.6vw,1.12rem);font-weight:600;color:var(--ink-soft);text-shadow:0 1px 10px rgba(251,249,202,.95)}
.pills{display:flex;flex-wrap:wrap;gap:9px;justify-content:center;margin-top:15px}
.pill{padding:7px 15px;border-radius:999px;font-size:.8rem;font-weight:700;color:var(--sage);background:rgba(251,249,202,.7);border:1px solid rgba(123,146,104,.35);backdrop-filter:blur(6px);transition:.3s}
.pill:hover{transform:translateY(-3px);box-shadow:0 8px 20px rgba(123,146,104,.3);background:#FBF9CA}

/* ---------- glass card ---------- */
.card{
  background:rgba(251,249,202,.58);
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  border:1.5px solid rgba(255,255,255,.7);border-radius:30px;padding:30px;
  box-shadow:0 20px 56px rgba(123,146,104,.32),0 4px 14px rgba(156,182,135,.25),inset 0 0 0 1px rgba(242,240,152,.5);
  transition:transform .4s,box-shadow .4s;animation:rise .9s cubic-bezier(.2,.8,.2,1) both;
}
.card:hover{transform:translateY(-3px);box-shadow:0 28px 66px rgba(123,146,104,.42),0 0 40px rgba(242,240,152,.75)}
@keyframes rise{from{opacity:0;transform:translateY(38px) scale(.97)}to{opacity:1;transform:none}}
.card h2{font-family:'Fraunces',serif;color:var(--sage);font-size:1.45rem;margin-bottom:4px}
.card .sub{color:var(--ink-soft);font-weight:600;font-size:.92rem;margin-bottom:22px}

.banner{display:none;margin-bottom:18px;padding:13px 16px;border-radius:16px;background:rgba(255,255,255,.7);border:1.5px solid var(--sage);color:var(--ink);font-weight:700;font-size:.92rem}
.banner.show{display:block;animation:shake .45s}
@keyframes shake{25%{transform:translateX(-7px)}50%{transform:translateX(7px)}75%{transform:translateX(-4px)}}

/* ---------- form sections ---------- */
.section-title{font-family:'Fraunces',serif;font-weight:700;font-size:1.05rem;color:var(--sage);margin:20px 0 10px;display:flex;align-items:center;gap:10px}
.section-title::after{content:"";flex:1;height:2px;border-radius:2px;background:linear-gradient(90deg,rgba(156,182,135,.7),transparent)}
.section-title:first-child{margin-top:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}
.field{background:rgba(255,255,255,.55);border:1.5px solid rgba(156,182,135,.55);border-radius:20px;padding:15px 17px;transition:.3s}
.field:hover,.field:focus-within{border-color:var(--sage);box-shadow:0 0 0 4px rgba(156,182,135,.25),0 0 24px rgba(242,240,152,.9);background:rgba(255,255,255,.8)}
.field.bad{border-color:#b5533c;box-shadow:0 0 0 4px rgba(181,83,60,.15)}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.field label,.field .lbl{font-weight:800;color:var(--sage);font-size:.98rem;display:flex;align-items:center;gap:7px}
.numwrap{display:flex;align-items:baseline;gap:5px}
.num{width:86px;padding:7px 9px;border-radius:12px;border:2px solid var(--leaf);background:#fff;font:800 1.15rem 'Nunito',sans-serif;color:var(--ink);text-align:center;outline:none;transition:.25s}
.num:focus{border-color:var(--sage);box-shadow:0 0 0 4px rgba(156,182,135,.3)}
.outof{font-weight:700;color:var(--ink-soft);font-size:.9rem}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:9px;border-radius:99px;margin-top:14px;outline:none;cursor:pointer;
  background:linear-gradient(90deg,#9CB687 var(--p,0%),rgba(156,182,135,.3) var(--p,0%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:26px;height:26px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#FBF9CA,#F2F098);border:3px solid var(--sage);box-shadow:0 0 14px rgba(242,240,152,1),0 3px 8px rgba(123,146,104,.5);transition:.2s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.18)}
input[type=range]::-moz-range-thumb{width:22px;height:22px;border-radius:50%;background:#F2F098;border:3px solid var(--sage);box-shadow:0 0 14px rgba(242,240,152,1)}
.scale{display:flex;justify-content:space-between;font-size:.72rem;font-weight:700;color:var(--ink-soft);margin-top:5px}

/* categorical choices (education level) */
.choices{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px}
.choice input{position:absolute;opacity:0;pointer-events:none}
.choice span{display:inline-flex;align-items:center;gap:8px;padding:11px 18px;border-radius:999px;cursor:pointer;font-weight:800;color:var(--ink);
  background:linear-gradient(135deg,#fff,#FBF9CA);border:2px solid rgba(156,182,135,.7);box-shadow:0 4px 12px rgba(156,182,135,.3);transition:.25s}
.choice span:hover{transform:translateY(-3px);box-shadow:0 10px 22px rgba(123,146,104,.4)}
.choice input:focus-visible+span{outline:3px solid var(--sage);outline-offset:2px}
.choice input:checked+span{color:#fff;text-shadow:0 1px 3px rgba(51,64,43,.45);background:linear-gradient(135deg,#7B9268,#9CB687);border-color:var(--sage);box-shadow:0 8px 22px rgba(123,146,104,.55),0 0 22px rgba(242,240,152,.95);transform:translateY(-2px)}

.actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:26px}
.btn{position:relative;overflow:hidden;border:none;cursor:pointer;font:800 1.05rem 'Nunito',sans-serif;letter-spacing:.3px;padding:15px 32px;border-radius:999px;transition:.3s}
.btn-main{flex:1 1 220px;color:#fff;text-shadow:0 1px 3px rgba(51,64,43,.45);
  background:linear-gradient(135deg,#7B9268,#9CB687 55%,#7B9268);background-size:200% 200%;
  box-shadow:0 10px 26px rgba(123,146,104,.55);animation:btnFlow 5s ease infinite,glow 2.6s ease-in-out infinite}
.btn-main::after{content:"";position:absolute;top:0;left:-120%;width:55%;height:100%;background:linear-gradient(90deg,transparent,rgba(242,240,152,.8),transparent);transform:skewX(-20deg);transition:.7s}
.btn-main:hover::after{left:140%}
.btn-main:hover{transform:translateY(-3px) scale(1.02);box-shadow:0 16px 36px rgba(123,146,104,.7),0 0 30px rgba(242,240,152,1)}
.btn-main:active{transform:scale(.98)}
.btn-main:disabled{opacity:.75;cursor:not-allowed;animation:none}
.btn-ghost{background:rgba(255,255,255,.7);color:var(--sage);border:2px solid var(--leaf)}
.btn-ghost:hover{background:#fff;transform:translateY(-3px);box-shadow:0 10px 24px rgba(123,146,104,.35)}
@keyframes btnFlow{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
@keyframes glow{0%,100%{box-shadow:0 10px 26px rgba(123,146,104,.5)}50%{box-shadow:0 10px 40px rgba(123,146,104,.75),0 0 28px rgba(242,240,152,.95)}}

/* ---------- loader ---------- */
.loader{display:none;text-align:center;padding:34px 10px 8px}
.loader.show{display:block;animation:rise .5s both}
.ring{position:relative;width:96px;height:96px;margin:0 auto 14px}
.ring i{position:absolute;inset:0;border-radius:50%;border:5px solid transparent;border-top-color:var(--sage);animation:spin 1.1s linear infinite}
.ring i:nth-child(2){inset:13px;border-top-color:var(--leaf);animation-duration:1.6s;animation-direction:reverse}
.ring i:nth-child(3){inset:26px;border-top-color:#e2de5f;animation-duration:.85s}
.ring b{position:absolute;inset:0;display:grid;place-items:center;font-size:28px;animation:bob 1.3s ease-in-out infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.loader p{font-weight:800;color:var(--sage)}
.dots span{animation:blink 1.4s infinite both}.dots span:nth-child(2){animation-delay:.2s}.dots span:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.15}40%{opacity:1}}

/* ---------- result ---------- */
.result{display:none;margin-top:26px}
.result.show{display:block}
.res{position:relative;overflow:hidden;text-align:center;padding:30px 20px 26px;border-radius:26px;animation:pop .7s cubic-bezier(.2,1.3,.4,1) both}
@keyframes pop{from{opacity:0;transform:scale(.7) translateY(30px)}to{opacity:1;transform:none}}
.res::before{content:"";position:absolute;inset:-60%;background:conic-gradient(from 0deg,transparent,rgba(255,255,255,.4),transparent 28%);animation:spin 7s linear infinite}
.res>*{position:relative}
/* category colours */
.res.placed{background:linear-gradient(135deg,#7B9268,#9CB687);color:#fff;box-shadow:0 16px 44px rgba(123,146,104,.7),0 0 48px rgba(156,182,135,.9)}
.res.not_placed{background:linear-gradient(135deg,#F2F098,#FBF9CA);color:var(--ink);box-shadow:0 16px 44px rgba(226,222,95,.65),0 0 48px rgba(242,240,152,1)}
.res.unknown{background:linear-gradient(135deg,#FBF9CA,#9CB687);color:var(--ink);box-shadow:0 16px 44px rgba(156,182,135,.6)}
.res-gif{width:118px;height:118px;object-fit:contain;filter:drop-shadow(0 8px 14px rgba(51,64,43,.25));animation:bob 2.4s ease-in-out infinite}
.res-fb{display:none;font-size:88px;line-height:1.2;animation:bob 2.4s ease-in-out infinite}
.kicker{font-size:.8rem;font-weight:800;letter-spacing:2px;text-transform:uppercase;opacity:.9;margin-top:4px}
.verdict{font-family:'Fraunces',serif;font-weight:800;font-size:clamp(2rem,7vw,3rem);margin-top:2px;text-shadow:0 3px 14px rgba(51,64,43,.22)}
.res.not_placed .verdict{text-shadow:0 2px 12px rgba(255,255,255,.9)}
.recap{margin-top:20px;background:rgba(255,255,255,.7);border:1.5px solid rgba(255,255,255,.9);border-radius:22px;padding:18px;box-shadow:0 8px 24px rgba(123,146,104,.22)}
.recap h3{font-size:.78rem;letter-spacing:1.4px;text-transform:uppercase;color:var(--ink-soft);margin-bottom:12px}
.chips{display:flex;flex-wrap:wrap;gap:10px;justify-content:center}
.chip{padding:9px 15px;border-radius:16px;background:linear-gradient(135deg,#FBF9CA,#F2F098);border:1.5px solid rgba(123,146,104,.4);font-weight:800;color:var(--ink);box-shadow:0 4px 12px rgba(156,182,135,.35);transition:.25s;text-align:center}
.chip:hover{transform:translateY(-3px) scale(1.03);box-shadow:0 10px 22px rgba(123,146,104,.45)}
.chip small{display:block;font-size:.68rem;font-weight:700;color:var(--ink-soft);letter-spacing:.8px;text-transform:uppercase}
.note{margin-top:14px;font-size:.78rem;font-weight:600;color:var(--ink-soft);text-align:center}

footer{text-align:center;margin-top:30px;font-weight:700;font-size:.86rem;color:var(--ink-soft);text-shadow:0 1px 10px rgba(251,249,202,.95)}
footer b{color:var(--sage)}

@media (max-width:600px){
  .card{padding:22px 15px;border-radius:24px}
  .btn{width:100%}
  .grid{grid-template-columns:1fr}
  .res-gif{width:96px;height:96px}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
}
</style>
</head>
<body>
<div class="nature" id="nature" aria-hidden="true">
  <div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>
</div>

<div class="wrap">
  <header>
    <img class="mascot" alt="" src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f33f/512.gif"
         onerror="this.style.display='none';this.nextElementSibling.style.display='block'">
    <div class="mascot-fb">&#127807;</div>
    <h1>Perceptra <span>AI</span></h1>
    <p class="tagline">Placement insight, grown from your profile &#127793;</p>
    <div class="pills">
      <span class="pill">&#127807; Perceptron model</span>
      <span class="pill">&#9889; Instant prediction</span>
      <span class="pill">&#127775; Clear results</span>
    </div>
  </header>

  <main class="card" style="animation-delay:.12s">
    <h2>Check a placement outcome</h2>
    <p class="sub">Fill in the profile below and let the model decide.</p>

    <div class="banner" id="banner" role="alert"></div>

    <form id="form" novalidate>
      <div id="fields"></div>
      <div class="actions">
        <button type="submit" class="btn btn-main" id="go">&#10024; Predict Placement</button>
        <button type="button" class="btn btn-ghost" id="reset">&#8635; Reset</button>
      </div>
    </form>

    <div class="loader" id="loader" aria-live="polite">
      <div class="ring"><i></i><i></i><i></i><b>&#127793;</b></div>
      <p>Perceptra is thinking<span class="dots"><span>.</span><span>.</span><span>.</span></span></p>
    </div>

    <section class="result" id="result" aria-live="polite">
      <div class="res" id="res">
        <img class="res-gif" id="resGif" alt="" src="">
        <div class="res-fb" id="resFb"></div>
        <div class="kicker">Prediction</div>
        <div class="verdict" id="verdict"></div>
      </div>
      <div class="recap">
        <h3>Your input</h3>
        <div class="chips" id="chips"></div>
        <p class="note">Predicted by the trained Perceptron model. This is a model output, not a guarantee.</p>
      </div>
    </section>
  </main>

  <footer>Made with &#127807; &mdash; <b>Perceptra AI</b> &middot; Machine Learning Web App</footer>
</div>

<script>
(function(){
  var $ = function(id){ return document.getElementById(id); };
  var FIELDS = /*__CONFIG__*/null;     /* filled in by the server */

  /* ---- category look & feel (keys come from the server) ---- */
  var GIF = function(c){ return 'https://fonts.gstatic.com/s/e/notoemoji/latest/'+c+'/512.gif'; };
  var LOOK = {
    placed:     {gif:GIF('1f389'), emoji:'\uD83C\uDF89', cls:'placed'},
    not_placed: {gif:GIF('1f331'), emoji:'\uD83C\uDF31', cls:'not_placed'},
    unknown:    {gif:GIF('2728'),  emoji:'\u2728',       cls:'unknown'}
  };
  var SECTION_ICON = {Education:'\uD83C\uDF93', Academics:'\uD83D\uDCDA', Experience:'\uD83D\uDCBC', Skills:'\uD83E\uDDE0'};

  function rnd(a,b){ return a+Math.random()*(b-a); }
  function esc(s){ var d=document.createElement('div'); d.textContent=String(s); return d.innerHTML; }

  /* ---- floating leaves & fireflies ---- */
  var nature=$('nature'), leaves=['\uD83C\uDF43','\uD83C\uDF3F','\uD83C\uDF42','\uD83C\uDF3F'], i, el;
  for(i=0;i<12;i++){
    el=document.createElement('span'); el.className='leaf'; el.textContent=leaves[i%leaves.length];
    el.style.left=rnd(0,100)+'%'; el.style.fontSize=rnd(18,34)+'px';
    el.style.animationDuration=rnd(14,26)+'s'; el.style.animationDelay=(-rnd(0,24))+'s';
    nature.appendChild(el);
  }
  for(i=0;i<22;i++){
    el=document.createElement('div'); el.className='fly';
    el.style.left=rnd(0,100)+'%'; el.style.top=rnd(0,100)+'%';
    el.style.setProperty('--s',rnd(4,8)+'px'); el.style.setProperty('--d',rnd(2.5,5.5)+'s');
    el.style.setProperty('--w',rnd(9,18)+'s');  el.style.setProperty('--dl',(-rnd(0,10))+'s');
    nature.appendChild(el);
  }

  /* ---- build the form from the server's field list ---- */
  var holder=$('fields'), banner=$('banner'), lastSection=null, grid=null;

  function paint(r){ r.style.setProperty('--p',((r.value-r.min)/(r.max-r.min)*100)+'%'); }
  function clearBad(){ banner.classList.remove('show'); document.querySelectorAll('.field').forEach(function(f){ f.classList.remove('bad'); }); }

  FIELDS.forEach(function(f){
    if(f.section!==lastSection){
      var t=document.createElement('div'); t.className='section-title';
      t.textContent=(SECTION_ICON[f.section]||'\uD83C\uDF3F')+' '+f.section;
      holder.appendChild(t);
      grid=document.createElement('div'); grid.className='grid'; holder.appendChild(grid);
      lastSection=f.section;
    }
    var box=document.createElement('div'); box.className='field'; box.id='f_'+f.key;
    if(f.kind==='category'){
      box.style.gridColumn='1 / -1';
      var h='<div class="lbl">'+f.icon+' '+esc(f.label)+'</div><div class="choices" role="radiogroup" aria-label="'+esc(f.label)+'">';
      f.options.forEach(function(o){
        h+='<label class="choice"><input type="radio" name="'+f.key+'" value="'+esc(o.id)+'"><span>'+o.icon+' '+esc(o.name)+'</span></label>';
      });
      box.innerHTML=h+'</div>';
      box.addEventListener('change',clearBad);
    } else {
      var mid=(f.min+f.max)/2, mm=(mid%1===0)?mid:mid.toFixed(2).replace(/0+$/,'').replace(/\.$/,'');
      box.innerHTML=
        '<div class="row"><label for="'+f.key+'">'+f.icon+' '+esc(f.label)+'</label>'+
        '<div class="numwrap"><input class="num" id="'+f.key+'" type="number" inputmode="decimal" min="'+f.min+'" max="'+f.max+'" step="'+f.step+'" placeholder="0">'+
        '<span class="outof">/ '+f.max+'</span></div></div>'+
        '<input type="range" id="'+f.key+'_r" min="'+f.min+'" max="'+f.max+'" step="'+f.slider_step+'" value="'+f.min+'" aria-label="'+esc(f.label)+' slider">'+
        '<div class="scale"><span>'+f.min+'</span><span>'+mm+'</span><span>'+f.max+'</span></div>';
    }
    grid.appendChild(box);
    if(f.kind!=='category'){
      var n=$(f.key), r=$(f.key+'_r'); paint(r);
      r.addEventListener('input',function(){ n.value=(f.kind==='int')?r.value:parseFloat(r.value).toString(); paint(r); clearBad(); });
      n.addEventListener('input',function(){
        var v=parseFloat(n.value);
        if(!isNaN(v)){ r.value=Math.min(f.max,Math.max(f.min,v)); paint(r); }
        clearBad();
      });
    }
  });

  /* ---- helpers ---- */
  function showBanner(msg){ banner.textContent='\uD83C\uDF3F '+msg; banner.classList.remove('show'); void banner.offsetWidth; banner.classList.add('show'); }
  function bad(f,msg,focusEl){ $('f_'+f.key).classList.add('bad'); if(focusEl){ focusEl.focus(); } return {error:msg}; }

  /* client-side checks (the server validates everything again) */
  function validate(){
    var out={};
    for(var k=0;k<FIELDS.length;k++){
      var f=FIELDS[k];
      if(f.kind==='category'){
        var chosen=document.querySelector('input[name="'+f.key+'"]:checked');
        if(!chosen){ return bad(f,'Please choose '+f.label+'.',document.querySelector('input[name="'+f.key+'"]')); }
        out[f.key]=chosen.value; continue;
      }
      var inp=$(f.key), raw=inp.value.trim();
      if(raw===''){ return bad(f,'Please enter '+f.label+'.',inp); }
      var v=Number(raw.replace(',','.'));
      if(!isFinite(v)){ return bad(f,f.label+' must be a valid number.',inp); }
      if(v<f.min||v>f.max){ return bad(f,f.label+' must be between '+f.min+' and '+f.max+'.',inp); }
      if(f.kind==='int' && Math.floor(v)!==v){ return bad(f,f.label+' must be a whole number.',inp); }
      out[f.key]=v;
    }
    return {values:out};
  }

  function render(d){
    var look=LOOK[d.category_key]||LOOK.unknown;
    var res=$('res'); res.className='res '+look.cls;
    var g=$('resGif'), fb=$('resFb');
    fb.textContent=look.emoji; fb.style.display='none'; g.style.display='inline-block';
    g.onerror=function(){ g.style.display='none'; fb.style.display='block'; };
    g.src=look.gif;
    $('verdict').textContent=d.category;
    var html='';
    d.inputs.forEach(function(x){
      html+='<div class="chip"><small>'+esc(x.icon)+' '+esc(x.label)+'</small>'+esc(x.value)+'</div>';
    });
    $('chips').innerHTML=html;
    $('result').classList.add('show');
    setTimeout(function(){ $('result').scrollIntoView({behavior:'smooth',block:'center'}); },150);
  }

  /* ---- submit ---- */
  $('form').addEventListener('submit',function(e){
    e.preventDefault(); clearBad();
    var chk=validate();
    if(chk.error){ showBanner(chk.error); return; }

    $('result').classList.remove('show');
    $('loader').classList.add('show');
    var go=$('go'); go.disabled=true; go.textContent='Predicting...';
    var t0=Date.now();

    fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(chk.values)})
      .then(function(r){ return r.json().then(function(j){ return {ok:r.ok,data:j}; },function(){ return {ok:false,data:{error:'Unexpected response from the server.'}}; }); })
      .then(function(res){
        setTimeout(function(){
          $('loader').classList.remove('show');
          if(res.ok){ render(res.data); } else { showBanner(res.data.error||'Something went wrong. Please try again.'); }
        },Math.max(0,900-(Date.now()-t0)));
      })
      .catch(function(){
        $('loader').classList.remove('show');
        showBanner('Could not reach the server. Please check your connection and try again.');
      })
      .then(function(){ setTimeout(function(){ go.disabled=false; go.innerHTML='\u2728 Predict Placement'; },950); });
  });

  $('reset').addEventListener('click',function(){
    FIELDS.forEach(function(f){
      if(f.kind==='category'){ document.querySelectorAll('input[name="'+f.key+'"]').forEach(function(r){ r.checked=false; }); }
      else { $(f.key).value=''; $(f.key+'_r').value=f.min; paint($(f.key+'_r')); }
    });
    clearBad(); $('result').classList.remove('show'); window.scrollTo({top:0,behavior:'smooth'});
  });
})();
</script>
</body>
</html>
"""

# --------------------------------------------------------------------------
# 7. Entry point (Render provides PORT; production uses: gunicorn app:app)
# --------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
