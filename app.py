"""
app.py  —  Scam Sense Flask Backend
Endpoints:
  POST /api/predict        – classify a single call transcript
  POST /api/batch          – classify multiple transcripts at once
  POST /api/transcribe     – speech-to-text from uploaded audio file
  POST /api/voice-analyze  – transcribe + classify in one shot
  GET  /api/stats          – model performance stats
  GET  /api/health         – health check
  GET  /                   – serve the frontend HTML
"""

import os, sys, math, time, re, string, pickle, json, tempfile
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_numpy import TFIDFVectorizer, LogisticRegressionNP  # noqa

app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

BASE  = os.path.dirname(os.path.abspath(__file__))
VEC_P = os.path.join(BASE, "saved_models", "tfidf_vectorizer.pkl")
CLF_P = os.path.join(BASE, "saved_models", "logistic_regression.pkl")
MET_P = os.path.join(BASE, "results",      "numpy_metrics.json")

print("[Boot] Loading model...", end=" ", flush=True)
with open(VEC_P, "rb") as f: VEC = pickle.load(f)
with open(CLF_P, "rb") as f: CLF = pickle.load(f)
with open(MET_P, "r")  as f: METRICS = json.load(f)
print("OK")

try:
    import speech_recognition as sr
    RECOGNIZER = sr.Recognizer()
    RECOGNIZER.energy_threshold         = 300
    RECOGNIZER.dynamic_energy_threshold = True
    RECOGNIZER.pause_threshold          = 0.8
    SR_AVAILABLE = True
    print("[Boot] SpeechRecognition OK")
except ImportError:
    SR_AVAILABLE = False
    print("[Boot] SpeechRecognition not installed — voice disabled")

ALLOWED_AUDIO = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}

STOP = {"the","a","an","is","it","in","on","at","to","for","of","and","or",
        "but","so","this","that","was","are","be","have","has","had"}

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[%s\d]" % re.escape(string.punctuation), " ", text)
    return " ".join(w for w in text.split() if w not in STOP)

def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, float(z)))))

import numpy as np

FRAUD_KEYWORDS = [
    "otp","account","compromised","arrested","arrest","police","officer",
    "prize","lottery","fee","deposit","kyc","aadhaar","pan","blocked",
    "urgent","immediately","verify","security","suspicious","fraud",
    "parcel","customs","clearance","loan","outstanding","disconnect",
    "transfer","investment","guaranteed","returns","earn","income",
    "sim","expiring","wallet","stolen","rupees","pay","payment",
    "click","link","password","pin","card","credit","debit"
]

def classify(text: str):
    X           = VEC.transform([text])
    score       = float(np.dot(X, CLF.W).item() + CLF.b)
    fraud_prob  = _sigmoid(score)
    normal_prob = 1.0 - fraud_prob
    label       = "FRAUD" if fraud_prob >= 0.5 else "NORMAL"
    confidence  = max(fraud_prob, normal_prob)
    words_lower = set(preprocess(text).split())
    found_kws   = [kw for kw in FRAUD_KEYWORDS if kw in words_lower]
    return {
        "label":       label,
        "fraud_prob":  round(fraud_prob,  4),
        "normal_prob": round(normal_prob, 4),
        "confidence":  round(confidence,  4),
        "score":       round(score,       4),
        "keywords":    found_kws[:8],
    }

def audio_to_text(file_path: str, lang: str = "en-IN") -> dict:
    if not SR_AVAILABLE:
        return {"error": "SpeechRecognition library not installed on server."}
    ext     = os.path.splitext(file_path)[1].lower()
    wav_path= file_path
    tmp_wav = None
    if ext != ".wav":
        try:
            from pydub import AudioSegment
            fmt_map = {".mp3":"mp3",".ogg":"ogg",".flac":"flac",".m4a":"m4a",".webm":"webm"}
            fmt   = fmt_map.get(ext, ext.lstrip("."))
            audio = AudioSegment.from_file(file_path, format=fmt)
            tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            audio.export(tmp_wav.name, format="wav")
            wav_path = tmp_wav.name
        except Exception as e:
            return {"error": f"Cannot convert {ext}: {e}. Upload a .wav file directly."}
    try:
        with sr.AudioFile(wav_path) as source:
            RECOGNIZER.adjust_for_ambient_noise(source, duration=0.3)
            audio_data = RECOGNIZER.record(source)
        try:
            text = RECOGNIZER.recognize_google(audio_data, language=lang)
            return {"text": text, "engine": "Google Speech API", "language": lang}
        except sr.UnknownValueError:
            return {"error": "Could not understand audio. Please speak clearly."}
        except sr.RequestError as e:
            try:
                text = RECOGNIZER.recognize_sphinx(audio_data)
                return {"text": text, "engine": "CMU Sphinx (offline)", "language": "en"}
            except Exception:
                return {"error": f"Google Speech API unavailable: {e}. Check internet."}
    finally:
        if tmp_wav:
            try: os.unlink(tmp_wav.name)
            except: pass

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","model":"TF-IDF + LogisticRegression",
                    "vocab_size":len(VEC.vocab),"voice_enabled":SR_AVAILABLE})

@app.route("/api/stats")
def stats():
    paper_results = {
        "CNN":        {"accuracy":0.8933,"precision":0.8920,"recall":0.8933,"f1":0.8935},
        "BiLSTM":     {"accuracy":0.8805,"precision":0.8810,"recall":0.8805,"f1":0.8808},
        "BiGRU":      {"accuracy":0.8885,"precision":0.8890,"recall":0.8885,"f1":0.8884},
        "BiLSTM-ATT": {"accuracy":0.8926,"precision":0.8930,"recall":0.8926,"f1":0.8923},
        "BiGRU-ATT":  {"accuracy":0.8976,"precision":0.8980,"recall":0.8976,"f1":0.8972},
        "RCNN":       {"accuracy":0.8931,"precision":0.8935,"recall":0.8931,"f1":0.8934},
        "LHACL":      {"accuracy":0.9408,"precision":0.9416,"recall":0.9409,"f1":0.9408},
    }
    return jsonify({"active_model":"TF-IDF + Logistic Regression","vocab_size":len(VEC.vocab),
                    "paper_results":paper_results,"sklearn_results":METRICS,"voice_enabled":SR_AVAILABLE})

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text: return jsonify({"error":"Field 'text' is required"}), 400
    if len(text) > 5000: return jsonify({"error":"Text too long (max 5000 chars)"}), 400
    t0 = time.perf_counter()
    result = classify(text)
    result["latency_ms"]   = round((time.perf_counter()-t0)*1000, 2)
    result["text_preview"] = text[:120]
    return jsonify(result)

@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    if not SR_AVAILABLE:
        return jsonify({"error":"Voice unavailable — install SpeechRecognition"}), 503
    if "audio" not in request.files:
        return jsonify({"error":"No audio file. Send as form field 'audio'"}), 400
    audio_file = request.files["audio"]
    lang       = request.form.get("lang", "en-IN")
    ext        = os.path.splitext(audio_file.filename or "a.wav")[1].lower() or ".wav"
    if ext not in ALLOWED_AUDIO:
        return jsonify({"error":f"Unsupported format '{ext}'"}), 400
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        audio_file.save(tmp.name); tmp.flush()
        t0     = time.perf_counter()
        result = audio_to_text(tmp.name, lang=lang)
        result["latency_ms"] = round((time.perf_counter()-t0)*1000, 2)
        return jsonify(result)
    finally:
        try: os.unlink(tmp.name)
        except: pass

@app.route("/api/voice-analyze", methods=["POST"])
def voice_analyze():
    if not SR_AVAILABLE:
        return jsonify({"error":"Voice unavailable — install SpeechRecognition"}), 503
    if "audio" not in request.files:
        return jsonify({"error":"No audio file. Send as form field 'audio'"}), 400
    audio_file = request.files["audio"]
    lang       = request.form.get("lang", "en-IN")
    ext        = os.path.splitext(audio_file.filename or "a.wav")[1].lower() or ".wav"
    if ext not in ALLOWED_AUDIO:
        return jsonify({"error":f"Unsupported format '{ext}'"}), 400
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        audio_file.save(tmp.name); tmp.flush()
        t0          = time.perf_counter()
        transcribed = audio_to_text(tmp.name, lang=lang)
        if "error" in transcribed:
            return jsonify(transcribed), 422
        text   = transcribed["text"]
        result = classify(text)
        result["transcript"]   = text
        result["engine"]       = transcribed.get("engine","unknown")
        result["language"]     = lang
        result["latency_ms"]   = round((time.perf_counter()-t0)*1000, 2)
        result["text_preview"] = text[:120]
        return jsonify(result)
    finally:
        try: os.unlink(tmp.name)
        except: pass

@app.route("/api/batch", methods=["POST"])
def batch():
    data  = request.get_json(silent=True) or {}
    texts = data.get("texts") or []
    if not texts or not isinstance(texts, list):
        return jsonify({"error":"Field 'texts' must be a non-empty list"}), 400
    if len(texts) > 50:
        return jsonify({"error":"Max 50 texts per batch"}), 400
    t0      = time.perf_counter()
    results = []
    for idx, text in enumerate(texts):
        text = str(text).strip()
        if not text:
            results.append({"index":idx,"error":"empty text"}); continue
        r = classify(text)
        r["index"] = idx; r["text_preview"] = text[:80]
        results.append(r)
    elapsed      = round((time.perf_counter()-t0)*1000, 2)
    fraud_count  = sum(1 for r in results if r.get("label")=="FRAUD")
    normal_count = sum(1 for r in results if r.get("label")=="NORMAL")
    return jsonify({"results":results,"total":len(results),
                    "fraud_count":fraud_count,"normal_count":normal_count,"latency_ms":elapsed})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Scam Sense API  →  http://localhost:{port}\n")
    app.run(debug=False, host="0.0.0.0", port=port)
