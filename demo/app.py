"""FastAPI backend for live offline CWRU bearing fault inference using the lolo_3 Random Forest."""

from collections import OrderedDict
import hashlib
import io
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import scipy.io
import scipy.signal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

DEMO_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEMO_DIR.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phase2_features import extract_window_features
from phase4_train_eval import CLASS_TO_IDX, get_majority_vote

FS_12K = 12000.0
WINDOW_SIZE = 2048
STEP_SIZE = 1024
HANN_WIN = np.hanning(WINDOW_SIZE)
HANN_NORM = float(np.sum(HANN_WIN) / 2.0)
FFT_FREQS = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / FS_12K)

ALLOWED_VARIANTS = {"none", "variant_A", "variant_B"}
ALLOWED_SNRS = {"clean", "30", "20", "10", "5"}
ALLOWED_MODELS = {"clean_rf", "aug_svm"}
MAX_CACHE_ENTRIES = 64

# Load model bundle and unseen 3 HP preset signals
BUNDLE = joblib.load(DEMO_DIR / "rf_lolo3_bundle.joblib")
MODEL_RF = BUNDLE["model"]
# Single-threaded inference avoids joblib pool overhead on small per-file batches inside AnyIO worker threads
MODEL_RF.n_jobs = 1
MODELS_MAP = {"clean_rf": MODEL_RF}
if "svm_aug_model" in BUNDLE and BUNDLE["svm_aug_model"] is not None:
    MODELS_MAP["aug_svm"] = BUNDLE["svm_aug_model"]
ALL_FEATURES = BUNDLE["ALL_FEATURES"]
CLASS_NAMES = BUNDLE["CLASS_NAMES"]
LP_SOS = BUNDLE["lp_sos"]
BP_SOS = BUNDLE["bp_sos"]
P_REF = float(BUNDLE["P_ref"])

with open(DEMO_DIR / "test_signals_lolo3.pkl", "rb") as _f:
    TEST_SIGNALS = pickle.load(_f)

# Thread-safe bounded LRU caches
CACHE_LOCK = threading.Lock()
FILE_CACHE: OrderedDict[tuple[str, str, str, str], dict] = OrderedDict()
UPLOAD_SIGNALS: OrderedDict[str, tuple[np.ndarray, float, str]] = OrderedDict()

app = FastAPI(title="CWRU Bearing Fault Diagnosis Demo", docs_url="/docs")


class PresetPredictRequest(BaseModel):
    file_id: int
    window_index: int = 0
    noise_variant: Optional[str] = None
    snr_db: Union[str, int] = "clean"
    model_key: str = "clean_rf"


def _normalize_model(model_key: Optional[str]) -> str:
    mk = (model_key or "clean_rf").strip()
    if mk not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Invalid model_key '{mk}'. Expected one of {sorted(ALLOWED_MODELS)}.")
    if mk not in MODELS_MAP:
        raise HTTPException(status_code=500, detail=f"Model '{mk}' is not available in loaded bundle. Re-run prepare_demo.py.")
    return mk


def _normalize_noise(noise_variant: Optional[str], snr_db: Union[str, int]) -> tuple[str, str]:
    snr_str = str(snr_db).strip().lower()
    if snr_str not in ALLOWED_SNRS:
        raise HTTPException(status_code=400, detail=f"Invalid snr_db '{snr_db}'. Expected one of ['clean', 30, 20, 10, 5].")

    if noise_variant is None or str(noise_variant).strip() == "":
        nv = "none" if snr_str == "clean" else "variant_A"
    else:
        nv = str(noise_variant).strip()

    if nv not in ALLOWED_VARIANTS:
        raise HTTPException(status_code=400, detail=f"Invalid noise_variant '{nv}'. Expected one of {sorted(ALLOWED_VARIANTS)}.")

    if nv == "none" or snr_str == "clean":
        return "none", "clean"
    return nv, snr_str


def _cache_get(cache_key: tuple[str, str, str, str]) -> Optional[dict]:
    with CACHE_LOCK:
        entry = FILE_CACHE.get(cache_key)
        if entry is not None:
            FILE_CACHE.move_to_end(cache_key)
        return entry


def _cache_put(cache_key: tuple[str, str, str, str], entry: dict) -> None:
    with CACHE_LOCK:
        FILE_CACHE[cache_key] = entry
        FILE_CACHE.move_to_end(cache_key)
        if len(FILE_CACHE) > MAX_CACHE_ENTRIES:
            FILE_CACHE.popitem(last=False)


def _process_whole_file(
    cache_key: tuple[str, str, str, str],
    raw_x: np.ndarray,
    rpm: float,
    ground_truth: Optional[str],
) -> tuple[dict, bool]:
    """Process whole signal (noise -> 3500 Hz LP -> window features -> selected model predictions), cached by key."""
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached, True

    _, noise_variant, snr_key, model_key = cache_key
    active_model = MODELS_MAP[model_key]

    x_12k = np.asarray(raw_x, dtype=np.float64)
    if len(x_12k) < WINDOW_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Signal length at 12 kHz ({len(x_12k)} samples) is shorter than one {WINDOW_SIZE}-sample window.",
        )

    # 1. Optional pre-LP additive white Gaussian noise via default_rng(42)
    if noise_variant != "none" and snr_key != "clean":
        snr_val = float(snr_key)
        p_file = float(np.mean((x_12k - np.mean(x_12k)) ** 2))
        if noise_variant == "variant_A":
            noise_var = p_file / (10.0 ** (snr_val / 10.0))
        else:  # variant_B
            noise_var = P_REF / (10.0 ** (snr_val / 10.0))
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, np.sqrt(noise_var), size=len(x_12k))
        x_in = x_12k + noise
    else:
        x_in = x_12k

    # 2. Zero-phase 8th-order Butterworth 3500 Hz low-pass filter
    sig_lp = scipy.signal.sosfiltfilt(LP_SOS, x_in)

    # 3. Slice 2048-sample windows with step 1024 and extract features
    n_windows = (len(sig_lp) - WINDOW_SIZE) // STEP_SIZE + 1
    f_shaft = float(rpm) / 60.0
    bpfo = 3.5848 * f_shaft
    bpfi = 5.4152 * f_shaft
    bsf = 4.7135 * f_shaft

    feat_dicts = []
    feat_matrix = np.empty((n_windows, len(ALL_FEATURES)), dtype=np.float64)

    for w_idx in range(n_windows):
        start = w_idx * STEP_SIZE
        win_raw = sig_lp[start : start + WINDOW_SIZE]
        feats = extract_window_features(win_raw, FFT_FREQS, HANN_WIN, BP_SOS, bpfo, bpfi, bsf)
        feat_dicts.append(feats)
        feat_matrix[w_idx] = [feats[name] for name in ALL_FEATURES]

    # 4. Batch predictions across all windows in the file
    probs = active_model.predict_proba(feat_matrix)
    preds = active_model.predict(feat_matrix).astype(int)

    mv_idx = get_majority_vote(preds, probs)
    majority_vote_pred = CLASS_NAMES[mv_idx]

    if ground_truth is not None and ground_truth in CLASS_TO_IDX:
        gt_idx = CLASS_TO_IDX[ground_truth]
        file_window_accuracy = float(np.mean(preds == gt_idx))
    else:
        file_window_accuracy = None

    entry = {
        "sig_lp": sig_lp,
        "n_windows": n_windows,
        "feat_dicts": feat_dicts,
        "probs": probs,
        "preds": preds,
        "majority_vote_pred": majority_vote_pred,
        "file_window_accuracy": file_window_accuracy,
        "ground_truth": ground_truth,
        "rpm": float(rpm),
        "bpfo": float(bpfo),
        "bpfi": float(bpfi),
        "bsf": float(bsf),
        "model_key": model_key,
    }

    _cache_put(cache_key, entry)
    return entry, False


def _build_window_response(
    entry: dict,
    window_index: int,
    cache_hit: bool,
    elapsed_ms: float,
    file_label: str,
    upload_id: Optional[str] = None,
) -> dict:
    n_windows = entry["n_windows"]
    if window_index < 0 or window_index >= n_windows:
        raise HTTPException(
            status_code=400,
            detail=f"window_index {window_index} out of bounds [0, {n_windows - 1}].",
        )

    pred_idx = int(entry["preds"][window_index])
    prob_vec = entry["probs"][window_index]
    probabilities = {cls: float(prob_vec[i]) for i, cls in enumerate(CLASS_NAMES)}
    feats = entry["feat_dicts"][window_index]

    start = window_index * STEP_SIZE
    win = entry["sig_lp"][start : start + WINDOW_SIZE]
    win_demeaned = win - np.mean(win)

    # 512-point downsampled waveform (2048 / 4 = 512 samples)
    waveform_512 = [round(float(v), 6) for v in win_demeaned[::4]]

    # 0-6000 Hz single-sided FFT magnitude spectrum (Hann amplitude-corrected)
    fft_mag = np.abs(np.fft.rfft(win_demeaned * HANN_WIN)) / HANN_NORM
    fft_list = [round(float(v), 6) for v in fft_mag]
    freqs_list = [round(float(f), 3) for f in FFT_FREQS]

    resp = {
        "file_label": file_label,
        "window_index": window_index,
        "window_count": n_windows,
        "rpm": entry["rpm"],
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": float(prob_vec[pred_idx]),
        "probabilities": probabilities,
        "ground_truth": entry["ground_truth"],
        "majority_vote_pred": entry["majority_vote_pred"],
        "file_window_accuracy": entry["file_window_accuracy"],
        "features": {
            "rms": float(feats["rms"]),
            "kurtosis": float(feats["kurtosis"]),
            "spectral_centroid": float(feats["spectral_centroid"]),
            "env_snr_bpfi": float(feats["env_snr_bpfi"]),
            "env_snr_bpfo": float(feats["env_snr_bpfo"]),
            "env_snr_bsf": float(feats["env_snr_bsf"]),
        },
        "fault_frequencies_hz": {
            "bpfi": round(entry["bpfi"], 2),
            "bpfo": round(entry["bpfo"], 2),
            "bsf": round(entry["bsf"], 2),
        },
        "waveform": waveform_512,
        "fft_freqs": freqs_list,
        "fft_spectrum": fft_list,
        "cache_hit": cache_hit,
        "latency_ms": round(elapsed_ms, 2),
        "model_key": entry["model_key"],
    }
    if upload_id is not None:
        resp["upload_id"] = upload_id
    return resp


def _parse_scalar_rpm(val: object) -> Optional[float]:
    try:
        arr = np.asarray(val, dtype=np.float64).squeeze()
        if arr.ndim != 0:
            return None
        fval = float(arr)
        if np.isfinite(fval) and fval > 0.0:
            return fval
    except Exception:
        return None
    return None


def _extract_upload_signal(raw_bytes: bytes, filename: str, is_48khz: bool, rpm_fallback: float) -> tuple[np.ndarray, float]:
    """Safely extract DE time-series and RPM from an uploaded CWRU .mat payload."""
    if not np.isfinite(rpm_fallback) or rpm_fallback <= 0.0:
        raise HTTPException(status_code=400, detail=f"Invalid fallback RPM: {rpm_fallback}. Must be > 0.")

    try:
        mat_data = scipy.io.loadmat(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse .mat file '{filename}': {exc}") from exc

    stem = Path(filename or "").stem
    de_key = None
    expected_rpm_key = None

    if stem.isdigit():
        fid_num = int(stem)
        candidate_de = f"X{fid_num:03d}_DE_time"
        if candidate_de in mat_data:
            de_key = candidate_de
        candidate_rpm = f"X{fid_num:03d}RPM"
        if candidate_rpm in mat_data:
            expected_rpm_key = candidate_rpm

    if de_key is None:
        de_keys = sorted(k for k in mat_data.keys() if k.endswith("_DE_time"))
        if not de_keys:
            raise HTTPException(status_code=400, detail="No '*_DE_time' variable found in uploaded .mat file.")
        de_key = de_keys[0]

    try:
        x_raw = np.asarray(mat_data[de_key], dtype=np.float64).squeeze()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Variable '{de_key}' is not numeric: {exc}") from exc

    if x_raw.ndim != 1 or len(x_raw) == 0:
        raise HTTPException(status_code=400, detail=f"Variable '{de_key}' is not a valid 1D signal.")
    if not np.isfinite(x_raw).all():
        raise HTTPException(status_code=400, detail=f"Variable '{de_key}' contains NaN or Inf values.")

    rpm_val: Optional[float] = None
    if expected_rpm_key is not None:
        rpm_val = _parse_scalar_rpm(mat_data[expected_rpm_key])
    else:
        rpm_keys = sorted(k for k in mat_data.keys() if k.endswith("RPM") or k.endswith("_RPM"))
        for rk in rpm_keys:
            parsed = _parse_scalar_rpm(mat_data[rk])
            if parsed is not None:
                rpm_val = parsed
                break

    if rpm_val is None:
        rpm_val = float(rpm_fallback)

    if is_48khz:
        x_12k = scipy.signal.resample_poly(x_raw, 1, 4)
    else:
        x_12k = x_raw

    return x_12k, rpm_val


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    html_path = DEMO_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/presets")
def get_presets() -> dict:
    presets = [TEST_SIGNALS[fid]["meta"] for fid in sorted(TEST_SIGNALS.keys())]
    return {"presets": presets}


@app.post("/api/predict/preset")
def predict_preset(req: PresetPredictRequest) -> dict:
    t0 = time.perf_counter()
    if req.file_id not in TEST_SIGNALS:
        raise HTTPException(status_code=404, detail=f"Preset file_id {req.file_id} not found in unseen 3 HP set.")

    nv, snr_key = _normalize_noise(req.noise_variant, req.snr_db)
    mk = _normalize_model(req.model_key)
    rec = TEST_SIGNALS[req.file_id]
    meta = rec["meta"]

    cache_key = (f"preset:{req.file_id}", nv, snr_key, mk)
    entry, cache_hit = _process_whole_file(
        cache_key=cache_key,
        raw_x=rec["x"],
        rpm=meta["rpm"],
        ground_truth=meta["fault_class"],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sev_txt = "Healthy" if meta["severity"] == "none" else f'{meta["severity"]}"'
    label = f'File {meta["file_id"]} — {meta["fault_class"]} ({sev_txt}, {meta["load_hp"]} HP)'
    return _build_window_response(entry, req.window_index, cache_hit, elapsed_ms, label)


@app.post("/api/predict/upload")
async def predict_upload(
    file: Optional[UploadFile] = File(None),
    upload_id: Optional[str] = Form(None),
    window_index: int = Form(0),
    is_48khz: bool = Form(False),
    rpm_fallback: float = Form(1750.0),
    noise_variant: Optional[str] = Form(None),
    snr_db: str = Form("clean"),
    model_key: str = Form("clean_rf"),
) -> dict:
    t0 = time.perf_counter()
    nv, snr_key = _normalize_noise(noise_variant, snr_db)
    mk = _normalize_model(model_key)

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        digest = hashlib.blake2b(raw_bytes, digest_size=12).hexdigest()
        uid = f"{digest}:{int(bool(is_48khz))}:{round(float(rpm_fallback), 3)}"
        fname = file.filename or "uploaded.mat"
    elif upload_id is not None:
        uid = upload_id.strip()
        fname = "uploaded.mat"
    else:
        raise HTTPException(status_code=400, detail="Either 'file' or 'upload_id' must be provided.")

    cache_key = (f"upload:{uid}", nv, snr_key, mk)
    cached = _cache_get(cache_key)
    if cached is not None:
        entry = cached
        cache_hit = True
        with CACHE_LOCK:
            up_meta = UPLOAD_SIGNALS.get(uid)
        if up_meta is not None:
            fname = up_meta[2]
    else:
        with CACHE_LOCK:
            up_meta = UPLOAD_SIGNALS.get(uid)
            if up_meta is not None:
                UPLOAD_SIGNALS.move_to_end(uid)
        if up_meta is not None:
            x_12k, rpm_val, fname = up_meta
        else:
            if file is None:
                raise HTTPException(status_code=404, detail="Cached upload expired; please re-upload the .mat file.")
            x_12k, rpm_val = _extract_upload_signal(
                raw_bytes=raw_bytes,
                filename=fname,
                is_48khz=is_48khz,
                rpm_fallback=rpm_fallback,
            )
            with CACHE_LOCK:
                UPLOAD_SIGNALS[uid] = (x_12k, rpm_val, fname)
                UPLOAD_SIGNALS.move_to_end(uid)
                if len(UPLOAD_SIGNALS) > MAX_CACHE_ENTRIES:
                    UPLOAD_SIGNALS.popitem(last=False)

        entry, cache_hit = _process_whole_file(
            cache_key=cache_key,
            raw_x=x_12k,
            rpm=rpm_val,
            ground_truth=None,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    label = f'{fname} (12 kHz processed, {entry["rpm"]:.0f} RPM)'
    return _build_window_response(entry, window_index, cache_hit, elapsed_ms, label, upload_id=uid)
