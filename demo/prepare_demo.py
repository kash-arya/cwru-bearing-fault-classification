"""Prepare model bundle and unseen 3 HP test signals for the localhost fault diagnosis demo."""

import json
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = Path(__file__).resolve().parent.parent
DEMO_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phase2_features import ALL_FEATURES
from phase4_train_eval import CLASS_NAMES, CLASS_TO_IDX, CorrelationFilter


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    proc_dir = ROOT_DIR / "data" / "processed"
    results_dir = ROOT_DIR / "results"

    # Load feature table, splits, hyperparameters, signals, and manifest
    df = pd.read_csv(proc_dir / "phase2_features_lp3500.csv", keep_default_na=False)
    df["severity"] = df["severity"].astype(str).str.strip("\"'")

    with open(proc_dir / "phase3_splits.json", "r", encoding="utf-8") as f:
        splits_json = json.load(f)

    with open(proc_dir / "phase4_best_params.json", "r", encoding="utf-8") as f:
        best_params_json = json.load(f)

    with open(proc_dir / "phase1_signals_12k.pkl", "rb") as f:
        signals = pickle.load(f)

    manifest_df = pd.read_csv(results_dir / "phase1_file_manifest.csv", keep_default_na=False)
    manifest_df["file_id"] = manifest_df["file_id"].astype(int)
    manifest_df["load_hp"] = manifest_df["load_hp"].astype(int)
    manifest_df["window_count"] = manifest_df["window_count"].astype(int)
    manifest_df["rpm"] = manifest_df["rpm"].astype(float)
    manifest_df = manifest_df.set_index("file_id")

    # Map strict integer class labels 0..3 across the feature table
    y_all = df["fault_class"].map(CLASS_TO_IDX)
    assert not y_all.isna().any(), "Unmapped fault_class found in phase2_features_lp3500.csv"
    df = df.copy()
    df["y"] = y_all.values.astype(int)

    lolo3 = splits_json["lolo_3"]
    train_files = [int(fid) for fid in lolo3["train_files"]]
    test_files = [int(fid) for fid in lolo3["test_files"]]
    assert len(train_files) == 30, f"Expected 30 train files, got {len(train_files)}"
    assert len(test_files) == 10, f"Expected 10 test files, got {len(test_files)}"

    train_df = df[df["file_id"].isin(train_files)]
    test_df = df[df["file_id"].isin(test_files)]

    X_tr = train_df[ALL_FEATURES].values
    y_tr = train_df["y"].values
    X_te = test_df[ALL_FEATURES].values
    y_te = test_df["y"].values

    p = best_params_json["rf"]["lolo_3"]["best_params"]
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=p["min_samples_leaf"],
        max_depth=p["max_depth"],
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)

    assert list(model.classes_) == [0, 1, 2, 3], f"Unexpected model.classes_: {list(model.classes_)}"

    y_pred = model.predict(X_te)
    test_macro_f1 = float(f1_score(y_te, y_pred, average="macro"))
    print(f"lolo_3 RF params: {p}")
    print(f"lolo_3 test macro-F1 (10 unseen 3 HP files): {test_macro_f1:.4f} (expected 0.9478 +- 0.001)")
    assert abs(test_macro_f1 - 0.9478) <= 0.001, (
        f"Test macro-F1 {test_macro_f1:.4f} differs from 0.9478 by more than 0.001"
    )

    # Train Noise-Augmented RBF-SVM mitigation model on clean + 20 dB & 10 dB (Variants A & B, reps 0 & 1)
    # 5 dB noise and all 3 HP test recordings remain completely unseen by this model.
    cache_dir = proc_dir / "phase6_cache" / "features"
    aug_parts = [train_df]
    for var_name in ("variant_A", "variant_B"):
        for snr_db in (20, 10):
            for rep in (0, 1):
                c_path = cache_dir / f"{var_name}__snr{snr_db}__rep{rep}.pkl"
                with open(c_path, "rb") as f:
                    df_rep = pickle.load(f)
                df_rep = df_rep.copy()
                df_rep["y"] = df_rep["fault_class"].map(CLASS_TO_IDX).astype(int)
                aug_parts.append(df_rep[df_rep["file_id"].isin(train_files)])
    aug_train_df = pd.concat(aug_parts, ignore_index=True)

    p_svm = best_params_json["svm"]["lolo_3"]["best_params"]
    svm_aug_model = Pipeline([
        ("corr", CorrelationFilter(0.95)),
        ("scaler", StandardScaler()),
        ("svc", SVC(
            kernel="rbf",
            C=p_svm["C"],
            gamma=p_svm["gamma"],
            class_weight="balanced",
            probability=True,
            random_state=42,
        )),
    ])
    svm_aug_model.fit(aug_train_df[ALL_FEATURES].values, aug_train_df["y"].values)
    svm_clean_f1 = float(f1_score(y_te, svm_aug_model.predict(X_te), average="macro"))
    print(f"lolo_3 Noise-Aug SVM params: {p_svm} | clean test macro-F1: {svm_clean_f1:.4f}")

    # Filter definitions matching Phase 2 & Phase 6 (fs = 12000 Hz)
    lp_sos = scipy.signal.butter(8, 3500, btype="lowpass", fs=12000, output="sos")
    bp_sos = scipy.signal.butter(4, [1500, 3000], btype="bandpass", fs=12000, output="sos")

    # Median AC power across all 36 fault files (excluding the 4 Normal recordings)
    fault_fids = [
        fid for fid in sorted(signals.keys())
        if manifest_df.loc[fid, "fault_class"] != "Normal"
    ]
    assert len(fault_fids) == 36, f"Expected 36 fault files, got {len(fault_fids)}"
    fault_powers = [
        float(np.mean((signals[fid]["x"] - np.mean(signals[fid]["x"])) ** 2))
        for fid in fault_fids
    ]
    P_ref = float(np.median(fault_powers))
    print(f"Computed P_ref across {len(fault_fids)} fault files: {P_ref:.6f}")

    bundle = {
        "model": model,
        "svm_aug_model": svm_aug_model,
        "ALL_FEATURES": ALL_FEATURES,
        "CLASS_NAMES": CLASS_NAMES,
        "lp_sos": lp_sos,
        "bp_sos": bp_sos,
        "P_ref": P_ref,
    }
    bundle_path = DEMO_DIR / "rf_lolo3_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"Saved model bundle: {bundle_path}")

    # Save the 10 unseen 3 HP test signals and verified metadata
    test_signals = {}
    for fid in sorted(test_files):
        m_row = manifest_df.loc[fid]
        x_sig = np.asarray(signals[fid]["x"], dtype=np.float64)
        n_win = (len(x_sig) - 2048) // 1024 + 1
        assert n_win == int(m_row["window_count"]), f"Window count mismatch for file {fid}"
        test_signals[fid] = {
            "x": x_sig,
            "meta": {
                "file_id": int(fid),
                "filename": str(m_row["filename"]),
                "fault_class": str(m_row["fault_class"]),
                "severity": str(m_row["severity"]),
                "load_hp": int(m_row["load_hp"]),
                "rpm": float(m_row["rpm"]),
                "window_count": int(m_row["window_count"]),
            },
        }

    test_pkl_path = DEMO_DIR / "test_signals_lolo3.pkl"
    with open(test_pkl_path, "wb") as f:
        pickle.dump(test_signals, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(test_signals)} unseen 3 HP test signals: {test_pkl_path}")


if __name__ == "__main__":
    main()
