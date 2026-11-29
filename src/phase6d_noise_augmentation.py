"""Phase 6d: Noise-Augmented Training & Unseen-Severity Noise Extrapolation.

Evaluates SVM (RBF), Random Forest, and XGBoost across all 7 splits under
clean-only and noise-augmented training regimes using strict file and
noise-realization separation:
- Training uses split train_files and Phase 6 cache repetitions {0, 1} only.
- Evaluation uses split test_files (clean) and held-out repetition 2.

Tests three scientific questions:
1. Unseen noise-level extrapolation: train on clean + 20 dB + 10 dB (Variants A & B),
   test on unseen 5 dB.
2. Cross-variant noise transfer: train on clean + Variant A (30..5 dB),
   test on unseen Variant B (fixed industrial background floor).
3. Full noise-range augmentation & Cross-Severity trade-off across SVM, RF, XGBoost.
"""
# Reads: data/processed/phase2_features_lp3500.csv, data/processed/phase3_splits.json, data/processed/phase4_best_params.json, data/processed/phase6_cache/features/*.pkl
# Writes: results/phase6d_noise_augmentation_metrics.csv, results/fig_phase6d_extrapolation.png, results/phase6d_summary.md

import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir / "src"))

from phase2_features import ALL_FEATURES
from phase4_train_eval import CLASS_NAMES, CLASS_TO_IDX, CorrelationFilter, SPLIT_NAMES, to_markdown_table

MODELS = ["svm", "rf", "xgb"]
EVAL_VARIANTS = ["variant_A", "variant_B"]
EVAL_SNRS = [30, 20, 10, 5]
TRAIN_REPS = [0, 1]
TEST_REP = 2

# Mapping from training regime name to list of (variant, snr_db) passes merged with clean train windows
REGIMES = {
    "clean_only": [],
    "aug_both_20_10": [
        ("variant_A", 20), ("variant_A", 10),
        ("variant_B", 20), ("variant_B", 10),
    ],
    "aug_varA_all": [
        ("variant_A", 30), ("variant_A", 20), ("variant_A", 10), ("variant_A", 5),
    ],
    "aug_both_all": [
        ("variant_A", 30), ("variant_A", 20), ("variant_A", 10), ("variant_A", 5),
        ("variant_B", 30), ("variant_B", 20), ("variant_B", 10), ("variant_B", 5),
    ],
}


def build_estimator(model_name: str, best_params: dict, s_name: str):
    """Instantiate SVM, RF, or XGB with Phase 4 tuned split hyperparameters."""
    if model_name == "svm":
        p = best_params["svm"][s_name]["best_params"]
        return Pipeline([
            ("corr", CorrelationFilter(0.95)),
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], class_weight="balanced", random_state=42)),
        ])
    if model_name == "rf":
        p = best_params["rf"][s_name]["best_params"]
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=p["min_samples_leaf"],
            max_depth=p["max_depth"],
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "xgb":
        p = best_params["xgb"][s_name]["best_params"]
        return XGBClassifier(
            n_estimators=200,
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_estimator(model_name: str, est, X_tr: np.ndarray, y_tr: np.ndarray) -> None:
    """Fit classifier with balanced class weighting matching Phase 4 and Phase 6."""
    if model_name == "xgb":
        sw = compute_sample_weight("balanced", y_tr)
        est.fit(X_tr, y_tr, sample_weight=sw)
    else:
        est.fit(X_tr, y_tr)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute Macro-F1 and per-class recall for all 4 CWRU classes."""
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0.0))
    rec = recall_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0.0)
    return {
        "macro_f1": f1,
        "recall_Normal": float(rec[0]),
        "recall_Inner Race": float(rec[1]),
        "recall_Ball": float(rec[2]),
        "recall_Outer Race": float(rec[3]),
    }


def make_figure(df_metrics: pd.DataFrame, out_path: Path) -> None:
    """Plot LOLO and Cross-Severity comparison across models and training regimes."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
    panel_specs = [
        ("LOLO: Unseen 5 dB Extrapolation\n(Train: clean + 20 & 10 dB)", "lolo", "aug_both_20_10", "variant_B", "5"),
        ("LOLO: Cross-Variant Transfer\n(Train: clean + Var A -> Test: Var B 5 dB)", "lolo", "aug_varA_all", "variant_B", "5"),
        ("Cross-Severity: Variant B 5 dB\n(Train: clean vs clean + 20 & 10 dB)", "sev", "aug_both_20_10", "variant_B", "5"),
    ]
    model_labels = ["SVM (RBF)", "Random Forest", "XGBoost"]
    x = np.arange(len(MODELS))
    width = 0.25

    for ax, (title, s_grp, aug_regime, ev_var, ev_snr) in zip(axes, panel_specs):
        clean_vals = []
        aug_vals = []
        oracle_vals = []
        for m in MODELS:
            sub_c = df_metrics[
                (df_metrics["regime"] == "clean_only")
                & (df_metrics["model"] == m)
                & (df_metrics["split_group"] == s_grp)
                & (df_metrics["eval_variant"] == ev_var)
                & (df_metrics["eval_snr_db"] == ev_snr)
            ]
            sub_a = df_metrics[
                (df_metrics["regime"] == aug_regime)
                & (df_metrics["model"] == m)
                & (df_metrics["split_group"] == s_grp)
                & (df_metrics["eval_variant"] == ev_var)
                & (df_metrics["eval_snr_db"] == ev_snr)
            ]
            sub_o = df_metrics[
                (df_metrics["regime"] == "aug_both_all")
                & (df_metrics["model"] == m)
                & (df_metrics["split_group"] == s_grp)
                & (df_metrics["eval_variant"] == ev_var)
                & (df_metrics["eval_snr_db"] == ev_snr)
            ]
            clean_vals.append(float(sub_c["macro_f1"].mean()))
            aug_vals.append(float(sub_a["macro_f1"].mean()))
            oracle_vals.append(float(sub_o["macro_f1"].mean()))

        b1 = ax.bar(x - width, clean_vals, width, label="Clean-Only Train", color="#94a3b8")
        b2 = ax.bar(x, aug_vals, width, label="Restricted Noise Aug (Extrap.)", color="#2563eb")
        b3 = ax.bar(x + width, oracle_vals, width, label="Full-Range Aug (30..5 dB)", color="#16a34a")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, fontsize=9)
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Mean Macro-F1 (held-out rep 2)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Phase 6d: Noise-Augmented Extrapolation Across SVM, Random Forest, and XGBoost", fontsize=12, fontweight="bold", y=0.97)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, fontsize=9, framealpha=0.95)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.85])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    data_dir = root_dir / "data" / "processed"
    cache_dir = data_dir / "phase6_cache" / "features"
    results_dir = root_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 6d: NOISE-AUGMENTED TRAINING & EXTRAPOLATION (SVM, RF, XGBoost)")
    print("=" * 80)

    df_clean = pd.read_csv(data_dir / "phase2_features_lp3500.csv", keep_default_na=False)
    assert len(df_clean) == 4643, f"Expected 4643 clean rows, got {len(df_clean)}"

    with open(data_dir / "phase3_splits.json", "r", encoding="utf-8") as f:
        splits_json = json.load(f)

    with open(data_dir / "phase4_best_params.json", "r", encoding="utf-8") as f:
        best_params = json.load(f)

    cached_dfs = {}
    for variant in EVAL_VARIANTS:
        for snr_db in EVAL_SNRS:
            for rep in TRAIN_REPS + [TEST_REP]:
                p = cache_dir / f"{variant}__snr{snr_db}__rep{rep}.pkl"
                assert p.exists(), f"Missing Phase 6 cache file: {p}. Run phase6_noise_robustness.py first."
                with open(p, "rb") as f:
                    cached_dfs[(variant, snr_db, rep)] = pickle.load(f)

    print(f"Loaded clean table ({len(df_clean)} rows) and {len(cached_dfs)} cached noisy passes.")

    # Pre-build evaluation test DataFrames per (split, eval_variant, eval_snr)
    eval_sets = {}
    for s_name in SPLIT_NAMES:
        te_files = splits_json[s_name]["test_files"]
        df_c_te = df_clean[df_clean["file_id"].isin(te_files)]
        eval_sets[(s_name, "clean", "clean")] = (
            df_c_te[ALL_FEATURES].values,
            np.array([CLASS_TO_IDX[c] for c in df_c_te["fault_class"]], dtype=int),
        )
        for ev_var in EVAL_VARIANTS:
            for ev_snr in EVAL_SNRS:
                df_n_te = cached_dfs[(ev_var, ev_snr, TEST_REP)]
                sub = df_n_te[df_n_te["file_id"].isin(te_files)]
                eval_sets[(s_name, ev_var, str(ev_snr))] = (
                    sub[ALL_FEATURES].values,
                    np.array([CLASS_TO_IDX[c] for c in sub["fault_class"]], dtype=int),
                )

    rows = []
    for regime_name, aug_specs in REGIMES.items():
        t_reg = time.time()
        for s_name in SPLIT_NAMES:
            tr_files = splits_json[s_name]["train_files"]
            s_grp = "lolo" if "lolo" in s_name else "sev"

            tr_parts = [df_clean[df_clean["file_id"].isin(tr_files)]]
            for var_name, snr_db in aug_specs:
                for rep in TRAIN_REPS:
                    df_rep = cached_dfs[(var_name, snr_db, rep)]
                    tr_parts.append(df_rep[df_rep["file_id"].isin(tr_files)])

            tr_df = pd.concat(tr_parts, ignore_index=True)
            X_tr = tr_df[ALL_FEATURES].values
            y_tr = np.array([CLASS_TO_IDX[c] for c in tr_df["fault_class"]], dtype=int)

            for model_name in MODELS:
                est = build_estimator(model_name, best_params, s_name)
                fit_estimator(model_name, est, X_tr, y_tr)

                # Clean test evaluation
                X_c, y_c = eval_sets[(s_name, "clean", "clean")]
                metrics_c = evaluate_predictions(y_c, est.predict(X_c))
                rows.append({
                    "regime": regime_name,
                    "model": model_name,
                    "split": s_name,
                    "split_group": s_grp,
                    "eval_variant": "clean",
                    "eval_snr_db": "clean",
                    **metrics_c,
                })

                # Noisy test evaluations (held-out repetition 2)
                for ev_var in EVAL_VARIANTS:
                    for ev_snr in EVAL_SNRS:
                        X_te, y_te = eval_sets[(s_name, ev_var, str(ev_snr))]
                        metrics_n = evaluate_predictions(y_te, est.predict(X_te))
                        rows.append({
                            "regime": regime_name,
                            "model": model_name,
                            "split": s_name,
                            "split_group": s_grp,
                            "eval_variant": ev_var,
                            "eval_snr_db": str(ev_snr),
                            **metrics_n,
                        })
        print(f"  Completed regime '{regime_name}' across 7 splits x 3 models in {time.time() - t_reg:.2f}s")

    df_out = pd.DataFrame(rows)
    csv_path = results_dir / "phase6d_noise_augmentation_metrics.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path} ({len(df_out)} rows)")

    fig_path = results_dir / "fig_phase6d_extrapolation.png"
    make_figure(df_out, fig_path)
    print(f"Saved: {fig_path}")

    # Build concise summary markdown with key comparison tables
    summary_lines = [
        "# Phase 6d: Noise-Augmented Training & Unseen-SNR Extrapolation\n",
        "**Protocol**: All training sets use only split `train_files` and Phase 6 noise repetitions `{0, 1}`. All evaluations use unseen `test_files` cleanly or with held-out repetition `2` (`84` fitted pipelines: `4 regimes x 7 splits x 3 models`).\n",
        "## 1. LOLO Mean Macro-F1 & Normal Recall: Unseen 5 dB Extrapolation (`clean + 20 & 10 dB` Train -> `5 dB` Test)\n",
    ]

    def summary_table(s_grp: str, ev_var: str, ev_snr: str, regimes_show: list[str]) -> str:
        t_rows = []
        for m in MODELS:
            for reg in regimes_show:
                sub = df_out[
                    (df_out["regime"] == reg)
                    & (df_out["model"] == m)
                    & (df_out["split_group"] == s_grp)
                    & (df_out["eval_variant"] == ev_var)
                    & (df_out["eval_snr_db"] == ev_snr)
                ]
                t_rows.append({
                    "Model": m.upper(),
                    "Training Regime": reg,
                    "Macro-F1": f"{sub['macro_f1'].mean():.4f}",
                    "Normal Recall": f"{sub['recall_Normal'].mean():.4f}",
                    "Inner Recall": f"{sub['recall_Inner Race'].mean():.4f}",
                    "Ball Recall": f"{sub['recall_Ball'].mean():.4f}",
                    "Outer Recall": f"{sub['recall_Outer Race'].mean():.4f}",
                })
        return to_markdown_table(pd.DataFrame(t_rows))

    summary_lines.append("### Variant B 5 dB (Fixed Floor — Held-out Test)\n")
    summary_lines.append(summary_table("lolo", "variant_B", "5", ["clean_only", "aug_both_20_10", "aug_varA_all", "aug_both_all"]))
    summary_lines.append("\n### Variant A 5 dB (Per-File SNR — Held-out Test)\n")
    summary_lines.append(summary_table("lolo", "variant_A", "5", ["clean_only", "aug_both_20_10", "aug_varA_all", "aug_both_all"]))
    summary_lines.append("\n### Clean Test Evaluation (Regression Check)\n")
    summary_lines.append(summary_table("lolo", "clean", "clean", ["clean_only", "aug_both_20_10", "aug_varA_all", "aug_both_all"]))
    summary_lines.append("\n## 2. Cross-Severity Mean Macro-F1 (`sev_0.007, sev_0.014, sev_0.021`)\n")
    summary_lines.append("### Clean Test Evaluation\n")
    summary_lines.append(summary_table("sev", "clean", "clean", ["clean_only", "aug_both_20_10", "aug_both_all"]))
    summary_lines.append("\n### Variant B 5 dB (Held-out Test)\n")
    summary_lines.append(summary_table("sev", "variant_B", "5", ["clean_only", "aug_both_20_10", "aug_both_all"]))

    md_path = results_dir / "phase6d_summary.md"
    md_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Saved: {md_path}")
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
