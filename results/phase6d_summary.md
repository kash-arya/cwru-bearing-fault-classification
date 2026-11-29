# Phase 6d: Noise-Augmented Training & Unseen-SNR Extrapolation

**Protocol**: All training sets use only split `train_files` and Phase 6 noise repetitions `{0, 1}`. All evaluations use unseen `test_files` cleanly or with held-out repetition `2` (`84` fitted pipelines: `4 regimes x 7 splits x 3 models`).

## 1. LOLO Mean Macro-F1 & Normal Recall: Unseen 5 dB Extrapolation (`clean + 20 & 10 dB` Train -> `5 dB` Test)

### Variant B 5 dB (Fixed Floor — Held-out Test)

| Model | Training Regime | Macro-F1 | Normal Recall | Inner Recall | Ball Recall | Outer Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | clean_only | 0.4297 | 0.9487 | 0.4830 | 0.0695 | 0.7127 |
| SVM | aug_both_20_10 | 0.8873 | 0.9979 | 0.9180 | 0.7626 | 0.9469 |
| SVM | aug_varA_all | 0.8668 | 0.6393 | 0.9492 | 0.8731 | 0.9519 |
| SVM | aug_both_all | 0.9468 | 1.0000 | 0.9287 | 0.9015 | 0.9731 |
| RF | clean_only | 0.6174 | 0.0000 | 0.8881 | 0.9950 | 0.6716 |
| RF | aug_both_20_10 | 0.6291 | 0.0385 | 0.8697 | 0.9972 | 0.6674 |
| RF | aug_varA_all | 0.6300 | 0.0000 | 0.9611 | 0.9929 | 0.6674 |
| RF | aug_both_all | 0.9843 | 1.0000 | 0.9590 | 0.9894 | 0.9887 |
| XGB | clean_only | 0.6240 | 0.0000 | 0.9518 | 0.9249 | 0.7184 |
| XGB | aug_both_20_10 | 0.7032 | 0.1755 | 0.9413 | 0.9915 | 0.6900 |
| XGB | aug_varA_all | 0.6343 | 0.0085 | 0.9647 | 0.9901 | 0.6688 |
| XGB | aug_both_all | 0.9838 | 0.9979 | 0.9576 | 0.9880 | 0.9908 |

### Variant A 5 dB (Per-File SNR — Held-out Test)

| Model | Training Regime | Macro-F1 | Normal Recall | Inner Recall | Ball Recall | Outer Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | clean_only | 0.2776 | 0.9828 | 0.1184 | 0.1446 | 0.4239 |
| SVM | aug_both_20_10 | 0.9354 | 1.0000 | 0.9074 | 0.8845 | 0.9555 |
| SVM | aug_varA_all | 0.9604 | 1.0000 | 0.9421 | 0.9320 | 0.9689 |
| SVM | aug_both_all | 0.9581 | 1.0000 | 0.9145 | 0.9490 | 0.9724 |
| RF | clean_only | 0.9219 | 1.0000 | 0.8846 | 0.9965 | 0.8012 |
| RF | aug_both_20_10 | 0.9648 | 1.0000 | 0.8697 | 0.9986 | 0.9915 |
| RF | aug_varA_all | 0.9868 | 1.0000 | 0.9625 | 0.9957 | 0.9887 |
| RF | aug_both_all | 0.9831 | 1.0000 | 0.9498 | 0.9908 | 0.9915 |
| XGB | clean_only | 0.9017 | 0.8155 | 0.9383 | 0.9717 | 0.8331 |
| XGB | aug_both_20_10 | 0.9839 | 1.0000 | 0.9463 | 0.9950 | 0.9944 |
| XGB | aug_varA_all | 0.9862 | 0.9741 | 0.9718 | 0.9943 | 0.9944 |
| XGB | aug_both_all | 0.9873 | 1.0000 | 0.9654 | 0.9901 | 0.9936 |

### Clean Test Evaluation (Regression Check)

| Model | Training Regime | Macro-F1 | Normal Recall | Inner Recall | Ball Recall | Outer Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | clean_only | 0.9760 | 1.0000 | 0.9393 | 0.9759 | 0.9901 |
| SVM | aug_both_20_10 | 0.9740 | 1.0000 | 0.9195 | 0.9880 | 0.9901 |
| SVM | aug_varA_all | 0.9737 | 1.0000 | 0.9195 | 0.9851 | 0.9943 |
| SVM | aug_both_all | 0.9735 | 1.0000 | 0.9153 | 0.9873 | 0.9936 |
| RF | clean_only | 0.9852 | 1.0000 | 0.9541 | 0.9929 | 0.9936 |
| RF | aug_both_20_10 | 0.9815 | 1.0000 | 0.9491 | 0.9851 | 0.9936 |
| RF | aug_varA_all | 0.9839 | 1.0000 | 0.9555 | 0.9865 | 0.9936 |
| RF | aug_both_all | 0.9792 | 1.0000 | 0.9442 | 0.9837 | 0.9929 |
| XGB | clean_only | 0.9835 | 1.0000 | 0.9491 | 0.9887 | 0.9965 |
| XGB | aug_both_20_10 | 0.9835 | 1.0000 | 0.9470 | 0.9894 | 0.9979 |
| XGB | aug_varA_all | 0.9850 | 1.0000 | 0.9555 | 0.9887 | 0.9958 |
| XGB | aug_both_all | 0.9846 | 1.0000 | 0.9604 | 0.9851 | 0.9972 |

## 2. Cross-Severity Mean Macro-F1 (`sev_0.007, sev_0.014, sev_0.021`)

### Clean Test Evaluation

| Model | Training Regime | Macro-F1 | Normal Recall | Inner Recall | Ball Recall | Outer Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | clean_only | 0.5968 | 1.0000 | 0.6172 | 0.9568 | 0.2681 |
| SVM | aug_both_20_10 | 0.5184 | 1.0000 | 0.4054 | 0.9696 | 0.1812 |
| SVM | aug_both_all | 0.5551 | 1.0000 | 0.4650 | 0.9696 | 0.1974 |
| RF | clean_only | 0.6112 | 1.0000 | 0.3333 | 0.9993 | 0.5218 |
| RF | aug_both_20_10 | 0.4901 | 1.0000 | 0.0000 | 0.9986 | 0.5049 |
| RF | aug_both_all | 0.5800 | 1.0000 | 0.0480 | 0.9887 | 0.6645 |
| XGB | clean_only | 0.4871 | 1.0000 | 0.3800 | 0.9922 | 0.0000 |
| XGB | aug_both_20_10 | 0.5911 | 1.0000 | 0.4039 | 0.9979 | 0.3459 |
| XGB | aug_both_all | 0.6059 | 1.0000 | 0.4372 | 0.9880 | 0.2219 |

### Variant B 5 dB (Held-out Test)

| Model | Training Regime | Macro-F1 | Normal Recall | Inner Recall | Ball Recall | Outer Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | clean_only | 0.2895 | 0.9174 | 0.3654 | 0.0644 | 0.4087 |
| SVM | aug_both_20_10 | 0.4886 | 1.0000 | 0.4528 | 0.7201 | 0.2215 |
| SVM | aug_both_all | 0.5424 | 1.0000 | 0.5202 | 0.8796 | 0.2335 |
| RF | clean_only | 0.3494 | 0.0000 | 0.3333 | 0.9965 | 0.3817 |
| RF | aug_both_20_10 | 0.2703 | 0.0000 | 0.0000 | 0.9993 | 0.5106 |
| RF | aug_both_all | 0.5603 | 1.0000 | 0.0078 | 0.9858 | 0.6660 |
| XGB | clean_only | 0.2108 | 0.0000 | 0.3552 | 0.9412 | 0.0014 |
| XGB | aug_both_20_10 | 0.3590 | 0.0370 | 0.3658 | 0.9929 | 0.3296 |
| XGB | aug_both_all | 0.5512 | 1.0000 | 0.3546 | 0.9851 | 0.1965 |
