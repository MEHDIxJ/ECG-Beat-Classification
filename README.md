# ECG Beat Classification — MIT-BIH Arrhythmia Database

**Machine learning project | Supervised and unsupervised ECG beat analysis**

This project explores ECG heartbeat structure using PCA and K-Means, then classifies individual annotated beats into **normal-family (0)** and **abnormal (1)** categories with supervised models. A local Streamlit application supports browsing previously extracted beats and uploading compatible annotated WFDB recordings.

> **Research/education only.** This is not a medical diagnostic tool. The model is designed for retrospective, annotation-assisted MIT-BIH-style recordings; it is not validated for clinical use, real-time monitoring, arbitrary ECG images, or recordings without heartbeat-location annotations.

## Main results

| Experiment | Balanced accuracy | Abnormal-class F1 |
|---|---:|---:|
| Random Forest, waveform only — 3-fold GroupKFold | 68.39% | 34.83% |
| Random Forest + RR — 3-fold GroupKFold | 74.41% | 51.18% |
| AdaBoost + RR — 3-fold GroupKFold (exploratory) | 80.18% | 52.68% |
| AdaBoost + RR, nested threshold tuning (exploratory) | 75.79% | 51.30% |
| Random Forest + RR — 4-recording development validation | 94.31% | 93.57% |
| **Random Forest + RR — reserved 22-recording test** | **78.02%** | **51.53%** |

**Official reserved-test Random Forest results:** accuracy **86.03%**, balanced accuracy **78.02%**, abnormal precision **41.58%**, abnormal recall **67.75%**, abnormal F1 **51.53%**. Confusion matrix (rows: actual normal-family/abnormal; columns: predicted normal-family/abnormal):

```text
[[39057, 5183],
 [ 1756, 3689]]
```

The unusually strong four-recording development validation result **does not represent final generalization**. Recordings vary considerably in morphology and annotation-type distribution. AdaBoost comparisons were conducted after the original Random Forest final test; they are development/exploratory results, **not independent final-test scores for AdaBoost**.

## Dataset and labeling

- **Source:** [MIT-BIH Arrhythmia Database v1.0.0, PhysioNet](https://physionet.org/content/mitdb/1.0.0/).
- **Selected:** 44 non-paced recordings; excluded paced recordings `102`, `104`, `107`, and `217`.
- **Channel:** MLII selected by its channel *name*, not by fixed index. This matters for recording 114.
- **Sampling:** 360 Hz. Every extracted beat uses **90 samples before** and **162 samples starting at the annotated beat position** (252 samples total, approximately 0.70 s).
- **Binary classes:** `0 = {N, L, R, e, j}` (normal-family); `1 = {A, a, J, S, V, E, F}` (abnormal). Other annotation symbols are excluded.
- **Extracted beats:** 100,679 total: 90,088 normal-family and 10,591 abnormal (~10.52% abnormal).

**Normal-family is a project-specific grouping**, not a statement that all `L`, `R`, `e`, or `j` beats are clinically normal.

### Recording-independent split

| Partition | Recordings | Beats |
|---|---:|---:|
| Training | 18 | 41,869 |
| Development validation | 4 | 9,125 |
| Reserved test | 22 | 49,685 |

Groups were defined by recording ID, so no recording is shared between partitions. For the saved final Random Forest, the 18 training + 4 validation recordings (50,994 beats) were used to fit the model, and the 22 reserved test recordings (49,685 beats) were evaluated once. The original held-out test was later inspected for error analysis, so subsequent model experiments must not be presented as a new independent evaluation on that same test set.

## Feature processing and prediction

1. Read the WFDB `.hea` header, `.dat` signal, and `.atr` expert annotations.
2. Identify the **MLII** lead and annotated positions for the selected beat types.
3. Extract a **252-sample** waveform around each eligible annotation; exclude incomplete boundary windows.
4. **Normalize each beat independently:** subtract its median, then divide by the maximum absolute centered amplitude (with a small nonzero floor).
5. Add three **RR interval** features in this order: previous RR (seconds), next RR (seconds), and previous RR relative to the median of up to five preceding intervals (including the current previous RR).
6. The final feature vector has **255 values**: 252 normalized waveform samples + 3 RR features.
7. Load `models/random_forest_rr_final.joblib` and call `predict` / `predict_proba` to classify a beat. The abnormal-class score is **not a clinically calibrated probability**.

The model was trained with `RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1)`, with no PCA in the final classifier. The expert **class label is not supplied as an input feature**, but the expert **beat locations are needed** to extract windows and compute RR intervals. `Next RR` uses a following beat, making this a **retrospective**, not immediate real-time, pipeline.

## Methods and experiments

- **Unsupervised:** per-beat normalization, PCA, K-Means (2 clusters), cluster-versus-expert-label analysis. Clusters do not necessarily map one-to-one to normal/abnormal classes.
- **Supervised:** Logistic Regression, balanced Logistic Regression, Decision Tree, Random Forest with/without PCA, Random Forest with/without RR features, and AdaBoost.
- **Validation:** recording-independent 3-fold GroupKFold on training recordings; recording-level error inspection; nested GroupKFold to assess AdaBoost threshold selection.
- **Label-availability experiment:** 10%, 25%, 50%, and 100% labeled training beats with repeated seeds and GroupKFold.
- **Final test:** reserved 22 recordings; full confusion matrix and recording/annotation-symbol-specific error analysis.

## Project organization

```text
ECG-Beat-Classification/
├── app.py                           # Streamlit interface
├── README.md
├── requirements.txt
├── 01_ecg_exploration.ipynb
├── 02_dataset_preparation.ipynb
├── 03_data_splitting.ipynb
├── 04_unsupervised_learning.ipynb
├── 05_supervised_learning.ipynb
├── data/
│   ├── raw/                         # MIT-BIH .dat/.hea/.atr files (local)
│   └── processed/
│       ├── ecg_beats_44.npz         # X, y, groups, symbols, positions
│       ├── ecg_split_44.npz         # Original recording-independent indices
│       └── ecg_rr_features_44.npy  # 3 RR features per extracted beat
├── models/
│   └── random_forest_rr_final.joblib
└── results/
    ├── final_test_metrics.csv
    ├── final_test_predictions.npy
    ├── final_test_by_recording.csv
    ├── final_test_error_analysis.csv
    ├── labeled_data_repeated_cv.csv
    ├── labeled_data_summary.csv
    ├── adaboost_groupkfold.csv
    ├── adaboost_nested_groupkfold.csv
    ├── adaboost_threshold_exploration.csv
    ├── model_comparison_exploratory.csv
    └── figures/
        ├── final_test_confusion_matrix.png
        ├── model_comparison_groupkfold.png
        ├── labeled_data_learning_curve.png
        └── test_errors_by_recording.png
```

All listed local data/model/result assets are needed for the **full** notebook-plus-app workflow. They are **not automatically included in a public GitHub repository**. If datasets and models are omitted from the repository, the original `app.py` will show a missing-files error until they are restored.

## Install and run locally (Windows / VS Code)

Requirements: **Python 3.11** recommended (development environment: Python 3.11.9) and VS Code with Python/Jupyter extensions.

In PowerShell, from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the `py` command is unavailable, use the full path to your Python 3.11 interpreter to run `-m venv .venv`. Do **not** reuse a `.venv` copied from another computer. Install the project's verified `requirements.txt`, including Streamlit; if Streamlit was installed **after** the requirements file was generated, refresh it with `python -m pip freeze > requirements.txt` from the project's active environment.

Open **http://localhost:8501** (local access only). For notebooks, select the `.venv` kernel in VS Code. Run notebooks in numbered order only when rebuilding the project; some model fitting and nested cross-validation operations are computationally expensive. Use the saved assets for normal demonstrations instead.

### Interface mode 1: Browse saved beats

Choose a dataset partition, MIT-BIH recording, and heartbeat. The app shows the original MLII waveform, Random Forest prediction, expert class, model score, and RR interval values. This mode requires the processed `.npz` / `.npy` files and the saved model.

### Interface mode 2: Upload a complete annotated recording

Upload **three matching WFDB files** such as `100.hea`, `100.dat`, `100.atr`, preferably from `data/raw/` or [PhysioNet](https://physionet.org/content/mitdb/1.0.0/). The app checks for an MLII lead and **360 Hz**, extracts/classifies eligible beats, displays a single-beat waveform and nearby signal overview, compares with expert annotations, and allows CSV prediction export. The app currently limits uploaded file size to **40 MiB per file** internally, despite any larger Streamlit uploader UI limit.

It **does not support** raw unannotated ECG, standalone screenshots/PDFs, arbitrary CSV formats, or automatic R-peak detection. Predictions from recordings already present in the project's train/test partitions are demonstrations of the existing model, **not independent validation**.

## Reproducibility and limitations

- The saved Random Forest expects **exactly 255 features in the original order**. A different lead, sampling rate, normalization, or RR definition changes the input distribution.
- The model was successfully reloaded with scikit-learn **1.9.1**, and its saved predictions matched the final-test prediction file in the original environment.
- The full dataset and all split groups must remain available to reproduce training results.
- Class imbalance, recording-to-recording changes, class-label grouping, and missed atrial premature/fusion beats limit generalization.
- The original test F1 (**51.53%**) is the appropriate reference for the final Random Forest model, not its much higher four-recording validation F1.
- Uploaded WFDB data are processed temporarily by the **machine hosting Streamlit**. Do not submit identifiable patient information or deploy publicly without proper privacy/security review.
- `joblib` files use pickle-compatible loading: **never load untrusted model files**.

## GitHub publication and cloud deployment

Publishing the **code/notebooks/figures/README** on GitHub can help reviewers inspect the project. Public hosting is optional unless your assignment explicitly requests it. **GitHub is code hosting; it does not automatically host a running Streamlit app.** For an online demo, Streamlit Community Cloud can deploy an `app.py` from a GitHub repository: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

**Before publishing:**

1. Do not commit `.venv/`, `.venv_old/`, local caches, secrets, or private content.
2. Check sizes of `.npz`, `.npy`, `.joblib`, `.dat`, etc. Standard GitHub Git commits warn at >50 MiB/file and block >100 MiB/file. Consider excluding raw/processed datasets and providing official PhysioNet access instructions; large model/data distribution may require Git LFS or another deliberately configured storage approach.
3. If you exclude the model or processed data, **the current Streamlit app cannot deploy unchanged**: it eagerly loads all of them at startup, even for upload-only use. A deployable upload-only version would need to load only the trusted model plus any required compact metadata, and handle any model-size/distribution constraints.
4. Refresh `requirements.txt` after adding Streamlit; verify package compatibility and hosting resources.
5. For a supervisor demonstration, running the app locally and sharing a short video/screenshots is entirely reasonable.

For a safe code-first repository layout, see the accompanying `.gitignore` example. Review its exclusions against your submission requirements before committing.

## Dataset citation and license

Moody, G., & Mark, R. (2005). *MIT-BIH Arrhythmia Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305

Original publication: Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45–50.

MIT-BIH data are distributed under **Open Data Commons Attribution License v1.0**. Attribute the original dataset if redistributing its files. Code licensing, if any, should be selected separately by the project authors.
