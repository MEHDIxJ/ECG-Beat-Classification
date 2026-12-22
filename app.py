"""Educational MIT-BIH ECG beat classification demo.

Run from the project root:
    python -m streamlit run app.py

Uses the saved 255-feature Random Forest and the exact precomputed RR features.
No model training, resampling, or metric selection occurs in this application.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import warnings

import pandas as pd
import wfdb
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

import joblib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "ecg_beats_44.npz"
RR_FILE = ROOT / "data" / "processed" / "ecg_rr_features_44.npy"
SPLIT_FILE = ROOT / "data" / "processed" / "ecg_split_44.npz"
MODEL_FILE = ROOT / "models" / "random_forest_rr_final.joblib"
FS = 360

st.set_page_config(page_title="ECG Beat Classifier", page_icon="🫀", layout="wide")

st.title("🫀 ECG Beat Classification")
st.caption("MIT-BIH Arrhythmia Database · Random Forest + RR intervals · Educational demonstration")


@st.cache_resource(show_spinner="Loading ECG data and saved model…")
def load_assets():
    missing = [str(p.relative_to(ROOT)) for p in (DATA_FILE, RR_FILE, SPLIT_FILE, MODEL_FILE) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing project files: " + ", ".join(missing))

    with np.load(DATA_FILE, allow_pickle=False) as dataset:
        waveforms = dataset["X"]
        labels = dataset["y"]
        groups = dataset["groups"].astype(str)
        symbols = dataset["symbols"].astype(str)
    rr = np.load(RR_FILE, allow_pickle=False)
    with np.load(SPLIT_FILE, allow_pickle=False) as splits:
        train_indices = splits["train_indices"]
        val_indices = splits["val_indices"]
        test_indices = splits["test_indices"]

    # Load only a model file you created yourself or otherwise trust.
    model = joblib.load(MODEL_FILE)
    n = len(labels)
    if waveforms.shape != (n, 252) or rr.shape != (n, 3):
        raise ValueError(f"Unexpected shapes: X={waveforms.shape}, RR={rr.shape}, y={labels.shape}")
    if groups.shape != (n,) or symbols.shape != (n,):
        raise ValueError("Recording IDs or symbols do not align with the dataset")
    if model.n_features_in_ != 255:
        raise ValueError(f"The saved model expects {model.n_features_in_} features, not 255")

    partitions = np.full(n, "Other", dtype="<U14")
    partitions[train_indices] = "Training"
    partitions[val_indices] = "Validation"
    partitions[test_indices] = "Held-out Test"
    return waveforms, labels, groups, symbols, rr, partitions, model


try:
    X, y, groups, symbols, rr, partitions, model = load_assets()
except Exception as exc:
    st.error(f"Could not initialize the demo: {exc}")
    st.info("Run this app from the ECG-Beat-Classification project containing the data/ and models/ folders.")
    st.stop()

tab_explorer, tab_upload = st.tabs(["📚 Browse saved beats", "📤 Upload ECG recording"])

with tab_explorer:
    st.sidebar.header("Choose a heartbeat")
    selected_partition = st.sidebar.selectbox(
        "Dataset partition", ["Held-out Test", "Validation", "Training"], index=0
    )
    partition_indices = np.flatnonzero(partitions == selected_partition)
    recording_options = sorted(np.unique(groups[partition_indices]).tolist())
    recording = st.sidebar.selectbox("MIT-BIH recording", recording_options)
    record_indices = partition_indices[groups[partition_indices] == recording]
    beat_num = st.sidebar.number_input(
        "Beat number within this recording", min_value=1, max_value=len(record_indices), value=1, step=1
    )
    idx = int(record_indices[int(beat_num) - 1])

    st.info(
        "This is a retrospective, annotation-assisted demonstration. "
        "RR features were computed from expert-annotated beat positions, and next RR requires a later beat. "
        "It is not a medical diagnostic tool."
    )

    # The identical per-beat normalization used for model training.
    beat = X[idx].astype(np.float64)
    centered = beat - np.median(beat)
    scale = max(float(np.max(np.abs(centered))), 1e-8)
    normalized = centered / scale
    features = np.concatenate([normalized, rr[idx].astype(np.float64)])[None, :]
    assert features.shape == (1, 255)

    predicted = int(model.predict(features)[0])
    positive_idx = int(np.where(model.classes_ == 1)[0][0])
    score = float(model.predict_proba(features)[0, positive_idx])
    actual = int(y[idx])

    class_name = {0: "Normal-family", 1: "Abnormal"}

    st.subheader(f"Recording {recording} · Beat {int(beat_num):,} / {len(record_indices):,}")
    left, mid, right = st.columns(3)
    left.metric("Model prediction", class_name[predicted])
    mid.metric("Expert reference", f"{class_name[actual]} ({symbols[idx]})")
    right.metric("Agreement", "Yes ✓" if predicted == actual else "No ✕")

    st.write(f"**Abnormal-class model score:** {score:.1%}")
    st.caption("This is a model score, not a clinically calibrated probability or diagnosis.")

    fig, ax = plt.subplots(figsize=(10, 3.3))
    time_axis = (np.arange(252) - 90) / FS
    ax.plot(time_axis, beat, color="#0e7490", linewidth=1.7)
    ax.axvline(0, color="#ef4444", linestyle="--", linewidth=1.1, label="Annotated R-peak")
    ax.set_xlabel("Time relative to R-peak (seconds)")
    ax.set_ylabel("MLII amplitude (mV)")
    ax.set_title("Extracted ECG beat — MLII lead")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("RR interval features")
    a, b, c = st.columns(3)
    a.metric("Previous RR", f"{rr[idx, 0]:.3f} s")
    b.metric("Next RR", f"{rr[idx, 1]:.3f} s")
    c.metric("Relative RR", f"{rr[idx, 2]:.3f}")

    with st.expander("How this prediction was generated"):
        st.write(
            "The original 252-point MLII waveform was normalized by subtracting its median "
            "and dividing by its maximum absolute centered amplitude. The three saved RR "
            "features were then appended in this order: previous RR, next RR, relative RR. "
            "The saved 255-feature Random Forest produces the prediction. "
            "The expert label is displayed only for comparison; it is not supplied to the model."
        )
        st.write(f"**Dataset partition:** {selected_partition}; **global beat index:** {idx:,}")

    st.divider()
    st.caption(
        "Normal-family is the project's binary mapping (N, L, R, e, j), not a claim "
        "that all these morphologies are clinically normal. "
        "This interface is an exploratory showcase; it does not change the official held-out test metrics."
    )


# New upload flow: complete WFDB MIT-BIH-style annotated recording (.hea/.dat/.atr).
# This is NOT a raw-signal peak detector. Annotation positions are needed for RR.
NORMAL_SYMBOLS = {"N", "L", "R", "e", "j"}
ABNORMAL_SYMBOLS = {"A", "a", "J", "S", "V", "E", "F"}
BEAT_SYMBOLS = NORMAL_SYMBOLS | ABNORMAL_SYMBOLS
PRE = 90    # 0.25 seconds before R-peak at 360 Hz
POST = 162  # 0.45 seconds after R-peak, endpoint excluded


@st.cache_data(show_spinner="Reading uploaded ECG and classifying beats…")
def analyze_upload(hea_bytes: bytes, dat_bytes: bytes, atr_bytes: bytes, stem: str):
    # Use a temporary local directory and an explicitly constrained basename.
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", stem):
        raise ValueError("Use a simple matching recording name, for example 100.hea, 100.dat, 100.atr")
    if not all((hea_bytes, dat_bytes, atr_bytes)):
        raise ValueError("All three files must contain data.")
    if max(len(hea_bytes), len(dat_bytes), len(atr_bytes)) > 40 * 1024 * 1024:
        raise ValueError("Each file must be 40 MB or smaller for this demo.")

    with TemporaryDirectory(prefix="ecg_upload_") as temp_dir:
        base = Path(temp_dir) / stem
        base.with_suffix(".hea").write_bytes(hea_bytes)
        base.with_suffix(".dat").write_bytes(dat_bytes)
        base.with_suffix(".atr").write_bytes(atr_bytes)

        # WFDB reader names still supported by version 6.3 (legacy aliases).
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*deprecated.*")
            record = wfdb.rdrecord(str(base))
            annotation = wfdb.rdann(str(base), "atr")

    if abs(float(record.fs) - FS) > 1e-6:
        raise ValueError(f"Recording frequency is {record.fs} Hz; this model requires {FS} Hz. Do not silently resample.")
    if "MLII" not in record.sig_name:
        raise ValueError("MLII lead not found. This trained model requires the MLII channel.")
    channel = record.sig_name.index("MLII")
    signal = np.asarray(record.p_signal[:, channel], dtype=float)
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains NaN or infinite values.")

    beat_positions = np.asarray([
        int(pos) for pos, symbol in zip(annotation.sample, annotation.symbol)
        if symbol in BEAT_SYMBOLS
    ], dtype=np.int64)
    beat_symbols = np.asarray([
        str(symbol) for symbol in annotation.symbol if symbol in BEAT_SYMBOLS
    ], dtype=str)

    if len(beat_positions) < 3 or np.any(np.diff(beat_positions) <= 0):
        raise ValueError("Need at least three correctly ordered beat annotations.")
    if beat_positions[0] < 0 or beat_positions[-1] >= len(signal):
        raise ValueError("Annotation position is outside the signal.")
    if len(beat_positions) > 50000:
        raise ValueError("This demo supports up to 50,000 annotated beats per recording.")

    intervals = np.diff(beat_positions) / FS
    if np.any(intervals <= 0):
        raise ValueError("Invalid RR intervals.")
    fallback = float(np.median(intervals))

    prev_rr = np.full(len(beat_positions), np.nan, dtype=float)
    next_rr = np.full(len(beat_positions), np.nan, dtype=float)
    relative_rr = np.full(len(beat_positions), np.nan, dtype=float)
    prev_rr[1:] = intervals
    next_rr[:-1] = intervals
    # EXACTLY reproduce the notebook's previous-five-interval definition:
    # current previous RR is included in the local median.
    for i in range(1, len(beat_positions)):
        history = intervals[max(0, i - 5):i]
        relative_rr[i] = prev_rr[i] / np.median(history)

    keep = ((beat_positions >= PRE) &
            (beat_positions + POST <= len(signal)))
    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError("No beats have a complete 252-sample waveform window.")
    valid_positions = beat_positions[indices]
    valid_symbols = beat_symbols[indices]
    waveform = np.stack([signal[pos - PRE:pos + POST] for pos in valid_positions])
    rr = np.column_stack([prev_rr[indices], next_rr[indices], relative_rr[indices]])
    rr = np.nan_to_num(rr, nan=fallback, posinf=fallback, neginf=fallback).astype(np.float32)

    centered = waveform - np.median(waveform, axis=1, keepdims=True)
    normalized = centered / np.maximum(
        np.max(np.abs(centered), axis=1, keepdims=True), 1e-8
    )
    features = np.column_stack([normalized, rr])
    if features.shape[1] != 255 or not np.isfinite(features).all():
        raise ValueError("Feature preparation failed (expected 255 finite values per beat).")

    # A trusted model is loaded from this project's own model directory.
    predicted = model.predict(features).astype(int)
    abnormal_column = int(np.flatnonzero(model.classes_ == 1)[0])
    scores = model.predict_proba(features)[:, abnormal_column]
    expert_labels = np.asarray([int(s in ABNORMAL_SYMBOLS) for s in valid_symbols], dtype=int)

    table = pd.DataFrame({
        "Beat": np.arange(1, len(indices) + 1),
        "Sample": valid_positions,
        "Time (s)": valid_positions / FS,
        "Symbol": valid_symbols,
        "Expert class": np.where(expert_labels == 1, "Abnormal", "Normal-family"),
        "Predicted class": np.where(predicted == 1, "Abnormal", "Normal-family"),
        "Abnormal model score": scores,
        "Previous RR (s)": rr[:, 0],
        "Next RR (s)": rr[:, 1],
        "Relative RR": rr[:, 2],
        "Matches annotation": predicted == expert_labels,
    })
    # Keep waveform and context signal for interactive charts.
    return table, waveform, signal, expert_labels, predicted


with tab_upload:
    st.subheader("Upload a complete annotated WFDB ECG recording")
    st.write(
        "Upload three files from the **same recording**, such as "
        "`100.hea`, `100.dat`, and `100.atr`. We read the MLII lead, use expert "
        "beat positions to compute RR intervals, and classify each extracted beat."
    )
    st.warning(
        "Educational retrospective research demo only. Do not use this for diagnosis. "
        "This model assumes 360 Hz, MLII, annotated R-peaks, and MIT-BIH-like signals. "
        "The expert labels are used for locating beats and comparison, NOT supplied as a class feature."
    )
    uploads = st.file_uploader(
        "Choose matching .hea, .dat and .atr files",
        type=["hea", "dat", "atr"],
        accept_multiple_files=True,
        help="For example: 100.hea, 100.dat, 100.atr",
        key="wfdb_files",
    )
    files = {f.name.lower().rsplit(".", 1)[-1]: f for f in uploads}
    ok = False
    stem = None
    if uploads:
        if len(uploads) != 3 or set(files) != {"hea", "dat", "atr"}:
            st.error("Choose exactly one .hea, one .dat, and one .atr file.")
        else:
            stems = {f.name.rsplit(".", 1)[0] for f in uploads}
            if len(stems) != 1:
                st.error("All three filenames must have the same base name (e.g., 100).")
            else:
                stem = stems.pop()
                ok = bool(re.fullmatch(r"[A-Za-z0-9_-]{1,60}", stem))
                if not ok:
                    st.error("Use only letters, digits, underscores, and hyphens in the recording name.")
    if ok and stem:
        st.success(f"Ready to analyze recording: {stem}")
        try:
            table, waveforms, full_signal, actual, predicted = analyze_upload(
                files["hea"].getvalue(), files["dat"].getvalue(), files["atr"].getvalue(), stem
            )
        except Exception as exc:
            st.error(f"Unable to analyze this recording: {exc}")
        else:
            total = len(table)
            n_abnormal = int(np.sum(predicted))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Beats classified", f"{total:,}")
            c2.metric("Predicted normal-family", f"{total-n_abnormal:,}")
            c3.metric("Predicted abnormal", f"{n_abnormal:,}")
            c4.metric("Agreement with annotations", f"{np.mean(actual == predicted):.1%}")
            st.caption("Agreement is for this uploaded annotated recording, not a validated clinical performance estimate.")

            st.subheader("Inspect an individual beat")
            chosen = st.slider("Beat index", 1, total, 1)
            j = chosen - 1
            r = table.iloc[j]
            col1, col2, col3 = st.columns(3)
            col1.metric("Prediction", r["Predicted class"])
            col2.metric("Expert annotation", f"{r['Expert class']} ({r['Symbol']})")
            col3.metric("Abnormal model score", f"{r['Abnormal model score']:.1%}")
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot((np.arange(252) - PRE) / FS, waveforms[j], color="#0e7490", lw=1.7)
            ax.axvline(0, color="#dc2626", ls="--", lw=1, label="Annotated R-peak")
            ax.set(title=f"Recording {stem} · Beat {chosen}", xlabel="Time from R-peak (s)", ylabel="MLII (mV)")
            ax.grid(alpha=0.2)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            x1, x2, x3 = st.columns(3)
            x1.metric("Previous RR", f"{r['Previous RR (s)']:.3f} s")
            x2.metric("Next RR", f"{r['Next RR (s)']:.3f} s")
            x3.metric("Relative RR", f"{r['Relative RR']:.3f}")

            st.subheader("Recording overview")
            # Show only a manageable local excerpt around the selected beat.
            center = int(r["Sample"])
            start = max(0, center - 3 * FS)
            end = min(len(full_signal), center + 3 * FS)
            fig2, ax2 = plt.subplots(figsize=(11, 2.8))
            ax2.plot(np.arange(start, end) / FS, full_signal[start:end], color="#64748b", lw=1)
            visible = table[(table["Sample"] >= start) & (table["Sample"] < end)]
            for _, item in visible.iterrows():
                pos = int(item["Sample"])
                ax2.axvline(pos / FS, color="#dc2626" if item["Predicted class"] == "Abnormal" else "#059669", alpha=0.5, lw=1)
            ax2.set(xlabel="Time (s)", ylabel="MLII (mV)", title="6-second signal excerpt: red = predicted abnormal, green = predicted normal-family")
            ax2.grid(alpha=0.2)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

            st.subheader("Predictions table")
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download predictions as CSV",
                table.to_csv(index=False).encode("utf-8"),
                file_name=f"{stem}_ecg_predictions.csv",
                mime="text/csv",
            )
            with st.expander("Confusion matrix and classification metrics for this upload"):
                cm = confusion_matrix(actual, predicted, labels=[0, 1])
                st.write(pd.DataFrame(cm, index=["Actual normal", "Actual abnormal"], columns=["Predicted normal", "Predicted abnormal"]))
                st.write(f"Abnormal precision: {precision_score(actual, predicted, zero_division=0):.3f}")
                st.write(f"Abnormal recall: {recall_score(actual, predicted, zero_division=0):.3f}")
                st.write(f"Abnormal F1: {f1_score(actual, predicted, zero_division=0):.3f}")
                st.caption("These figures require the uploaded expert annotations. They are not independent model validation.")
            st.caption("Uploaded files are processed temporarily on the machine running Streamlit; no permanent upload files are written by the app.")
