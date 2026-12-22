"""Upload-only ECG classifier for Streamlit Community Cloud.
Research demonstration using expert-annotated MIT-BIH-style WFDB records.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import wfdb
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / 'models' / 'random_forest_rr_final.joblib'
FS, PRE, POST = 360, 90, 162
NORMAL = {'N', 'L', 'R', 'e', 'j'}
ABNORMAL = {'A', 'a', 'J', 'S', 'V', 'E', 'F'}
BEAT_SYMBOLS = NORMAL | ABNORMAL

st.set_page_config(page_title='ECG Beat Classification', page_icon='🫀', layout='wide')
st.title('🫀 ECG Beat Classification')
st.caption('MIT-BIH · Random Forest + RR intervals · Upload-only educational demonstration')
st.warning('Research demonstration only—not a diagnostic tool. Requires an annotated 360 Hz MLII WFDB record. Expert beat positions and future RR intervals are used.')

@st.cache_resource
def load_model():
    if not MODEL_FILE.is_file():
        raise FileNotFoundError('Model missing: models/random_forest_rr_final.joblib')
    # Load only the trusted joblib model trained by this project.
    model = joblib.load(MODEL_FILE)
    if model.n_features_in_ != 255 or set(model.classes_) != {0, 1}:
        raise ValueError('The saved classifier must use 255 features and binary labels 0/1.')
    return model

try:
    model = load_model()
except Exception as exc:
    st.error(f'Unable to load trained model: {exc}')
    st.stop()

@st.cache_data(show_spinner='Extracting and classifying annotated heartbeats…', max_entries=2)
def analyze_upload(hea_bytes: bytes, dat_bytes: bytes, atr_bytes: bytes, stem: str):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', stem):
        raise ValueError('Use a simple shared recording name such as 100.')
    if not all((hea_bytes, dat_bytes, atr_bytes)):
        raise ValueError('All three input files must contain data.')
    if max(map(len, (hea_bytes, dat_bytes, atr_bytes))) > 40 * 1024 * 1024:
        raise ValueError('Each file must be 40 MiB or smaller.')

    with TemporaryDirectory(prefix='mitbih_') as temp_dir:
        base = Path(temp_dir) / stem
        for ext, content in [('hea', hea_bytes), ('dat', dat_bytes), ('atr', atr_bytes)]:
            base.with_suffix('.' + ext).write_bytes(content)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            record = wfdb.rdrecord(str(base))
            ann = wfdb.rdann(str(base), 'atr')
        if abs(float(record.fs) - FS) > 1e-6:
            raise ValueError(f'Recording frequency is {record.fs} Hz, but the trained model needs 360 Hz.')
        if 'MLII' not in record.sig_name:
            raise ValueError('Required MLII signal channel not found.')
        signal = np.asarray(record.p_signal[:, record.sig_name.index('MLII')], dtype=np.float64)
        if not np.isfinite(signal).all():
            raise ValueError('ECG signal contains missing/non-finite amplitudes.')
        samples_and_symbols = [(int(p), str(s)) for p, s in zip(ann.sample, ann.symbol) if s in BEAT_SYMBOLS]
        if len(samples_and_symbols) < 3 or len(samples_and_symbols) > 50000:
            raise ValueError('Requires 3–50,000 annotated beats in supported classes.')
        positions = np.array([v[0] for v in samples_and_symbols], dtype=np.int64)
        symbols = np.array([v[1] for v in samples_and_symbols])
        if np.any(np.diff(positions) <= 0) or positions[0] < 0 or positions[-1] >= len(signal):
            raise ValueError('Invalid/out-of-order annotation positions.')

        intervals = np.diff(positions) / FS
        fallback = float(np.median(intervals))
        prev_rr = np.full(len(positions), np.nan)
        next_rr = np.full(len(positions), np.nan)
        relative_rr = np.full(len(positions), np.nan)
        prev_rr[1:] = intervals
        next_rr[:-1] = intervals
        for i in range(1, len(positions)):
            relative_rr[i] = prev_rr[i] / np.median(intervals[max(0, i - 5):i])
        keep = (positions >= PRE) & (positions + POST <= len(signal))
        inds = np.flatnonzero(keep)
        if len(inds) == 0:
            raise ValueError('No complete 252-sample heartbeat windows were found.')
        beat_positions = positions[inds]
        beat_symbols = symbols[inds]
        waveforms = np.stack([signal[p - PRE:p + POST] for p in beat_positions])
        rr = np.nan_to_num(
            np.column_stack([prev_rr[inds], next_rr[inds], relative_rr[inds]]),
            nan=fallback, posinf=fallback, neginf=fallback
        ).astype(np.float32)
        centered = waveforms - np.median(waveforms, axis=1, keepdims=True)
        normalized = centered / np.maximum(np.max(np.abs(centered), axis=1, keepdims=True), 1e-8)
        features = np.column_stack([normalized, rr])
        if features.shape[1] != 255 or not np.isfinite(features).all():
            raise ValueError('Could not construct valid 255-feature beat vectors.')
        predicted = model.predict(features).astype(int)
        abnormal_idx = int(np.flatnonzero(model.classes_ == 1)[0])
        scores = model.predict_proba(features)[:, abnormal_idx]
        actual = np.array([int(s in ABNORMAL) for s in beat_symbols])
        table = pd.DataFrame({
            'Beat': np.arange(1, len(inds) + 1), 'Sample': beat_positions,
            'Time (s)': beat_positions / FS, 'Annotation symbol': beat_symbols,
            'Expert class': np.where(actual == 1, 'Abnormal', 'Normal-family'),
            'Predicted class': np.where(predicted == 1, 'Abnormal', 'Normal-family'),
            'Abnormal model score': scores, 'Previous RR (s)': rr[:, 0],
            'Next RR (s)': rr[:, 1], 'Relative RR': rr[:, 2],
            'Matches expert annotation': predicted == actual,
        })
        return table, waveforms, signal, actual, predicted

st.subheader('Upload a complete annotated ECG recording')
st.write('Choose three matching files from the **same** MIT-BIH recording, for example `100.hea`, `100.dat`, and `100.atr`.')
uploads = st.file_uploader('WFDB recording files', type=['hea', 'dat', 'atr'], accept_multiple_files=True)
if uploads:
    files = {f.name.rsplit('.', 1)[-1].lower(): f for f in uploads}
    stems = {f.name.rsplit('.', 1)[0] for f in uploads}
    if len(uploads) != 3 or set(files) != {'hea', 'dat', 'atr'} or len(stems) != 1:
        st.error('Select exactly one matching .hea, .dat, and .atr file.')
    else:
        stem = stems.pop()
        try:
            table, waveforms, full_signal, actual, predictions = analyze_upload(
                files['hea'].getvalue(), files['dat'].getvalue(), files['atr'].getvalue(), stem
            )
        except Exception as exc:
            st.error(f'Could not process the uploaded ECG: {exc}')
        else:
            count = len(table)
            a, b, c, d = st.columns(4)
            a.metric('Beats classified', f'{count:,}')
            b.metric('Predicted normal-family', f'{np.sum(predictions == 0):,}')
            c.metric('Predicted abnormal', f'{np.sum(predictions == 1):,}')
            d.metric('Agreement with annotations', f'{np.mean(actual == predictions):.2%}')
            st.caption('Agreement on this upload is not an independent clinical validation.')
            st.subheader('Inspect one heartbeat')
            selected = st.slider('Beat number', min_value=1, max_value=count, value=1)
            j = selected - 1
            row = table.iloc[j]
            p, e, s = st.columns(3)
            p.metric('Model prediction', row['Predicted class'])
            e.metric('Expert reference', f"{row['Expert class']} ({row['Annotation symbol']})")
            s.metric('Abnormal model score', f"{row['Abnormal model score']:.1%}")
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot((np.arange(252) - PRE) / FS, waveforms[j], color='#0e7490', linewidth=1.5)
            ax.axvline(0, linestyle='--', color='#dc2626', label='Expert-annotated beat position')
            ax.set(xlabel='Time relative to annotation (seconds)', ylabel='MLII amplitude (mV)', title=f'Recording {stem} — Beat {selected}')
            ax.grid(alpha=.2)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            x, y, z = st.columns(3)
            x.metric('Previous RR', f"{row['Previous RR (s)']:.3f} s")
            y.metric('Next RR', f"{row['Next RR (s)']:.3f} s")
            z.metric('Relative RR', f"{row['Relative RR']:.3f}")
            st.subheader('Six-second ECG overview')
            center = int(row['Sample'])
            start, end = max(0, center - 3 * FS), min(len(full_signal), center + 3 * FS)
            fig2, ax2 = plt.subplots(figsize=(11, 2.8))
            ax2.plot(np.arange(start, end) / FS, full_signal[start:end], color='#64748b', lw=1)
            for _, visible in table[(table['Sample'] >= start) & (table['Sample'] < end)].iterrows():
                ax2.axvline(float(visible['Time (s)']), color='#dc2626' if visible['Predicted class'] == 'Abnormal' else '#059669', alpha=.5)
            ax2.set(xlabel='Time (s)', ylabel='MLII (mV)', title='Red: predicted abnormal · Green: predicted normal-family')
            ax2.grid(alpha=.2)
            st.pyplot(fig2)
            plt.close(fig2)
            st.subheader('Predictions table')
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button('Download predictions as CSV', table.to_csv(index=False).encode('utf-8'), file_name=f'{stem}_predictions.csv', mime='text/csv')
            with st.expander('Confusion matrix and per-recording metrics'):
                st.dataframe(pd.DataFrame(confusion_matrix(actual, predictions, labels=[0,1]), index=['Expert normal-family','Expert abnormal'], columns=['Predicted normal-family','Predicted abnormal']))
                st.write(f'Abnormal precision: {precision_score(actual, predictions, zero_division=0):.3f}')
                st.write(f'Abnormal recall: {recall_score(actual, predictions, zero_division=0):.3f}')
                st.write(f'Abnormal F1-score: {f1_score(actual, predictions, zero_division=0):.3f}')
            st.caption('Only use public/de-identified research recordings. Uploaded data are temporarily processed by the cloud server. This is not for diagnosis.')
