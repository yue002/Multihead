# train_from_manifest_v2.py
# -*- coding: utf-8 -*-
#
# Architecture:
#   Phase 1 — Base model: Multi-Head Attention (MAED-Net / Hybrid Encoder)
#   Phase 2 — Comparison models: DNN, CNN, GRU, LSTM, BiLSTM, CNN-GRU, Attention
#   Metrics  : Accuracy, F1-macro, Precision-macro, Recall-macro, MAE, SAE
#

import os, sys, json, math, warnings, shutil, random, re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

try:
    from colorama import just_fix_windows_console
    just_fix_windows_console()
except Exception:
    pass

from tqdm.auto import tqdm
from tqdm.keras import TqdmCallback

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Dense, Dropout, GRU, LSTM, Bidirectional, Conv1D,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D,
    Add, Reshape
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy, Huber

from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, classification_report,
    mean_absolute_error, confusion_matrix, accuracy_score
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multioutput import MultiOutputClassifier

import joblib

import os as _os_for_mpl
_os_for_mpl.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.ioff()
import seaborn as sns

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.random.set_seed(42); np.random.seed(42); random.seed(42)

# ========================= CONFIGURATION =========================
config = {
    'paths': {
        'manifest_path': "prep_out/manifest_plus.jsonl",
        'saved_model_dir': "saved_models",
        'plot_dir': "training_plots",
        'runs_root': "runs",
        # ── output จาก nilm_sync_pipeline.py ──
        # ถ้าไฟล์นี้มีอยู่ จะใช้แทน samples.csv อัตโนมัติ
        'sync_combined_csv': "nilm_sync_outputs/03_combined/all_devices_normalized_10s_long.csv",
    },
    'main_controls': {
        'run_training': True,
        'run_knn_eval': True,
        'run_infer_demo': True
    },
    'optimization': {
        'fast_mode': False,
        'training_data_fraction': 1.0,
        'jit_compile': True
    },

    # ---------------------------------------------------------------
    # Phase 1: BASE model (Multi-Head Attention backbone)
    # Phase 2: COMPARISON models
    # ---------------------------------------------------------------
    'base_model': 'maed_net',
    'comparison_models': [
        'dnn',
        'cnn',
        'gru',
        'lstm',
        'attention',
    ],
    'fast_mode_models': ['gru', 'dnn'],

    'training': {
        'n_splits': 3,
        'epochs': 30,
        'batch_size': 512,
        'test_ratio': 0.20,
        'train_ratio': 0.80,
    },
    'optimizer': {
        'learning_rate': 1e-3,
        'loss_weights': {'status': 10.0, 'power': 1.0, 'current': 2.0, 'voltage': 0.5},
        'es_patience': 7,
        'es_min_delta': 1e-4,
        'es_start_epoch': 5,
        'plateau_patience': 3,
    },
    'resume': {
        'enabled': False,
        'model_name': 'maed_net',
        'from_fold': 1,
        'from_epoch': 0
    },
    'progress': {
        'use_tqdm_epoch_batch': False,
        'tqdm_leave_epoch': True,
        'tqdm_leave_batch': False,
        'tqdm_ascii': True,
        'tqdm_dynamic_ncols': True
    },
    'anomaly_detection': {
        'power_threshold': 2000.0,
        'current_threshold': 10.0,
        'confidence_threshold': 0.4
    },
    'viz': {
        'max_reg_plots_per_head': 12,
        'scatter_sample': 1000,
        'draw_identity_line': True
    }
}

SAVED_MODEL_DIR = Path(config['paths']['saved_model_dir']); SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR = Path(config['paths']['plot_dir']); PLOT_DIR.mkdir(exist_ok=True)
RUNS_ROOT = Path(config['paths']['runs_root']); RUNS_ROOT.mkdir(parents=True, exist_ok=True)

# ========================= Utilities =========================
def _strip_bom(text: str) -> str:
    return text.lstrip('\ufeff')

def _remove_json_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"(^|\s)//.*?$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"(^|\s)#.*?$", r"\1", text, flags=re.MULTILINE)
    return text

def _json5ish_to_json(text: str) -> str:
    s = text
    s = re.sub(r"(?<!\\)\'([^\'\\]*(?:\\.[^\'\\]*)*)\'", r'"\1"', s)
    s = re.sub(r'(?m)^\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*:', r'"\1":', s)
    s = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)\s*:', r'\1"\2":', s)
    s = re.sub(r",\s*([\]}])", r"\1", s)
    return s

def _try_parse_manifest(raw: str) -> dict:
    try: return json.loads(raw)
    except Exception: pass
    for ln in [l for l in raw.splitlines() if l.strip()]:
        try: return json.loads(ln)
        except Exception: continue
    no_c = _remove_json_comments(raw)
    try: return json.loads(no_c)
    except Exception: pass
    j5 = _json5ish_to_json(no_c)
    try: return json.loads(j5)
    except Exception: pass
    for ln in [l for l in j5.splitlines() if l.strip()]:
        try: return json.loads(ln)
        except Exception: continue
    raise ValueError("Cannot parse manifest.")

def resolve_manifest_path(preferred: str) -> Path:
    p = Path(preferred)
    if p.exists(): return p.resolve()
    prep = Path("prep_out")
    if prep.exists():
        cands = list(prep.glob("*manifest*.*")) or list(prep.glob("*.jsonl")) or list(prep.glob("*.json"))
        if cands: return cands[0].resolve()
    hits = list(Path(".").glob("**/*manifest*.*"))
    if hits: return hits[0].resolve()
    raise FileNotFoundError(f"Manifest not found ('{preferred}'). Run Data Preparation first.")


# ──────────────────────────────────────────────────────────────────
# SYNC-OUTPUT LOADER
# อ่านไฟล์จาก nilm_sync_pipeline.py แล้วแปลงเป็น format เดียวกับ
# load_data() เพื่อส่งต่อให้ training loop ได้ทันที
# ──────────────────────────────────────────────────────────────────

# คอลัมน์ meta / flag จาก sync pipeline ที่ไม่ใช่ feature
_SYNC_NON_FEATURE_COLS = {
    "timestamp", "device",
    "is_interpolated", "long_gap_flag", "sync_offset_ms", "train_set",
    "vi_trajectory_valid", "ppfd", "temp", "humi",  # sensor-only ที่ไม่ใช่ electrical
}

# prefix ของคอลัมน์ normalized ที่ sync pipeline สร้างไว้
# (_z, _minmax) — training จะใช้ raw magnitude แทน เพราะ RobustScaler จะ fit เอง
_SYNC_NORMALIZED_SUFFIXES = ("_z", "_minmax")


def _pivot_sync_long_to_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    แปลง long-format (แถว = timestamp×device) → wide-format (แถว = timestamp)
    คอลัมน์ = <device>__<measurement>  เช่น  cooling_fan1__voltage
    ใช้เฉพาะคอลัมน์ electrical magnitude (voltage, current, power, frequency, pf)
    ยกเว้น normalized columns (_z, _minmax) และ meta columns
    """
    # คอลัมน์ที่จะ pivot
    value_cols = [
        c for c in df_long.columns
        if c not in _SYNC_NON_FEATURE_COLS
        and not c.endswith(_SYNC_NORMALIZED_SUFFIXES)
    ]

    # ดึง meta columns ต่อแถว (timestamp-level)
    meta_cols_keep = [c for c in ["is_interpolated", "long_gap_flag", "train_set"]
                      if c in df_long.columns]

    frames = []
    for device, grp in df_long.groupby("device"):
        grp = grp.set_index("timestamp")[value_cols + meta_cols_keep].copy()
        # rename: voltage → cooling_fan1__voltage
        rename_map = {c: f"{device}__{c}" for c in value_cols}
        grp = grp.rename(columns=rename_map)
        frames.append(grp)

    wide = pd.concat(frames, axis=1)

    # รวม meta columns: ถ้า long_gap_flag == 1 ในอุปกรณ์ใดก็ mark ทั้งแถว
    for mc in meta_cols_keep:
        device_mc_cols = [c for c in wide.columns if c.endswith(f"__{mc}")]
        if device_mc_cols:
            wide[mc] = wide[device_mc_cols].max(axis=1)
            wide = wide.drop(columns=device_mc_cols)

    return wide.reset_index()  # timestamp กลับมาเป็นคอลัมน์


def _derive_status_from_sync(wide: pd.DataFrame, devices: List[str]) -> pd.DataFrame:
    """
    สร้าง y_status__<device> = 1 ถ้า power > 0 (และไม่ใช่ NaN)
    สำหรับแต่ละ device ที่มีคอลัมน์ power ใน wide DataFrame
    """
    for device in devices:
        power_col = f"{device}__power"
        if power_col in wide.columns:
            wide[f"y_status__{device}"] = (wide[power_col].fillna(0) > 0).astype(np.float32)
    return wide


def _build_manifest_from_wide(wide: pd.DataFrame, devices: List[str]) -> dict:
    """
    สร้าง manifest dict แบบ inline (ไม่ต้องอ่านไฟล์)
    inputs  = คอลัมน์ feature ทุกตัวที่ไม่ใช่ y_ หรือ meta
              รวมถึง feature ใหม่จาก feature_engineering.py
    targets = y_status__, y_power__, y_current__, y_voltage__
    """
    skip = {
        "timestamp", "is_interpolated", "long_gap_flag", "train_set",
        "sync_offset_ms", "vi_trajectory_valid",
    }
    y_prefixes = ("y_status__", "y_power__", "y_current__", "y_voltage__")

    # Feature columns: raw electrical + V-I trajectory + temporal + PINN residuals
    input_cols  = [c for c in wide.columns if c not in skip and not c.startswith(y_prefixes)]
    target_cols = [c for c in wide.columns if c.startswith(y_prefixes)]

    # สรุป feature groups เพื่อ logging
    vi_cols       = [c for c in input_cols if "__vi_"   in c]
    pinn_cols     = [c for c in input_cols if "__pinn_" in c]
    temporal_cols = [c for c in input_cols if c in {
        "hour_sin","hour_cos","dow_sin","dow_cos","month_sin","month_cos",
        "is_night","is_weekend","is_peak","hour","dayofweek","month"
    }]
    elec_cols = [c for c in input_cols
                 if c not in vi_cols and c not in pinn_cols and c not in temporal_cols]

    print(f"[manifest] inputs breakdown — "
          f"electrical: {len(elec_cols)}, vi: {len(vi_cols)}, "
          f"temporal: {len(temporal_cols)}, pinn: {len(pinn_cols)}, "
          f"total: {len(input_cols)}")

    manifest = {
        "source":  "nilm_sync_pipeline",
        "inputs":  [{"col": c} for c in input_cols],
        "targets": [{"col": c} for c in target_cols],
        "feature_groups": {
            "electrical":      elec_cols,
            "vi_trajectory":   vi_cols,
            "temporal":        temporal_cols,
            "pinn_residuals":  pinn_cols,
        },
    }
    return manifest


def load_from_sync_output(sync_csv: Path, fast_mode=False, frac=1.0):
    """
    โหลดข้อมูลจาก nilm_sync_pipeline output แล้วแปลงเป็น format เดียวกับ load_data()
    Pipeline:
      long CSV  →  pivot wide  →  feature engineering  →  derive y_status
                →  build manifest  →  scale X/Y
    ใช้ train_set column ของ sync pipeline (chronological split 80/20) เป็น meta ด้วย
    """
    print(f"[sync] Loading from: {sync_csv}")
    df_long = pd.read_csv(sync_csv, low_memory=False)
    df_long["timestamp"] = pd.to_datetime(df_long["timestamp"], errors="coerce")
    df_long = df_long.sort_values(["timestamp", "device"]).reset_index(drop=True)

    # รายชื่อ device ที่มีในไฟล์
    devices: List[str] = sorted(df_long["device"].dropna().unique().tolist())
    print(f"[sync] Devices found: {devices}")

    # ── ลบแถวที่ทุก electrical column เป็น NaN (grid slot ว่างเปล่าทั้งหมด) ──
    elec_cols = [c for c in df_long.columns
                 if c in {"voltage", "current", "power", "frequency", "pf"}]
    if elec_cols:
        all_nan_mask = df_long[elec_cols].isna().all(axis=1)
        df_long = df_long[~all_nan_mask].reset_index(drop=True)

    # ── fast mode ──
    if fast_mode and 0 < frac < 1.0:
        df_long = df_long.groupby("device", group_keys=False).apply(
            lambda g: g.sample(frac=frac, random_state=42)
        ).reset_index(drop=True)

    # ── pivot long → wide ──
    print("[sync] Pivoting long → wide …")
    wide = _pivot_sync_long_to_wide(df_long)

    # ── Feature Engineering (V-I trajectory, Temporal, PINN) ──────
    # import แบบ lazy เพื่อไม่บังคับให้มีไฟล์นี้ถ้าไม่ต้องการ
    _pinn_residuals: Dict[str, np.ndarray] = {}
    _pinn_weights:   Dict[str, float]      = {}
    try:
        from feature_engineering import run_feature_engineering
        print("[feat] Running feature engineering pipeline …")
        wide, _pinn_residuals, _pinn_weights, new_feat_cols = run_feature_engineering(
            wide,
            devices         = devices,
            enable_vi       = True,
            enable_temporal = True,
            enable_pinn     = True,
        )
        print(f"[feat] {len(new_feat_cols)} new feature columns added")
        # บันทึก PINN weights ไว้ใช้ตอน train
        pinn_weights_path = SAVED_MODEL_DIR / "pinn_weights.json"
        with open(pinn_weights_path, "w") as _f:
            json.dump(_pinn_weights, _f, indent=2)
        # บันทึก residuals array สำหรับ PINN loss ใน training loop
        joblib.dump(_pinn_residuals, SAVED_MODEL_DIR / "pinn_residuals.pkl")
        print(f"[feat] PINN weights saved → {pinn_weights_path}")
    except ImportError:
        print("[feat] feature_engineering.py not found — skipping feature extraction")
        print("       (place feature_engineering.py in the same directory to enable)")
    except Exception as _fe_err:
        print(f"[feat] Feature engineering failed: {_fe_err} — continuing without extra features")

    # ── derive status targets ──
    wide = _derive_status_from_sync(wide, devices)

    # ── เพิ่ม y_power__ / y_current__ / y_voltage__ per device ──
    for device in devices:
        for meas in ["power", "current", "voltage"]:
            src = f"{device}__{meas}"
            dst = f"y_{meas}__{device}"
            if src in wide.columns and dst not in wide.columns:
                wide[dst] = wide[src].astype(np.float32)

    # ── ลบแถวที่ timestamp เป็น NaT ──
    wide = wide.dropna(subset=["timestamp"]).reset_index(drop=True)

    # ── Deduplicate columns (อาจเกิดจาก feature engineering เพิ่ม column ซ้ำ) ──
    if wide.columns.duplicated().any():
        dup_cols = wide.columns[wide.columns.duplicated(keep=False)].unique().tolist()
        print(f"[sync] Removing {len(dup_cols)} duplicate column(s): {dup_cols[:5]}{'...' if len(dup_cols)>5 else ''}")
        wide = wide.loc[:, ~wide.columns.duplicated(keep='first')]

    # ── ถ้ามี long_gap_flag ให้ตัดแถวที่เป็น gap ยาวออก (ป้องกันเทรนบนค่าสมมติ) ──
    if "long_gap_flag" in wide.columns:
        n_before = len(wide)
        # ใช้ .loc กับ boolean Series โดยตรงเพื่อหลีกเลี่ยง reindex error
        mask = wide["long_gap_flag"].values == 0
        wide = wide.loc[mask].reset_index(drop=True)
        print(f"[sync] Dropped {n_before - len(wide):,} long-gap rows")

    # ── k_active: นับจำนวน device ที่ on พร้อมกัน ──
    status_cols_all = [c for c in wide.columns if c.startswith("y_status__")]
    if status_cols_all:
        wide["k_active"] = wide[status_cols_all].fillna(0).sum(axis=1).astype(np.int32)
    else:
        wide["k_active"] = 0

    # ── build manifest ──
    manifest = _build_manifest_from_wide(wide, devices)
    input_cols  = [c["col"] for c in manifest["inputs"]]
    target_cols = [c["col"] for c in manifest["targets"]]

    # ── ตรวจสอบว่ามีคอลัมน์ครบ ──
    missing_x = [c for c in input_cols  if c not in wide.columns]
    missing_y = [c for c in target_cols if c not in wide.columns]
    if missing_x or missing_y:
        raise ValueError(f"Missing columns — inputs: {missing_x}, targets: {missing_y}")

    # ── เติม NaN ด้วย 0 สำหรับ feature (จาก gap สั้นที่ยังเหลือ) ──
    wide[input_cols]  = wide[input_cols].fillna(0)
    wide[target_cols] = wide[target_cols].fillna(0)

    X = wide[input_cols].values.astype(np.float32)
    Y = wide[target_cols].copy()
    meta_df = wide[["k_active"]].copy()

    # ── scale X ด้วย RobustScaler ──
    # ใช้ train_set จาก sync pipeline ถ้ามี (chronological split)
    if "train_set" in wide.columns:
        train_mask = wide["train_set"].values == 1
        print(f"[sync] Using chronological split from sync pipeline: "
              f"train={train_mask.sum():,}  test={(~train_mask).sum():,}")
    else:
        train_mask = np.ones(len(wide), dtype=bool)

    scaler_X = RobustScaler().fit(X[train_mask])
    Xs = scaler_X.transform(X)

    # ── scale Y (regression heads เท่านั้น) ──
    scalers_Y = {}
    for col in target_cols:
        if col.startswith("y_power__") or col.startswith("y_current__") or col.startswith("y_voltage__"):
            y = Y[col].values.reshape(-1, 1).astype(np.float32)
            # fit บน train portion เท่านั้น (ป้องกัน data leakage)
            y_train = y[train_mask]
            nz = (np.abs(y_train[:, 0]) > 1e-9)
            fit_data = y_train[nz] if nz.any() else y_train
            if len(fit_data) < 2:
                continue
            sc = StandardScaler().fit(fit_data)
            scalers_Y[col] = sc
            Y[col] = sc.transform(y).ravel().astype(np.float32)
        else:
            Y[col] = Y[col].astype(np.float32)

    joblib.dump({'X': scaler_X, 'Y': scalers_Y}, SAVED_MODEL_DIR / "scalers.pkl")

    # ── fan groups ──
    Y_status_cols = [c for c in target_cols if c.startswith("y_status__")]
    fan_groups = _build_fan_groups_from_cols(Y_status_cols)
    print(f"[sync] fan groups: { {k: len(v) for k, v in fan_groups.items()} }")
    print(f"[sync] X: {X.shape}  |  Y: {Y.shape}  |  inputs: {len(input_cols)}  |  targets: {len(target_cols)}")

    return Xs, Y, Y.copy(), meta_df, manifest


# ──────────────────────────────────────────────────────────────────
# ORIGINAL MANIFEST LOADER (ยังคงใช้ได้ถ้าไม่มี sync output)
# ──────────────────────────────────────────────────────────────────

def load_data(manifest_path: Path, fast_mode=False, frac=1.0):
    """
    โหลดข้อมูลจาก manifest + samples.csv (pipeline เดิม)
    จะถูกเรียกก็ต่อเมื่อ sync_combined_csv ไม่มีอยู่ในระบบไฟล์
    """
    with open(manifest_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = _strip_bom(f.read())
    manifest = _try_parse_manifest(raw)

    raw_sample = manifest.get('sample_file', None)
    candidates = []
    if raw_sample:
        candidates += [Path(raw_sample), manifest_path.parent / Path(raw_sample).name]
    candidates.append(Path('prep_out') / 'samples.csv')
    hits = [c for c in candidates if c.exists()]
    if not hits:
        glob_hits = list(Path('.').glob('**/samples.csv'))
        hits = [glob_hits[0]] if glob_hits else []
    if not hits:
        raise FileNotFoundError("samples.csv not found. Run Data Preparation.")
    manifest['sample_file'] = str(hits[0].resolve())

    df = pd.read_csv(manifest["sample_file"])
    if fast_mode and 0 < frac < 1.0:
        df = df.sample(frac=frac, random_state=42).reset_index(drop=True)

    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    Y_cols     = [c['col'] if isinstance(c, dict) else c for c in manifest['targets']]
    Y_status_cols = [c for c in Y_cols if c.startswith("y_status__")]
    FAN_GROUPS = _build_fan_groups_from_cols(Y_status_cols)
    print(f"[post] fan groups detected: { {k: len(v) for k, v in FAN_GROUPS.items()} }")

    X = df[input_cols].values.astype(np.float32)
    Y = df[Y_cols].copy()
    meta_df = df[['k_active']].copy() if 'k_active' in df.columns else \
              pd.DataFrame({'k_active': np.zeros(len(df), dtype=np.int32)})

    scaler_X = RobustScaler().fit(X)
    Xs = scaler_X.transform(X)
    scalers_Y = {}
    for col in Y_cols:
        if col.startswith('y_power__') or col.startswith('y_current__') or col.startswith('y_voltage__'):
            y = Y[col].values.reshape(-1, 1).astype(np.float32)
            nz = (np.abs(y[:, 0]) > 1e-9)
            fit_data = y[nz] if nz.any() else y
            sc = StandardScaler().fit(fit_data)
            scalers_Y[col] = sc
            Y[col] = sc.transform(y).ravel().astype(np.float32)
        else:
            Y[col] = Y[col].astype(np.float32)

    joblib.dump({'X': scaler_X, 'Y': scalers_Y}, SAVED_MODEL_DIR / "scalers.pkl")
    print(f"[info] X: {X.shape} | Y: {Y.shape} | inputs: {len(input_cols)} | targets: {len(Y_cols)}")
    return Xs, Y, Y.copy(), meta_df, manifest

# ======== Fan group helpers ========
from collections import defaultdict

def _build_fan_groups_from_cols(status_cols):
    buckets = defaultdict(list)
    pat = re.compile(r'^(y_status__.+?_FAN_)([0-9]+)$')
    for c in status_cols:
        m = pat.match(c)
        if m:
            base = m.group(1)
            buckets[base].append(c)
    return {base: sorted(cols, key=lambda x: int(re.search(r'(\d+)$', x).group(1)))
            for base, cols in buckets.items() if len(cols) >= 2}

def _apply_groupwise_argmax_hysteresis(proba_df, groups, delta=0.10, min_hold=0.50):
    out = proba_df.copy()
    for base, members in groups.items():
        last = None
        for t in range(len(out)):
            row = out.loc[out.index[t], members]
            best = row.idxmax(); best_val = row[best]
            if last is not None and best != last:
                if best_val < out.loc[out.index[t], last] + delta:
                    best, best_val = last, out.loc[out.index[t], last]
            if last is not None and best_val < min_hold:
                best = last; best_val = out.loc[out.index[t], last]
            out.loc[out.index[t], members] = 0.0
            out.loc[out.index[t], best] = float(best_val)
            if best_val >= min_hold:
                last = best
    return out

# ========================= Model Builders =========================
def _build_heads(h, n_outs):
    outs = []
    if n_outs.get('status',  0) > 0: outs.append(Dense(n_outs['status'],  activation='sigmoid', name='status')(h))
    if n_outs.get('power',   0) > 0: outs.append(Dense(n_outs['power'],   activation='linear',  name='power')(h))
    if n_outs.get('current', 0) > 0: outs.append(Dense(n_outs['current'], activation='linear',  name='current')(h))
    if n_outs.get('voltage', 0) > 0: outs.append(Dense(n_outs['voltage'], activation='linear',  name='voltage')(h))
    return outs


# ──────────────────────────────────────────────────────────────────
# Feature Group Index Helper
# ──────────────────────────────────────────────────────────────────
# แต่ละกลุ่มมี indices ของ column ใน input vector
# ใช้ส่งเข้า build_maed_net_grouped เพื่อแยก input ตาม group

def get_feature_group_indices(manifest: dict) -> Dict[str, List[int]]:
    """
    แยก index ของ input columns ตามกลุ่ม feature
    Returns dict:
      {
        "electrical": [0, 1, 2, ...],
        "vi":         [35, 36, ...],
        "temporal":   [65, 66, ...],
        "pinn":       [77, 78, ...],
      }
    กลุ่มที่ไม่มี column → list ว่าง (จะ fallback เป็น flat input)
    """
    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]

    temporal_names = {
        "hour_sin","hour_cos","dow_sin","dow_cos",
        "month_sin","month_cos","is_night","is_weekend",
        "is_peak","hour","dayofweek","month",
    }

    groups: Dict[str, List[int]] = {
        "electrical": [], "vi": [], "temporal": [], "pinn": []
    }
    for i, col in enumerate(input_cols):
        if "__vi_"   in col:
            groups["vi"].append(i)
        elif "__pinn_" in col:
            groups["pinn"].append(i)
        elif col in temporal_names:
            groups["temporal"].append(i)
        else:
            groups["electrical"].append(i)

    print(f"[group] Feature groups — "
          f"electrical: {len(groups['electrical'])}, "
          f"vi: {len(groups['vi'])}, "
          f"temporal: {len(groups['temporal'])}, "
          f"pinn: {len(groups['pinn'])}")
    return groups


# ──────────────────────────────────────────────────────────────────
# Phase-1 Base: MAED-Net with Grouped Multi-Head Attention
# ──────────────────────────────────────────────────────────────────

def build_maed_net_model(n_features: int, n_outs: dict,
                          feature_groups: Optional[Dict[str, List[int]]] = None):
    """
    MAED-Net — Grouped Multi-Head Attention

    Architecture:
      ┌─ Group 1: electrical ─► Linear proj ─► MHA head 1 ─┐
      ├─ Group 2: V-I traj   ─► Linear proj ─► MHA head 2 ─┤
      ├─ Group 3: temporal   ─► Linear proj ─► MHA head 3 ─┤─► Cross-Attn ─► FF ─► heads
      └─ Group 4: PINN       ─► Linear proj ─► MHA head 4 ─┘

    ถ้าไม่มี feature_groups (fallback) → flat concat แบบเดิม

    Parameters
    ----------
    feature_groups : dict จาก get_feature_group_indices()
                     ถ้า None → ใช้ flat input (backward compat)
    """
    import tensorflow as tf
    from tensorflow.keras.layers import Lambda, Concatenate

    inputs = Input(shape=(n_features,), name="all_features")

    # ── ถ้าไม่มี group info → flat mode (backward compat) ─────────
    if feature_groups is None or all(len(v) == 0 for v in feature_groups.values()):
        x = Reshape((n_features, 1))(inputs)
        x = Dense(64, activation="relu")(x)
        a1 = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
        x = LayerNormalization(epsilon=1e-6)(Add()([x, a1]))
        ff = Dense(128, activation="relu")(x); ff = Dense(64)(ff)
        x = LayerNormalization(epsilon=1e-6)(Add()([x, ff]))
        a2 = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
        x = LayerNormalization(epsilon=1e-6)(Add()([x, a2]))
        shared = GlobalAveragePooling1D()(x)
        shared = Dropout(0.3)(shared)
        return Model(inputs=inputs, outputs=_build_heads(shared, n_outs), name="maed_net")

    # ── Grouped mode ───────────────────────────────────────────────
    D_proj = 64   # projection dimension ต่อ group
    group_order = ["electrical", "vi", "temporal", "pinn"]
    group_tokens = []   # รวม token ของทุก group ไว้ใน list

    for g_name in group_order:
        idxs = feature_groups.get(g_name, [])
        if len(idxs) == 0:
            continue   # ข้ามกลุ่มที่ไม่มี feature

        # ── slice feature ของกลุ่มนี้ออกมา ──────────────────────
        # Lambda + tf.gather: shape [batch, len(idxs)]
        g_input = Lambda(
            lambda x, idx=idxs: tf.gather(x, idx, axis=1),
            name=f"slice_{g_name}",
        )(inputs)

        # ── reshape เป็น sequence: [batch, len(idxs), 1] ─────────
        n_g = len(idxs)
        g_seq = Reshape((n_g, 1), name=f"reshape_{g_name}")(g_input)

        # ── Linear projection → [batch, n_g, D_proj] ─────────────
        g_proj = Dense(D_proj, activation="relu", name=f"proj_{g_name}")(g_seq)

        # ── Self-Attention ต่อ group (1 block) ────────────────────
        g_attn = MultiHeadAttention(
            num_heads=4, key_dim=D_proj // 4,
            name=f"self_attn_{g_name}",
        )(g_proj, g_proj)
        g_attn = LayerNormalization(epsilon=1e-6, name=f"ln1_{g_name}")(
            Add(name=f"add1_{g_name}")([g_proj, g_attn])
        )

        # ── Feed-Forward per group ────────────────────────────────
        g_ff = Dense(D_proj * 2, activation="relu", name=f"ff1_{g_name}")(g_attn)
        g_ff = Dense(D_proj,                         name=f"ff2_{g_name}")(g_ff)
        g_out = LayerNormalization(epsilon=1e-6, name=f"ln2_{g_name}")(
            Add(name=f"add2_{g_name}")([g_attn, g_ff])
        )

        # ── Pool → 1 token ต่อกลุ่ม: [batch, 1, D_proj] ──────────
        g_token = GlobalAveragePooling1D(name=f"pool_{g_name}")(g_out)
        # reshape กลับเป็น [batch, 1, D_proj] เพื่อ stack
        g_token = Reshape((1, D_proj), name=f"token_{g_name}")(g_token)
        group_tokens.append(g_token)

    # ── Stack tokens: [batch, n_groups, D_proj] ───────────────────
    n_groups = len(group_tokens)
    if n_groups == 1:
        tokens = group_tokens[0]
    else:
        tokens = Concatenate(axis=1, name="stack_tokens")(group_tokens)
        # tokens shape: [batch, n_groups, D_proj]

    # ── Cross-Group Attention (2 blocks) ─────────────────────────
    # โมเดลเรียนรู้ความสัมพันธ์ระหว่างกลุ่ม feature
    ca1 = MultiHeadAttention(
        num_heads=n_groups, key_dim=D_proj // n_groups,
        name="cross_attn_1",
    )(tokens, tokens)
    tokens = LayerNormalization(epsilon=1e-6, name="cross_ln1")(
        Add(name="cross_add1")([tokens, ca1])
    )
    ff_cross = Dense(D_proj * 2, activation="relu", name="cross_ff1")(tokens)
    ff_cross = Dense(D_proj,                         name="cross_ff2")(ff_cross)
    tokens = LayerNormalization(epsilon=1e-6, name="cross_ln2")(
        Add(name="cross_add2")([tokens, ff_cross])
    )

    ca2 = MultiHeadAttention(
        num_heads=n_groups, key_dim=D_proj // n_groups,
        name="cross_attn_2",
    )(tokens, tokens)
    tokens = LayerNormalization(epsilon=1e-6, name="cross_ln3")(
        Add(name="cross_add3")([tokens, ca2])
    )

    # ── Global pool → shared representation ──────────────────────
    shared = GlobalAveragePooling1D(name="global_pool")(tokens)
    shared = Dropout(0.3, name="dropout_shared")(shared)

    return Model(inputs=inputs, outputs=_build_heads(shared, n_outs), name="maed_net")

def build_hybrid_encoder_model(n_features, n_outs):
    """Hybrid: CNN + Multi-Head Attention encoder (comparison variant)"""
    inputs = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inputs)
    x = Conv1D(32, 7, padding="same", activation="relu")(x)
    x = Conv1D(64, 5, padding="same", activation="relu")(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    a = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = Add()([a, x])
    ff = Dense(128, activation="relu")(x); ff = Dense(64)(ff)
    x = Add()([ff, x])
    shared = GlobalAveragePooling1D()(x)
    shared = Dropout(0.3)(shared)
    return Model(inputs=inputs, outputs=_build_heads(shared, n_outs), name="hybrid_encoder")

# ------ Phase-2 comparison models ------
def build_dnn_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Dense(128, activation='relu')(inp); x = Dropout(0.3)(x)
    x = Dense(64,  activation='relu')(x);  x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="dnn")

def build_gru_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inp)
    x = GRU(128, return_sequences=True)(x); x = Dropout(0.2)(x)
    x = GRU(128)(x);                        x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="gru")

def build_lstm_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inp)
    x = LSTM(128, return_sequences=True)(x); x = Dropout(0.2)(x)
    x = LSTM(128)(x);                         x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="lstm")

def build_bilstm_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inp)
    x = Bidirectional(LSTM(128, return_sequences=True))(x); x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(128))(x);                        x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="bilstm")

def build_cnn_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inp)
    x = Conv1D(32, 3, activation='relu', padding='same')(x)
    x = Conv1D(64, 3, activation='relu', padding='same')(x)
    x = GlobalAveragePooling1D()(x); x = Dropout(0.3)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="cnn")

def build_attention_model(n_features, n_outs):
    """Lightweight single-block attention (comparison baseline)"""
    inp = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inp)
    a = MultiHeadAttention(num_heads=8, key_dim=64)(x, x)
    x = LayerNormalization()(a)
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.5)(x); x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="attention")

def build_cnn_gru_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inp)
    x = Conv1D(32, 5, activation='relu', padding='same')(x)
    x = Conv1D(64, 5, activation='relu', padding='same')(x)
    x = GRU(128)(x); x = Dropout(0.3)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs), name="cnn_gru")

def build_model_for(name: str, n_features: int, n_outs: dict,
                    feature_groups: Optional[Dict[str, List[int]]] = None):
    """
    feature_groups ส่งเข้าได้เฉพาะ maed_net
    โมเดลอื่นใช้ flat input เหมือนเดิม
    """
    if name == 'maed_net':
        return build_maed_net_model(n_features, n_outs, feature_groups)

    builders = {
        'hybrid_encoder_model': build_hybrid_encoder_model,
        'dnn':                  build_dnn_model,
        'gru':                  build_gru_model,
        'lstm':                 build_lstm_model,
        'bilstm':               build_bilstm_model,
        'cnn':                  build_cnn_model,
        'attention':            build_attention_model,
        'cnn_gru':              build_cnn_gru_model,
    }
    if name not in builders:
        raise ValueError(f"Unknown model: {name}. Available: {['maed_net'] + list(builders.keys())}")
    return builders[name](n_features, n_outs)

# ========================= Directory helpers =========================
def ensure_model_dirs(model_name: str) -> Dict[str, Path]:
    base = RUNS_ROOT / model_name
    paths = {"base": base, "plots": base / "plots", "reports": base / "reports", "preds": base / "preds"}
    for v in paths.values(): v.mkdir(parents=True, exist_ok=True)
    return paths

# ========================= Metrics helpers =========================
def compute_sae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sum of Absolute Errors"""
    return float(np.sum(np.abs(y_true - y_pred)))

# ========================= Save / Plot helpers =========================
def save_history_logs(history, fold, model_name, model_dirs):
    hist = history.history or {}
    dfh = pd.DataFrame(hist)
    dfh.to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_history.csv", index_label="epoch")
    with open(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_history.json", "w") as f:
        json.dump(hist, f, indent=2)

def plot_and_save_history(history, fold, model_name, model_dirs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.plot(history.history.get('loss', []), label='Train Loss')
    if 'val_loss' in history.history: ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title(f'Fold {fold+1} Loss ({model_name})'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(True)
    if 'status_accuracy' in history.history:
        ax2.plot(history.history['status_accuracy'], label='Train Acc')
        if 'val_status_accuracy' in history.history: ax2.plot(history.history['val_status_accuracy'], label='Val Acc')
        ax2.set_title(f'Fold {fold+1} Accuracy ({model_name})'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(True)
    for p in [PLOT_DIR / f"fold_{fold+1}_{model_name}_history.png",
              model_dirs["plots"] / f"fold_{fold+1}_{model_name}_history.png"]:
        plt.savefig(p, bbox_inches='tight')
    plt.close(fig)
    save_history_logs(history, fold, model_name, model_dirs)

def plot_cv_summary(df_summary, model_name, model_dirs):
    fold_results = df_summary.drop(index=[i for i in ['mean', 'std'] if i in df_summary.index], errors='ignore')
    mean_f1 = df_summary.loc['mean', 'f1_macro_tuned'] if 'mean' in df_summary.index else fold_results['f1_macro_tuned'].mean()
    plt.figure(figsize=(10, 6))
    sns.barplot(x=[f"Fold {int(r)}" for r in fold_results['fold']], y=fold_results['f1_macro_tuned'])
    plt.axhline(y=mean_f1, color='r', linestyle='--', label=f'Mean F1: {mean_f1:.4f}')
    plt.title(f'CV F1-Scores ({model_name})'); plt.ylabel('F1-macro (Tuned)'); plt.xlabel('Folds'); plt.ylim(0, 1); plt.legend()
    for p in [PLOT_DIR / f"final_{model_name}_cv_summary.png",
              model_dirs["plots"] / f"final_{model_name}_cv_summary.png"]:
        plt.savefig(p, bbox_inches='tight')
    plt.close()

def plot_confusion_matrices(y_true, y_pred, status_cols, fold, model_name, model_dirs):
    for i, dev in enumerate(status_cols):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Pred OFF', 'Pred ON'], yticklabels=['Actual OFF', 'Actual ON'])
        plt.title(f'Fold {fold+1} CM: {dev} ({model_name})'); plt.tight_layout()
        plt.savefig(model_dirs["plots"] / f"fold_{fold+1}_{model_name}_cm_{dev.replace('y_status__','')}.png")
        plt.close()

def _scatter_true_vs_pred(y_true, y_pred, title, out_path, sample=1000, draw_identity=True):
    n = y_true.shape[0]
    if n == 0: return
    if sample and n > sample:
        rng = np.random.default_rng(42); idx = rng.choice(n, size=sample, replace=False)
        yt, yp = y_true[idx], y_pred[idx]
    else:
        yt, yp = y_true, y_pred
    plt.figure(figsize=(6, 6))
    plt.scatter(yt, yp, s=6, alpha=0.5)
    if draw_identity:
        mn = float(min(np.min(yt), np.min(yp))); mx = float(max(np.max(yt), np.max(yp)))
        plt.plot([mn, mx], [mn, mx], linestyle='--')
    plt.xlabel('True'); plt.ylabel('Pred'); plt.title(title); plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight'); plt.close()

def plot_regression_per_device(Y_val_raw, preds_inv_map, fold, model_name, model_dirs, cfg_viz):
    max_plots = int(cfg_viz.get('max_reg_plots_per_head', 12))
    sample = int(cfg_viz.get('scatter_sample', 1000))
    draw_id = bool(cfg_viz.get('draw_identity_line', True))
    for head, pack in preds_inv_map.items():
        preds_inv, cols = pack
        if preds_inv is None or not cols: continue
        for j, col in enumerate(cols[:max_plots]):
            out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_{head}_{col.replace('y_'+head+'__','')}_scatter.png"
            _scatter_true_vs_pred(Y_val_raw[col].values, preds_inv[:, j],
                                  f"{head.upper()} True vs Pred: {col}", out, sample, draw_id)

def plot_regression_timeseries(Y_val_raw, preds_inv_map, fold, model_name, model_dirs, max_points=600_000):
    for head, (preds_inv, cols) in preds_inv_map.items():
        if preds_inv is None or not cols: continue
        for j, col in enumerate(cols):
            yt = Y_val_raw[col].values; yp = preds_inv[:, j]; n = len(yt)
            if n == 0: continue
            stride = max(1, math.ceil(n / max_points)) if max_points else 1
            xs = np.arange(0, n, stride)
            plt.figure(figsize=(16, 5))
            plt.plot(xs, yt[::stride], label="Ground Truth", linewidth=1.0)
            plt.plot(xs, yp[::stride], label="Prediction", linewidth=1.0, alpha=0.9)
            plt.title(f"Fold {fold+1} {head.title()}: {col.replace('y_'+head+'__','')} ({model_name})")
            plt.xlabel("Sample Index"); plt.ylabel(head.title()); plt.legend(); plt.tight_layout()
            plt.savefig(model_dirs["plots"] / f"fold_{fold+1}_{model_name}_{head}_{col.replace('y_'+head+'__','')}_timeseries.png", bbox_inches="tight")
            plt.close()

def plot_status_timeseries_per_device(y_true, y_pred, status_cols, fold, model_name, model_dirs, max_points=120_000):
    N = y_true.shape[0]; stride = max(1, math.ceil(N / max_points)) if max_points else 1; xs = np.arange(0, N, stride)
    for i, col in enumerate(status_cols):
        dev = col.replace("y_status__", "")
        plt.figure(figsize=(16, 3.8))
        plt.plot(xs, y_true[:, i][::stride], marker='o', markersize=3, linewidth=0.8, label='Ground Truth')
        plt.plot(xs, y_pred[:, i][::stride], marker='x', markersize=3, linewidth=0.8, linestyle='--', label='Prediction')
        plt.ylim(-0.1, 1.1); plt.yticks([0, 1], ['Off', 'On']); plt.grid(True, alpha=0.3)
        plt.title(f"{dev} - Ground Truth vs Prediction"); plt.xlabel("Sample Index"); plt.ylabel("Status"); plt.legend(); plt.tight_layout()
        plt.savefig(model_dirs["plots"] / f"fold_{fold+1}_{model_name}_status_{dev}_timeseries.png", bbox_inches="tight")
        plt.close()

def plot_status_timeseries_combined(y_true, y_pred, status_cols, model_name, fold, model_dirs, max_panels=8, max_points=50_000):
    D = len(status_cols); use = min(D, max_panels)
    N = y_true.shape[0]; stride = max(1, math.ceil(N / max_points)) if max_points else 1; xs = np.arange(0, N, stride)
    fig, axes = plt.subplots(use, 1, figsize=(16, use * 2.0), sharex=True)
    if use == 1: axes = [axes]
    fig.suptitle(f"Ground Truth vs Prediction — {model_name.title()}", y=0.995, fontsize=16)
    for r in range(use):
        col = status_cols[r]; dev = col.replace("y_status__", ""); ax = axes[r]
        ax.plot(xs, y_true[:, r][::stride], marker='o', markersize=3, linewidth=0.8, label='Ground Truth')
        ax.plot(xs, y_pred[:, r][::stride], marker='x', markersize=3, linewidth=0.8, linestyle='--', label='Prediction')
        ax.set_ylim(-0.1, 1.1); ax.set_yticks([0, 1]); ax.set_yticklabels(['Off', 'On']); ax.grid(True, alpha=0.3)
        ax.set_title(f"{dev}", fontsize=11)
        if r == use - 1: ax.set_xlabel("Sample Index")
        ax.set_ylabel("Status"); ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(model_dirs["plots"] / f"fold_{fold+1}_{model_name}_status_timeseries_combined.png", bbox_inches="tight")
    plt.close()

# ---- Multi-state helpers ----
_multi_state_regex = re.compile(r"^(?P<base>.+?)_(?P<state>\d+)$")

def detect_multistate_families(status_cols):
    fam = {}
    for col in status_cols:
        dev = col.replace("y_status__", "")
        if dev.startswith("SuperLabel__"): continue
        m = _multi_state_regex.match(dev)
        if not m: continue
        base = m.group("base"); st = int(m.group("state"))
        fam.setdefault(base, []).append((st, col))
    return {base: [c for _, c in sorted(v)] for base, v in fam.items() if len(v) >= 2}

def compute_multistate_series(y_true_status, y_pred_status_proba, best_thresholds, status_cols):
    families = detect_multistate_families(status_cols)
    if not families: return {}
    col_index_map = {c: i for i, c in enumerate(status_cols)}
    out = {}; N = y_true_status.shape[0]
    for fam, cols in families.items():
        idxs = [col_index_map[c] for c in cols]
        true_states = np.zeros(N, dtype=np.int32); pred_states = np.zeros(N, dtype=np.int32)
        for n in range(N):
            active = [k for k, c in enumerate(cols) if y_true_status[n, col_index_map[c]] == 1]
            true_states[n] = (active[-1] + 1) if active else 0
            if y_pred_status_proba is None:
                pred_states[n] = 0
            else:
                passed = [(k, y_pred_status_proba[n, idxs[k]] - float(best_thresholds.get(cols[k], 0.5)))
                          for k in range(len(cols)) if y_pred_status_proba[n, idxs[k]] >= float(best_thresholds.get(cols[k], 0.5))]
                if passed:
                    passed.sort(key=lambda t: (t[1], t[0]))
                    pred_states[n] = passed[-1][0] + 1
                else:
                    pred_states[n] = 0
        out[fam] = {"true": true_states, "pred": pred_states, "levels": len(cols)}
    return out

def plot_multistate_timeseries(fam_series, fold, model_name, model_dirs, max_points=200_000):
    for fam, payload in fam_series.items():
        y_true = payload["true"]; y_pred = payload["pred"]; K = payload["levels"]
        N = len(y_true)
        if N == 0: continue
        stride = max(1, math.ceil(N / max_points)) if max_points else 1; xs = np.arange(0, N, stride)
        plt.figure(figsize=(16, 5))
        plt.step(xs, y_true[::stride], where='post', label='Ground Truth', linewidth=1.2)
        plt.step(xs, y_pred[::stride], where='post', label='Prediction', linewidth=1.2, linestyle='--')
        plt.yticks(range(0, K + 1)); plt.ylim(-0.3, K + 0.3); plt.grid(True, alpha=0.3)
        plt.title(f"Fold {fold+1} MULTI-STATE {fam} ({model_name})"); plt.xlabel("Sample Index"); plt.ylabel(f"State (0..{K})"); plt.legend(); plt.tight_layout()
        plt.savefig(model_dirs["plots"] / f"fold_{fold+1}_{model_name}_multistate_{fam}_timeseries.png", bbox_inches="tight")
        plt.close()

def _inverse_df_with_scalers(df, scalers_Y):
    df2 = df.copy()
    for col, sc in scalers_Y.items():
        if col in df2.columns:
            df2[col] = sc.inverse_transform(df2[[col]].values).ravel()
    return df2

def _inverse_preds_with_scalers(pred, cols, scalers_Y):
    if pred is None or not cols: return None
    P = pred.copy()
    for j, col in enumerate(cols):
        sc = scalers_Y.get(col)
        if sc is not None:
            P[:, j] = sc.inverse_transform(P[:, j].reshape(-1, 1)).ravel()
    return P

def save_thresholds(best_thresholds, model_name, fold, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"thresholds_{model_name}_fold_{fold}.json"
    with open(p, "w") as f: json.dump(best_thresholds, f, indent=2)
    return p

def export_best_model(best, saved_dir):
    best_dir = saved_dir / "best"; best_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best["weights_path"],   best_dir / "model_best.weights.h5")
    shutil.copyfile(best["thresholds_path"], best_dir / "thresholds.json")
    info = {"model_name": best["model_name"], "fold": best["fold"], "mean_f1": best["mean_f1"],
            "weights": str((best_dir / "model_best.weights.h5").as_posix()),
            "thresholds": str((best_dir / "thresholds.json").as_posix())}
    with open(best_dir / "best_model.json", "w") as f: json.dump(info, f, indent=2)
    print(f"[BEST] Exported best model -> {best_dir}")

# ========================= Balanced batch sampler =========================
class BalancedBatchSampler(tf.keras.utils.Sequence):
    def __init__(self, X, Y_df, meta_df, batch_size, pinn_residuals=None):
        self.X = X.astype(np.float32, copy=False)
        self.Y = {h: Y_df.filter(like=f'y_{h}__').to_numpy(dtype=np.float32, copy=False)
                  for h in ['status', 'power', 'current', 'voltage']}
        self.N = len(meta_df); self.batch_size = int(batch_size)
        k = meta_df['k_active'].values if 'k_active' in meta_df.columns else np.zeros(self.N, dtype=np.int32)
        self.ids0 = np.where(k == 0)[0]; self.ids1 = np.where(k == 1)[0]; self.ids2 = np.where(k >= 2)[0]
        self.rng = np.random.default_rng(1337); self.q0, self.q1 = 0.30, 0.50; self.q2 = 1.0 - (self.q0 + self.q1)
        self.steps = max(1, math.ceil(self.N / self.batch_size))
        # PINN residuals (optional) — เก็บไว้เพื่อส่ง penalty ออกมาพร้อม batch
        self.pinn_residuals = pinn_residuals  # dict {key: np.ndarray shape [N]}

    def __len__(self): return self.steps

    def __getitem__(self, idx):
        b0 = max(1, int(round(self.batch_size * self.q0)))
        b1 = max(1, int(round(self.batch_size * self.q1)))
        b2 = self.batch_size - (b0 + b1)
        def _pick(pool, n):
            if len(pool) == 0: return self.rng.integers(0, self.N, size=n, dtype=np.int64)
            return self.rng.choice(pool, size=n, replace=(len(pool) < n))
        ids = np.concatenate([_pick(self.ids0, b0), _pick(self.ids1, b1), _pick(self.ids2, b2)])
        self.rng.shuffle(ids)
        Xb = self.X[ids]
        Yb = {h: self.Y[h][ids] for h in self.Y.keys() if self.Y[h].size > 0}
        return Xb, Yb

    def compute_pinn_penalty(self, indices: np.ndarray, pinn_weights: dict) -> float:
        """คืนค่า PINN physics penalty สำหรับ batch ที่กำหนด"""
        if not self.pinn_residuals or not pinn_weights:
            return 0.0
        penalty = 0.0
        for key, arr in self.pinn_residuals.items():
            w = pinn_weights.get(key, 0.1)
            batch_res = arr[indices]
            penalty += w * float(np.mean(np.abs(batch_res[np.isfinite(batch_res)])))
        return penalty * 1e-3   # scale ลง ไม่ให้ dominate task loss

# ========================= Compile helper =========================
def _compile_model(model, cfg):
    n_outs_detected = {name: int(model.get_layer(name).output.shape[-1])
                       for name in ['status', 'power', 'current', 'voltage']
                       if name in [l.name for l in model.layers]}
    losses, metrics_map = {}, {}
    lw = cfg['optimizer']['loss_weights']
    if 'status'  in n_outs_detected: losses['status']  = BinaryCrossentropy()
    if 'power'   in n_outs_detected: losses['power']   = Huber()
    if 'current' in n_outs_detected: losses['current'] = Huber()
    if 'voltage' in n_outs_detected: losses['voltage'] = Huber()
    if 'status'  in n_outs_detected:
        metrics_map['status'] = [tf.keras.metrics.BinaryAccuracy(name='status_accuracy', threshold=0.5)]
    model.compile(
        optimizer=Adam(cfg['optimizer']['learning_rate']),
        loss=losses, loss_weights=lw,
        metrics=metrics_map,
        jit_compile=bool(cfg['optimization']['jit_compile'] and tf.config.list_physical_devices('GPU'))
    )
    return model

# ========================= TRAIN (single model, all folds) =========================
def run_training(X, Y_orig, meta_df, manifest, model_to_use, cfg,
                 resume_this=False,
                 train_idx_global: Optional[np.ndarray] = None,
                 pinn_residuals: Optional[Dict[str, np.ndarray]] = None,
                 pinn_weights:   Optional[Dict[str, float]]      = None):
    """
    รัน 5-Fold TimeSeriesSplit CV บน train portion (80%) เท่านั้น
    test set (20%) ถูกแยกออกก่อนใน main() และไม่แตะในฟังก์ชันนี้

    Parameters
    ----------
    train_idx_global : indices ของ train set ใน X/Y_orig ทั้งหมด
                       ถ้า None = ใช้ทั้ง dataset (backward compat)
    """
    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    n_features = len(input_cols)
    n_outs = {
        'status':  len([c for c in manifest['targets'] if 'y_status__'  in (c['col'] if isinstance(c, dict) else c)]),
        'power':   len([c for c in manifest['targets'] if 'y_power__'   in (c['col'] if isinstance(c, dict) else c)]),
        'current': len([c for c in manifest['targets'] if 'y_current__' in (c['col'] if isinstance(c, dict) else c)]),
        'voltage': len([c for c in manifest['targets'] if 'y_voltage__' in (c['col'] if isinstance(c, dict) else c)]),
    }
    model_dirs = ensure_model_dirs(model_to_use)

    # ── คำนวณ feature group indices (ใช้เฉพาะ maed_net) ──────────
    feature_groups = None
    if model_to_use == 'maed_net':
        feature_groups = get_feature_group_indices(manifest)
        active_groups  = {k: v for k, v in feature_groups.items() if len(v) > 0}
        print(f"[maed_net] Grouped input: "
              + ", ".join(f"{k}({len(v)})" for k, v in active_groups.items()))

    # ── ใช้เฉพาะ train portion ──
    if train_idx_global is not None:
        X_train_pool   = X[train_idx_global]
        Y_train_pool   = Y_orig.iloc[train_idx_global].reset_index(drop=True)
        meta_train_pool = meta_df.iloc[train_idx_global].reset_index(drop=True)
        pinn_res_pool  = {k: v[train_idx_global] for k, v in pinn_residuals.items()} \
                         if pinn_residuals else None
    else:
        X_train_pool   = X
        Y_train_pool   = Y_orig
        meta_train_pool = meta_df
        pinn_res_pool  = pinn_residuals

    N_train = len(X_train_pool)
    print(f"[cv] Train pool: {N_train:,} rows  →  "
          f"5-Fold TimeSeriesSplit (no shuffle — chronological)")

    # ── TimeSeriesSplit: chronological, no shuffle ──
    tscv = TimeSeriesSplit(n_splits=cfg['training']['n_splits'])

    all_results = []; fold_threshold_paths = []

    for fold, (fold_train_idx, fold_val_idx) in enumerate(tscv.split(X_train_pool)):
        current_fold_number = fold + 1
        n_tr = len(fold_train_idx); n_vl = len(fold_val_idx)
        print(f"\n===== {model_to_use} | Fold {current_fold_number}/{cfg['training']['n_splits']} "
              f"| train={n_tr:,}  val={n_vl:,} =====")

        X_tr  = X_train_pool[fold_train_idx]
        X_vl  = X_train_pool[fold_val_idx]
        Y_tr  = Y_train_pool.iloc[fold_train_idx].copy()
        Y_vl  = Y_train_pool.iloc[fold_val_idx].copy()
        meta_tr = meta_train_pool.iloc[fold_train_idx]

        model = build_model_for(model_to_use, n_features, n_outs, feature_groups)
        model = _compile_model(model, cfg)

        checkpoint_path = SAVED_MODEL_DIR / model_to_use / f"fold_{current_fold_number}" / "best.weights.h5"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        # ── Early Stopping — ปรับปรุง ──────────────────────────────
        es_patience    = cfg['optimizer']['es_patience']
        es_min_delta   = cfg['optimizer'].get('es_min_delta',   1e-4)
        es_start_epoch = cfg['optimizer'].get('es_start_epoch', 10)

        callbacks = [
            # Primary: หยุดถ้า val_loss ไม่ดีขึ้นเกิน es_patience epochs
            EarlyStopping(
                monitor         = 'val_loss',
                patience        = es_patience,
                min_delta       = es_min_delta,
                restore_best_weights = True,
                start_from_epoch= es_start_epoch,
                verbose         = 1,
            ),
            # Secondary: หยุดถ้า val_status_accuracy ไม่ดีขึ้น (ถ้ามี)
            EarlyStopping(
                monitor         = 'val_status_accuracy',
                patience        = es_patience + 5,   # ให้ tolerance มากกว่า loss นิดหน่อย
                min_delta       = 1e-4,
                mode            = 'max',
                restore_best_weights = True,
                start_from_epoch= es_start_epoch,
                verbose         = 1,
            ),
            ReduceLROnPlateau(
                monitor  = 'val_loss',
                factor   = 0.5,
                patience = max(2, cfg['optimizer'].get('plateau_patience', 4)),
                min_delta= es_min_delta,
                verbose  = 1,
            ),
            ModelCheckpoint(
                filepath       = str(checkpoint_path),
                save_weights_only = True,
                save_best_only    = True,
                monitor           = 'val_loss',
                mode              = 'min',
            ),
        ]
        if cfg['progress']['use_tqdm_epoch_batch']:
            callbacks.append(TqdmCallback(verbose=1))

        initial_epoch = 0
        if resume_this and checkpoint_path.exists():
            print(f"  Resuming fold {current_fold_number} from epoch {cfg['resume']['from_epoch'] + 1}")
            model.load_weights(checkpoint_path)
            initial_epoch = cfg['resume']['from_epoch']

        train_sampler = BalancedBatchSampler(
            X_tr, Y_tr, meta_tr,
            cfg['training']['batch_size'],
            pinn_residuals={k: v[fold_train_idx] for k, v in pinn_res_pool.items()}
                if pinn_res_pool else None,
        )

        # log PINN penalty ที่ start of fold
        if pinn_res_pool and pinn_weights:
            sample_ids = np.arange(min(512, len(fold_train_idx)))
            penalty = train_sampler.compute_pinn_penalty(sample_ids, pinn_weights)
            print(f"  [pinn] Initial physics penalty (sample): {penalty:.6f}")

        val_targets = {name: Y_vl.filter(like=f'y_{name}__').values
                       for name in model.output_names}

        history = model.fit(
            train_sampler,
            validation_data  = (X_vl, val_targets),
            epochs           = cfg['training']['epochs'],
            callbacks        = callbacks,
            steps_per_epoch  = len(train_sampler),
            initial_epoch    = initial_epoch,
            verbose          = (0 if cfg['progress']['use_tqdm_epoch_batch'] else 2),
        )

        model.load_weights(checkpoint_path)

        fold_results, best_thresholds, y_true_status, y_pred_tuned, status_cols = evaluate_and_log(
            model, X_vl, Y_vl.copy(), fold, model_to_use, model_dirs
        )
        all_results.append(fold_results)
        thr_path = save_thresholds(best_thresholds, model_to_use, current_fold_number,
                                   SAVED_MODEL_DIR / model_to_use / f"fold_{current_fold_number}")
        fold_threshold_paths.append((current_fold_number, thr_path))
        plot_and_save_history(history, fold, model_to_use, model_dirs)
        plot_confusion_matrices(y_true_status, y_pred_tuned, status_cols, fold, model_to_use, model_dirs)

        # log actual epoch stopped
        actual_epochs = len(history.history.get('loss', []))
        print(f"  [es] Stopped at epoch {actual_epochs}/{cfg['training']['epochs']}")

    print("\n" + "="*20 + f" CV SUMMARY — {model_to_use.upper()} " + "="*20)
    df_results = pd.DataFrame(all_results)
    df_results.loc['mean'] = df_results.mean(numeric_only=True)
    df_results.loc['std']  = df_results.std(numeric_only=True)
    results_path = model_dirs["reports"] / f"cross_validation_results_{model_to_use}.csv"
    df_results.to_csv(results_path)
    print(df_results)
    return df_results, fold_threshold_paths

# ========================= EVAL & LOG =========================
def evaluate_and_log(model, X_val, Y_val_orig, fold, model_name, model_dirs):
    y_pred_all = model.predict(X_val, verbose=0)
    outs = model.output_names
    out_map = ({outs[i]: y_pred_all[i] for i in range(len(outs))}
               if isinstance(y_pred_all, list) else {outs[0]: y_pred_all})

    y_pred_status_proba = out_map.get('status')
    y_pred_power   = out_map.get('power')
    y_pred_current = out_map.get('current')
    y_pred_voltage = out_map.get('voltage')

    status_cols = Y_val_orig.filter(like='y_status__').columns.tolist()
    y_true_status = Y_val_orig[status_cols].values.astype(int)

    # ---- Threshold tuning ----
    best_thresholds = {}
    if y_pred_status_proba is not None and len(status_cols) > 0:
        for i, device_name in enumerate(tqdm(status_cols, desc="Tuning Thresholds", leave=False)):
            best_f1, best_thresh = -1.0, 0.5
            for t in np.arange(0.10, 0.91, 0.01):
                f1 = f1_score(y_true_status[:, i], (y_pred_status_proba[:, i] > t).astype(int), zero_division=0)
                if f1 > best_f1: best_f1, best_thresh = f1, t
            best_thresholds[str(device_name)] = float(best_thresh)
        y_pred_tuned = (y_pred_status_proba >= np.array([best_thresholds[str(c)] for c in status_cols])[None, :]).astype(int)
    else:
        y_pred_tuned = np.zeros_like(y_true_status, dtype=int)

    # ---- Classification metrics ----
    if len(status_cols) > 0:
        report_dict = classification_report(y_true_status, y_pred_tuned, target_names=status_cols,
                                            output_dict=True, zero_division=0)
        df_report = pd.DataFrame(report_dict).transpose()
        df_report.to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_class_report.csv")
        status_acc    = float((y_true_status == y_pred_tuned).mean())
        f1_macro      = float(df_report.loc['macro avg', 'f1-score'])
        prec_macro    = float(df_report.loc['macro avg', 'precision'])
        rec_macro     = float(df_report.loc['macro avg', 'recall'])
    else:
        status_acc = f1_macro = prec_macro = rec_macro = None

    # ---- Save status compare CSV ----
    comp_rows = {'row_index': np.arange(len(Y_val_orig))}
    for j, col in enumerate(status_cols):
        comp_rows[f"true__{col}"] = y_true_status[:, j]
        if y_pred_status_proba is not None: comp_rows[f"prob__{col}"] = y_pred_status_proba[:, j]
        comp_rows[f"pred__{col}"] = y_pred_tuned[:, j]
    pd.DataFrame(comp_rows).to_csv(model_dirs["preds"] / f"fold_{fold+1}_{model_name}_status_compare.csv", index=False)

    # ---- Multi-state ----
    families = detect_multistate_families(status_cols)
    multi_rows = []; multi_metrics = []
    if families and y_pred_status_proba is not None:
        col_index_map = {c: i for i, c in enumerate(status_cols)}
        for fam, cols in families.items():
            idxs = [col_index_map[c] for c in cols]
            true_states = []; pred_states = []
            for n in range(len(Y_val_orig)):
                active = [k for k, c in enumerate(cols) if y_true_status[n, col_index_map[c]] == 1]
                true_state = (active[-1] + 1) if active else 0
                passed = [(k, y_pred_status_proba[n, idxs[k]] - float(best_thresholds[cols[k]]))
                          for k in range(len(cols)) if y_pred_status_proba[n, idxs[k]] >= float(best_thresholds[cols[k]])]
                if passed:
                    passed.sort(key=lambda t: (t[1], t[0])); pred_state = passed[-1][0] + 1
                else:
                    pred_state = 0
                true_states.append(true_state); pred_states.append(pred_state)
                multi_rows.append({"family": fam, "true_state": true_state, "pred_state": pred_state})
            multi_metrics.append({"family": fam, "multistate_accuracy": float(accuracy_score(true_states, pred_states))})
    pd.DataFrame(multi_rows).to_csv(model_dirs["preds"] / f"fold_{fold+1}_{model_name}_multistate_rows.csv", index=False)
    pd.DataFrame(multi_metrics).to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_multistate_metrics.csv", index=False)

    # ---- Regression metrics (inverse-scale) ----
    scalers_Y = joblib.load(SAVED_MODEL_DIR / "scalers.pkl")['Y']
    Y_val_raw = _inverse_df_with_scalers(Y_val_orig, scalers_Y)
    power_cols   = [c for c in Y_val_orig.columns if c.startswith('y_power__')]
    current_cols = [c for c in Y_val_orig.columns if c.startswith('y_current__')]
    voltage_cols = [c for c in Y_val_orig.columns if c.startswith('y_voltage__')]

    y_pred_power_inv   = _inverse_preds_with_scalers(y_pred_power,   power_cols,   scalers_Y)
    y_pred_current_inv = _inverse_preds_with_scalers(y_pred_current, current_cols, scalers_Y)
    y_pred_voltage_inv = _inverse_preds_with_scalers(y_pred_voltage, voltage_cols, scalers_Y)

    # ---- Save regression predictions ----
    out_rows = {'row_index': np.arange(len(Y_val_orig))}
    for cols, preds in [(power_cols, y_pred_power_inv), (current_cols, y_pred_current_inv), (voltage_cols, y_pred_voltage_inv)]:
        if cols and preds is not None:
            for j, col in enumerate(cols):
                out_rows[f"true__{col}"] = Y_val_raw[col].values
                out_rows[f"pred__{col}"] = preds[:, j]
    pd.DataFrame(out_rows).to_csv(model_dirs["preds"] / f"fold_{fold+1}_{model_name}_regression_predictions.csv", index=False)

    # ---- Plots ----
    preds_inv_map = {
        'power':   (y_pred_power_inv,   power_cols),
        'current': (y_pred_current_inv, current_cols),
        'voltage': (y_pred_voltage_inv, voltage_cols),
    }
    plot_regression_timeseries(Y_val_raw, preds_inv_map, fold, model_name, model_dirs, max_points=600_000)
    plot_regression_per_device(Y_val_raw, preds_inv_map, fold, model_name, model_dirs, config['viz'])
    plot_status_timeseries_per_device(y_true_status, y_pred_tuned, status_cols, fold, model_name, model_dirs)
    plot_status_timeseries_combined(y_true_status, y_pred_tuned, status_cols, model_name, fold, model_dirs)
    fam_series = compute_multistate_series(y_true_status, y_pred_status_proba, best_thresholds, status_cols)
    plot_multistate_timeseries(fam_series, fold, model_name, model_dirs)

    # ---- Compile fold results ----
    results = {
        'fold':                    fold + 1,
        'accuracy':                status_acc,
        'f1_macro_tuned':          f1_macro,
        'precision_macro_tuned':   prec_macro,
        'recall_macro_tuned':      rec_macro,
    }
    for head, cols, preds_inv in [
        ('power',   power_cols,   y_pred_power_inv),
        ('current', current_cols, y_pred_current_inv),
        ('voltage', voltage_cols, y_pred_voltage_inv),
    ]:
        if cols and preds_inv is not None:
            y_true_head = Y_val_raw[cols].values
            results[f'{head}_mae'] = float(mean_absolute_error(y_true_head, preds_inv))
            results[f'{head}_sae'] = float(compute_sae(y_true_head, preds_inv))
        else:
            results[f'{head}_mae'] = None
            results[f'{head}_sae'] = None

    # ---- Per-device accuracy CSV ----
    per_device_acc = [{"device": col.replace("y_status__",""), "accuracy": float((y_true_status[:,j] == y_pred_tuned[:,j]).mean())}
                      for j, col in enumerate(status_cols)]
    pd.DataFrame(per_device_acc).to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_per_device_accuracy.csv", index=False)

    with open(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_thresholds.json", "w") as f:
        json.dump(best_thresholds, f, indent=2)

    return results, best_thresholds, y_true_status, y_pred_tuned, status_cols

# ========================= Comparison plot =========================
def plot_model_comparison(df_agg: pd.DataFrame, base_model: str):
    """Bar chart comparing all metrics across models, highlighting the base."""
    metric_cols = [c for c in df_agg.columns if c.startswith('mean_') and
                   any(m in c for m in ['f1_macro', 'accuracy', 'precision', 'recall', 'power_mae', 'current_mae', 'voltage_mae'])]
    if not metric_cols:
        return
    n_metrics = len(metric_cols)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6), sharey=False)
    if n_metrics == 1: axes = [axes]
    colors = ['#E63946' if m == base_model else '#457B9D' for m in df_agg['model']]
    for ax, mc in zip(axes, metric_cols):
        vals = df_agg[mc].values
        bars = ax.bar(df_agg['model'], vals, color=colors)
        ax.set_title(mc.replace('mean_', '').replace('_', '\n'), fontsize=10)
        ax.set_xticklabels(df_agg['model'], rotation=45, ha='right', fontsize=9)
        ax.set_ylabel("Value")
        ax.grid(axis='y', alpha=0.3)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                        f'{v:.4f}', ha='center', va='bottom', fontsize=7)
    # Legend patch
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#E63946', label=f'Base: {base_model}'),
                       Patch(facecolor='#457B9D', label='Comparison models')]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Model Comparison — All Metrics", fontsize=14, y=1.05)
    plt.tight_layout()
    out = RUNS_ROOT / "_ALL_model_comparison.png"
    plt.savefig(out, bbox_inches='tight'); plt.close()
    print(f"[ok] comparison chart -> {out}")

def plot_radar_comparison(df_agg: pd.DataFrame, base_model: str):
    """Radar/spider chart for classification metrics only."""
    radar_metrics = ['mean_accuracy', 'mean_f1_macro_tuned', 'mean_precision_macro_tuned', 'mean_recall_macro_tuned']
    radar_metrics = [m for m in radar_metrics if m in df_agg.columns]
    if len(radar_metrics) < 3: return
    labels = [m.replace('mean_', '').replace('_tuned', '').replace('_', '\n') for m in radar_metrics]
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    angles += angles[:1]  # close polygon
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for _, row in df_agg.iterrows():
        vals = [row.get(m, 0) or 0 for m in radar_metrics]
        vals += vals[:1]
        lw = 2.5 if row['model'] == base_model else 1.5
        ls = '-' if row['model'] == base_model else '--'
        ax.plot(angles, vals, lw=lw, linestyle=ls, label=row['model'])
        ax.fill(angles, vals, alpha=0.05)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1); ax.set_title("Radar — Classification Metrics", size=13, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9)
    plt.tight_layout()
    out = RUNS_ROOT / "_ALL_model_radar.png"
    plt.savefig(out, bbox_inches='tight'); plt.close()
    print(f"[ok] radar chart -> {out}")

# ========================= Combined summary =========================
def write_combined_cv_summaries(model_fold_assets: dict):
    rows = []; aggs = []
    for model_name, pack in model_fold_assets.items():
        df = pack.get("df"); 
        if df is None: continue
        df_rows = df.drop(index=[i for i in ['mean', 'std'] if i in df.index], errors='ignore').copy()
        df_rows = df_rows.assign(model=model_name); rows.append(df_rows)
        agg = {'model': model_name}
        for idx_label, prefix in [('mean', 'mean_'), ('std', 'std_')]:
            if idx_label in df.index:
                for c in df.columns:
                    try: agg[f"{prefix}{c}"] = float(df.loc[idx_label, c])
                    except Exception: pass
        aggs.append(agg)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(RUNS_ROOT / "_ALL_cv_summary_rows.csv", index=False)
        print(f"[ok] combined per-fold -> {RUNS_ROOT / '_ALL_cv_summary_rows.csv'}")
    if aggs:
        df_agg = pd.DataFrame(aggs)
        if 'mean_f1_macro_tuned' in df_agg.columns:
            df_agg = df_agg.sort_values('mean_f1_macro_tuned', ascending=False).reset_index(drop=True)
            df_agg.insert(0, 'rank_by_f1_macro', df_agg.index + 1)
        df_agg.to_csv(RUNS_ROOT / "_ALL_cv_aggregate.csv", index=False)
        print(f"[ok] combined aggregates -> {RUNS_ROOT / '_ALL_cv_aggregate.csv'}")
        return df_agg
    return pd.DataFrame()

# ========================= Chronological Hold-out Split =========================
def chronological_train_test_split(
    X: np.ndarray,
    Y: pd.DataFrame,
    meta: pd.DataFrame,
    test_ratio: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    แบ่ง Train 80% / Test 20% ตามลำดับเวลา (ไม่สุ่ม)
    Test set = ช่วงท้ายสุดของ dataset เสมอ

    Returns
    -------
    X_train, X_test, Y_train, Y_test, meta_train, meta_test
    """
    N = len(X)
    n_test  = max(1, int(N * test_ratio))
    n_train = N - n_test
    cut = n_train

    print(f"[split] Chronological 80/20 split:")
    print(f"        Total : {N:,} rows")
    print(f"        Train : {n_train:,} rows  (rows 0 … {cut-1})")
    print(f"        Test  : {n_test:,}  rows  (rows {cut} … {N-1})  ← แตะครั้งเดียวตอนสุดท้าย")

    train_idx = np.arange(0, cut)
    test_idx  = np.arange(cut, N)

    return (
        X[train_idx], X[test_idx],
        Y.iloc[train_idx].reset_index(drop=True),
        Y.iloc[test_idx].reset_index(drop=True),
        meta.iloc[train_idx].reset_index(drop=True),
        meta.iloc[test_idx].reset_index(drop=True),
        train_idx, test_idx,
    )


# ========================= Final Test Evaluation =========================
def evaluate_final_test(
    best_model_name: str,
    best_fold: int,
    manifest: dict,
    X_test: np.ndarray,
    Y_test: pd.DataFrame,
    runs_root: Path,
    saved_model_dir: Path,
) -> Dict:
    """
    ประเมินผลบน hold-out test set (20%) ด้วย best model จาก CV
    เรียกครั้งเดียวหลังจาก CV ทุกโมเดลเสร็จแล้ว

    Metrics: Accuracy, F1-macro, Precision-macro, Recall-macro, MAE, SAE
    Output : runs/_FINAL_TEST_results.csv + plots
    """
    print("\n" + "█"*60)
    print(f"  FINAL TEST EVALUATION — {best_model_name.upper()}  (Fold {best_fold})")
    print(f"  Test set: {len(X_test):,} rows  (hold-out, unseen during training)")
    print("█"*60)

    # โหลด best weights
    weights_path = saved_model_dir / best_model_name / f"fold_{best_fold}" / "best.weights.h5"
    thr_path     = saved_model_dir / best_model_name / f"fold_{best_fold}" / \
                   f"thresholds_{best_model_name}_fold_{best_fold}.json"

    if not weights_path.exists():
        # fallback → best/ directory
        weights_path = saved_model_dir / "best" / "model_best.weights.h5"
        thr_path     = saved_model_dir / "best" / "thresholds.json"

    if not weights_path.exists():
        print("[test] ❌ Best model weights not found. Skipping final test.")
        return {}

    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    n_features = len(input_cols)
    n_outs = {
        'status':  len([c for c in manifest['targets'] if 'y_status__'  in (c['col'] if isinstance(c, dict) else c)]),
        'power':   len([c for c in manifest['targets'] if 'y_power__'   in (c['col'] if isinstance(c, dict) else c)]),
        'current': len([c for c in manifest['targets'] if 'y_current__' in (c['col'] if isinstance(c, dict) else c)]),
        'voltage': len([c for c in manifest['targets'] if 'y_voltage__' in (c['col'] if isinstance(c, dict) else c)]),
    }

    fg = get_feature_group_indices(manifest) if best_model_name == 'maed_net' else None
    model = build_model_for(best_model_name, n_features, n_outs, fg)
    model = _compile_model(model, config)
    model.load_weights(weights_path)

    best_thresholds = {}
    if thr_path.exists():
        with open(thr_path) as f:
            best_thresholds = json.load(f)

    # ── Predict ──────────────────────────────────────────────────
    y_pred_all = model.predict(X_test, verbose=0)
    outs = model.output_names
    out_map = ({outs[i]: y_pred_all[i] for i in range(len(outs))}
               if isinstance(y_pred_all, list) else {outs[0]: y_pred_all})

    y_pred_status_proba = out_map.get('status')
    y_pred_power   = out_map.get('power')
    y_pred_current = out_map.get('current')
    y_pred_voltage = out_map.get('voltage')

    status_cols   = Y_test.filter(like='y_status__').columns.tolist()
    y_true_status = Y_test[status_cols].values.astype(int)

    # ── Apply best thresholds (จาก CV) ──────────────────────────
    if y_pred_status_proba is not None and best_thresholds:
        thrs = np.array([best_thresholds.get(str(c), 0.5) for c in status_cols])
        y_pred_tuned = (y_pred_status_proba >= thrs[None, :]).astype(int)
    else:
        y_pred_tuned = np.zeros_like(y_true_status, dtype=int)

    # ── Classification metrics ────────────────────────────────────
    test_results: Dict = {"model": best_model_name, "fold_used": best_fold,
                          "test_rows": len(X_test)}
    if len(status_cols) > 0:
        report = classification_report(y_true_status, y_pred_tuned,
                                       target_names=status_cols,
                                       output_dict=True, zero_division=0)
        df_report = pd.DataFrame(report).transpose()
        test_results["test_accuracy"]          = float((y_true_status == y_pred_tuned).mean())
        test_results["test_f1_macro"]          = float(df_report.loc['macro avg', 'f1-score'])
        test_results["test_precision_macro"]   = float(df_report.loc['macro avg', 'precision'])
        test_results["test_recall_macro"]      = float(df_report.loc['macro avg', 'recall'])

    # ── Regression metrics (inverse-scale) ───────────────────────
    scalers_Y    = joblib.load(saved_model_dir / "scalers.pkl")['Y']
    Y_test_raw   = _inverse_df_with_scalers(Y_test, scalers_Y)
    power_cols   = [c for c in Y_test.columns if c.startswith('y_power__')]
    current_cols = [c for c in Y_test.columns if c.startswith('y_current__')]
    voltage_cols = [c for c in Y_test.columns if c.startswith('y_voltage__')]

    y_pred_power_inv   = _inverse_preds_with_scalers(y_pred_power,   power_cols,   scalers_Y)
    y_pred_current_inv = _inverse_preds_with_scalers(y_pred_current, current_cols, scalers_Y)
    y_pred_voltage_inv = _inverse_preds_with_scalers(y_pred_voltage, voltage_cols, scalers_Y)

    for head, cols, preds_inv in [
        ('power',   power_cols,   y_pred_power_inv),
        ('current', current_cols, y_pred_current_inv),
        ('voltage', voltage_cols, y_pred_voltage_inv),
    ]:
        if cols and preds_inv is not None:
            y_true_h = Y_test_raw[cols].values
            test_results[f"test_{head}_mae"] = float(mean_absolute_error(y_true_h, preds_inv))
            test_results[f"test_{head}_sae"] = float(compute_sae(y_true_h, preds_inv))
        else:
            test_results[f"test_{head}_mae"] = None
            test_results[f"test_{head}_sae"] = None

    # ── Save results ──────────────────────────────────────────────
    test_dir = runs_root / "_final_test"
    test_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([test_results]).to_csv(test_dir / "_FINAL_TEST_results.csv", index=False)

    # per-device accuracy
    per_dev = [{"device": c.replace("y_status__",""),
                "test_accuracy": float((y_true_status[:,j] == y_pred_tuned[:,j]).mean()),
                "test_f1": float(f1_score(y_true_status[:,j], y_pred_tuned[:,j], zero_division=0))}
               for j, c in enumerate(status_cols)]
    pd.DataFrame(per_dev).to_csv(test_dir / "_FINAL_TEST_per_device.csv", index=False)

    # full classification report
    if len(status_cols) > 0:
        df_report.to_csv(test_dir / "_FINAL_TEST_class_report.csv")

    # confusion matrices
    for j, col in enumerate(status_cols):
        cm = confusion_matrix(y_true_status[:, j], y_pred_tuned[:, j])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Pred OFF','Pred ON'],
                    yticklabels=['True OFF','True ON'])
        dev = col.replace("y_status__","")
        plt.title(f"[TEST SET] {dev} — {best_model_name}")
        plt.tight_layout()
        plt.savefig(test_dir / f"cm_test_{dev}.png", bbox_inches='tight')
        plt.close()

    # timeseries plot (status)
    model_dirs_test = {"plots": test_dir, "reports": test_dir, "preds": test_dir, "base": test_dir}
    plot_status_timeseries_combined(y_true_status, y_pred_tuned, status_cols,
                                   best_model_name, fold=0,
                                   model_dirs=model_dirs_test, max_panels=8, max_points=50_000)

    # print summary
    print(f"\n{'─'*55}")
    print(f"  TEST SET RESULTS  ({best_model_name}  fold={best_fold})")
    print(f"{'─'*55}")
    print(f"  Accuracy        : {test_results.get('test_accuracy',    float('nan')):.4f}")
    print(f"  F1-macro        : {test_results.get('test_f1_macro',    float('nan')):.4f}")
    print(f"  Precision-macro : {test_results.get('test_precision_macro', float('nan')):.4f}")
    print(f"  Recall-macro    : {test_results.get('test_recall_macro',    float('nan')):.4f}")
    for head in ['power','current','voltage']:
        mae = test_results.get(f'test_{head}_mae')
        sae = test_results.get(f'test_{head}_sae')
        if mae is not None:
            print(f"  {head.title():8s} MAE : {mae:.4f}   SAE : {sae:.2f}")
    print(f"{'─'*55}")
    print(f"[test] Results saved → {test_dir}")

    return test_results


# ========================= sklearn Baseline Suite =========================
def run_sklearn_baselines(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    Y_train: pd.DataFrame,
    Y_test:  pd.DataFrame,
    runs_root: Path,
):
    """
    รัน sklearn baseline models ทั้งหมดตามที่อาจารย์กำหนด
    แต่ละโมเดลวัด Classification (status) และ Regression (power/current/voltage)
    บันทึกผลลงใน runs/_sklearn_baselines/

    Models:
      Classification : KNN, Random Forest, Gradient Boosting, Decision Tree,
                       LGBM, MLP (Backprop), Naive Bayes, RANSAC (ข้าม — regression only)
      Regression     : Linear, Ridge, Lasso, Random Forest, Gradient Boosting,
                       KNN, RANSAC, LGBM, Decision Tree, MLP
    """
    from sklearn.linear_model        import LinearRegression, Ridge, Lasso, RANSACRegressor
    from sklearn.ensemble            import RandomForestRegressor, GradientBoostingRegressor, \
                                            RandomForestClassifier, GradientBoostingClassifier
    from sklearn.neighbors           import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.tree                import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.neural_network      import MLPRegressor, MLPClassifier
    from sklearn.naive_bayes         import GaussianNB
    from sklearn.multioutput         import MultiOutputClassifier, MultiOutputRegressor
    try:
        from lightgbm import LGBMRegressor, LGBMClassifier
        _has_lgbm = True
    except ImportError:
        _has_lgbm = False
        print("[sklearn] LightGBM not installed — skipping LGBM models")

    out_dir = runs_root / "_sklearn_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    status_cols  = Y_train.filter(like='y_status__').columns.tolist()
    power_cols   = Y_train.filter(like='y_power__').columns.tolist()
    current_cols = Y_train.filter(like='y_current__').columns.tolist()
    voltage_cols = Y_train.filter(like='y_voltage__').columns.tolist()

    Ytr_cls = Y_train[status_cols].values.astype(int)   if status_cols  else None
    Yte_cls = Y_test[status_cols].values.astype(int)    if status_cols  else None

    reg_target_cols = power_cols + current_cols + voltage_cols
    Ytr_reg = Y_train[reg_target_cols].values.astype(np.float32) if reg_target_cols else None
    Yte_reg = Y_test[reg_target_cols].values.astype(np.float32)  if reg_target_cols else None

    # ── Classifier definitions ─────────────────────────────────────
    classifiers = [
        ("KNN Classifier",                MultiOutputClassifier(KNeighborsClassifier(n_neighbors=7))),
        ("Random Forest Classifier",      RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
        ("Gradient Boosting Classifier",  MultiOutputClassifier(GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42))),
        ("Decision Tree Classifier",      MultiOutputClassifier(DecisionTreeClassifier(max_depth=10, random_state=42))),
        ("MLP Classifier",                MultiOutputClassifier(MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', max_iter=300, random_state=42))),
        ("Naive Bayes",                   MultiOutputClassifier(GaussianNB())),
    ]
    if _has_lgbm:
        classifiers.append(("LGBM Classifier", MultiOutputClassifier(LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1))))

    # ── Regressor definitions ──────────────────────────────────────
    regressors = [
        ("Linear Regression",             MultiOutputRegressor(LinearRegression())),
        ("Ridge Regression",              MultiOutputRegressor(Ridge(alpha=1.0))),
        ("Lasso Regression",              MultiOutputRegressor(Lasso(alpha=1.0, max_iter=2000))),
        ("Random Forest Regressor",       RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
        ("Gradient Boosting Regressor",   MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42))),
        ("KNN Regressor",                 MultiOutputRegressor(KNeighborsRegressor(n_neighbors=7))),
        ("Decision Tree Regressor",       DecisionTreeRegressor(max_depth=10, random_state=42)),
        ("MLP Regressor",                 MLPRegressor(hidden_layer_sizes=(128, 64), activation='tanh', max_iter=1000, random_state=42)),
        ("RANSAC Regressor",              MultiOutputRegressor(RANSACRegressor(min_samples=50, residual_threshold=5.0, max_trials=100, random_state=42))),
    ]
    if _has_lgbm:
        regressors.append(("LGBM Regressor", MultiOutputRegressor(LGBMRegressor(n_estimators=100, max_depth=5, random_state=42, verbose=-1))))

    cls_results = []
    reg_results = []

    # ── Classification ─────────────────────────────────────────────
    if Ytr_cls is not None and len(status_cols) > 0:
        print(f"\n{'='*20} sklearn CLASSIFICATION BASELINES {'='*20}")
        for name, clf in tqdm(classifiers, desc="sklearn Classifiers"):
            try:
                clf.fit(X_train, Ytr_cls)
                y_pred = clf.predict(X_test)
                acc    = float((Yte_cls == y_pred).mean())
                f1     = float(f1_score(Yte_cls, y_pred, average='macro', zero_division=0))
                prec   = float(precision_score(Yte_cls, y_pred, average='macro', zero_division=0))
                rec    = float(recall_score(Yte_cls, y_pred, average='macro', zero_division=0))

                # per-device
                per_dev = []
                for j, col in enumerate(status_cols):
                    per_dev.append({
                        "device":   col.replace("y_status__", ""),
                        "accuracy": float((Yte_cls[:, j] == y_pred[:, j]).mean()),
                        "f1":       float(f1_score(Yte_cls[:, j], y_pred[:, j], zero_division=0)),
                    })

                cls_results.append({
                    "model": name, "accuracy": acc, "f1_macro": f1,
                    "precision_macro": prec, "recall_macro": rec,
                })
                print(f"  {name:40s}  Acc={acc:.4f}  F1={f1:.4f}  P={prec:.4f}  R={rec:.4f}")

                # confusion matrices
                for j, col in enumerate(status_cols):
                    cm = confusion_matrix(Yte_cls[:, j], y_pred[:, j])
                    plt.figure(figsize=(5, 4))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                                xticklabels=['Pred OFF','Pred ON'],
                                yticklabels=['True OFF','True ON'])
                    dev = col.replace("y_status__","")
                    plt.title(f"[sklearn] {name}\n{dev}")
                    plt.tight_layout()
                    safe = name.replace(" ","_").replace("(","").replace(")","")
                    plt.savefig(out_dir / f"cm_{safe}_{dev}.png", bbox_inches='tight')
                    plt.close()

                pd.DataFrame(per_dev).to_csv(
                    out_dir / f"per_device_{safe}.csv", index=False)

            except Exception as e:
                print(f"  [warn] {name} failed: {e}")
                cls_results.append({"model": name, "accuracy": None, "f1_macro": None,
                                    "precision_macro": None, "recall_macro": None})

    # ── Regression ─────────────────────────────────────────────────
    if Ytr_reg is not None and len(reg_target_cols) > 0:
        print(f"\n{'='*20} sklearn REGRESSION BASELINES {'='*20}")
        for name, reg in tqdm(regressors, desc="sklearn Regressors"):
            try:
                reg.fit(X_train, Ytr_reg)
                y_pred = reg.predict(X_test)
                mae = float(mean_absolute_error(Yte_reg, y_pred))
                sae = float(compute_sae(Yte_reg, y_pred))

                # per-head MAE
                head_mae = {}
                for head, cols in [("power", power_cols), ("current", current_cols), ("voltage", voltage_cols)]:
                    idxs = [reg_target_cols.index(c) for c in cols if c in reg_target_cols]
                    if idxs:
                        head_mae[f"{head}_mae"] = float(mean_absolute_error(
                            Yte_reg[:, idxs], y_pred[:, idxs]))
                        head_mae[f"{head}_sae"] = float(compute_sae(
                            Yte_reg[:, idxs], y_pred[:, idxs]))

                row = {"model": name, "mae_all": mae, "sae_all": sae, **head_mae}
                reg_results.append(row)

                mae_str = "  ".join(f"{k}={v:.3f}" for k, v in head_mae.items() if "mae" in k)
                print(f"  {name:40s}  MAE={mae:.4f}  SAE={sae:.1f}  |  {mae_str}")

            except Exception as e:
                print(f"  [warn] {name} failed: {e}")
                reg_results.append({"model": name, "mae_all": None, "sae_all": None})

    # ── Save results ──────────────────────────────────────────────
    if cls_results:
        df_cls = pd.DataFrame(cls_results).sort_values("f1_macro", ascending=False)
        df_cls.to_csv(out_dir / "_sklearn_classification_results.csv", index=False)
        print(f"\n[sklearn] Classification results → {out_dir / '_sklearn_classification_results.csv'}")

    if reg_results:
        df_reg = pd.DataFrame(reg_results).sort_values("mae_all", ascending=True)
        df_reg.to_csv(out_dir / "_sklearn_regression_results.csv", index=False)
        print(f"[sklearn] Regression results     → {out_dir / '_sklearn_regression_results.csv'}")

    # ── Combined comparison plot ──────────────────────────────────
    if cls_results:
        df_cls_plot = pd.DataFrame(cls_results).dropna(subset=["f1_macro"])
        if not df_cls_plot.empty:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            df_s = df_cls_plot.sort_values("f1_macro", ascending=True)
            axes[0].barh(df_s["model"], df_s["f1_macro"], color="#457B9D")
            axes[0].set_title("sklearn — F1 Macro (Classification)")
            axes[0].set_xlabel("F1 Macro")
            axes[0].grid(axis='x', alpha=0.3)
            df_a = df_cls_plot.sort_values("accuracy", ascending=True)
            axes[1].barh(df_a["model"], df_a["accuracy"], color="#E63946")
            axes[1].set_title("sklearn — Accuracy (Classification)")
            axes[1].set_xlabel("Accuracy")
            axes[1].grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_dir / "_sklearn_classification_comparison.png", bbox_inches='tight')
            plt.close()

    if reg_results:
        df_reg_plot = pd.DataFrame(reg_results).dropna(subset=["mae_all"])
        if not df_reg_plot.empty:
            df_r = df_reg_plot.sort_values("mae_all", ascending=False)
            plt.figure(figsize=(12, 6))
            plt.barh(df_r["model"], df_r["mae_all"], color="#2A9D8F")
            plt.title("sklearn — MAE (Regression, lower=better)")
            plt.xlabel("MAE")
            plt.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_dir / "_sklearn_regression_comparison.png", bbox_inches='tight')
            plt.close()

    print(f"\n[sklearn] All outputs → {out_dir}")
    return {"classification": cls_results, "regression": reg_results}

# ========================= Inference demo =========================
def run_infer_demo(model_name, manifest, X, Y_df, example_count=64):
    best_dir = SAVED_MODEL_DIR / "best"; best_info = best_dir / "best_model.json"
    if not best_info.exists(): print("[infer] Best model not found. Skip."); return
    meta = json.loads(best_info.read_text())
    weights = Path(meta["weights"]); thr_path = Path(meta["thresholds"])
    if not (weights.exists() and thr_path.exists()): print("[infer] Files missing. Skip."); return
    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    n_features = len(input_cols)
    n_outs = {
        'status':  len([c for c in manifest['targets'] if 'y_status__'  in (c['col'] if isinstance(c, dict) else c)]),
        'power':   len([c for c in manifest['targets'] if 'y_power__'   in (c['col'] if isinstance(c, dict) else c)]),
        'current': len([c for c in manifest['targets'] if 'y_current__' in (c['col'] if isinstance(c, dict) else c)]),
        'voltage': len([c for c in manifest['targets'] if 'y_voltage__' in (c['col'] if isinstance(c, dict) else c)]),
    }
    mdl = build_model_for(meta["model_name"], n_features, n_outs)
    mdl.load_weights(weights)
    thr = json.loads(thr_path.read_text())
    status_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['targets']
                   if (c['col'] if isinstance(c, dict) else c).startswith('y_status__')]
    N = min(example_count, X.shape[0]); Xsmall = X[:N]
    y_pred_all = mdl.predict(Xsmall, verbose=0)
    outs = mdl.output_names
    out_map = ({outs[i]: y_pred_all[i] for i in range(len(outs))} if isinstance(y_pred_all, list) else {outs[0]: y_pred_all})
    proba = out_map.get('status')
    rows = []
    for n in range(N):
        row = {'row_index': int(n)}
        if proba is not None:
            for j, col in enumerate(status_cols):
                t = float(thr.get(col, 0.5))
                row[f"prob__{col}"] = float(proba[n, j])
                row[f"pred__{col}"] = int(proba[n, j] >= t)
        rows.append(row)
    demo_dir = RUNS_ROOT / "infer_demo"; demo_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(demo_dir / "infer_demo_status.csv", index=False)
    (demo_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[infer] Demo saved -> {demo_dir}")

# ========================= MAIN =========================
def main():
    fast_mode = config['optimization']['fast_mode']
    frac      = config['optimization']['training_data_fraction']

    # ── Auto-detect data source ──────────────────────────────────────
    # Priority 1: sync pipeline output (nilm_sync_outputs/03_combined/...)
    # Priority 2: manifest + samples.csv (pipeline เดิม)
    # ─────────────────────────────────────────────────────────────────
    sync_csv = Path(config['paths'].get('sync_combined_csv',
                    "nilm_sync_outputs/03_combined/all_devices_normalized_10s_long.csv"))

    if sync_csv.exists():
        print(f"\n[data] ✅ Found sync pipeline output → using {sync_csv}")
        print("[data]    (to force manifest mode, delete or rename that file)\n")
        X, Y_orig, Y_scaled, meta_df, manifest = load_from_sync_output(
            sync_csv, fast_mode=fast_mode, frac=frac
        )
    else:
        print(f"\n[data] Sync output not found at '{sync_csv}'")
        print("[data] Falling back to manifest + samples.csv …\n")
        try:
            manifest_path = resolve_manifest_path(config['paths']['manifest_path'])
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            print("[data] ❌ Neither sync output nor manifest found. Aborting.", file=sys.stderr)
            return
        X, Y_orig, Y_scaled, meta_df, manifest = load_data(
            manifest_path, fast_mode=fast_mode, frac=frac
        )

    # ── โหลด PINN data ถ้ามี (สร้างโดย load_from_sync_output) ──
    _pinn_residuals: Optional[Dict] = None
    _pinn_weights:   Optional[Dict] = None
    pinn_res_path = SAVED_MODEL_DIR / "pinn_residuals.pkl"
    pinn_w_path   = SAVED_MODEL_DIR / "pinn_weights.json"
    if pinn_res_path.exists() and pinn_w_path.exists():
        try:
            _pinn_residuals = joblib.load(pinn_res_path)
            with open(pinn_w_path) as _f:
                _pinn_weights = json.load(_f)
            print(f"[pinn] Loaded {len(_pinn_residuals)} residual arrays + "
                  f"{len(_pinn_weights)} loss weights")
        except Exception as _e:
            print(f"[pinn] Could not load PINN data: {_e} — training without PINN penalty")

    # ── Chronological 80/20 Hold-out Split ───────────────────────────
    # ทำก่อนเทรนทุกอย่าง — test set จะไม่ถูกแตะจนกว่า CV ทุกโมเดลจะเสร็จ
    test_ratio  = config['training'].get('test_ratio', 0.20)
    (X_train, X_test,
     Y_train, Y_test,
     meta_train, meta_test,
     train_idx_global, test_idx_global) = chronological_train_test_split(
        X, Y_orig, meta_df, test_ratio=test_ratio
    )
    # บันทึก split info
    split_info = {
        "total_rows":  int(len(X)),
        "train_rows":  int(len(X_train)),
        "test_rows":   int(len(X_test)),
        "test_ratio":  test_ratio,
        "split_type":  "chronological (no shuffle)",
        "train_idx_end":   int(train_idx_global[-1]),
        "test_idx_start":  int(test_idx_global[0]),
    }
    (RUNS_ROOT / "_split_info.json").write_text(
        json.dumps(split_info, indent=2), encoding="utf-8"
    )
    print(f"[split] Info saved → {RUNS_ROOT / '_split_info.json'}\n")

    if not config['main_controls']['run_training']:
        print("[skip] Training disabled by config.")
    else:
        base_model = config['base_model']
        if config['optimization']['fast_mode']:
            comparison_models = [m for m in config['fast_mode_models'] if m != base_model]
        else:
            comparison_models = [m for m in config['comparison_models'] if m != base_model]

        # ---------------------------------------------------------------
        # Phase 1 — BASE: Multi-Head Attention (MAED-Net)
        # ---------------------------------------------------------------
        print("\n" + "#"*60)
        print(f"  PHASE 1 — BASE MODEL: {base_model.upper()}")
        print(f"  CV on TRAIN 80% only  |  TimeSeriesSplit 5-Fold")
        print("#"*60)
        df_base, thr_base = run_training(
            X, Y_orig, meta_df, manifest, base_model, config,
            resume_this      = (config['resume']['enabled'] and
                                config['resume']['model_name'] == base_model),
            train_idx_global = train_idx_global,
            pinn_residuals   = _pinn_residuals,
            pinn_weights     = _pinn_weights,
        )
        base_mean_f1  = float(df_base.loc['mean', 'f1_macro_tuned'])
        base_mean_acc = float(df_base.loc['mean', 'accuracy']) if 'accuracy' in df_base.columns else float('nan')
        print(f"\n[BASE] {base_model}: CV mean F1={base_mean_f1:.4f}  |  CV mean Acc={base_mean_acc:.4f}")
        plot_cv_summary(df_base, base_model, ensure_model_dirs(base_model))

        model_fold_assets = {base_model: {"df": df_base, "thr_paths": thr_base}}
        all_summaries = [{'model': base_model, 'mean_f1': base_mean_f1,
                          'mean_accuracy': base_mean_acc, 'phase': 'base'}]

        # ---------------------------------------------------------------
        # Phase 2 — COMPARISON models
        # ---------------------------------------------------------------
        print("\n" + "#"*60)
        print(f"  PHASE 2 — COMPARISON MODELS ({len(comparison_models)} models)")
        print(f"  CV on TRAIN 80% only  |  TimeSeriesSplit 5-Fold")
        print("#"*60)

        resume_started = not config['resume']['enabled']
        models_pbar = tqdm(comparison_models, desc="Comparison Progress", ncols=100)
        for model_name in models_pbar:
            models_pbar.set_postfix_str(f"Model: {model_name}")
            if config['resume']['enabled'] and model_name == config['resume']['model_name']:
                resume_started = True
            if not resume_started:
                print(f"--- RESUME: Skipping {model_name} ---")
                results_path = RUNS_ROOT / model_name / "reports" / f"cross_validation_results_{model_name}.csv"
                if results_path.exists():
                    df_ex = pd.read_csv(results_path, index_col=0)
                    all_summaries.append({
                        'model': model_name,
                        'mean_f1': df_ex.loc['mean', 'f1_macro_tuned'],
                        'mean_accuracy': df_ex.loc['mean', 'accuracy'] if 'accuracy' in df_ex.columns else float('nan'),
                        'phase': 'comparison',
                    })
                continue

            df_s, thr_s = run_training(
                X, Y_orig, meta_df, manifest, model_name, config,
                resume_this      = (config['resume']['enabled'] and
                                    model_name == config['resume']['model_name']),
                train_idx_global = train_idx_global,
                pinn_residuals   = _pinn_residuals,
                pinn_weights     = _pinn_weights,
            )
            mf1  = float(df_s.loc['mean', 'f1_macro_tuned'])
            macc = float(df_s.loc['mean', 'accuracy']) if 'accuracy' in df_s.columns else float('nan')
            all_summaries.append({'model': model_name, 'mean_f1': mf1,
                                  'mean_accuracy': macc, 'phase': 'comparison'})
            model_fold_assets[model_name] = {"df": df_s, "thr_paths": thr_s}
            plot_cv_summary(df_s, model_name, ensure_model_dirs(model_name))

        # ---------------------------------------------------------------
        # CV Summary & Comparison charts
        # ---------------------------------------------------------------
        df_comparison = pd.DataFrame(all_summaries).sort_values('mean_f1', ascending=False).reset_index(drop=True)
        df_comparison.insert(0, 'rank', df_comparison.index + 1)
        print("\n" + "#"*20 + " CV RANKING (Train 80%) " + "#"*20)
        print(df_comparison.to_string(index=False))
        (RUNS_ROOT / "_ALL_model_rankings.csv").write_text(df_comparison.to_csv(index=False), encoding="utf-8")

        df_agg = write_combined_cv_summaries(model_fold_assets)
        if not df_agg.empty:
            plot_model_comparison(df_agg, base_model)
            plot_radar_comparison(df_agg, base_model)

        print(f"\n[compare] Base ({base_model}) CV F1={base_mean_f1:.4f}")
        for _, row in df_comparison.iterrows():
            if row['model'] == base_model: continue
            delta = row['mean_f1'] - base_mean_f1
            sign  = '+' if delta >= 0 else ''
            print(f"  {row['model']:30s}  F1={row['mean_f1']:.4f}  ({sign}{delta:.4f} vs base)")

        # ── export best model weights ────────────────────────────
        best_row  = df_comparison.iloc[0]
        bname, bf1 = best_row['model'], float(best_row['mean_f1'])
        df_best    = model_fold_assets[bname]["df"]
        numeric_df = df_best.drop(index=[i for i in ['mean','std'] if i in df_best.index], errors='ignore')
        best_fold_idx = int(numeric_df.sort_values('f1_macro_tuned', ascending=False).iloc[0]['fold'])
        best_weights  = SAVED_MODEL_DIR / bname / f"fold_{best_fold_idx}" / "best.weights.h5"
        best_thr_path = dict(model_fold_assets[bname]["thr_paths"]).get(best_fold_idx)
        if best_weights.exists() and best_thr_path:
            export_best_model({"model_name": bname, "fold": best_fold_idx, "mean_f1": bf1,
                               "weights_path": best_weights, "thresholds_path": best_thr_path},
                              SAVED_MODEL_DIR)

        # ---------------------------------------------------------------
        # FINAL TEST EVALUATION — แตะ test set ครั้งเดียวตอนนี้
        # ---------------------------------------------------------------
        print("\n" + "#"*60)
        print("  PHASE 3 — FINAL TEST EVALUATION  (hold-out 20%)")
        print("  ⚠️  Test set แตะครั้งเดียว — ห้ามใช้ผลนี้ tune hyperparameter")
        print("#"*60)
        final_test_results = evaluate_final_test(
            best_model_name = bname,
            best_fold       = best_fold_idx,
            manifest        = manifest,
            X_test          = X_test,
            Y_test          = Y_test,
            runs_root       = RUNS_ROOT,
            saved_model_dir = SAVED_MODEL_DIR,
        )

        # รวม CV mean vs Test ในตารางเดียว
        if final_test_results:
            compare_rows = []
            for _, row in df_comparison.iterrows():
                compare_rows.append({
                    'model':          row['model'],
                    'phase':          row.get('phase','comparison'),
                    'cv_mean_f1':     row['mean_f1'],
                    'cv_mean_acc':    row.get('mean_accuracy', float('nan')),
                    'test_f1':        final_test_results.get('test_f1_macro', float('nan'))
                                      if row['model'] == bname else float('nan'),
                    'test_acc':       final_test_results.get('test_accuracy', float('nan'))
                                      if row['model'] == bname else float('nan'),
                })
            pd.DataFrame(compare_rows).to_csv(
                RUNS_ROOT / "_ALL_cv_vs_test_summary.csv", index=False
            )
            print(f"[ok] CV vs Test summary → {RUNS_ROOT / '_ALL_cv_vs_test_summary.csv'}")

    if config['main_controls']['run_knn_eval']:
        run_sklearn_baselines(X_train, X_test, Y_train, Y_test, RUNS_ROOT)

    if config['main_controls']['run_infer_demo']:
        run_infer_demo("best", manifest, X_test, Y_test)  # demo บน test set


if __name__ == "__main__":
    main()