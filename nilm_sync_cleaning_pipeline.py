from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
INPUT_XLSX     = Path(__file__).parent / "_summary.xlsx"
OUTPUT_DIR     = Path(__file__).parent / "nilm_sync_outputs"
DIR_CLEANED    = OUTPUT_DIR / "01_cleaned"
DIR_NORMALIZED = OUTPUT_DIR / "02_normalized"
DIR_COMBINED   = OUTPUT_DIR / "03_combined"
DIR_PLOTS      = OUTPUT_DIR / "04_proxy_vi_plots"
MASTER_FREQ = "10s"

# Hourly devices: บันทึกทุก 1 ชั่วโมง → ต้องใช้ ffill ไม่ใช่ linear interp.
HOURLY_DEVICES = {"cooling_pump", "fert_pump", "solar"}

# Sub-minute devices: บันทึกถี่ → ใช้ linear interp. ปกติ
SUBMINUTE_DEVICES = {"cooling_fan1", "cooling_fan2", "cooling_fan3", "led_temp_humid"}

# interpolation สำหรับ sub-minute: 6 steps × 10 s = 60 s
INTERP_LIMIT_SUBMINUTE = 6

# ffill limit แยกตาม device (steps × 10 s)
#   solar:        5 นาที  =  30 steps
#   fert_pump:   30 นาที  = 180 steps  (ช่วงกลางระหว่าง 10–30 นาที)
#   cooling_pump: 1 ชั่วโมง = 360 steps (conservative เพราะไม่รู้ลักษณะจริง)
FFILL_LIMIT_PER_DEVICE: Dict[str, int] = {
    "solar":        30,   # 5 นาที
    "fert_pump":   180,   # 30 นาที
    "cooling_pump": 360,  # 1 ชั่วโมง — ปรับได้เมื่อรู้ลักษณะจริงของปั๊ม
}

ZSCORE_THRESHOLD         = 3.0
PLOT_WINDOWS_PER_DEVICE  = 3
TRAJECTORY_WINDOW_POINTS = 12
RANDOM_STATE             = 42
ENABLE_PROXY_VI          = True

# ① long gap: gap เกิน LONG_GAP_STEPS × 10 s = 10 นาที → mark long_gap_flag = True
LONG_GAP_STEPS = 60

# ③ train/test split ratio (ตามเวลา ไม่สุ่ม เพื่อป้องกัน data leakage)
TRAIN_RATIO = 0.8

# device ที่ค่า current สูงผิดปกติแต่เป็นค่าจริง → ข้าม Z-score สำหรับ current และ power
# cooling_pump: current ≈ 1245 A ซึ่งเจ้าของงาน confirm ว่าปกติสำหรับปั๊มนี้
ZSCORE_SKIP_COLS: Dict[str, set] = {
    "cooling_pump": {"current", "power"},
}


# tolerance สำหรับ merge_asof จับคู่ I/V timestamp แยกตาม device
# solar:        5 นาที  — sample ถี่กว่า ควรจับคู่แคบ
# fert_pump:   30 นาที  — sample ปานกลาง
# cooling_pump: 30 นาที — sample ห่าง ยังไม่รู้ลักษณะจริง
MERGE_TOLERANCE_PER_DEVICE: Dict[str, str] = {
    "solar":        "5min",
    "fert_pump":    "30min",
    "cooling_pump": "30min",
}

# ─────────────────────────────────────────
# 1) SHEET PARSERS
# ─────────────────────────────────────────

def _nearest_merge_iv(
    cur: pd.DataFrame,
    vol: pd.DataFrame,
    tolerance: str = "30min",
) -> pd.DataFrame:
    """
    รวม current และ voltage ที่มี timestamp ต่างกัน
    ใช้ merge_asof (nearest) แทน outer merge เพื่อให้ V×I จับคู่ timestamp ใกล้กันที่สุด
    tolerance แยกตาม device ผ่าน MERGE_TOLERANCE_PER_DEVICE
    คู่ที่ห่างเกิน tolerance จะได้ NaN แทนที่จะจับคู่ผิด
    """
    cur = cur.sort_values("timestamp").reset_index(drop=True)
    vol = vol.sort_values("timestamp").reset_index(drop=True)
    merged = pd.merge_asof(
        cur, vol,
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(tolerance),
    )
    return merged


def parse_iso_iv_sheet(file_path: Path, sheet_name: str) -> pd.DataFrame:
    """
    Sheets: cooling_pump, fert_pump, solar
    Format:
      I | last_changed | V | last_changed.1
    FIX: ใช้ nearest merge แทน outer merge เพื่อป้องกัน power = V×I ที่ผิด timestamp
    """
    raw = pd.read_excel(file_path, sheet_name=sheet_name)
    raw = raw.iloc[:, :4].copy()
    raw.columns = ["current", "current_ts", "voltage", "voltage_ts"]

    raw["current"] = pd.to_numeric(raw["current"], errors="coerce")
    raw["voltage"] = pd.to_numeric(raw["voltage"], errors="coerce")
    raw["current_ts"] = (
        pd.to_datetime(raw["current_ts"], errors="coerce", utc=True)
        .dt.tz_convert(None)
    )
    raw["voltage_ts"] = (
        pd.to_datetime(raw["voltage_ts"], errors="coerce", utc=True)
        .dt.tz_convert(None)
    )

    cur = (
        raw[["current_ts", "current"]]
        .dropna(subset=["current_ts"])
        .rename(columns={"current_ts": "timestamp"})
        .sort_values("timestamp")
        .groupby("timestamp", as_index=False)
        .mean(numeric_only=True)
    )

    vol = (
        raw[["voltage_ts", "voltage"]]
        .dropna(subset=["voltage_ts"])
        .rename(columns={"voltage_ts": "timestamp"})
        .sort_values("timestamp")
        .groupby("timestamp", as_index=False)
        .mean(numeric_only=True)
    )

    # nearest merge แยก tolerance ตาม device
    tol = MERGE_TOLERANCE_PER_DEVICE.get(sheet_name, "30min")
    df = _nearest_merge_iv(cur, vol, tolerance=tol)
    df["frequency"] = np.nan
    df["power"]     = df["voltage"] * df["current"]   # ถูกต้องแล้ว เพราะ V,I จับคู่ใกล้กัน
    df["pf"]        = np.nan
    df["device"]    = sheet_name
    return df


def parse_buddhist_datetime(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    d = date_series.astype(str).str.strip()
    t = time_series.astype(str).str.strip()
    parts   = d.str.split("/", expand=True)
    day     = pd.to_numeric(parts[0], errors="coerce")
    month   = pd.to_numeric(parts[1], errors="coerce")
    year_be = pd.to_numeric(parts[2], errors="coerce")
    year_ce = year_be - 543
    ts_str  = (
        year_ce.astype("Int64").astype(str).str.zfill(4) + "-"
        + month.astype("Int64").astype(str).str.zfill(2) + "-"
        + day.astype("Int64").astype(str).str.zfill(2) + " "
        + t
    )
    return pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M:%S", errors="coerce")


def parse_fan_sheet(file_path: Path, sheet_name: str) -> pd.DataFrame:
    """
    Sheets: cooling_fan1 / 2 / 3
    Format starts after 3 header rows:
      Date | Time | Voltage | Current | Frequency
    Date is in Buddhist Era (e.g. 13/2/2569)
    """
    raw = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
    raw = raw.iloc[3:, :5].copy()
    raw.columns = ["date", "time", "voltage", "current", "frequency"]
    raw["timestamp"] = parse_buddhist_datetime(raw["date"], raw["time"])
    for col in ["voltage", "current", "frequency"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    df = raw[["timestamp", "voltage", "current", "frequency"]].dropna(subset=["timestamp"]).copy()
    df["power"]  = df["voltage"] * df["current"]
    df["pf"]     = np.nan
    df["device"] = sheet_name
    return df.sort_values("timestamp")


def parse_led_sheet(file_path: Path, sheet_name: str) -> pd.DataFrame:
    """
    Sheet: led_temp_humid
    NOTE: จากข้อมูลจริง current = 0 ตลอด แต่ power ≈ 1 W
    → power มาจาก sensor แยก ไม่ใช่ V×I
    → เก็บ power ของ sensor ไว้ อย่า overwrite ด้วย V×I
    """
    raw = pd.read_excel(file_path, sheet_name=sheet_name)
    raw = raw.copy()

    if pd.api.types.is_numeric_dtype(raw["timestamp"]):
        raw["timestamp"] = pd.to_datetime(
            raw["timestamp"], unit="D", origin="1899-12-30", errors="coerce"
        )
    else:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")

    numeric_cols = ["voltage", "current", "power", "frequency", "pf", "ppfd", "temp", "humi"]
    for col in numeric_cols:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # FIX: เก็บ power จาก sensor ตรงๆ (ไม่ overwrite ด้วย V×I เพราะ current = 0 จาก sensor)
    keep_cols = ["timestamp", "voltage", "current", "power", "frequency", "pf", "ppfd", "temp", "humi"]
    df = raw[keep_cols].dropna(subset=["timestamp"]).copy()
    df["device"] = sheet_name

    # flag ว่า current = 0 ทั้งหมด → ไม่ใช้ทำ V-I trajectory
    if df["current"].eq(0).all():
        df["vi_trajectory_valid"] = False
    else:
        df["vi_trajectory_valid"] = True

    return df.sort_values("timestamp")


def load_all_sheets(file_path: Path) -> Dict[str, pd.DataFrame]:
    parsed: Dict[str, pd.DataFrame] = {}
    for sheet in ["cooling_pump", "fert_pump", "solar"]:
        parsed[sheet] = parse_iso_iv_sheet(file_path, sheet)
    for sheet in ["cooling_fan1", "cooling_fan2", "cooling_fan3"]:
        parsed[sheet] = parse_fan_sheet(file_path, sheet)
    parsed["led_temp_humid"] = parse_led_sheet(file_path, "led_temp_humid")
    return parsed


# ─────────────────────────────────────────
# 2) TIMESTAMP SYNCHRONIZATION
# ─────────────────────────────────────────

def initial_domain_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    bounds = {
        "voltage":   (0,    1000),
        "current":   (-5000, 5000),
        "frequency": (40,   70),
        "pf":        (-1.2, 1.2),
        "power":     (-5e6, 5e6),
        "ppfd":      (0,    1e6),
        "temp":      (-20,  80),
        "humi":      (0,    100),
    }
    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    return df


def build_master_grid(device_frames: Dict[str, pd.DataFrame], freq: str = MASTER_FREQ) -> pd.DatetimeIndex:
    min_ts = min(df["timestamp"].min() for df in device_frames.values())
    max_ts = max(df["timestamp"].max() for df in device_frames.values())
    return pd.date_range(min_ts.floor(freq), max_ts.ceil(freq), freq=freq)


def sync_to_master_grid(df: pd.DataFrame, master_grid: pd.DatetimeIndex, device_name: str) -> pd.DataFrame:
    """
    Sync device ขึ้น master grid 10 วิ
    - hourly devices   → reindex แล้ว ffill (step/hold)
    - subminute devices → reindex แล้วใช้ linear interp. ในขั้น cleaning
    ① เพิ่ม sync_offset_ms: ระยะห่าง (ms) ระหว่าง raw timestamp กับ grid slot ที่ใกล้ที่สุด
    """
    df = df.copy()
    numeric_cols = [c for c in df.columns if c not in ["timestamp", "device", "vi_trajectory_valid"]]
    agg = {c: "mean" for c in numeric_cols}

    raw_agg = (
        df.groupby("timestamp", as_index=False)
          .agg(agg)
          .sort_values("timestamp")
    )

    # ① คำนวณ sync_offset_ms ก่อน reindex
    #    ใช้ merge_asof จับคู่ raw timestamp กับ grid slot ที่ใกล้ที่สุด
    grid_df = pd.DataFrame({"timestamp": master_grid})
    matched = pd.merge_asof(
        raw_agg[["timestamp"]].copy(),
        grid_df,
        on="timestamp",
        direction="nearest",
        suffixes=("_raw", "_grid"),
    )
    # merge_asof direction='nearest' ใส่ผลใน timestamp_y (grid)
    # แต่เพราะ key เดียวกัน ต้องดึง grid timestamp แยก
    grid_df2 = grid_df.rename(columns={"timestamp": "grid_ts"})
    matched2 = pd.merge_asof(
        raw_agg[["timestamp"]].rename(columns={"timestamp": "raw_ts"}),
        grid_df2,
        left_on="raw_ts", right_on="grid_ts",
        direction="nearest",
    )
    matched2["sync_offset_ms"] = (
        (matched2["raw_ts"] - matched2["grid_ts"])
        .dt.total_seconds() * 1000
    ).round(1)
    offset_map = dict(zip(matched2["raw_ts"], matched2["sync_offset_ms"]))
    raw_agg["sync_offset_ms"] = raw_agg["timestamp"].map(offset_map)

    synced = raw_agg.set_index("timestamp").reindex(master_grid)
    synced.index.name = "timestamp"

    if device_name in HOURLY_DEVICES:
        # ffill hold state แยก limit ตาม device
        limit = FFILL_LIMIT_PER_DEVICE.get(device_name, 360)
        cols_to_ffill = [c for c in synced.columns if c != "sync_offset_ms"]
        synced[cols_to_ffill] = synced[cols_to_ffill].ffill(limit=limit)
        # sync_offset_ms เติมเฉพาะ slot ที่มีข้อมูล ที่เหลือ NaN (ถูกต้อง)

    return synced.reset_index()


# ─────────────────────────────────────────
# 3) DATA CLEANING
# ─────────────────────────────────────────

def interpolate_short_gaps(df: pd.DataFrame, device_name: str) -> pd.DataFrame:
    """
    hourly devices: ffill ทำไปแล้วใน sync → ไม่ต้อง interp. ซ้ำ
    subminute: linear interp. forward-only, limit 60 วิ
    """
    if device_name in HOURLY_DEVICES:
        return df

    df = df.copy().set_index("timestamp")
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != "sync_offset_ms"   # ไม่ interp. offset
    ]
    for col in numeric_cols:
        df[col] = df[col].interpolate(
            method="time",
            limit=INTERP_LIMIT_SUBMINUTE,
            limit_direction="forward",
        )
    return df.reset_index()


def mark_long_gaps(df: pd.DataFrame, device_name: str,
                   long_gap_steps: int = LONG_GAP_STEPS) -> pd.DataFrame:
    """
    ② เพิ่ม long_gap_flag = True สำหรับแถวที่อยู่ใน gap ยาวเกิน long_gap_steps × 10 s
    ทำหลัง interpolation เพื่อ flag เฉพาะ NaN ที่เหลืออยู่ (gap ยาวที่ interp. ไม่ถึง)
    Logic:
      - หา column หลักของแต่ละ device (voltage หรือ current)
      - นับ NaN ต่อเนื่อง (consecutive NaN run)
      - ถ้า run ≥ long_gap_steps → ทุกแถวใน run นั้น = long_gap_flag True
    """
    df = df.copy()

    # เลือก reference column: ใช้ voltage เป็นหลัก (มีทุก device)
    ref_col = "voltage" if "voltage" in df.columns else df.select_dtypes(include=[np.number]).columns[0]

    is_nan   = df[ref_col].isna()
    # label แต่ละ consecutive run ด้วย cumsum trick
    run_id   = (~is_nan).cumsum()
    run_id[~is_nan] = np.nan          # เก็บเฉพาะ NaN rows

    # นับความยาวแต่ละ run
    run_lengths = is_nan.groupby(run_id).transform("sum")
    run_lengths = run_lengths.where(is_nan, 0)

    df["long_gap_flag"] = (run_lengths >= long_gap_steps).astype(int)
    return df


def zscore_outlier_clean(
    df: pd.DataFrame,
    device_name: str,
    threshold: float = ZSCORE_THRESHOLD,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    rolling Z-score (window=1h) สำหรับ subminute devices
    global Z-score สำหรับ hourly devices
    ข้าม column ที่อยู่ใน ZSCORE_SKIP_COLS[device_name]
    เพื่อป้องกันค่าที่สูงแต่ถูกต้องตามจริงถูกลบเป็น outlier
    เช่น cooling_pump current ≈ 1245 A ที่ confirm แล้วว่าปกติ
    """
    df    = df.copy()
    skip_cols_for_device = ZSCORE_SKIP_COLS.get(device_name, set())
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in {"is_interpolated", "vi_trajectory_valid",
                     "long_gap_flag", "sync_offset_ms", "train_set"}
        and c not in skip_cols_for_device
    ]
    counts: Dict[str, int] = {}

    # columns ที่ข้ามให้ใส่ count = 0 ไว้ก็พอ
    for sc in skip_cols_for_device:
        counts[sc] = 0

    # window size: 1 ชั่วโมง = 360 steps (10 วิ × 360)
    roll_window = 360 if device_name in SUBMINUTE_DEVICES else None

    for col in numeric_cols:
        series = df[col]
        valid  = series.dropna()
        if len(valid) < 3:
            counts[col] = 0
            continue

        if roll_window and len(valid) > roll_window:
            roll_mean = series.rolling(window=roll_window, center=True, min_periods=10).mean()
            roll_std  = series.rolling(window=roll_window, center=True, min_periods=10).std(ddof=0)
            roll_std  = roll_std.replace(0, np.nan)
            z         = (series - roll_mean) / roll_std
        else:
            mu    = valid.mean()
            sigma = valid.std(ddof=0)
            if sigma == 0 or np.isnan(sigma):
                counts[col] = 0
                continue
            z = (series - mu) / sigma

        mask        = z.abs() > threshold
        counts[col] = int(mask.sum())
        df.loc[mask, col] = np.nan

    return df, counts


def add_interpolation_flags(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    out  = after.copy()
    numeric_cols = [c for c in after.select_dtypes(include=[np.number]).columns]
    flags = pd.Series(False, index=out.index)
    for col in numeric_cols:
        if col in before.columns:
            became_filled = before[col].isna() & after[col].notna()
            flags = flags | became_filled
    out["is_interpolated"] = flags.astype(int)
    return out


# ─────────────────────────────────────────
# 4) NORMALIZATION
# ─────────────────────────────────────────

def add_normalized_columns(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
) -> pd.DataFrame:
    """
    ③ fit scaler บน train set เท่านั้น แล้ว apply ทั้ง dataset
    split ตามเวลา (chronological) ไม่สุ่ม เพื่อป้องกัน data leakage
    สร้าง _z (Z-score) และ _minmax (Min-Max) สำหรับทุก numeric column
    เก็บ magnitude columns ไว้ด้วย ไม่ overwrite ด้วย normalized version
    """
    df = df.copy().sort_values("timestamp").reset_index(drop=True)

    skip_cols = {"is_interpolated", "vi_trajectory_valid", "long_gap_flag", "sync_offset_ms"}
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in skip_cols and not c.endswith(("_z", "_minmax"))
    ]

    # ③ chronological split — ใช้แค่ train portion สำหรับ fit
    n_train = max(2, int(len(df) * train_ratio))
    train_df = df.iloc[:n_train]

    for col in numeric_cols:
        train_valid = train_df[col].dropna()
        if len(train_valid) < 2:
            continue

        # fit บน train เท่านั้น
        mu   = train_valid.mean()
        sigma = train_valid.std(ddof=0)
        cmin = train_valid.min()
        cmax = train_valid.max()

        # apply ทั้ง dataset (train + test)
        s = df[col]
        df[f"{col}_z"] = (s - mu) / sigma if (sigma and not np.isnan(sigma)) else np.nan
        df[f"{col}_minmax"] = (s - cmin) / (cmax - cmin) if cmax > cmin else np.nan

    # เพิ่ม column บอก boundary
    df["train_set"] = (df.index < n_train).astype(int)
    return df


# ─────────────────────────────────────────
# 5) PROXY V-I TRAJECTORY
# ─────────────────────────────────────────

def save_proxy_vi_trajectories(df: pd.DataFrame, device: str, output_dir: Path) -> List[str]:
    """
    FIX: ข้ามการสร้าง plot ถ้า current = 0 ทั้งหมด (เช่น led_temp_humid)
    cooling_fan ดีที่สุดสำหรับ proxy เพราะมี V, I, และ frequency
    """
    saved_files: List[str] = []
    if not ENABLE_PROXY_VI:
        return saved_files
    if "voltage" not in df.columns or "current" not in df.columns:
        return saved_files
    output_dir = DIR_PLOTS
    output_dir.mkdir(parents=True, exist_ok=True)

    # FIX: ตรวจสอบว่า current มีค่าจริง ไม่ใช่ 0 ทั้งหมด
    current_valid = df["current"].dropna()
    if len(current_valid) == 0 or current_valid.eq(0).all():
        print(f"  [skip proxy V-I] {device}: current = 0 ทั้งหมด → ไม่สามารถสร้าง V-I trajectory")
        return saved_files

    work = df[["timestamp", "voltage", "current"]].dropna().copy()
    if len(work) < TRAJECTORY_WINDOW_POINTS:
        return saved_files

    # เพิ่ม frequency ใน plot title ถ้ามี (เฉพาะ fan)
    has_freq = "frequency" in df.columns and df["frequency"].notna().any()

    for k in range(PLOT_WINDOWS_PER_DEVICE):
        start = k * TRAJECTORY_WINDOW_POINTS
        end   = start + TRAJECTORY_WINDOW_POINTS
        if end > len(work):
            break

        window = work.iloc[start:end].copy()
        v = window["voltage"].to_numpy(dtype=float)
        i = window["current"].to_numpy(dtype=float)

        if np.nanmax(np.abs(v)) == 0 or np.nanmax(np.abs(i)) == 0:
            continue

        v_norm = v / np.nanmax(np.abs(v))
        i_norm = i / np.nanmax(np.abs(i))

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(v_norm, i_norm, marker="o", linewidth=1.5)
        ts_start = window["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M")
        freq_info = ""
        if has_freq:
            freq_slice = df.loc[window.index, "frequency"].dropna()
            if len(freq_slice):
                freq_info = f"  |  freq={freq_slice.mean():.1f} Hz"
        ax.set_title(
            f"Proxy V-I — {device} — window {k+1}\n{ts_start}{freq_info}",
            fontsize=11,
        )
        ax.set_xlabel("V normalized")
        ax.set_ylabel("I normalized")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)

        out_path = output_dir / f"{device}_proxy_vi_window_{k+1}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_files.append(str(out_path))

    return saved_files


# ─────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────

def run_pipeline(file_path: Path = INPUT_XLSX, output_dir: Path = OUTPUT_DIR) -> None:
    for d in [OUTPUT_DIR, DIR_CLEANED, DIR_NORMALIZED, DIR_COMBINED, DIR_PLOTS]:
        d.mkdir(parents=True, exist_ok=True)

    print("Loading sheets …")
    device_frames = load_all_sheets(file_path)
    master_grid   = build_master_grid(device_frames, freq=MASTER_FREQ)
    print(f"Master grid: {master_grid[0]}  →  {master_grid[-1]}  ({len(master_grid):,} steps @ 10 s)")

    synced_cleaned  = []
    summary_rows    = []
    trajectory_paths = []

    for device, raw_df in device_frames.items():
        print(f"\nProcessing: {device}  (raw rows: {len(raw_df):,})")

        # 1. domain clean (ขอบเขตฟิสิกส์)
        step1 = initial_domain_clean(raw_df)

        # 2. sync ขึ้น master grid 10 วิ
        #    hourly devices → ffill, subminute → reindex เปล่า (interp ทีหลัง)
        step2 = sync_to_master_grid(step1, master_grid, device)
        step2["device"] = device

        # 3a. interpolate short gaps (subminute เท่านั้น)
        step3a = interpolate_short_gaps(step2, device)

        # 3b. ② mark long gaps ก่อน outlier removal (NaN ที่เหลือคือ long gap จริง)
        step3a = mark_long_gaps(step3a, device, long_gap_steps=LONG_GAP_STEPS)

        # 3c. rolling Z-score outlier removal
        step3b, outlier_counts = zscore_outlier_clean(step3a, device, threshold=ZSCORE_THRESHOLD)

        # 3d. second interp pass หลัง outlier removal (subminute เท่านั้น)
        step3c = interpolate_short_gaps(step3b, device)

        # 3e. flag แถวที่ถูก interpolate
        step3d = add_interpolation_flags(step2, step3c)
        step3d["device"] = device
        # copy long_gap_flag จาก step3a (ก่อน outlier removal เพื่อให้ flag ถูกต้อง)
        if "long_gap_flag" in step3a.columns:
            step3d["long_gap_flag"] = step3a["long_gap_flag"].values

        # บันทึก 01_cleaned — sync + clean เท่านั้น ยังไม่ normalize
        cleaned_csv = DIR_CLEANED / f"{device}_cleaned_10s.csv"
        step3d.to_csv(cleaned_csv, index=False)
        print(f"  [cleaned]    {cleaned_csv.name}  ({len(step3d):,} rows)")

        # 4. normalization
        step4 = add_normalized_columns(step3d)
        step4["device"] = device

        # บันทึก 02_normalized — sync + clean + normalize ครบ
        norm_csv = DIR_NORMALIZED / f"{device}_normalized_10s.csv"
        step4.to_csv(norm_csv, index=False)
        print(f"  [normalized] {norm_csv.name}  ({len(step4):,} rows)")

        synced_cleaned.append(step4)

        # proxy V-I trajectory
        trajectory_paths.extend(save_proxy_vi_trajectories(step4, device, output_dir))

        # summary stats
        native_diffs      = raw_df["timestamp"].sort_values().drop_duplicates().diff().dt.total_seconds().dropna()
        median_native_dt  = float(native_diffs.median()) if len(native_diffs) else np.nan
        interp_type       = "ffill (step hold)" if device in HOURLY_DEVICES else "linear interp."

        summary_rows.append({
            "device":               device,
            "device_type":          "hourly" if device in HOURLY_DEVICES else "subminute",
            "sync_method":          interp_type,
            "raw_rows":             int(len(raw_df)),
            "synced_rows":          int(len(step4)),
            "start_time":           raw_df["timestamp"].min(),
            "end_time":             raw_df["timestamp"].max(),
            "median_native_dt_sec": median_native_dt,
            "interpolated_rows":    int(step4["is_interpolated"].sum()) if "is_interpolated" in step4.columns else 0,
            "long_gap_rows":        int(step4["long_gap_flag"].sum()) if "long_gap_flag" in step4.columns else 0,
            "train_rows":           int(step4["train_set"].sum()) if "train_set" in step4.columns else 0,
            "test_rows":            int((step4["train_set"] == 0).sum()) if "train_set" in step4.columns else 0,
            "outliers_voltage":     outlier_counts.get("voltage", 0),
            "outliers_current":     outlier_counts.get("current", 0),
            "outliers_frequency":   outlier_counts.get("frequency", 0),
            "outliers_power":       outlier_counts.get("power", 0),
        })

    # รวมทุก device
    all_data = pd.concat(synced_cleaned, ignore_index=True)
    all_data.to_csv(DIR_COMBINED / "all_devices_normalized_10s_long.csv", index=False)
    print(f"\n  [combined]   all_devices_normalized_10s_long.csv  ({len(all_data):,} rows)")

    # summary table
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "pipeline_summary.csv", index=False)
    print("\n── Pipeline summary ──")
    print(summary_df[["device", "device_type", "sync_method",
                       "raw_rows", "synced_rows", "median_native_dt_sec",
                       "interpolated_rows"]].to_string(index=False))

    # metadata
    metadata = {
        "input_file":              str(file_path),
        "output_dir":              str(output_dir),
        "master_frequency":        MASTER_FREQ,
        "hourly_devices":          list(HOURLY_DEVICES),
        "subminute_devices":       list(SUBMINUTE_DEVICES),
        "sync_strategy": {
            "hourly_per_device": {
                k: f"ffill {v} steps = {v*10//60} min"
                for k, v in FFILL_LIMIT_PER_DEVICE.items()
            },
            "subminute": f"linear interp. forward-only, limit {INTERP_LIMIT_SUBMINUTE} steps ({INTERP_LIMIT_SUBMINUTE*10} s)",
        },
        "added_columns": {
            "sync_offset_ms":  "① offset (ms) ระหว่าง raw timestamp กับ grid slot ที่ใกล้ที่สุด",
            "long_gap_flag":   f"② 1 = แถวอยู่ใน gap ยาว ≥ {LONG_GAP_STEPS} steps ({LONG_GAP_STEPS*10} s)",
            "is_interpolated": "1 = ค่าถูกเติมด้วย interpolation",
            "train_set":       f"③ 1 = train ({int(TRAIN_RATIO*100)}%), 0 = test ({int((1-TRAIN_RATIO)*100)}%) — chronological split",
        },
        "outlier_strategy":       "rolling Z-score (window=1h) for subminute; global Z-score for hourly",
        "zscore_threshold":       ZSCORE_THRESHOLD,
        "normalization_note":     f"③ scaler fit บน train {int(TRAIN_RATIO*100)}% เท่านั้น — apply ทั้ง dataset",
        "power_calculation_fix":  "nearest merge_asof (tolerance 30 min) for hourly iso-IV sheets",
        "led_current_note":       "current=0 in led_temp_humid — power kept from sensor column, V-I trajectory skipped",
        "devices":                list(device_frames.keys()),
        "trajectory_note":        "Proxy V-I from scalar V/I points. True V-I loop requires ≥1 kHz waveform data.",
        "trajectory_files":       trajectory_paths,
    }
    with open(OUTPUT_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)

    print(f"""
Done. Output folders:
  01_cleaned    → {DIR_CLEANED}
  02_normalized → {DIR_NORMALIZED}
  03_combined   → {DIR_COMBINED}
  04_plots      → {DIR_PLOTS}
  summary       → {OUTPUT_DIR / "pipeline_summary.csv"}
""")


if __name__ == "__main__":
    run_pipeline() 