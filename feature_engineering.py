# feature_engineering.py
# -*- coding: utf-8 -*-
#
# Feature Extraction Pipeline สำหรับ NILM
# ──────────────────────────────────────────────────────────────────
# กลุ่ม 1 : V-I Trajectory Features
#            loop_area, asymmetry, peak_ratio, convexity, mean_slope
# กลุ่ม 2 : Temporal Context Features
#            hour_sin/cos, dow_sin/cos, is_night, is_weekend, is_peak
# กลุ่ม 3 : PINN (Physics-Informed) Residuals
#            power_residual  = P - V×I
#            pf_residual     = PF - P/S   (S = V×I apparent power)
#            ohm_residual    = V - I×R_est
#            energy_balance  = cumulative power drift (per device)
#            current_thd_est = proxy THD จาก rolling std/mean ของ current
# ──────────────────────────────────────────────────────────────────
# Input  : wide DataFrame ที่ผ่าน sync pipeline แล้ว
#          คอลัมน์ format: <device>__<measurement>
#          เช่น  cooling_fan1__voltage, cooling_fan1__current, ...
# Output : wide DataFrame + feature columns ใหม่ทั้งหมด
# ──────────────────────────────────────────────────────────────────

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────

# หน้าต่าง rolling สำหรับ V-I trajectory (steps × 10 s)
#   window_vi  : ความกว้าง window ที่ใช้คำนวณ loop features ต่อ 1 จุด
#   stride_vi  : ข้าม stride steps ระหว่าง window (ลด computation)
WINDOW_VI   = 12    # 12 × 10s = 2 นาที
STRIDE_VI   = 1     # คำนวณทุก step (ลดได้ถ้า dataset ใหญ่มาก)

# Rolling window สำหรับ PINN features
WINDOW_PINN = 36    # 36 × 10s = 6 นาที

# ช่วงเวลา (hour, inclusive)
NIGHT_START  = 22
NIGHT_END    =  6   # < 6 = กลางคืน
PEAK_HOURS   = {8, 9, 10, 11, 12, 17, 18, 19, 20}  # ชั่วโมง peak demand

# ชื่อ measurement columns ของแต่ละ device ใน wide format
MEAS_COLS = ["voltage", "current", "power", "frequency", "pf"]

# อุปกรณ์ที่ current = 0 ตลอด → ข้าม V-I trajectory
VI_SKIP_DEVICES = {"led_temp_humid"}

# ──────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────

def _col(device: str, meas: str) -> str:
    return f"{device}__{meas}"


def _get_devices(wide: pd.DataFrame) -> List[str]:
    """ดึงชื่อ device ทั้งหมดจากชื่อคอลัมน์ format <device>__<meas>"""
    devices = set()
    for c in wide.columns:
        parts = c.split("__", 1)
        if len(parts) == 2 and parts[1] in MEAS_COLS:
            devices.add(parts[0])
    return sorted(devices)


# ──────────────────────────────────────────────────────────────────
# กลุ่ม 1 : V-I Trajectory Features
# ──────────────────────────────────────────────────────────────────
# หมายเหตุ: ข้อมูลเดิมเป็น scalar 10s ไม่ใช่ waveform 1-cycle
# ดังนั้น V-I trajectory ที่ได้คือ "proxy trajectory" จาก window ของ
# scalar readings เรียงตามเวลา ไม่ใช่ true Lissajous curve
# แต่ยังสะท้อน dynamic ของ device ได้ดีในระดับ sub-minute

def _vi_loop_area(v: np.ndarray, i: np.ndarray) -> float:
    """
    พื้นที่ภายใน V-I loop (proxy) โดยใช้ Shoelace formula
    = |½ Σ(v_k × i_{k+1} − v_{k+1} × i_k)|
    ค่าสูง → device มี non-linear / inductive load
    ค่าต่ำ → resistive (เส้นตรง)
    """
    n = len(v)
    if n < 3:
        return 0.0
    area = 0.0
    for k in range(n - 1):
        area += v[k] * i[k + 1] - v[k + 1] * i[k]
    return abs(area) * 0.5


def _vi_asymmetry(v: np.ndarray, i: np.ndarray) -> float:
    """
    ความไม่สมมาตรของ trajectory:
    แบ่ง window ครึ่งแรก/ครึ่งหลัง คำนวณ mean |I| แต่ละครึ่ง
    ratio ห่างจาก 1.0 → device มี transient / asymmetric load
    """
    mid = len(i) // 2
    if mid < 1:
        return 0.0
    m1 = float(np.mean(np.abs(i[:mid]))) + 1e-9
    m2 = float(np.mean(np.abs(i[mid:]))) + 1e-9
    return abs(m1 - m2) / max(m1, m2)


def _vi_peak_ratio(v: np.ndarray, i: np.ndarray) -> float:
    """
    Peak ratio = max|I| / (mean|I| + ε)
    สูง → มี current spike (motor start, compressor)
    ≈ 1 → ค่อนข้างคงที่ (resistive heater, LED)
    """
    abs_i = np.abs(i)
    mean_i = float(np.mean(abs_i)) + 1e-9
    peak_i = float(np.max(abs_i))
    return peak_i / mean_i


def _vi_convexity(v: np.ndarray, i: np.ndarray) -> float:
    """
    Convexity proxy: วัดว่า trajectory โค้งมากแค่ไหน
    = std(cross product ของ consecutive tangent vectors) / (mean |I| + ε)
    ค่าสูง → trajectory มีการเปลี่ยนทิศทางมาก (inductive / capacitive)
    """
    if len(v) < 3:
        return 0.0
    dv = np.diff(v.astype(float))
    di = np.diff(i.astype(float))
    cross = dv[:-1] * di[1:] - dv[1:] * di[:-1]
    mean_i = float(np.mean(np.abs(i))) + 1e-9
    return float(np.std(cross)) / mean_i


def _vi_mean_slope(v: np.ndarray, i: np.ndarray) -> float:
    """
    Mean slope ของ I เทียบกับ V ใน window
    ≈ conductance (1/R) เฉลี่ยในช่วงเวลานั้น
    """
    dv = np.diff(v.astype(float))
    di = np.diff(i.astype(float))
    mask = np.abs(dv) > 1e-6
    if not mask.any():
        return 0.0
    return float(np.mean(di[mask] / dv[mask]))


def compute_vi_trajectory_features(
    wide: pd.DataFrame,
    devices: Optional[List[str]] = None,
    window: int = WINDOW_VI,
    stride: int = STRIDE_VI,
) -> pd.DataFrame:
    """
    คำนวณ V-I trajectory features ต่อ device ต่อ timestep
    โดยใช้ rolling window แบบ vectorised (loop เฉพาะ device ไม่ใช่ row)

    Features per device (prefix: <device>__vi_):
      vi_loop_area, vi_asymmetry, vi_peak_ratio, vi_convexity, vi_mean_slope
    """
    out = wide.copy()
    if devices is None:
        devices = _get_devices(wide)

    for device in devices:
        if device in VI_SKIP_DEVICES:
            continue

        vcol = _col(device, "voltage")
        icol = _col(device, "current")

        if vcol not in wide.columns or icol not in wide.columns:
            continue

        v_arr = wide[vcol].fillna(0).to_numpy(dtype=np.float64)
        i_arr = wide[icol].fillna(0).to_numpy(dtype=np.float64)

        # ข้าม device ที่ current เป็น 0 ทั้งหมด
        if np.all(np.abs(i_arr) < 1e-9):
            continue

        N = len(v_arr)
        loop_area  = np.zeros(N, dtype=np.float32)
        asymmetry  = np.zeros(N, dtype=np.float32)
        peak_ratio = np.zeros(N, dtype=np.float32)
        convexity  = np.zeros(N, dtype=np.float32)
        mean_slope = np.zeros(N, dtype=np.float32)

        for t in range(window - 1, N, stride):
            v_win = v_arr[t - window + 1: t + 1]
            i_win = i_arr[t - window + 1: t + 1]

            loop_area[t]  = _vi_loop_area(v_win, i_win)
            asymmetry[t]  = _vi_asymmetry(v_win, i_win)
            peak_ratio[t] = _vi_peak_ratio(v_win, i_win)
            convexity[t]  = _vi_convexity(v_win, i_win)
            mean_slope[t] = _vi_mean_slope(v_win, i_win)

        # Forward-fill สำหรับ step ที่ stride ข้ามไป
        def _ffill_arr(arr: np.ndarray) -> np.ndarray:
            s = pd.Series(arr)
            s[s == 0] = np.nan
            return s.ffill().fillna(0).to_numpy(dtype=np.float32)

        pfx = f"{device}__vi_"
        out[pfx + "loop_area"]  = _ffill_arr(loop_area)
        out[pfx + "asymmetry"]  = _ffill_arr(asymmetry)
        out[pfx + "peak_ratio"] = _ffill_arr(peak_ratio)
        out[pfx + "convexity"]  = _ffill_arr(convexity)
        out[pfx + "mean_slope"] = _ffill_arr(mean_slope)

        print(f"  [vi] {device}: loop_area μ={out[pfx+'loop_area'].mean():.3f}  "
              f"peak_ratio μ={out[pfx+'peak_ratio'].mean():.3f}")

    return out


# ──────────────────────────────────────────────────────────────────
# กลุ่ม 2 : Temporal Context Features
# ──────────────────────────────────────────────────────────────────

def compute_temporal_features(wide: pd.DataFrame) -> pd.DataFrame:
    """
    สร้าง temporal context features จาก timestamp column

    Features (ไม่มี prefix เพราะเป็น global ทุก device):
      hour_sin, hour_cos       : cyclic encoding ชั่วโมง (0-23)
      dow_sin, dow_cos         : cyclic encoding วันในสัปดาห์ (0=Mon)
      month_sin, month_cos     : cyclic encoding เดือน (1-12)
      is_night                 : 1 ถ้า hour < NIGHT_END หรือ >= NIGHT_START
      is_weekend               : 1 ถ้า dayofweek >= 5
      is_peak                  : 1 ถ้า hour ∈ PEAK_HOURS
      hour                     : raw hour (0-23) สำหรับ interpretability
      dayofweek                : raw dow (0-6)
      month                    : raw month (1-12)
    """
    out = wide.copy()

    if "timestamp" not in out.columns:
        raise ValueError("ต้องมีคอลัมน์ 'timestamp' ใน DataFrame")

    ts = pd.to_datetime(out["timestamp"], errors="coerce")

    hour = ts.dt.hour.astype(float)
    dow  = ts.dt.dayofweek.astype(float)   # 0=Mon, 6=Sun
    month = ts.dt.month.astype(float)

    # Cyclic encoding: sin/cos ให้โมเดลเข้าใจ periodicity ได้โดยตรง
    out["hour_sin"]   = np.sin(2 * np.pi * hour  / 24.0).astype(np.float32)
    out["hour_cos"]   = np.cos(2 * np.pi * hour  / 24.0).astype(np.float32)
    out["dow_sin"]    = np.sin(2 * np.pi * dow   /  7.0).astype(np.float32)
    out["dow_cos"]    = np.cos(2 * np.pi * dow   /  7.0).astype(np.float32)
    out["month_sin"]  = np.sin(2 * np.pi * (month - 1) / 12.0).astype(np.float32)
    out["month_cos"]  = np.cos(2 * np.pi * (month - 1) / 12.0).astype(np.float32)

    # Binary flags
    out["is_night"]   = ((hour < NIGHT_END) | (hour >= NIGHT_START)).astype(np.float32)
    out["is_weekend"] = (dow >= 5).astype(np.float32)
    out["is_peak"]    = hour.isin(PEAK_HOURS).astype(np.float32)

    # Raw values (สำหรับ interpretability / rule-based downstream)
    out["hour"]       = hour.astype(np.float32)
    out["dayofweek"]  = dow.astype(np.float32)
    out["month"]      = month.astype(np.float32)

    print(f"  [temporal] added: hour_sin/cos, dow_sin/cos, month_sin/cos, "
          f"is_night, is_weekend, is_peak  |  night_rows={out['is_night'].sum():.0f}")

    return out


# ──────────────────────────────────────────────────────────────────
# กลุ่ม 3 : PINN (Physics-Informed) Residuals
# ──────────────────────────────────────────────────────────────────
# Residuals เหล่านี้ถูกใช้ 2 แบบ:
#   A) เป็น input feature เพิ่มเติม (ส่งให้โมเดลรู้ว่า physics ผิดเท่าไร)
#   B) เป็น physics_residuals dict ส่งคืนให้ training loop นำไป
#      เพิ่มเป็น auxiliary loss (PINN penalty) ได้

def compute_pinn_residuals(
    wide: pd.DataFrame,
    devices: Optional[List[str]] = None,
    window: int = WINDOW_PINN,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    คำนวณ physics residuals ต่อ device:

    1. power_residual  = |P_measured - V×I|
       ควรเป็น 0 สำหรับ ideal sensor → ถ้าสูง = sensor drift / noise
       (led_temp_humid ยกเว้น เพราะ I=0 แต่ P จาก sensor แยก)

    2. apparent_power  = V × |I|   (VA, ไม่มีเครื่องหมาย)
       reactive_est    = sqrt(max(S² - P², 0))   (VAR estimated)

    3. pf_residual     = |PF_measured - P/S|
       ถ้าไม่มี PF column → คำนวณ estimated PF = P/S แทน

    4. ohm_residual    = rolling |V - I × R_est|
       R_est           = rolling median(V/I) ช่วง window

    5. energy_balance  = rolling cumulative sum ของ power (proxy energy)
       บอกว่า device ใช้ไฟสะสมไปเท่าไรใน window นั้น

    6. current_thd_est = rolling std(I) / (|rolling mean(I)| + ε)
       proxy ของ Total Harmonic Distortion จาก scalar readings

    Returns:
        out_df         : wide DataFrame + residual columns
        residuals_dict : { "<device>__<residual>": np.ndarray }
                         ส่งให้ training loop เพื่อใช้เป็น PINN loss weight
    """
    out = wide.copy()
    if devices is None:
        devices = _get_devices(wide)

    residuals_dict: Dict[str, np.ndarray] = {}

    for device in devices:
        vcol  = _col(device, "voltage")
        icol  = _col(device, "current")
        pcol  = _col(device, "power")
        pfcol = _col(device, "pf")

        has_v  = vcol  in wide.columns
        has_i  = icol  in wide.columns
        has_p  = pcol  in wide.columns
        has_pf = pfcol in wide.columns

        if not (has_v and has_i):
            continue

        v = out[vcol].fillna(0).to_numpy(dtype=np.float64)
        i = out[icol].fillna(0).to_numpy(dtype=np.float64)
        p = out[pcol].fillna(0).to_numpy(dtype=np.float64) if has_p else v * i
        pf_meas = out[pfcol].fillna(0).to_numpy(dtype=np.float64) if has_pf else None

        N = len(v)
        pfx = f"{device}__pinn_"

        # ── 1. Power residual ──────────────────────────────────────
        vi_product = v * i
        if device in VI_SKIP_DEVICES:
            # led: I=0 แต่ P มาจาก sensor จริง → residual ไม่มีความหมาย
            power_res = np.zeros(N, dtype=np.float32)
        else:
            power_res = np.abs(p - vi_product).astype(np.float32)
        out[pfx + "power_residual"] = power_res
        residuals_dict[pfx + "power_residual"] = power_res

        # ── 2. Apparent power & estimated reactive ─────────────────
        s = np.abs(v * i)   # apparent power (VA)
        reactive_est = np.sqrt(np.maximum(s**2 - p**2, 0.0)).astype(np.float32)
        out[pfx + "apparent_power"] = s.astype(np.float32)
        out[pfx + "reactive_est"]   = reactive_est

        # ── 3. PF residual ─────────────────────────────────────────
        s_safe = np.where(s > 1e-6, s, np.nan)
        pf_calc = p / s_safe
        pf_calc = np.where(np.isfinite(pf_calc), pf_calc, 0.0)
        if pf_meas is not None:
            pf_res = np.abs(pf_meas - pf_calc).astype(np.float32)
        else:
            # ไม่มี PF column → ใช้ estimated PF เป็น feature แทน residual
            pf_res = np.abs(pf_calc).astype(np.float32)
        out[pfx + "pf_residual"] = pf_res
        residuals_dict[pfx + "pf_residual"] = pf_res

        # ── 4. Ohm residual (rolling R estimate) ───────────────────
        i_safe = pd.Series(i).replace(0, np.nan)
        r_ratio = pd.Series(v) / i_safe       # V/I per step
        r_est   = r_ratio.rolling(window, min_periods=3, center=False).median().ffill().fillna(0).to_numpy()
        ohm_res = np.abs(v - i * r_est).astype(np.float32)
        out[pfx + "ohm_residual"] = ohm_res
        residuals_dict[pfx + "ohm_residual"] = ohm_res

        # ── 5. Energy balance (rolling cumulative power) ───────────
        energy_bal = (
            pd.Series(np.abs(p))
            .rolling(window, min_periods=1, center=False)
            .sum()
            .to_numpy(dtype=np.float32)
            * 10.0          # × 10 วิ → joules
        )
        out[pfx + "energy_balance"] = energy_bal

        # ── 6. Current THD estimate ────────────────────────────────
        roll_std  = pd.Series(i).rolling(window, min_periods=3).std(ddof=0).fillna(0)
        roll_mean = pd.Series(np.abs(i)).rolling(window, min_periods=3).mean().fillna(0)
        thd_est   = (roll_std / (roll_mean + 1e-9)).to_numpy(dtype=np.float32)
        out[pfx + "thd_est"] = thd_est

        print(f"  [pinn] {device}: power_res μ={power_res.mean():.3f}  "
              f"ohm_res μ={ohm_res.mean():.3f}  thd_est μ={thd_est.mean():.3f}")

    return out, residuals_dict


# ──────────────────────────────────────────────────────────────────
# PINN LOSS WEIGHT BUILDER
# ──────────────────────────────────────────────────────────────────

def build_pinn_loss_weights(
    residuals_dict: Dict[str, np.ndarray],
    base_weight: float = 0.1,
    max_weight: float  = 2.0,
) -> Dict[str, float]:
    """
    แปลง residuals_dict → scalar loss weight ต่อ residual term
    Logic: weight = base_weight × (1 + normalised mean residual)
    cap ที่ max_weight เพื่อป้องกัน exploding gradient

    ใช้ใน training loop ได้แบบ:
        pinn_weights = build_pinn_loss_weights(residuals_dict)
        # เพิ่มเข้า loss รวม:
        #   total_loss += Σ pinn_weights[key] × mse(residual_pred, 0)
    """
    weights: Dict[str, float] = {}
    for key, arr in residuals_dict.items():
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            weights[key] = base_weight
            continue
        norm_mean = float(np.mean(np.abs(valid)))
        # normalise ด้วย 99th percentile เพื่อลด outlier
        p99 = float(np.percentile(np.abs(valid), 99)) + 1e-9
        w = base_weight * (1.0 + min(norm_mean / p99, 1.0))
        weights[key] = min(w, max_weight)
    return weights


# ──────────────────────────────────────────────────────────────────
# MAIN PIPELINE FUNCTION
# ──────────────────────────────────────────────────────────────────

TEMPORAL_FEATURE_COLS = [
    "hour_sin", "hour_cos",
    "dow_sin",  "dow_cos",
    "month_sin","month_cos",
    "is_night", "is_weekend", "is_peak",
    "hour", "dayofweek", "month",
]


def run_feature_engineering(
    wide: pd.DataFrame,
    devices: Optional[List[str]] = None,
    enable_vi: bool         = True,
    enable_temporal: bool   = True,
    enable_pinn: bool       = True,
    window_vi: int          = WINDOW_VI,
    window_pinn: int        = WINDOW_PINN,
    stride_vi: int          = STRIDE_VI,
    output_csv: Optional[Path] = None,
    output_meta_json: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, float], List[str]]:
    """
    รัน feature engineering ทั้ง 3 กลุ่มตามลำดับ:
      1. V-I Trajectory  (ต่อ device)
      2. Temporal Context (global)
      3. PINN Residuals   (ต่อ device)

    Parameters
    ----------
    wide             : DataFrame จาก sync pipeline (หลัง pivot long→wide)
    devices          : list of device names (None = auto-detect)
    enable_*         : เปิด/ปิดแต่ละกลุ่ม feature
    window_vi        : rolling window size สำหรับ V-I (steps)
    window_pinn      : rolling window size สำหรับ PINN (steps)
    stride_vi        : stride สำหรับ V-I window
    output_csv       : path สำหรับ export DataFrame ที่มี feature ครบ (optional)
    output_meta_json : path สำหรับ export feature metadata (optional)

    Returns
    -------
    out_df           : DataFrame + feature columns ทั้งหมด
    residuals_dict   : physics residuals arrays (ใช้คำนวณ PINN loss)
    pinn_weights     : scalar loss weights ต่อ residual term
    new_feature_cols : list ของ column ใหม่ที่เพิ่มเข้ามา (ใช้อัปเดต manifest)
    """
    if devices is None:
        devices = _get_devices(wide)

    cols_before = set(wide.columns)
    out_df = wide.copy()
    residuals_dict: Dict[str, np.ndarray] = {}

    # ── กลุ่ม 1: V-I Trajectory ──────────────────────────────────
    if enable_vi:
        print("\n[feat] Computing V-I Trajectory features …")
        out_df = compute_vi_trajectory_features(
            out_df, devices=devices, window=window_vi, stride=stride_vi
        )

    # ── กลุ่ม 2: Temporal Context ─────────────────────────────────
    if enable_temporal:
        print("\n[feat] Computing Temporal Context features …")
        out_df = compute_temporal_features(out_df)

    # ── กลุ่ม 3: PINN Residuals ───────────────────────────────────
    if enable_pinn:
        print("\n[feat] Computing PINN Physics Residuals …")
        out_df, residuals_dict = compute_pinn_residuals(
            out_df, devices=devices, window=window_pinn
        )

    # ── สรุป feature ใหม่ ─────────────────────────────────────────
    cols_after    = set(out_df.columns)
    new_feat_cols = sorted(cols_after - cols_before)

    # แยกตาม group เพื่อ metadata
    vi_cols       = [c for c in new_feat_cols if "__vi_"   in c]
    temporal_cols = [c for c in new_feat_cols if c in TEMPORAL_FEATURE_COLS]
    pinn_cols     = [c for c in new_feat_cols if "__pinn_" in c]

    print(f"\n[feat] ── Feature Summary ──────────────────────────────")
    print(f"        V-I Trajectory : {len(vi_cols):3d} columns")
    print(f"        Temporal       : {len(temporal_cols):3d} columns")
    print(f"        PINN Residuals : {len(pinn_cols):3d} columns")
    print(f"        Total new      : {len(new_feat_cols):3d} columns")
    print(f"        DataFrame size : {out_df.shape}")

    # ── PINN loss weights ─────────────────────────────────────────
    pinn_weights = build_pinn_loss_weights(residuals_dict) if residuals_dict else {}
    if pinn_weights:
        print(f"\n[pinn] Loss weights:")
        for k, w in sorted(pinn_weights.items()):
            print(f"        {k:55s}  w={w:.4f}")

    # ── Export CSV (optional) ─────────────────────────────────────
    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_csv, index=False)
        print(f"\n[feat] Saved enriched CSV → {output_csv}")

    # ── Export metadata JSON (optional) ──────────────────────────
    if output_meta_json is not None:
        output_meta_json = Path(output_meta_json)
        output_meta_json.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "devices":          devices,
            "window_vi_steps":  window_vi,
            "window_vi_sec":    window_vi * 10,
            "window_pinn_steps": window_pinn,
            "window_pinn_sec":  window_pinn * 10,
            "stride_vi":        stride_vi,
            "vi_feature_cols":       vi_cols,
            "temporal_feature_cols": temporal_cols,
            "pinn_feature_cols":     pinn_cols,
            "pinn_loss_weights":     pinn_weights,
            "total_new_features":    len(new_feat_cols),
            "all_new_feature_cols":  new_feat_cols,
        }
        with open(output_meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
        print(f"[feat] Saved feature metadata → {output_meta_json}")

    return out_df, residuals_dict, pinn_weights, new_feat_cols


# ──────────────────────────────────────────────────────────────────
# PINN LOSS LAYER (ใช้ใน Keras training loop)
# ──────────────────────────────────────────────────────────────────

class PhysicsResidualLoss:
    """
    Helper สำหรับเพิ่ม PINN penalty เข้า training loop
    ใช้งาน:
        pinn_loss = PhysicsResidualLoss(pinn_weights, residuals_dict, scalers_Y)
        # ใน custom training step:
        total_loss = task_loss + pinn_loss.compute(y_pred_dict, batch_indices)
    """

    def __init__(
        self,
        pinn_weights: Dict[str, float],
        residuals_dict: Dict[str, np.ndarray],
        scale_factor: float = 1e-3,
    ):
        self.weights   = pinn_weights
        self.residuals = {k: v.astype(np.float32) for k, v in residuals_dict.items()}
        self.scale     = scale_factor   # ลด magnitude เพื่อไม่ dominate task loss

    def get_batch_residuals(
        self,
        indices: np.ndarray,
        device: str,
        residual_type: str = "power_residual",
    ) -> np.ndarray:
        """ดึง residual array สำหรับ batch indices และ device ที่ระบุ"""
        key = f"{device}__pinn_{residual_type}"
        if key not in self.residuals:
            return np.zeros(len(indices), dtype=np.float32)
        return self.residuals[key][indices]

    def total_physics_penalty(self, indices: np.ndarray) -> float:
        """
        คำนวณ PINN penalty รวมสำหรับ batch
        = Σ_k  weight_k × mean(|residual_k[indices]|)
        """
        penalty = 0.0
        for key, arr in self.residuals.items():
            w = self.weights.get(key, 0.1)
            batch_res = arr[indices]
            penalty += w * float(np.mean(np.abs(batch_res)))
        return penalty * self.scale


# ──────────────────────────────────────────────────────────────────
# STANDALONE RUNNER (รันไฟล์นี้โดยตรงเพื่อ test)
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    SYNC_CSV = Path("nilm_sync_outputs/03_combined/all_devices_normalized_10s_long.csv")
    OUT_CSV  = Path("nilm_sync_outputs/05_features/all_devices_features_10s.csv")
    OUT_META = Path("nilm_sync_outputs/05_features/feature_metadata.json")

    if not SYNC_CSV.exists():
        print(f"[error] ไม่พบ sync output: {SYNC_CSV}", file=sys.stderr)
        print("        รัน nilm_sync_pipeline.py ก่อน", file=sys.stderr)
        sys.exit(1)

    print(f"[standalone] Loading {SYNC_CSV} …")
    df_long = pd.read_csv(SYNC_CSV, low_memory=False)
    df_long["timestamp"] = pd.to_datetime(df_long["timestamp"], errors="coerce")

    # pivot long → wide (เหมือน training file)
    devices = sorted(df_long["device"].dropna().unique().tolist())
    MEAS    = ["voltage", "current", "power", "frequency", "pf"]

    frames = []
    for dev, grp in df_long.groupby("device"):
        val_cols = [c for c in grp.columns
                    if c not in {"timestamp", "device"}
                    and not c.endswith(("_z", "_minmax"))]
        sub = grp.set_index("timestamp")[val_cols].copy()
        sub.columns = [f"{dev}__{c}" for c in val_cols]
        frames.append(sub)
    wide_df = pd.concat(frames, axis=1).reset_index()
    wide_df.rename(columns={"index": "timestamp"}, inplace=True)

    # รัน feature engineering
    out_df, residuals, pinn_w, new_cols = run_feature_engineering(
        wide_df,
        devices          = devices,
        enable_vi        = True,
        enable_temporal  = True,
        enable_pinn      = True,
        output_csv       = OUT_CSV,
        output_meta_json = OUT_META,
    )

    print(f"\n[done] Output shape: {out_df.shape}")
    print(f"       New features : {len(new_cols)}")
    print(f"       Saved to     : {OUT_CSV}")
