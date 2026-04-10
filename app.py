from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Unified Hardware Predictive Failure Analysis", page_icon="🛠️", layout="wide")

MAX_ROWS = 100000
MODEL_OUTPUT_DIR = Path("artifacts") / "saved_models"
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FAILURE_MODE_MAP = {
    0: "Healthy",
    1: "Wear-Out Failure",
    2: "Thermal Failure",
    3: "Power-Related Failure",
    4: "Controller / Firmware Failure",
    5: "Rapid Error Accumulation",
}


def derive_status_and_risk(pred_class: int, prob: float) -> tuple[str, str]:
    status = FAILURE_MODE_MAP.get(pred_class, "Healthy" if pred_class == 0 else "Unknown Failure")
    if pred_class == 0:
        risk = "Healthy"
    else:
        risk = "Warning" if prob < 0.3 else "Critical"
    # Safety check to prevent contradictory outputs.
    if status == "Healthy":
        risk = "Healthy"
    return status, risk

KEYWORDS = ["error", "fail", "temperature", "voltage", "memory", "disk", "network"]

ALIASES = {
    "temperature_c": [r"temp", r"temperature", r"thermal", r"heat"],
    "voltage": [r"voltage", r"battery"],
    "rtc_drift_seconds": [r"rtc.*drift", r"clock.*drift", r"drift"],
    "boot_error_count": [r"boot.*error", r"boot.*fail", r"boot_errors"],
    "cmos_warning_flag": [r"cmos.*warning", r"warning.*flag"],
    "bios_reset_count": [r"bios.*reset", r"reset.*bios"],
    "power_cycles": [r"power.*cycles", r"cycles"],
    "system_age_years": [r"system.*age", r"age.*years"],
    "power_on_hours": [r"power.*on.*hours", r"poweronhours", r"uptime"],
    "total_bytes_written": [r"tbw", r"bytes.*written", r"write.*bytes"],
    "total_bytes_read": [r"bytes.*read", r"read.*bytes"],
    "percent_life_used": [r"percent.*life", r"percentage.*used", r"life.*used", r"wear"],
    "media_errors": [r"media.*error", r"disk.*error", r"io.*error"],
    "crc_errors": [r"crc.*error", r"corrupt", r"checksum"],
    "unsafe_shutdowns": [r"unsafe.*shutdown", r"abrupt.*shutdown", r"power.*loss"],
    "firmware_version": [r"firmware", r"fw.*version"],
    "controller": [r"controller"],
    "log_message": [r"log", r"message", r"event", r"description", r"error_message"],
    "level": [r"level", r"severity"],
    "timestamp": [r"timestamp", r"time", r"datetime"],
    "source": [r"source", r"service", r"module", r"component"],
    "failure_class": [r"failure.*class", r"class", r"failure_mode", r"label_multi"],
    "failure_flag": [r"failure_flag", r"target", r"label", r"binary"],
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg:#0E1117;
                --card:rgba(28,31,38,0.62);
                --text:#FFFFFF;
                --accent:#4A90E2;
                --ok:#2ECC71;
                --warn:#F39C12;
                --bad:#E74C3C;
            }
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
                background: radial-gradient(circle at 20% 15%, #132033 0%, #0E1117 48%, #0A0D13 100%) !important;
                color: var(--text) !important;
            }
            .hero {
                border-radius: 18px;
                padding: 22px 24px;
                margin-bottom: 14px;
                background: linear-gradient(135deg, rgba(74,144,226,0.20), rgba(74,144,226,0.06));
                border: 1px solid rgba(255,255,255,0.14);
                box-shadow: 0 10px 30px rgba(0,0,0,0.28);
                backdrop-filter: blur(8px);
            }
            .hero h1 { margin:0; font-size: 31px; font-weight: 780; color:#FFFFFF; }
            .hero p { margin:8px 0 0; color:rgba(255,255,255,0.86); font-size: 14px; }
            .glass {
                border-radius: 14px;
                background: var(--card);
                border: 1px solid rgba(255,255,255,0.10);
                box-shadow: 0 8px 22px rgba(0,0,0,0.22);
                backdrop-filter: blur(7px);
                padding: 12px;
            }
            [data-testid="stFileUploader"] {
                background: rgba(28,31,38,0.62) !important;
                border: 1px dashed rgba(74,144,226,0.65) !important;
                border-radius: 12px !important;
            }
            [data-testid="stMetric"] {
                background: rgba(28,31,38,0.62);
                border: 1px solid rgba(255,255,255,0.10);
                border-radius: 14px;
                box-shadow: 0 8px 22px rgba(0,0,0,0.20);
            }
            [data-testid="stMetricLabel"] p { color:#C5DCF8 !important; font-weight:650; }
            [data-testid="stMetricValue"] { color:#FFFFFF !important; font-weight:760; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _clean_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _canonical_name(name: str) -> str:
    cleaned = _clean_col(name)
    for target, patterns in ALIASES.items():
        if any(re.search(pat, cleaned) for pat in patterns):
            return target
    return cleaned


def _ensure_unique(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for c in cols:
        if c not in seen:
            seen[c] = 0
            out.append(c)
        else:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
    return out


def _make_unique_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = _ensure_unique([str(c) for c in out.columns])
    return out


@st.cache_data(show_spinner=False)
def read_csv(uploaded: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(uploaded), low_memory=False)


@st.cache_data(show_spinner=False)
def normalize_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    original_cols = df.columns.tolist()
    mapped = [_canonical_name(c) for c in original_cols]
    mapped = _ensure_unique(mapped)
    norm_df = df.copy()
    norm_df.columns = mapped
    mapping_df = pd.DataFrame({"original": original_cols, "normalized": mapped})
    return norm_df, mapping_df


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric = [c for c in df.columns if c not in numeric_cols]
    text_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in non_numeric:
        s = df[col].astype(str)
        avg_len = s.str.len().mean()
        unique_ratio = s.nunique(dropna=True) / max(len(s), 1)
        keyword_ratio = s.str.contains(r"error|fail|warn|timeout|critical|overheat|memory|disk|network", case=False, regex=True).mean()
        if avg_len > 24 or keyword_ratio > 0.03:
            text_cols.append(col)
        elif unique_ratio <= 0.25:
            categorical_cols.append(col)
        else:
            text_cols.append(col)

    return {"numeric": numeric_cols, "categorical": categorical_cols, "text": text_cols}


def detect_dataset_family(df: pd.DataFrame, types: dict[str, list[str]]) -> str:
    cols = set(df.columns)
    nvme_hits = len(cols.intersection({"power_on_hours", "percent_life_used", "media_errors", "crc_errors", "temperature_c"}))
    cmos_hits = len(cols.intersection({"voltage", "rtc_drift_seconds", "boot_error_count", "cmos_warning_flag"}))
    log_hits = len(cols.intersection({"log_message", "level", "timestamp", "source"}))

    text_blob = combine_text(df, types["text"]) if types["text"] else pd.Series(["" for _ in range(len(df))])
    log_signal = text_blob.str.contains(r"error|failure|critical|warn|timeout|exception|overheat|disk|network", case=False, regex=True).mean()

    if nvme_hits >= 3 and nvme_hits >= cmos_hits:
        return "NVMe"
    if cmos_hits >= 3 and cmos_hits > nvme_hits:
        return "CMOS"
    if log_hits >= 2 or log_signal > 0.03:
        return "Logs"
    return "Generic"


def combine_text(df: pd.DataFrame, text_cols: list[str]) -> pd.Series:
    if not text_cols:
        return pd.Series([""] * len(df), index=df.index)
    text_df = df[text_cols].fillna("").astype(str)
    combined = text_df[text_cols[0]]
    for col in text_cols[1:]:
        combined = combined.str.cat(text_df[col], sep=" ")
    return combined.str.lower()


def normalize_series(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0.0)
    mn = float(x.min())
    mx = float(x.max())
    if mx == mn:
        return pd.Series(np.full(len(x), 0.0), index=x.index)
    return (x - mn) / (mx - mn)


def first_existing(df: pd.DataFrame, names: list[str]) -> pd.Series:
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce")
    return pd.Series(np.nan, index=df.index)


@st.cache_data(show_spinner=False)
def preprocess_and_engineer(df: pd.DataFrame, types: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    out = df.copy()
    num_cols = types["numeric"]
    cat_cols = types["categorical"]

    if num_cols:
        out[num_cols] = out[num_cols].apply(pd.to_numeric, errors="coerce")
        out[num_cols] = out[num_cols].fillna(out[num_cols].mean(numeric_only=True))

    if cat_cols:
        out[cat_cols] = out[cat_cols].fillna("Unknown")

    text_blob = combine_text(out, types["text"]) if types["text"] else pd.Series([""] * len(out), index=out.index)
    keyword_counts = pd.DataFrame(index=out.index)
    for kw in KEYWORDS:
        keyword_counts[kw] = text_blob.str.count(rf"\b{kw}\b", flags=re.IGNORECASE)

    temperature = first_existing(out, ["temperature_c", "temp", "temperature"])
    voltage = first_existing(out, ["voltage", "battery_voltage"])
    power_on_hours = first_existing(out, ["power_on_hours", "poweronhours", "uptime_hours"])
    total_written = first_existing(out, ["total_bytes_written", "tbw", "bytes_written"])
    percent_used = first_existing(out, ["percent_life_used", "percentage_used", "wear_level"])
    unsafe_shutdowns = first_existing(out, ["unsafe_shutdowns", "unsafe_shutdown_count"])
    media_errors = first_existing(out, ["media_errors", "disk_errors", "io_errors"])
    crc_errors = first_existing(out, ["crc_errors", "corruption_errors"])
    boot_errors = first_existing(out, ["boot_error_count", "boot_errors"])
    rtc_drift = first_existing(out, ["rtc_drift_seconds", "rtc_drift"])
    power_cycles = first_existing(out, ["power_cycles", "cycles"])

    wear_from_percent = normalize_series(percent_used.fillna(0))
    wear_from_tbw = normalize_series(total_written.fillna(0))
    wear_level = np.where(percent_used.notna().values, wear_from_percent.values, wear_from_tbw.values)
    wear_level = pd.Series(wear_level, index=out.index)

    thermal_risk = (temperature.fillna(0) > 70).astype(float)
    power_risk = normalize_series(unsafe_shutdowns.fillna(0))
    raw_error = media_errors.fillna(0) + crc_errors.fillna(0) + boot_errors.fillna(0) + keyword_counts["error"].fillna(0)
    error_rate = raw_error / (power_on_hours.fillna(power_on_hours.mean() if power_on_hours.notna().any() else 1) + 1)
    early_failure = ((error_rate > error_rate.quantile(0.75)) & (power_on_hours.fillna(999999) < 3000)).astype(float)

    thermal_spike_with_errors = ((temperature.fillna(0) > 70) & (raw_error > raw_error.quantile(0.7))).astype(float)
    firmware_version = out["firmware_version"].astype(str).str.lower() if "firmware_version" in out.columns else pd.Series(["unknown"] * len(out), index=out.index)
    unstable_fw = firmware_version.str.contains(r"beta|rc|old|unstable|0\.|1\.0", regex=True, case=False).astype(float)
    controller_anomaly = text_blob.str.contains(r"controller|firmware|microcode", regex=True, case=False).astype(float)

    features = pd.DataFrame(
        {
            "wear_level": wear_level,
            "thermal_risk": thermal_risk,
            "power_risk": power_risk,
            "error_rate": normalize_series(error_rate.fillna(0)),
            "early_failure": early_failure,
            "thermal_spike_with_errors": thermal_spike_with_errors,
            "unstable_firmware": unstable_fw,
            "controller_anomaly": controller_anomaly,
            "voltage_risk": normalize_series((3.2 - voltage.fillna(3.2)).clip(lower=0)),
            "rtc_drift_risk": normalize_series(rtc_drift.fillna(0)),
            "boot_error_risk": normalize_series(boot_errors.fillna(0)),
            "power_cycle_risk": normalize_series(power_cycles.fillna(0)),
            "keyword_error": normalize_series(keyword_counts["error"]),
            "keyword_fail": normalize_series(keyword_counts["fail"]),
            "keyword_temp": normalize_series(keyword_counts["temperature"]),
            "keyword_voltage": normalize_series(keyword_counts["voltage"]),
            "keyword_memory": normalize_series(keyword_counts["memory"]),
            "keyword_disk": normalize_series(keyword_counts["disk"]),
            "keyword_network": normalize_series(keyword_counts["network"]),
        },
        index=out.index,
    )

    return out, features, text_blob, keyword_counts


def derive_failure_class(df: pd.DataFrame, features: pd.DataFrame) -> pd.Series:
    high_tbw = first_existing(df, ["total_bytes_written", "tbw", "bytes_written"]) > first_existing(df, ["total_bytes_written", "tbw", "bytes_written"]).quantile(0.75)
    high_used = first_existing(df, ["percent_life_used", "percentage_used", "wear_level"]).fillna(0) > 75
    wear_out = high_tbw | high_used | (features["wear_level"] > 0.75)

    thermal_failure = (first_existing(df, ["temperature_c", "temp", "temperature"]).fillna(0) > 70) & (features["thermal_spike_with_errors"] > 0)
    power_related = (first_existing(df, ["unsafe_shutdowns", "unsafe_shutdown_count"]).fillna(0) > 3) | (
        first_existing(df, ["crc_errors", "corruption_errors"]).fillna(0) > first_existing(df, ["crc_errors", "corruption_errors"]).fillna(0).quantile(0.75)
    )
    controller_fw = (features["unstable_firmware"] > 0) | (features["controller_anomaly"] > 0)
    rapid_error = (features["error_rate"] > 0.7) & (first_existing(df, ["power_on_hours", "poweronhours", "uptime_hours"]).fillna(999999) < 3000)

    failure_class = np.select(
        condlist=[rapid_error, thermal_failure, power_related, controller_fw, wear_out],
        choicelist=[5, 2, 3, 4, 1],
        default=0,
    )
    return pd.Series(failure_class, index=df.index, dtype="int64")


def derive_binary_flag(failure_class: pd.Series) -> pd.Series:
    return (failure_class > 0).astype(int)


def prepare_targets(df: pd.DataFrame, features: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    rule_multi = derive_failure_class(df, features)
    rule_binary = derive_binary_flag(rule_multi)

    multi = rule_multi.copy()
    if "failure_class" in df.columns:
        raw = pd.to_numeric(df["failure_class"], errors="coerce")
        if raw.notna().mean() > 0.7:
            cleaned = raw.fillna(rule_multi).clip(0, 5).round().astype(int)
            multi = cleaned

    binary = rule_binary.copy()
    if "failure_flag" in df.columns:
        raw_b = pd.to_numeric(df["failure_flag"], errors="coerce")
        if raw_b.notna().mean() > 0.7:
            binary = (raw_b.fillna(rule_binary) > 0).astype(int)

    # If multiclass labels are unavailable/degenerate but binary labels contain failures,
    # assign a non-healthy fallback class for those positive rows.
    if (multi.nunique(dropna=True) <= 1) and int(multi.mode().iloc[0]) == 0 and int(binary.sum()) > 0:
        fallback_multi = rule_multi.copy()
        fallback_multi = fallback_multi.where((binary == 0) | (fallback_multi > 0), 1)
        multi = fallback_multi.astype(int)

    # Keep targets internally consistent: binary must reflect multiclass outcome.
    binary = derive_binary_flag(multi)

    return multi, binary


def build_preprocessor(raw_df: pd.DataFrame, types: dict[str, list[str]]) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = [c for c in types["numeric"] if c in raw_df.columns]
    categorical_cols = [c for c in types["categorical"] if c in raw_df.columns]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
                categorical_cols,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return pre, numeric_cols, categorical_cols


def _safe_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    if len(X) < 20:
        return X, X, y, y
    value_counts = y.value_counts()
    can_stratify = value_counts.min() >= 2 and len(value_counts) >= 2
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y if can_stratify else None)


def _positive_class_probability(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    clf = pipe.named_steps["clf"]
    if not hasattr(pipe, "predict_proba"):
        return pipe.predict(X).astype(float)
    probs = pipe.predict_proba(X)
    classes = getattr(clf, "classes_", np.array([0, 1]))
    if probs.shape[1] == 1:
        return np.ones(len(X)) if int(classes[0]) == 1 else np.zeros(len(X))
    pos_idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 1
    return probs[:, pos_idx]


def train_and_evaluate(raw_df: pd.DataFrame, features: pd.DataFrame, types: dict[str, list[str]], y_multi: pd.Series, y_binary: pd.Series) -> dict[str, object]:
    train_df = pd.concat([raw_df, features], axis=1)
    train_df = _make_unique_dataframe_columns(train_df)

    pre, _, _ = build_preprocessor(train_df, detect_column_types(train_df))

    rf_multi = RandomForestClassifier(n_estimators=260, random_state=42, n_jobs=-1)
    rf_binary = RandomForestClassifier(n_estimators=240, random_state=42, n_jobs=-1)

    multi_pipe = Pipeline(steps=[("pre", pre), ("clf", rf_multi)])
    binary_pipe = Pipeline(steps=[("pre", pre), ("clf", rf_binary)])

    X_train_m, X_test_m, y_train_m, y_test_m = _safe_split(train_df, y_multi)
    X_train_b, X_test_b, y_train_b, y_test_b = _safe_split(train_df, y_binary)

    multi_pipe.fit(X_train_m, y_train_m)
    binary_pipe.fit(X_train_b, y_train_b)

    pred_m = multi_pipe.predict(X_test_m)
    pred_b = binary_pipe.predict(X_test_b)
    proba_b = _positive_class_probability(binary_pipe, X_test_b)

    metrics_multi = {
        "accuracy": float(accuracy_score(y_test_m, pred_m)),
        "precision": float(precision_score(y_test_m, pred_m, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test_m, pred_m, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test_m, pred_m, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test_m, pred_m, labels=[0, 1, 2, 3, 4, 5]),
    }
    metrics_binary = {
        "accuracy": float(accuracy_score(y_test_b, pred_b)),
        "precision": float(precision_score(y_test_b, pred_b, zero_division=0)),
        "recall": float(recall_score(y_test_b, pred_b, zero_division=0)),
        "f1": float(f1_score(y_test_b, pred_b, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test_b, pred_b, labels=[0, 1]),
        "avg_probability": float(np.mean(proba_b)) if len(proba_b) else 0.0,
    }

    pred_all_multi = multi_pipe.predict(train_df)
    prob_all_multi = multi_pipe.predict_proba(train_df)
    prob_all_multi_max = prob_all_multi.max(axis=1)
    pred_all_binary = binary_pipe.predict(train_df)
    prob_all_binary = _positive_class_probability(binary_pipe, train_df)

    return {
        "multi_pipe": multi_pipe,
        "binary_pipe": binary_pipe,
        "metrics_multi": metrics_multi,
        "metrics_binary": metrics_binary,
        "pred_all_multi": pd.Series(pred_all_multi, index=train_df.index),
        "prob_all_multi_max": pd.Series(prob_all_multi_max, index=train_df.index),
        "pred_all_binary": pd.Series(pred_all_binary, index=train_df.index),
        "prob_all_binary": pd.Series(prob_all_binary, index=train_df.index),
    }


def feature_importance_frame(pipe: Pipeline) -> pd.DataFrame:
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    feat_names = pre.get_feature_names_out()
    importance = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.zeros(len(feat_names))
    fdf = pd.DataFrame({"feature": feat_names, "importance": importance})
    fdf = fdf.sort_values("importance", ascending=False)
    return fdf


def build_combo_plot(scores: pd.DataFrame, mean_prob: float, top_features: pd.DataFrame):
    top = top_features.head(6).copy()
    if top.empty:
        top = pd.DataFrame({"feature": ["risk_probability_pct"], "importance": [1.0]})
    bar_vals = (top["importance"] / max(top["importance"].max(), 1e-9) * 100).values
    line_vals = np.clip(bar_vals * mean_prob, 0, 100)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=top["feature"],
            y=bar_vals,
            name="Feature Impact (Normalized)",
            marker_color="#4A90E2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=top["feature"],
            y=line_vals,
            mode="lines+markers",
            name="Failure Probability Signal",
            line=dict(color="#F39C12", width=3),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(28,31,38,0.65)",
        height=330,
        margin=dict(l=30, r=30, t=30, b=50),
        xaxis=dict(tickangle=0),
        yaxis_title="Score / Probability %",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def build_log_frequency_chart(keyword_counts: pd.DataFrame):
    counts = keyword_counts.sum(axis=0).reindex(KEYWORDS, fill_value=0)
    fig = go.Figure(
        data=[
            go.Bar(
                x=counts.index,
                y=counts.values,
                marker_color="#4A90E2",
                name="Keyword Count",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(28,31,38,0.65)",
        margin=dict(l=20, r=20, t=25, b=45),
        xaxis=dict(tickangle=0),
        yaxis_title="Occurrences",
    )
    return fig


def build_error_distribution(features: pd.DataFrame, pred_binary: pd.Series):
    healthy_count = int((pred_binary == 0).sum())
    failing_count = int((pred_binary == 1).sum())

    status_fig = go.Figure(
        data=[go.Bar(x=["Healthy", "Failing"], y=[healthy_count, failing_count], marker_color=["#2ECC71", "#E74C3C"])]
    )
    status_fig.update_layout(
        template="plotly_dark",
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(28,31,38,0.65)",
        margin=dict(l=20, r=20, t=25, b=35),
    )

    low_voltage = int((features["voltage_risk"] > 0.65).sum())
    rtc_drift = int((features["rtc_drift_risk"] > 0.65).sum())
    boot_error = int((features["boot_error_risk"] > 0.65).sum())
    thermal_event = int((features["thermal_risk"] > 0.5).sum())

    error_fig = go.Figure(
        data=[
            go.Bar(
                x=["Low Voltage", "RTC Drift", "Boot Errors", "Thermal Events"],
                y=[low_voltage, rtc_drift, boot_error, thermal_event],
                marker_color="#4A90E2",
            )
        ]
    )
    error_fig.update_layout(
        template="plotly_dark",
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(28,31,38,0.65)",
        margin=dict(l=20, r=20, t=25, b=35),
        xaxis=dict(tickangle=0),
    )
    return status_fig, error_fig


def build_risk_pie(risk_levels: pd.Series):
    counts = risk_levels.value_counts().reindex(["Healthy", "Warning", "Critical"], fill_value=0)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts.index,
                values=counts.values,
                marker=dict(colors=["#2ECC71", "#F39C12", "#E74C3C"]),
                hole=0.35,
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(28,31,38,0.65)",
        margin=dict(l=10, r=10, t=25, b=10),
    )
    return fig


def render_heatmap(df_numeric: pd.DataFrame, top_features: pd.DataFrame):
    if df_numeric.shape[1] < 2:
        st.info("Not enough numeric columns for correlation heatmap.")
        return

    numeric_cols = df_numeric.select_dtypes(include=['number']).columns
    if len(numeric_cols) < 2:
        st.info("Not enough numeric columns for correlation heatmap.")
        return

    top_num = numeric_cols[: min(15, len(numeric_cols))]
    corr = df_numeric[top_num].corr(numeric_only=True)

    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor("#1C1F26")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#1C1F26")
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", cbar=True, ax=ax, linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap", fontsize=12, fontweight="bold", color="#FFFFFF", pad=12)
    ax.tick_params(axis="y", rotation=0, labelsize=8, colors="#FFFFFF")
    plt.xticks(rotation=45, ha='right', fontsize=8, color="#FFFFFF")
    plt.yticks(rotation=0, fontsize=8, color="#FFFFFF")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    top3 = top_features.head(3)["feature"].tolist()
    top3_text = ", ".join(top3) if top3 else "Voltage, Temperature, Boot Errors"
    st.caption(f"Top contributors to failure: {top3_text}")


def generate_insights(features: pd.DataFrame, family: str) -> list[str]:
    out: list[str] = []
    if features["wear_level"].mean() > 0.65:
        out.append("High wear detected (SSD nearing end-of-life)")
    if features["thermal_risk"].mean() > 0.25:
        out.append("Thermal spikes detected above safe threshold")
    if features["power_risk"].mean() > 0.45:
        out.append("Frequent unsafe shutdowns detected")
    if features["voltage_risk"].mean() > 0.45:
        out.append("Voltage instability observed across samples")
    if features["early_failure"].mean() > 0.12:
        out.append("Rapid early-life error accumulation pattern identified")
    if not out:
        out.append("No dominant failure signature found; system currently stable")
    if family == "Logs":
        out.append("Log signal indicates repeated operational anomalies")
    return out[:5]


def generate_recommendations(features: pd.DataFrame, level: str, family: str) -> list[str]:
    recs: list[str] = []
    if level == "Critical":
        recs.append("Initiate immediate maintenance and isolate high-risk assets")
    elif level == "Warning":
        recs.append("Increase monitoring cadence and schedule preventive checks")
    else:
        recs.append("Continue routine monitoring and monthly diagnostics")

    if features["voltage_risk"].mean() > 0.45:
        recs.append("Replace CMOS battery and validate RTC stability")
    if features["thermal_risk"].mean() > 0.25:
        recs.append("Improve cooling path and verify fan/airflow performance")
    if features["power_risk"].mean() > 0.45:
        recs.append("Check power supply quality and shutdown procedures")
    if features["unstable_firmware"].mean() > 0.2:
        recs.append("Update firmware to stable release and retest controller behavior")
    if family == "Logs":
        recs.append("Map recurring log patterns to incident response playbooks")
    return recs[:6]


def make_report_csv(preview: pd.DataFrame) -> bytes:
    return preview.to_csv(index=False).encode("utf-8")


def detect_anomalies(df: pd.DataFrame, features: pd.DataFrame) -> tuple[int, str]:
    """Detect anomalies using Isolation Forest on numeric features."""
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if not numeric_cols:
        return 0, "Normal anomaly levels"
    
    X = pd.concat([df[numeric_cols], features], axis=1)
    X = X.fillna(X.mean(numeric_only=True))
    X_numeric = X.select_dtypes(include=['number'])
    
    if len(X_numeric) < 2 or X_numeric.shape[1] == 0:
        return 0, "Normal anomaly levels"
    
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    predictions = iso_forest.fit_predict(X_numeric)
    anomaly_count = int((predictions == -1).sum())
    anomaly_rate = anomaly_count / max(len(predictions), 1)
    
    if anomaly_rate > 0.1:
        return anomaly_count, "High anomaly rate detected"
    else:
        return anomaly_count, "Normal anomaly levels"


def make_report_pdf(summary: dict[str, str], insights: list[str], recs: list[str]) -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, ax = plt.subplots(figsize=(8.3, 11.7))
        ax.axis("off")
        ax.set_title("Unified Hardware Predictive Failure Analysis Report", fontsize=14, fontweight="bold", pad=12)
        y = 0.95
        ax.text(0.02, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=9, transform=ax.transAxes)
        y -= 0.06
        ax.text(0.02, y, "Summary", fontsize=12, fontweight="bold", transform=ax.transAxes)
        y -= 0.03
        for k, v in summary.items():
            ax.text(0.03, y, f"- {k}: {v}", fontsize=10, transform=ax.transAxes)
            y -= 0.028
        y -= 0.02
        ax.text(0.02, y, "Identified Failure Indicators", fontsize=12, fontweight="bold", transform=ax.transAxes)
        y -= 0.03
        for s in insights:
            ax.text(0.03, y, f"- {s}", fontsize=10, transform=ax.transAxes)
            y -= 0.028
        y -= 0.02
        ax.text(0.02, y, "Recommended Actions", fontsize=12, fontweight="bold", transform=ax.transAxes)
        y -= 0.03
        for r in recs:
            ax.text(0.03, y, f"- {r}", fontsize=10, transform=ax.transAxes)
            y -= 0.028
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


def main() -> None:
    inject_css()

    st.markdown(
        """
        <div class="hero">
            <h1>Unified Hardware Predictive Failure Analysis</h1>
            <p>Upload any telemetry or log dataset to predict potential hardware failures.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload Dataset (CSV)", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file to begin analysis.")
        return

    with st.spinner("Analyzing dataset, engineering features, and training models..."):
        try:
            raw_df = read_csv(uploaded.getvalue())
        except Exception as exc:
            st.error(f"Unable to read CSV file: {exc}")
            return

        if raw_df.empty:
            st.error("Uploaded dataset is empty.")
            return

        if len(raw_df) > MAX_ROWS:
            st.warning(f"Dataset larger than {MAX_ROWS:,} rows. Processing first {MAX_ROWS:,} rows for performance.")
            raw_df = raw_df.head(MAX_ROWS).copy()

        norm_df, mapping_df = normalize_dataframe(raw_df)
        col_types = detect_column_types(norm_df)
        family = detect_dataset_family(norm_df, col_types)

        clean_df, features, text_blob, keyword_counts = preprocess_and_engineer(norm_df, col_types)
        y_multi, y_binary = prepare_targets(clean_df, features)
        train_out = train_and_evaluate(clean_df, features, col_types, y_multi, y_binary)

        pred_multi = train_out["pred_all_multi"]
        pred_multi_prob = train_out["prob_all_multi_max"]
        pred_binary = (pred_multi > 0).astype(int)
        pred_prob = train_out["prob_all_binary"]

        dataset_prob = float(pred_prob.mean())
        row_outcomes = pd.DataFrame(
            [derive_status_and_risk(int(pred_class), float(prob)) for pred_class, prob in zip(pred_multi, pred_multi_prob)],
            columns=["status", "risk"],
            index=pred_multi.index,
        )
        row_status = row_outcomes["status"]
        row_risk = row_outcomes["risk"]

        top_class = int(pred_multi.mode().iloc[0]) if len(pred_multi) else 0
        class_label = FAILURE_MODE_MAP.get(top_class, "Healthy")
        dataset_pred = int(top_class > 0)
        if top_class == 0:
            top_class_prob = 1.0
        else:
            top_class_prob = float(pred_multi_prob[pred_multi == top_class].mean()) if (pred_multi == top_class).any() else float(pred_multi_prob.mean())
        class_label, level = derive_status_and_risk(top_class, top_class_prob)

        status_icon = "✅" if top_class == 0 else "⚠️"
        risk_icon_map = {"Healthy": "✅", "Warning": "⚠️", "Critical": "🔴"}
        icon = risk_icon_map.get(level, "⚠️")

        feature_importance = feature_importance_frame(train_out["binary_pipe"])
        model_confidence = train_out["metrics_binary"]["accuracy"] * 100

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Rows", f"{len(clean_df):,}")
    with c2:
        st.metric("Columns", len(clean_df.columns))
    with c3:
        st.metric("Missing Values", int(clean_df.isna().sum().sum()))

    st.markdown("---")
    
    st.markdown("### Simulation Result")
    sim_col1, sim_col2, sim_col3 = st.columns([1.5, 1.2, 1.2])
    with sim_col1:
        st.markdown(f"**Status:** {status_icon} {class_label}")
    with sim_col2:
        st.markdown(f"**Model Confidence (Overall Accuracy):** {model_confidence:.1f}%")
    with sim_col3:
        st.markdown(f"**Risk Level:** {icon} {level}")
    
    anomaly_count, anomaly_status = detect_anomalies(clean_df, features)
    st.markdown(f"**⚠️ {anomaly_count} anomalies detected in dataset**")
    st.caption(f"Anomaly Detection: {anomaly_status}")
    
    st.caption(f"Dataset Family Detected: {family}")
    
    st.markdown("---")

    st.markdown("### Risk Indicator Combo Chart")
    combo_fig = build_combo_plot(features, dataset_prob, feature_importance)
    st.plotly_chart(combo_fig, use_container_width=True)

    v1, v2 = st.columns(2)
    with v1:
        st.markdown("### Correlation Heatmap")
        render_heatmap(clean_df[col_types["numeric"]] if col_types["numeric"] else pd.DataFrame(), feature_importance)

    with v2:
        st.markdown("### Log Frequency Analysis")
        log_fig = build_log_frequency_chart(keyword_counts)
        st.plotly_chart(log_fig, use_container_width=True)

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("### Error Distribution - System Status")
        status_fig, error_fig = build_error_distribution(features, pred_binary)
        st.plotly_chart(status_fig, use_container_width=True)
    with d2:
        st.markdown("### Error Distribution - Error Types")
        st.plotly_chart(error_fig, use_container_width=True)

    pie_col1, pie_col2 = st.columns([1.3, 1.7])
    with pie_col1:
        st.markdown("### Risk Distribution")
        pie_fig = build_risk_pie(row_risk)
        st.plotly_chart(pie_fig, use_container_width=True)

    with pie_col2:
        st.markdown("### Feature Importance (Top 10)")
        top10 = feature_importance.head(10)
        imp_fig = go.Figure(data=[go.Bar(x=top10["importance"], y=top10["feature"], orientation="h", marker_color="#4A90E2")])
        imp_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(28,31,38,0.65)",
            margin=dict(l=20, r=20, t=20, b=20),
            height=330,
        )
        st.plotly_chart(imp_fig, use_container_width=True)

    insights = generate_insights(features, family)
    recs = generate_recommendations(features, level, family)

    st.markdown("### Identified Failure Indicators")
    for line in insights:
        st.write(f"- {line}")

    st.markdown("### Recommended Actions")
    for line in recs:
        st.write(f"- {line}")

    preview = pd.DataFrame(
        {
            "failure_class": pred_multi,
            "failure_class_label": row_status,
            "failure_flag": pred_binary,
            "failure_probability": pred_multi_prob,
            "risk_level": row_risk,
        }
    )
    preview = pd.concat([preview, raw_df.reset_index(drop=True)], axis=1)

    st.markdown("### Prediction Preview")
    st.dataframe(preview.sort_values("failure_probability", ascending=False).head(500), use_container_width=True, hide_index=True)

    st.markdown("### Download Processed Report")
    rep_summary = {
        "Dataset Family": family,
        "Rows": str(len(clean_df)),
        "Columns": str(len(clean_df.columns)),
        "Failure Class": f"{top_class} - {class_label}",
        "Failure_Flag": str(dataset_pred),
        "Probability": f"{dataset_prob * 100:.2f}%",
        "Risk Level": level,
    }

    csv_bytes = make_report_csv(preview)
    pdf_bytes = make_report_pdf(rep_summary, insights, recs)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button("Download CSV Report", data=csv_bytes, file_name="processed_failure_report.csv", mime="text/csv")
    with dl2:
        st.download_button("Download PDF Summary", data=pdf_bytes, file_name="failure_summary_report.pdf", mime="application/pdf")
    with dl3:
        saved_path_multi = MODEL_OUTPUT_DIR / "multiclass_model.joblib"
        saved_path_bin = MODEL_OUTPUT_DIR / "binary_model.joblib"
        joblib.dump(train_out["multi_pipe"], saved_path_multi)
        joblib.dump(train_out["binary_pipe"], saved_path_bin)
        st.success(f"Models saved to {saved_path_multi} and {saved_path_bin}")

    with st.expander("Detected Column Mapping"):
        st.dataframe(mapping_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
