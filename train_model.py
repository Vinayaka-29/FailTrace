from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocess import FAILURE_MODE_MAP, build_unified_dataset, preprocess_cmos, preprocess_nvme


DATA_DIR = Path("data")
ARTIFACTS_DIR = Path("artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

RANDOM_STATE = 42


def _xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401

        return True
    except Exception:
        return False


def _make_hybrid_preprocessor(numeric_cols: list[str], categorical_cols: list[str], text_col: str) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
            ("txt", TfidfVectorizer(max_features=250, ngram_range=(1, 2)), text_col),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def _candidate_models(task: str) -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(max_iter=1200, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=280, random_state=RANDOM_STATE, n_jobs=-1),
        "svm": SVC(probability=True, kernel="rbf", C=2.0, gamma="scale", random_state=RANDOM_STATE),
    }

    if _xgboost_available():
        from xgboost import XGBClassifier

        objective = "multi:softprob" if task == "multiclass" else "binary:logistic"
        num_class = 6 if task == "multiclass" else None
        models["xgboost"] = XGBClassifier(
            objective=objective,
            eval_metric="mlogloss" if task == "multiclass" else "logloss",
            n_estimators=220,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            num_class=num_class,
        )

    return models


def _fit_select_best(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    text_col: str,
    task: str,
) -> tuple[str, Pipeline, dict]:
    best_name = ""
    best_model: Pipeline | None = None
    best_auc = -1.0
    metrics_table: dict[str, dict[str, float]] = {}

    models = _candidate_models(task)

    for model_name, model in models.items():
        pre = _make_hybrid_preprocessor(numeric_cols, categorical_cols, text_col)
        pipe = Pipeline(steps=[("pre", pre), ("clf", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X_test)
        else:
            probs = None

        acc = accuracy_score(y_test, preds)

        if task == "binary":
            precision = precision_score(y_test, preds, zero_division=0)
            recall = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            auc = roc_auc_score(y_test, probs[:, 1]) if probs is not None else 0.0
            metrics_table[model_name] = {
                "accuracy": float(acc),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "roc_auc": float(auc),
            }
        else:
            weighted_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
            precision = precision_score(y_test, preds, average="weighted", zero_division=0)
            recall = recall_score(y_test, preds, average="weighted", zero_division=0)
            auc = roc_auc_score(y_test, probs, multi_class="ovr") if probs is not None else 0.0
            metrics_table[model_name] = {
                "accuracy": float(acc),
                "precision_weighted": float(precision),
                "recall_weighted": float(recall),
                "f1_weighted": float(weighted_f1),
                "roc_auc_ovr": float(auc),
            }

        if auc > best_auc:
            best_auc = auc
            best_name = model_name
            best_model = pipe

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    return best_name, best_model, metrics_table


def train() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    nvme_raw = pd.read_csv(DATA_DIR / "nvme_telemetry.csv")
    cmos_raw = pd.read_csv(DATA_DIR / "cmos_telemetry.csv")

    nvme_df = preprocess_nvme(nvme_raw)
    cmos_df = preprocess_cmos(cmos_raw)
    unified_df = build_unified_dataset(nvme_df, cmos_df)

    summary: dict[str, dict] = {}

    # NVMe failure mode classification
    nvme_target = "Failure_Mode"
    nvme_features = [
        "Power_On_Hours",
        "Total_Bytes_Written",
        "Total_Bytes_Read",
        "Temperature_C",
        "Percent_Life_Used",
        "Media_Errors",
        "CRC_Errors",
        "Unsafe_Shutdowns",
        "Read_Error_Rate",
        "Write_Error_Rate",
        "Lifetime_Write_Read_Ratio",
        "Error_Burden",
        "Thermal_Stress_Index",
        "Power_Instability_Index",
        "Vendor",
        "Model",
        "Firmware_Version",
        "Log_Message",
    ]
    X_nvme = nvme_df[nvme_features].copy()
    y_nvme = nvme_df[nvme_target].astype(int)
    Xn_train, Xn_test, yn_train, yn_test = train_test_split(
        X_nvme, y_nvme, test_size=0.2, stratify=y_nvme, random_state=RANDOM_STATE
    )

    nvme_numeric = [
        "Power_On_Hours",
        "Total_Bytes_Written",
        "Total_Bytes_Read",
        "Temperature_C",
        "Percent_Life_Used",
        "Media_Errors",
        "CRC_Errors",
        "Unsafe_Shutdowns",
        "Read_Error_Rate",
        "Write_Error_Rate",
        "Lifetime_Write_Read_Ratio",
        "Error_Burden",
        "Thermal_Stress_Index",
        "Power_Instability_Index",
    ]
    nvme_cat = ["Vendor", "Model", "Firmware_Version"]

    nvme_best_name, nvme_best_model, nvme_metrics_all = _fit_select_best(
        Xn_train,
        Xn_test,
        yn_train,
        yn_test,
        nvme_numeric,
        nvme_cat,
        "Log_Message",
        task="multiclass",
    )
    summary["nvme_mode"] = nvme_metrics_all[nvme_best_name]
    summary["nvme_mode"]["best_model"] = nvme_best_name
    summary["nvme_mode"]["classes"] = FAILURE_MODE_MAP

    joblib.dump(nvme_best_model, MODELS_DIR / "nvme_failure_mode_model.joblib")

    # CMOS binary risk
    cmos_target = "Failure_Label"
    cmos_features = [
        "Voltage",
        "RTC_Drift_Seconds",
        "Boot_Error_Count",
        "CMOS_Warning_Flag",
        "BIOS_Reset_Count",
        "Power_Cycles",
        "System_Age_Years",
        "Temperature_C",
        "Voltage_Drop_Index",
        "Drift_Per_Year",
        "Boot_Reset_Stress",
        "Log_Message",
    ]
    X_cmos = cmos_df[cmos_features].copy()
    y_cmos = cmos_df[cmos_target].astype(int)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_cmos, y_cmos, test_size=0.2, stratify=y_cmos, random_state=RANDOM_STATE
    )

    cmos_numeric = [
        "Voltage",
        "RTC_Drift_Seconds",
        "Boot_Error_Count",
        "CMOS_Warning_Flag",
        "BIOS_Reset_Count",
        "Power_Cycles",
        "System_Age_Years",
        "Temperature_C",
        "Voltage_Drop_Index",
        "Drift_Per_Year",
        "Boot_Reset_Stress",
    ]

    cmos_best_name, cmos_best_model, cmos_metrics_all = _fit_select_best(
        Xc_train,
        Xc_test,
        yc_train,
        yc_test,
        cmos_numeric,
        [],
        "Log_Message",
        task="binary",
    )
    summary["cmos_risk"] = cmos_metrics_all[cmos_best_name]
    summary["cmos_risk"]["best_model"] = cmos_best_name
    joblib.dump(cmos_best_model, MODELS_DIR / "cmos_risk_model.joblib")

    # Unified binary risk
    unified_features = [
        "source",
        "temperature_c",
        "lifecycle",
        "error_count",
        "power_instability",
        "usage_cycles",
        "health_voltage",
        "rtc_drift",
        "warning_flag",
        "log_message",
    ]
    X_unified = unified_df[unified_features].copy()
    y_unified = unified_df["at_risk"].astype(int)
    Xu_train, Xu_test, yu_train, yu_test = train_test_split(
        X_unified, y_unified, test_size=0.2, stratify=y_unified, random_state=RANDOM_STATE
    )

    unified_numeric = [
        "temperature_c",
        "lifecycle",
        "error_count",
        "power_instability",
        "usage_cycles",
        "health_voltage",
        "rtc_drift",
        "warning_flag",
    ]
    unified_cat = ["source"]

    unified_best_name, unified_best_model, unified_metrics_all = _fit_select_best(
        Xu_train,
        Xu_test,
        yu_train,
        yu_test,
        unified_numeric,
        unified_cat,
        "log_message",
        task="binary",
    )
    summary["unified_risk"] = unified_metrics_all[unified_best_name]
    summary["unified_risk"]["best_model"] = unified_best_name
    joblib.dump(unified_best_model, MODELS_DIR / "unified_risk_model.joblib")

    summary["dataset"] = {
        "nvme_rows": int(len(nvme_df)),
        "cmos_rows": int(len(cmos_df)),
        "unified_rows": int(len(unified_df)),
        "unified_positive_rate": float(y_unified.mean()),
    }

    with (ARTIFACTS_DIR / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    leaderboard = {
        "nvme_mode": nvme_metrics_all,
        "cmos_risk": cmos_metrics_all,
        "unified_risk": unified_metrics_all,
    }
    with (REPORTS_DIR / "model_leaderboard.json").open("w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2)

    return summary


if __name__ == "__main__":
    metrics = train()
    print("Training complete. Best model summary:")
    print(json.dumps(metrics, indent=2))
