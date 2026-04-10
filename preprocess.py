from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


FAILURE_MODE_MAP = {
    0: "Healthy",
    1: "Wear-Out Failure",
    2: "Thermal Failure",
    3: "Power-Related Failure",
    4: "Controller/Firmware Failure",
    5: "Rapid Error Accumulation",
}


NVME_REQUIRED_COLUMNS = [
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
    "Vendor",
    "Model",
    "Firmware_Version",
    "Failure_Flag",
    "Failure_Mode",
    "Log_Message",
]


CMOS_REQUIRED_COLUMNS = [
    "Voltage",
    "RTC_Drift_Seconds",
    "Boot_Error_Count",
    "CMOS_Warning_Flag",
    "BIOS_Reset_Count",
    "Power_Cycles",
    "System_Age_Years",
    "Temperature_C",
    "Failure_Label",
    "Log_Message",
]


def _ensure_columns(df: pd.DataFrame, required: Iterable[str], dataset_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")


def _clip_outliers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    clipped = df.copy()
    for col in cols:
        q1 = clipped[col].quantile(0.25)
        q3 = clipped[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        clipped[col] = clipped[col].clip(lower, upper)
    return clipped


def preprocess_nvme(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, NVME_REQUIRED_COLUMNS, "NVMe dataset")
    out = df.copy()

    numeric_cols = [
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
        "Failure_Flag",
        "Failure_Mode",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out[numeric_cols] = out[numeric_cols].fillna(out[numeric_cols].median(numeric_only=True))
    out[["Vendor", "Model", "Firmware_Version", "Log_Message"]] = out[
        ["Vendor", "Model", "Firmware_Version", "Log_Message"]
    ].fillna("Unknown")

    out = _clip_outliers(
        out,
        [
            "Temperature_C",
            "Media_Errors",
            "CRC_Errors",
            "Unsafe_Shutdowns",
            "Read_Error_Rate",
            "Write_Error_Rate",
        ],
    )

    out["Lifetime_Write_Read_Ratio"] = out["Total_Bytes_Written"] / (out["Total_Bytes_Read"] + 1.0)
    out["Error_Burden"] = out["Media_Errors"] + out["CRC_Errors"]
    out["Thermal_Stress_Index"] = out["Temperature_C"] * (1 + out["Percent_Life_Used"] / 100)
    out["Power_Instability_Index"] = out["Unsafe_Shutdowns"] / (out["Power_On_Hours"] + 1.0)

    return out


def preprocess_cmos(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, CMOS_REQUIRED_COLUMNS, "CMOS dataset")
    out = df.copy()

    numeric_cols = [
        "Voltage",
        "RTC_Drift_Seconds",
        "Boot_Error_Count",
        "CMOS_Warning_Flag",
        "BIOS_Reset_Count",
        "Power_Cycles",
        "System_Age_Years",
        "Temperature_C",
        "Failure_Label",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out[numeric_cols] = out[numeric_cols].fillna(out[numeric_cols].median(numeric_only=True))
    out["Log_Message"] = out["Log_Message"].fillna("No CMOS warning messages")

    out = _clip_outliers(
        out,
        [
            "Voltage",
            "RTC_Drift_Seconds",
            "Boot_Error_Count",
            "BIOS_Reset_Count",
            "Power_Cycles",
            "Temperature_C",
        ],
    )

    out["Voltage_Drop_Index"] = np.clip((3.2 - out["Voltage"]) / 0.8, 0, 2)
    out["Drift_Per_Year"] = out["RTC_Drift_Seconds"] / (out["System_Age_Years"] + 0.1)
    out["Boot_Reset_Stress"] = out["Boot_Error_Count"] + out["BIOS_Reset_Count"]

    return out


def build_unified_dataset(nvme_df: pd.DataFrame, cmos_df: pd.DataFrame) -> pd.DataFrame:
    nvme_records = pd.DataFrame(
        {
            "source": "nvme",
            "temperature_c": nvme_df["Temperature_C"],
            "lifecycle": nvme_df["Percent_Life_Used"],
            "error_count": nvme_df["Error_Burden"],
            "power_instability": nvme_df["Power_Instability_Index"],
            "usage_cycles": nvme_df["Power_On_Hours"],
            "health_voltage": np.nan,
            "rtc_drift": np.nan,
            "warning_flag": 0,
            "log_message": nvme_df["Log_Message"],
            "at_risk": nvme_df["Failure_Flag"].astype(int),
        }
    )

    cmos_records = pd.DataFrame(
        {
            "source": "cmos",
            "temperature_c": cmos_df["Temperature_C"],
            "lifecycle": cmos_df["System_Age_Years"] * 10,
            "error_count": cmos_df["Boot_Reset_Stress"],
            "power_instability": cmos_df["CMOS_Warning_Flag"],
            "usage_cycles": cmos_df["Power_Cycles"],
            "health_voltage": cmos_df["Voltage"],
            "rtc_drift": cmos_df["RTC_Drift_Seconds"],
            "warning_flag": cmos_df["CMOS_Warning_Flag"],
            "log_message": cmos_df["Log_Message"],
            "at_risk": cmos_df["Failure_Label"].astype(int),
        }
    )

    unified = pd.concat([nvme_records, cmos_records], ignore_index=True)
    unified["log_message"] = unified["log_message"].fillna("No telemetry message")
    return unified
