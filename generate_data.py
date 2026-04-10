from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_STATE = 42
N_NVME = 3000
N_CMOS = 3000

FAILURE_MODE_MAP = {
    0: "Healthy",
    1: "Wear-Out Failure",
    2: "Thermal Failure",
    3: "Power-Related Failure",
    4: "Controller/Firmware Failure",
    5: "Rapid Error Accumulation",
}


VENDORS = ["Samsung", "Kioxia", "Micron", "Intel", "Western Digital"]
MODELS = ["PM9A3", "CD6", "7400 Pro", "P5510", "SN840"]
FIRMWARES = ["1.0A", "1.1B", "2.0C", "2.1D"]


def _nvme_message(mode: int) -> str:
    templates = {
        0: "SMART telemetry nominal, stable IO latency and no critical events.",
        1: "Wear pattern increased; NAND endurance threshold approaching alert zone.",
        2: "Thermal throttling observed, controller temp remained above policy target.",
        3: "Repeated unsafe shutdown signatures and power rail instability detected.",
        4: "Controller recovery and firmware exception entries found in SMART logs.",
        5: "Rapid accumulation of media and CRC errors detected in short interval.",
    }
    return templates[mode]


def _cmos_message(risk: int) -> str:
    if risk == 1:
        return "CMOS warning with RTC drift and repeated BIOS reset events detected."
    return "RTC stable, BIOS settings retained, and no low-voltage warning observed."


def make_nvme_dataset(n_rows: int = N_NVME, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    power_on_hours = rng.integers(200, 70000, size=n_rows)
    total_written = rng.integers(2e12, 16e15, size=n_rows)
    total_read = rng.integers(2e12, 22e15, size=n_rows)
    temperature = rng.normal(53, 12, size=n_rows).clip(20, 95)
    life_used = (power_on_hours / 70000 * 100 + rng.normal(0, 8, size=n_rows)).clip(1, 100)
    media_errors = rng.poisson(2.5, size=n_rows)
    crc_errors = rng.poisson(1.8, size=n_rows)
    unsafe_shutdowns = rng.poisson(1.7, size=n_rows)
    read_error_rate = rng.gamma(2.2, 0.08, size=n_rows)
    write_error_rate = rng.gamma(2.0, 0.06, size=n_rows)

    failure_mode = np.zeros(n_rows, dtype=int)

    # Enforce minimum representation for all failure modes to keep multiclass training stable.
    wear_score = life_used + 0.000002 * total_written + power_on_hours / 3000
    thermal_score = temperature + rng.normal(0, 1.5, size=n_rows)
    power_score = unsafe_shutdowns * 6 + rng.normal(0, 0.8, size=n_rows)
    controller_score = crc_errors * 3 + read_error_rate * 120 + write_error_rate * 90
    rapid_score = media_errors * 2 + crc_errors * 2 + (read_error_rate + write_error_rate) * 90

    quota = max(40, int(0.08 * n_rows))
    remaining = np.ones(n_rows, dtype=bool)

    for mode, score in [
        (1, wear_score),
        (2, thermal_score),
        (3, power_score),
        (4, controller_score),
        (5, rapid_score),
    ]:
        candidate_idx = np.argsort(score)[::-1]
        selected = [idx for idx in candidate_idx if remaining[idx]][:quota]
        failure_mode[selected] = mode
        remaining[selected] = False

    # Add extra random positives so failure prevalence resembles production imbalance.
    extra_count = int(0.04 * n_rows)
    extra_idx = rng.choice(np.where(remaining)[0], size=extra_count, replace=False)
    failure_mode[extra_idx] = rng.integers(1, 6, size=extra_count)

    failure_flag = (failure_mode != 0).astype(int)

    df = pd.DataFrame(
        {
            "Power_On_Hours": power_on_hours,
            "Total_Bytes_Written": total_written,
            "Total_Bytes_Read": total_read,
            "Temperature_C": temperature.round(2),
            "Percent_Life_Used": life_used.round(2),
            "Media_Errors": media_errors,
            "CRC_Errors": crc_errors,
            "Unsafe_Shutdowns": unsafe_shutdowns,
            "Read_Error_Rate": read_error_rate.round(5),
            "Write_Error_Rate": write_error_rate.round(5),
            "Vendor": rng.choice(VENDORS, size=n_rows),
            "Model": rng.choice(MODELS, size=n_rows),
            "Firmware_Version": rng.choice(FIRMWARES, size=n_rows),
            "Failure_Flag": failure_flag,
            "Failure_Mode": failure_mode,
        }
    )
    df["Log_Message"] = df["Failure_Mode"].map(_nvme_message)
    return df


def make_cmos_dataset(n_rows: int = N_CMOS, random_state: int = RANDOM_STATE + 11) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    system_age = rng.uniform(0.4, 12.0, size=n_rows)
    power_cycles = rng.integers(120, 22000, size=n_rows)
    voltage = (3.15 - system_age * 0.045 + rng.normal(0, 0.09, size=n_rows)).clip(2.35, 3.25)
    rtc_drift = (rng.gamma(2.3, 18, size=n_rows) + (3.0 - voltage) * 180).clip(0, 900)
    boot_errors = rng.poisson(1.3 + np.maximum(0, 2.85 - voltage) * 9.0, size=n_rows)
    cmos_warning = ((voltage < 2.78) | (rtc_drift > 140)).astype(int)
    bios_reset = rng.poisson(0.8 + cmos_warning * 3.0, size=n_rows)
    temperature = rng.normal(43, 8, size=n_rows).clip(15, 85)

    failure_label = (
        (voltage < 2.72)
        | (rtc_drift > 180)
        | ((boot_errors + bios_reset) > 11)
        | ((cmos_warning == 1) & (system_age > 6.5))
    ).astype(int)

    df = pd.DataFrame(
        {
            "Voltage": voltage.round(3),
            "RTC_Drift_Seconds": rtc_drift.round(2),
            "Boot_Error_Count": boot_errors,
            "CMOS_Warning_Flag": cmos_warning,
            "BIOS_Reset_Count": bios_reset,
            "Power_Cycles": power_cycles,
            "System_Age_Years": system_age.round(2),
            "Temperature_C": temperature.round(2),
            "Failure_Label": failure_label,
        }
    )
    df["Log_Message"] = df["Failure_Label"].map(_cmos_message)
    return df


def generate_all(output_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    nvme_df = make_nvme_dataset()
    cmos_df = make_cmos_dataset()

    nvme_df.to_csv(out / "nvme_telemetry.csv", index=False)
    cmos_df.to_csv(out / "cmos_telemetry.csv", index=False)

    mode_table = (
        nvme_df["Failure_Mode"].map(FAILURE_MODE_MAP).value_counts().rename_axis("mode").reset_index(name="count")
    )
    mode_table.to_csv(out / "nvme_failure_mode_distribution.csv", index=False)

    print(f"Generated {len(nvme_df)} NVMe rows and {len(cmos_df)} CMOS rows in {out.resolve()}")
    return nvme_df, cmos_df


if __name__ == "__main__":
    generate_all()
