# Unified Hardware Predictive Failure Analysis Using NVMe SMART and CMOS Telemetry

This project delivers an end-to-end predictive maintenance workflow that fuses NVMe SMART telemetry and CMOS battery telemetry to proactively identify hardware risks.

## Project Components

- `generate_data.py`: Creates synthetic NVMe and CMOS datasets with realistic failure patterns.
- `preprocess.py`: Validation, cleaning, outlier handling, and feature engineering.
- `train_model.py`: Trains and evaluates Logistic Regression, Random Forest, SVM, and XGBoost (if installed) for:
  - NVMe failure mode classification (6 classes)
  - CMOS battery risk prediction (binary)
  - Unified hybrid risk prediction (binary)
- `app.py`: Universal Streamlit dashboard that accepts any CSV (NVMe, CMOS, logs, generic telemetry), auto-detects structure, performs adaptive risk analysis, and renders professional analytics visuals.
- `artifacts/`: Saved model files and metrics reports generated after training.
- `docs/`: Technical report, slides, and architecture diagram.

## Dataset Schema

### NVMe SMART Telemetry

- Power_On_Hours
- Total_Bytes_Written
- Total_Bytes_Read
- Temperature_C
- Percent_Life_Used
- Media_Errors
- CRC_Errors
- Unsafe_Shutdowns
- Read_Error_Rate
- Write_Error_Rate
- Vendor
- Model
- Firmware_Version
- Failure_Flag
- Failure_Mode
- Log_Message

### NVMe Failure Mode Map

- 0 -> Healthy
- 1 -> Wear-Out Failure
- 2 -> Thermal Failure
- 3 -> Power-Related Failure
- 4 -> Controller/Firmware Failure
- 5 -> Rapid Error Accumulation

### CMOS Battery Telemetry

- Voltage
- RTC_Drift_Seconds
- Boot_Error_Count
- CMOS_Warning_Flag
- BIOS_Reset_Count
- Power_Cycles
- System_Age_Years
- Temperature_C
- Failure_Label
- Log_Message

## Setup

```bash
pip install -r requirements.txt
```

## Run Workflow

1. Generate datasets

```bash
python generate_data.py
```

2. Train all models and export artifacts

```bash
python train_model.py
```

3. Launch dashboard

```bash
streamlit run app.py
```

## Dashboard Input Behavior

- Upload exactly one CSV through **Upload Dataset (CSV)**.
- The application automatically detects:
  - NVMe Telemetry Dataset
  - CMOS Telemetry Dataset
  - Log-Based Dataset
  - Generic Telemetry Dataset
- Column normalization and semantic mapping are automatic (for example `Battery_Voltage -> Voltage`, `Temp -> Temperature_C`, `Log -> Log_Message`).
- If labels are available, supervised scoring is attempted.
- If labels are absent, unsupervised anomaly detection is applied.
- For large files, processing is capped at 100,000 rows to preserve responsiveness.

## Example Input Files

- `data/sample_nvme_input.csv`
- `data/sample_cmos_input.csv`
- `data/sample_generic_telemetry.csv`
- `data/sample_system_logs.csv`

## Expected Outputs

- Binary failure prediction (Healthy vs At-Risk)
- NVMe failure mode classification
- CMOS battery risk prediction
- Interactive visual analytics and trend charts
- Model performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Predictive maintenance recommendations

## Industry Alignment

The solution follows practical reliability-engineering principles:

- Hybrid telemetry fusion (numerical + log text)
- Risk scoring and class-based failure taxonomy
- Multi-model benchmarking and ROC-AUC-based model selection
- Dashboard-first operational visibility for maintenance planning
