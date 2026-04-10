# Technical Report

## Title

Unified Hardware Predictive Failure Analysis Using NVMe SMART and CMOS Telemetry

## 1. Abstract

This project presents an integrated predictive maintenance platform that combines NVMe SMART telemetry and CMOS battery telemetry for proactive hardware failure detection. A hybrid machine learning pipeline processes numerical metrics and text-based telemetry logs to identify hardware degradation patterns, classify NVMe failure modes, and estimate binary risk for both storage and motherboard subsystems.

## 2. Problem Statement

Enterprise systems often fail due to gradual storage wear, thermal excursions, unstable power events, and CMOS battery degradation. Conventional threshold-based monitoring reacts too late. The project introduces a predictive framework to:

- Detect early warning signs
- Classify probable failure causes
- Support preventive action scheduling

## 3. Objectives

- Analyze NVMe SMART metrics to identify storage failure patterns
- Predict CMOS battery degradation using telemetry
- Build failure classifiers and risk predictors
- Create a unified hybrid model handling numerical and text telemetry
- Provide an operational Streamlit dashboard for reliability teams

## 4. Methodology

### 4.1 Data Preprocessing

- Required-column validation for NVMe and CMOS schemas
- Missing value imputation using medians/modes
- IQR-based outlier clipping
- Categorical handling for Vendor, Model, Firmware_Version, source
- Log-message processing through TF-IDF vectorization

### 4.2 Feature Engineering

NVMe engineered features:

- Lifetime_Write_Read_Ratio
- Error_Burden
- Thermal_Stress_Index
- Power_Instability_Index

CMOS engineered features:

- Voltage_Drop_Index
- Drift_Per_Year
- Boot_Reset_Stress

Unified features:

- Source-aware telemetry vectors
- Standardized numerical indicators
- Textual telemetry context

### 4.3 Model Stack

The framework benchmarks:

- Logistic Regression
- Random Forest
- Support Vector Machine (RBF kernel)
- XGBoost (if available)

Task heads:

- NVMe failure-mode classification (6 classes)
- CMOS binary risk prediction
- Unified binary risk prediction

### 4.4 Evaluation

Metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC (OVR for multiclass)

Best model is selected by ROC-AUC per task and persisted as deployable artifact.

## 5. Dashboard Design

The Streamlit dashboard provides:

- Separate NVMe and CMOS CSV upload
- Health indicators (device/sample counts, health indices)
- Unified risk scoring and risk-level breakdown
- NVMe failure-mode trend analysis
- CMOS degradation trend charts
- Preventive maintenance recommendation panel

## 6. Results and Outputs

Generated outputs include:

- Binary At-Risk vs Healthy prediction
- NVMe failure mode classification
- CMOS battery risk prediction
- Artifacts in `artifacts/models`
- Metrics report in `artifacts/metrics_summary.json`

## 7. Reliability Engineering Relevance

The design aligns with industry reliability practices:

- Prognostics and health management (PHM) pattern
- Cross-subsystem telemetry fusion
- Failure-mode taxonomy support for root-cause triage
- Risk-based maintenance prioritization

## 8. Limitations

- Synthetic data may not capture all vendor-specific edge cases
- Time-series temporal dependency is approximated via static snapshots
- Additional domain adaptation is needed before production deployment

## 9. Future Work

- Integrate streaming telemetry ingestion (Kafka/IoT pipelines)
- Add survival analysis (time-to-failure modeling)
- Incorporate online drift detection and auto-retraining
- Use SHAP explanations for model transparency

## 10. Conclusion

The project demonstrates a deployable, engineering-grade predictive maintenance system that combines NVMe SMART telemetry and CMOS battery telemetry in a unified architecture. It offers actionable predictions, clear failure analytics, and preventive recommendations suitable for final-year research and practical enterprise reliability workflows.
