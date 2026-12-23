# Workshop Machine Failure Forecaster

**Domain:** Machine Learning – Predictive Maintenance & Uncertainty  
**Stack:** Python 3.11+, Streamlit, Pandas, NumPy, Scikit-learn, SciPy, Plotly, Matplotlib, SQLite, Joblib, ReportLab, Pytest

A full-stack, Streamlit-Cloud-ready predictive maintenance platform that helps workshop managers estimate probabilistic machine failure risk, audit data leakage, respect maintenance reset boundaries, communicate uncertainty honestly, and allocate limited technician inspection hours.

> **Honest Uncertainty & Safety Notice (NFR-02):** Predictions are probabilistic estimates conditioned on historical operational data and sensor distributions. This platform **does not guarantee prevention of physical machine failures**. Always combine model outputs with engineering judgment, physical inspection, and safety protocols.

---

## Key Features

- **Role-Based Authentication (`Admin` & `User`)**: Secure PBKDF2-HMAC-SHA256 password hashing with per-user salts, login, self-registration, offline-safe forgot-password flow, session management, and RBAC-protected pages.
- **CSV Dataset Upload & Quality Audit**: Flexible column mapping to the required 9-field schema (`machine_id`, `timestamp`, `operating_hours`, `temperature`, `vibration`, `load`, `maintenance_event`, `fault_date`, `censoring_flag`). Raw CSVs are preserved separately from cleaned/processed CSVs, with full dataset history and data quality report export.
- **Exploratory Data Analysis (EDA)**: Interactive Plotly charts for sensor distributions vs. failures, machine-wise failure analysis, failure/maintenance trends, correlation heatmap, health distribution, and the **CP-1 Event Timeline & Right-Censoring Map**.
- **Leakage-Free ML Pipeline (`Model Lab`)**:
  - **Model 1:** Usage-Age Baseline
  - **Model 2a:** Logistic Regression
  - **Model 2b:** Random Forest
  - **Model 3:** Gradient Boosting
  - Strictly uses **time-ordered** or **machine-held-out** evaluation (no random temporal leakage).
  - Excludes `fault_date` and post-fault rows (**NFR-01**).
  - Computes Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, **false alarms/day**, **event-level recall**, and **average prediction lead time (hours)** (**CP-3**).
  - Saves trained models with Joblib and tracks version metadata in SQLite.
- **Failure Prediction & Uncertainty**: Outputs `LOW RISK`, `MEDIUM RISK`, `HIGH RISK`, or `CRITICAL RISK`, top contributing factors, estimated lead time, and honest confidence/uncertainty flags. Automatically flags new machines with no failure history (**AT-02**).
- **Actionable Alerts & Human Override**: Generates HIGH/CRITICAL alerts with acknowledge/resolve workflows, engineering override controls on predictions, immutable audit logs, and explicit **Offline Replay Mode** (**NFR-03**).
- **Capacity-Aware Inspection Scheduler**: Recommends prioritized inspection schedules under finite technician hours, balances workload, and explicitly reports unscheduled high-risk machines and missed-event trade-offs when capacity decreases (**AT-03**, **CP-4**, **CP-5**).
- **Maintenance Reset Handling**: Detects `maintenance_event` boundaries and isolates rolling sensor features within each maintenance cycle (**AT-01**).
- **PDF & Markdown Report Generation**: One-click ReportLab PDF report covering overview, dataset quality, EDA, model comparison, predictions, inspection schedule, and limitations.

---

## Project Structure

```text
Workshop Machine Failure Forecaster/
├── app.py                      # Main Streamlit application
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── config/
│   └── settings.py             # Paths, schema aliases, thresholds, env config
├── authentication/
│   ├── auth.py                 # PBKDF2 hashing, login, register, reset, RBAC
│   └── permissions.py          # Admin/User page access guards
├── database/
│   ├── db.py                   # SQLite connection & schema initialization
│   └── models.py               # Audit, settings, dataset & model repositories
├── modules/
│   ├── dataset_upload.py       # Column mapping, raw/processed persistence
│   ├── preprocessing.py        # Cleaning, leakage prevention, feature engineering
│   ├── eda.py                  # Interactive Plotly EDA & CP-1 timeline charts
│   ├── model_training.py       # Baseline, LR, RF, GB training + Joblib saving
│   ├── model_evaluation.py     # Event-level recall, FA/day, lead time metrics
│   ├── prediction.py           # Real inference, uncertainty, AT-02, override
│   ├── alerts.py               # Alert lifecycle & acknowledgement
│   ├── inspection_scheduler.py # Capacity-aware scheduler (AT-03)
│   ├── maintenance.py          # Reset boundary detection (AT-01)
│   ├── audit.py                # Audit trail & offline replay support (NFR-03)
│   └── report_generator.py     # ReportLab PDF generator
├── assets/
│   ├── styles.css              # Industrial dark/light SaaS CSS theme
│   └── images/hero_industrial.svg
├── data/
│   ├── sample/                 # Documented synthetic demo generator & CSV
│   └── uploads/                # Separate raw/ and processed/ upload storage
├── models/                     # Saved Joblib model artifacts
├── reports/                    # Exported report storage
└── tests/                      # Automated Pytest suite (AT-01, AT-02, AT-03)
```

---

## Local Setup & Running Instructions

### 1. Create a virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure the Initial Admin Account (Environment-Based)

Never hardcode production passwords. Copy `.env.example` or set environment variables before launching:

```powershell
$env:WMFF_ADMIN_USERNAME = "admin"
$env:WMFF_ADMIN_EMAIL = "admin@workshop.local"
$env:WMFF_ADMIN_PASSWORD = "YourStrongPassword!2026"
```

Alternatively, on first local launch when no admin account exists, the login screen offers a one-time **Initial Admin Setup** expander.

### 3. Generate the Documented Synthetic Demo CSV (Optional)

```powershell
python data/sample/generate_demo_csv.py
```

> **Important:** `workshop_demo_synthetic.csv` is explicitly classified as `synthetic_demo` for local testing and mentor checkpoints. It is **not** real industrial data. For real benchmarking, download and upload a public dataset such as **AI4I 2020 Predictive Maintenance**.

### 4. Run the Streamlit App Locally

```powershell
streamlit run app.py
```

### 5. Run Automated Tests (Pytest)

```powershell
pytest -v
```

Includes mandatory acceptance tests:
- `tests/test_maintenance_reset.py` (**AT-01**)
- `tests/test_new_machine.py` (**AT-02**)
- `tests/test_inspection_scheduler.py` (**AT-03**)
- `tests/test_auth.py`, `tests/test_preprocessing.py`, `tests/test_prediction.py`

---

## How to Use the Workflow

1. **User Registration**: New engineers/operators register under the **Register** tab (`user` role). Admins can manage accounts, roles, and password resets inside **Admin Panel**.
2. **Upload a Real CSV**: Navigate to **Dataset Upload**, select source classification (`user_uploaded` or `public_benchmark`), map columns, and click **Validate, Clean & Save Dataset**.
3. **Inspect EDA & Event Timeline**: Open **EDA & Insights** to examine distributions, correlations, and **CP-1** maintenance/censoring timelines.
4. **Train ML Models (Admin)**: Open **Model Lab**, review the **CP-2** leakage audit, pick `time_ordered` or `machine_held_out` splitting, and click **Train & Evaluate Selected Models**.
5. **Run Predictions**: Open **Failure Prediction**, run inference on the active fleet or upload a new machine trace CSV (**CP-5 / AT-02**), and apply human overrides (**NFR-03**) if needed.
6. **Schedule Inspections (Admin)**: Open **Inspection Scheduler**, adjust technicians/hours/duration, and inspect missed-event trade-offs (**AT-03 / CP-4**).
7. **Export Reports**: Open **Reports** to download the full ReportLab PDF or dataset quality Markdown report.

---

## Streamlit Community Cloud Compatibility & Persistence Notes

- All paths are relative to the project root (`config/settings.py`).
- No external backend server or separate React build is required.
- Note for future cloud deployment: Streamlit Community Cloud uses an ephemeral filesystem, so local SQLite files and uploaded CSVs will reset after a container restart. For long-term production persistence, pair this codebase with an external managed database or cloud object store.
