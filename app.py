"""Workshop Machine Failure Forecaster — Streamlit Application.

Executive Industrial SaaS UI with:
- Role-based authentication (Admin & User)
- CSV upload with flexible column mapping & raw/processed separation
- Leakage-free preprocessing & maintenance reset boundary handling (NFR-01, AT-01)
- Real end-to-end ML training & comparison (Usage-Age Baseline, LR, RF, GB)
- Failure prediction with honest uncertainty & new-machine warnings (NFR-02, AT-02)
- Actionable alerts, human override, audit log & offline replay mode (NFR-03)
- Capacity-aware inspection scheduling with missed-event trade-offs (AT-03)
- ReportLab PDF report generation
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from authentication.auth import (
    admin_reset_password,
    authenticate_user,
    bootstrap_admin_from_env,
    has_admin_account,
    list_users,
    register_user,
    request_password_reset,
    set_user_active,
    update_user_role,
)
from authentication.permissions import can_access_page, get_allowed_pages
from config.settings import (
    APP_NAME,
    APP_SHORT_NAME,
    ASSETS_DIR,
    DEFAULT_HORIZON_HOURS,
    DEFAULT_INSPECTION_DURATION,
    DEFAULT_TECH_HOURS,
    DEFAULT_TECHNICIANS,
    IMAGES_DIR,
    PROJECT_CODE,
    REQUIRED_COLUMNS,
    SAMPLE_DATA_DIR,
    UNCERTAINTY_DISCLAIMER,
)
from database.db import init_db
from database.models import (
    get_active_model,
    get_setting,
    list_datasets,
    list_model_versions,
    set_active_model,
    set_setting,
)
from modules.alerts import (
    acknowledge_alert,
    generate_alerts_from_predictions,
    list_alerts,
    resolve_alert,
)
from modules.audit import get_audit_dataframe, record_event
from modules.dataset_upload import (
    generate_data_quality_markdown,
    save_raw_and_processed_dataset,
    suggest_column_mapping,
)
from modules.eda import (
    compute_eda_summary,
    plot_correlation_heatmap,
    plot_event_timeline_censoring,
    plot_failure_trend_over_time,
    plot_machine_failures,
    plot_machine_health_distribution,
    plot_maintenance_vibration_trace,
    plot_metric_vs_failure,
)
from modules.inspection_scheduler import build_inspection_schedule, save_schedule_to_db
from modules.maintenance import summarize_maintenance_history, verify_reset_boundary
from modules.model_training import train_and_compare_models
from modules.prediction import (
    apply_human_override,
    list_predictions,
    load_model_bundle,
    predict_machines,
)
from modules.preprocessing import clean_dataset, inspect_leakage_audit
from modules.report_generator import generate_full_pdf_report

st.set_page_config(
    page_title=f"{APP_NAME} · {PROJECT_CODE}",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _is_dark() -> bool:
    return st.session_state.get("theme_mode") == "dark"


def _init_app_state() -> None:
    init_db()
    bootstrap_admin_from_env()
    defaults: dict[str, Any] = {
        "user": None,
        "active_dataset_id": None,
        "active_df": None,
        "active_dataset_meta": None,
        "last_predictions": [],
        "last_schedule": None,
        "replay_mode": False,
        "theme_mode": "light",
        "current_page": "Dashboard",
        "selected_machine_inspect": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

    if _is_dark():
        st.markdown(
            """
            <style>
            .stApp { background: #0B1120 !important; color: #E2E8F0 !important; }
            section[data-testid="stSidebar"] { background: #0F172A !important; border-right-color: #1E293B !important; }
            header[data-testid="stHeader"] { background: rgba(11,17,32,0.85) !important; border-bottom-color: #1E293B !important; }
            .wmff-hero, .wmff-topbar, .wmff-kpi-card, .wmff-card, .wmff-login-hero, .wmff-feature-item,
            div[data-testid="stPlotlyChart"], div[data-testid="stMetric"], div[data-testid="stForm"],
            div[data-testid="stExpander"] {
                background: #111827 !important;
                border-color: #1F2937 !important;
                color: #E2E8F0 !important;
            }
            .stButton > button[kind="secondary"] {
                background: #1E293B !important;
                color: #CBD5E1 !important;
                border-color: #334155 !important;
            }
            .stButton > button[kind="secondary"]:hover {
                background: rgba(37,99,235,0.25) !important;
                color: #60A5FA !important;
                border-color: #3B82F6 !important;
            }
            .wmff-hero h1, .wmff-kpi-value, .wmff-brand-title, .wmff-feature-title,
            .wmff-section-title, div[data-testid="stMetricValue"] { color: #F8FAFC !important; }
            .wmff-hero p, .wmff-kpi-label, .wmff-kpi-sub, .wmff-feature-desc,
            div[data-testid="stMetricLabel"] { color: #94A3B8 !important; }
            .wmff-disclaimer { background: rgba(217,119,6,0.14) !important; border-color: rgba(245,158,11,0.35) !important; color: #FDE68A !important; }
            section[data-testid="stSidebar"] .stButton > button { color: #CBD5E1 !important; }
            section[data-testid="stSidebar"] .stButton > button:hover { background: #1E293B !important; color: #FFFFFF !important; }
            section[data-testid="stSidebar"] .stButton > button[kind="primary"] { background: rgba(37,99,235,0.22) !important; color: #60A5FA !important; border-color: rgba(59,130,246,0.4) !important; }
            .stTextInput input, .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] > div {
                background: #0F172A !important; border-color: #334155 !important; color: #F8FAFC !important;
            }
            .wmff-text-strong { color: #F8FAFC !important; }
            .wmff-text-body { color: #CBD5E1 !important; }
            .wmff-text-muted { color: #94A3B8 !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .wmff-text-strong { color: #0F172A; }
            .wmff-text-body { color: #334155; }
            .wmff-text-muted { color: #64748B; }
            </style>
            """,
            unsafe_allow_html=True,
        )


def _svg_img_tag(svg_path: Path, alt: str = "Industrial Hero") -> str:
    if not svg_path.exists():
        return ""
    encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="{alt}" '
        'style="width:100%; border-radius:16px; box-shadow:0 10px 28px rgba(15,23,42,0.12);"/>'
    )


def _risk_badge_html(risk_level: str) -> str:
    cls = {
        "LOW RISK": "risk-low",
        "MEDIUM RISK": "risk-medium",
        "HIGH RISK": "risk-high",
        "CRITICAL RISK": "risk-critical",
    }.get(risk_level, "risk-low")
    return f'<span class="risk-badge {cls}">{risk_level}</span>'


def _render_hero(title: str, subtitle: str, badge: str = PROJECT_CODE) -> None:
    st.markdown(
        f"""
        <div class="wmff-hero">
            <span class="wmff-pill">{badge}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_disclaimer() -> None:
    st.markdown(
        f'<div class="wmff-disclaimer"><strong>Uncertainty &amp; Safety Notice (NFR-02):</strong> {UNCERTAINTY_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def _load_dataset_into_session(dataset_meta: dict[str, Any]) -> pd.DataFrame | None:
    proc_path = dataset_meta.get("processed_path")
    if proc_path and Path(proc_path).exists():
        df = pd.read_csv(proc_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if "fault_date" in df.columns:
            df["fault_date"] = pd.to_datetime(df["fault_date"], errors="coerce")
        ds_id = dataset_meta["id"]
        st.session_state["active_dataset_id"] = ds_id
        st.session_state["active_dataset_meta"] = dataset_meta
        st.session_state["active_df"] = df
        # Load predictions belonging strictly to this dataset (no stale cross-CSV data)
        ds_preds = list_predictions(limit=100, dataset_id=ds_id)
        st.session_state["last_predictions"] = ds_preds
        st.session_state["last_schedule"] = None
        return df
    return None


def _run_full_csv_analysis(
    ds_id: int,
    proc_df: pd.DataFrame,
    user: dict[str, Any],
) -> tuple[list[dict[str, Any]], int, str]:
    """Run live ML prediction, alert generation, and scheduling for a newly uploaded CSV.

    If no trained model exists yet and the CSV has both normal and failure rows,
    trains a baseline + Random Forest automatically so the user immediately sees
    real model outputs for their uploaded CSV.
    """
    status_note = ""
    active_model = get_active_model()

    # Check if we need to auto-train an initial model
    if not active_model:
        try:
            train_res = train_and_compare_models(
                processed_df=proc_df,
                dataset_id=ds_id,
                trained_by=user["username"],
                split_strategy="time_ordered",
                horizon_hours=float(DEFAULT_HORIZON_HOURS),
                model_keys=["usage_age_baseline", "random_forest"],
            )
            active_model = get_active_model()
            status_note = f"Auto-trained {len(train_res)} model(s) on this CSV."
            record_event(
                user,
                action="auto_train_on_upload",
                entity_type="dataset",
                entity_id=str(ds_id),
                details=status_note,
            )
        except Exception as exc:
            status_note = f"Auto-training skipped: {exc}"
            st.session_state["last_predictions"] = []
            st.session_state["last_schedule"] = None
            return [], 0, status_note

    preds: list[dict[str, Any]] = []
    alerts_created = 0
    if active_model:
        try:
            bundle = load_model_bundle(active_model["artifact_path"])
            preds = predict_machines(
                processed_df=proc_df,
                model_bundle=bundle,
                dataset_id=ds_id,
                model_version_id=active_model["id"],
                horizon_hours=float(active_model["horizon_hours"]),
                created_by=user["username"],
                is_replay=False,
                persist=True,
            )
            st.session_state["last_predictions"] = preds
            alerts_created = generate_alerts_from_predictions(preds, dataset_id=ds_id)
            if preds:
                st.session_state["last_schedule"] = build_inspection_schedule(
                    predictions=preds,
                    total_technicians=int(get_setting("default_technicians", str(DEFAULT_TECHNICIANS))),
                    available_hours=float(get_setting("default_tech_hours", str(DEFAULT_TECH_HOURS))),
                    inspection_duration_hours=float(get_setting("default_insp_duration", str(DEFAULT_INSPECTION_DURATION))),
                )
        except Exception as exc:
            status_note = f"Prediction step notice: {exc}"

    return preds, alerts_created, status_note


def _render_uploaded_csv_breakdown(
    ds_id: int,
    proc_df: pd.DataFrame,
    ds_name: str,
    dark: bool,
    key_prefix: str = "csv",
) -> None:
    """Display complete live breakdown (Faults, EDA, Failure Risk, Alerts, Maintenance) for a CSV."""
    st.markdown(f'<div class="wmff-section-title" style="margin-top:0.8rem;">Live Analysis — {ds_name} (#{ds_id})</div>', unsafe_allow_html=True)

    summary = compute_eda_summary(proc_df)
    preds = list_predictions(limit=100, dataset_id=ds_id)
    ds_alerts = list_alerts(dataset_id=ds_id, limit=100)
    maint_df = summarize_maintenance_history(proc_df)

    m = st.columns(5)
    m[0].metric("Machines", summary["total_machines"])
    m[1].metric("Faults Found", summary["failure_records"])
    m[2].metric("Maintenance Events", summary["maintenance_events"])
    m[3].metric("Predictions", len(preds))
    m[4].metric("Alerts Created", len(ds_alerts))

    t_faults, t_eda, t_risk, t_alerts, t_maint = st.tabs(
        ["Faults Found", "EDA Charts", "Failure Risk", "Alerts", "Maintenance"]
    )

    with t_faults:
        if "failure_event" in proc_df.columns:
            fault_rows = proc_df[proc_df["failure_event"] == 1].copy()
        else:
            fault_rows = proc_df[pd.to_datetime(proc_df["fault_date"], errors="coerce").notna()].copy()

        if fault_rows.empty:
            st.info("No failure events (`fault_date`) were recorded in this CSV. Machines will be flagged as limited history (AT-02).")
        else:
            st.caption(f"Showing **{len(fault_rows)}** recorded fault row(s) across **{fault_rows['machine_id'].nunique()}** machine(s) in this CSV.")
            show_cols = [c for c in ["machine_id", "timestamp", "operating_hours", "temperature", "vibration", "load", "fault_date"] if c in fault_rows.columns]
            st.dataframe(fault_rows[show_cols].sort_values("timestamp", ascending=False), width="stretch", hide_index=True)

    with t_eda:
        ec1, ec2 = st.columns(2, gap="medium")
        with ec1:
            st.plotly_chart(
                plot_metric_vs_failure(proc_df, "temperature", "Temperature", dark=dark),
                width="stretch",
                key=f"{key_prefix}_temp_{ds_id}",
            )
        with ec2:
            st.plotly_chart(
                plot_metric_vs_failure(proc_df, "vibration", "Vibration", dark=dark),
                width="stretch",
                key=f"{key_prefix}_vib_{ds_id}",
            )
        ec3, ec4 = st.columns(2, gap="medium")
        with ec3:
            st.plotly_chart(
                plot_machine_failures(proc_df, dark=dark),
                width="stretch",
                key=f"{key_prefix}_mfail_{ds_id}",
            )
        with ec4:
            st.plotly_chart(
                plot_correlation_heatmap(proc_df, dark=dark),
                width="stretch",
                key=f"{key_prefix}_corr_{ds_id}",
            )

    with t_risk:
        if not preds:
            st.info("No predictions generated yet for this CSV. Train a model in **Model Lab** or click **Failure Risk → Run Predictions**.")
        else:
            seen_m: set[str] = set()
            for p in preds:
                mid = str(p["machine_id"])
                if mid in seen_m:
                    continue
                seen_m.add(mid)
                eff_risk = p.get("human_override_risk") or p["risk_level"]
                factors = " · ".join(f["label"] for f in p.get("top_factors", []))
                st.markdown(
                    f"""
                    <div class="wmff-card" style="padding:0.8rem 1rem;margin-bottom:0.45rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong class="wmff-text-strong">MACHINE {mid}</strong>
                            {_risk_badge_html(eff_risk)}
                        </div>
                        <div class="wmff-text-body" style="font-size:0.83rem;margin-top:0.3rem;">
                            <b>Risk Probability:</b> {p['failure_probability']*100:.1f}% ·
                            <b>Horizon:</b> {p['horizon_hours']:.0f}h ·
                            <b>Factors:</b> {factors or 'See details'}<br/>
                            <b>Action:</b> {p['recommended_action']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with t_alerts:
        if not ds_alerts:
            st.success("No HIGH or CRITICAL risk alerts triggered for this CSV.")
        else:
            for a in ds_alerts:
                st.markdown(
                    f"""
                    <div class="wmff-card" style="padding:0.75rem 0.95rem;margin-bottom:0.45rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong class="wmff-text-strong">{a['alert_code']} · {a['machine_id']}</strong>
                            <div>{_risk_badge_html(a['risk_level'])} &nbsp;<span class="wmff-pill">{a['status'].upper()}</span></div>
                        </div>
                        <div class="wmff-text-muted" style="font-size:0.8rem;margin-top:0.25rem;">
                            Risk: <b>{a['failure_probability']*100:.1f}%</b> · {a['recommended_action']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with t_maint:
        if maint_df.empty:
            st.info("No maintenance reset events (`maintenance_event = 1`) found in this CSV.")
        else:
            st.dataframe(maint_df, width="stretch", hide_index=True)
            m_choices = sorted(proc_df["machine_id"].unique().tolist())
            pick_m = st.selectbox("Inspect Vibration Reset Trace", options=m_choices, key=f"{key_prefix}_maint_pick_{ds_id}")
            st.plotly_chart(
                plot_maintenance_vibration_trace(proc_df, pick_m, dark=dark),
                width="stretch",
                key=f"{key_prefix}_maint_chart_{ds_id}_{pick_m}",
            )


def _ensure_active_dataset() -> pd.DataFrame | None:
    if st.session_state.get("active_df") is not None:
        return st.session_state["active_df"]
    datasets = list_datasets()
    if datasets:
        return _load_dataset_into_session(datasets[0])
    return None


def _load_sample_demo_dataset(user: dict[str, Any]) -> None:
    sample_path = SAMPLE_DATA_DIR / "workshop_demo_synthetic.csv"
    if not sample_path.exists():
        st.error("Sample demonstration CSV not found at data/sample/workshop_demo_synthetic.csv.")
        return
    raw_bytes = sample_path.read_bytes()
    raw_df = pd.read_csv(sample_path)
    mapping = {c: c for c in REQUIRED_COLUMNS}
    ds_id, proc_df, _ = save_raw_and_processed_dataset(
        raw_bytes=raw_bytes,
        raw_df=raw_df,
        mapping=mapping,
        dataset_name="Workshop Demo Fleet (Synthetic)",
        source_type="synthetic_demo",
        source_note=(
            "Clearly labeled SYNTHETIC demonstration telemetry generated for platform testing, "
            "acceptance tests (AT-01/AT-02/AT-03), and walkthroughs. "
            "NOT real industrial factory data."
        ),
        uploaded_by=user["username"],
    )
    meta = next((d for d in list_datasets() if d["id"] == ds_id), None)
    st.session_state["active_dataset_id"] = ds_id
    st.session_state["active_dataset_meta"] = meta
    st.session_state["active_df"] = proc_df
    record_event(
        user,
        action="load_synthetic_demo",
        entity_type="dataset",
        entity_id=str(ds_id),
        details="Loaded documented synthetic demonstration dataset",
    )


def _chart_layout(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    dark = _is_dark()
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            x=0.01,
            xanchor="left",
            font=dict(size=14, color="#F1F5F9" if dark else "#0F172A", family="Inter, Segoe UI, sans-serif"),
        ),
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1" if dark else "#334155", family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=40, r=20, t=54, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# AUTHENTICATION VIEWS
# ---------------------------------------------------------------------------
def render_auth_page() -> None:
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.22, 1.0], gap="large")

    with left:
        hero_svg = _svg_img_tag(IMAGES_DIR / "hero_industrial.svg", "Workshop Predictive Maintenance")
        st.markdown(hero_svg, unsafe_allow_html=True)
        st.markdown(
            """
            <div class="wmff-feature-grid">
                <div class="wmff-feature-item">
                    <div class="wmff-feature-title">Leakage-Free ML Lab</div>
                    <div class="wmff-feature-desc">Usage-Age Baseline, Logistic Regression, Random Forest &amp; Gradient Boosting with time-ordered / machine-held-out splits.</div>
                </div>
                <div class="wmff-feature-item">
                    <div class="wmff-feature-title">Maintenance Reset Aware</div>
                    <div class="wmff-feature-desc">Detects maintenance boundaries and resets rolling vibration baselines automatically (AT-01).</div>
                </div>
                <div class="wmff-feature-item">
                    <div class="wmff-feature-title">Honest Uncertainty</div>
                    <div class="wmff-feature-desc">Flags new machines without failure history and communicates probabilistic limits clearly (AT-02, NFR-02).</div>
                </div>
                <div class="wmff-feature-item">
                    <div class="wmff-feature-title">Capacity-Aware Scheduling</div>
                    <div class="wmff-feature-desc">Allocates limited technician hours and reports unscheduled high-risk trade-offs (AT-03, CP-4).</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="wmff-login-hero">
                <span class="wmff-pill">Secure Access</span>
                <h2 class="wmff-text-strong" style="margin:0.45rem 0 0.2rem 0; font-size:1.38rem; font-weight:800;">Sign in to your workspace</h2>
                <p class="wmff-text-muted" style="margin:0; font-size:0.86rem;">Access role-based machine health monitoring, ML evaluation, and inspection scheduling.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not has_admin_account():
            st.warning(
                "No admin account exists yet. Set `WMFF_ADMIN_PASSWORD` in your environment "
                "or use the one-time **Initial Admin Setup** section below."
            )

        tabs = st.tabs(["Sign In", "Register", "Forgot Password"])

        with tabs[0]:
            with st.form("login_form"):
                identifier = st.text_input("Username or Email", placeholder="admin or engineer@workshop.local")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", width="stretch")
            if submitted:
                user = authenticate_user(identifier, password)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error("Invalid credentials or inactive account.")

        with tabs[1]:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name", placeholder="Alex Kumar")
                reg_user = st.text_input("Username", placeholder="alex.kumar")
                reg_email = st.text_input("Email", placeholder="alex@workshop.local")
                reg_pw = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                reg_pw2 = st.text_input("Confirm Password", type="password")
                reg_btn = st.form_submit_button("Create User Account", width="stretch")
            if reg_btn:
                if reg_pw != reg_pw2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        created = register_user(reg_user, reg_email, reg_pw, full_name=reg_name, role="user")
                        st.success(f"Account '{created['username']}' created! You can now sign in.")
                    except ValueError as exc:
                        st.error(str(exc))

        with tabs[2]:
            with st.form("forgot_form"):
                fp_email = st.text_input("Registered Email", placeholder="engineer@workshop.local")
                fp_btn = st.form_submit_button("Request Password Reset", width="stretch")
            if fp_btn:
                ok, msg = request_password_reset(fp_email)
                if ok:
                    st.info(msg)
                else:
                    st.error(msg)

        if not has_admin_account():
            with st.expander("Initial Admin Setup (first-time local launch)"):
                st.caption("Creates the first administrator account securely with PBKDF2-HMAC-SHA256 hashing.")
                with st.form("bootstrap_admin_form"):
                    a_user = st.text_input("Admin Username", value="admin")
                    a_email = st.text_input("Admin Email", value="admin@workshop.local")
                    a_pw = st.text_input("Admin Password (min 6 chars)", type="password")
                    a_btn = st.form_submit_button("Initialize Admin Account", width="stretch")
                if a_btn:
                    try:
                        register_user(a_user, a_email, a_pw, full_name="Workshop Administrator", role="admin")
                        st.success("Initial admin account created! Please sign in above.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))


# ---------------------------------------------------------------------------
# PAGE: DASHBOARD
# ---------------------------------------------------------------------------
def page_dashboard(user: dict[str, Any]) -> None:
    _render_hero(
        f"Welcome back, {user['full_name']}",
        "Fleet health overview, failure risk distribution, active ML model status, and recent predictive alerts.",
        badge=f"{user['role'].upper()} · {PROJECT_CODE}",
    )
    _render_disclaimer()

    df = _ensure_active_dataset()
    if df is None or df.empty:
        st.markdown(
            """
            <div class="wmff-card" style="text-align:center; padding:2.2rem 1.5rem;">
                <div class="wmff-text-strong" style="font-size:1.15rem;font-weight:700;">No Active Dataset Loaded</div>
                <div class="wmff-text-muted" style="font-size:0.88rem;margin-top:0.35rem;">
                    Upload a real CSV dataset in <b>Dataset Upload</b> or load the documented synthetic demonstration dataset to explore all analytics modules.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns([1, 1.5, 1])
        with c2:
            if st.button("Load Documented Synthetic Demo Dataset", type="primary", width="stretch"):
                _load_sample_demo_dataset(user)
                st.rerun()
            st.caption("Explicitly tagged `synthetic_demo` — NOT real industrial factory data.")
        return

    meta = st.session_state.get("active_dataset_meta") or {}
    if meta.get("source_type") == "synthetic_demo":
        st.info("Active dataset: **Synthetic Demonstration Data** (`synthetic_demo`). Upload a real or public benchmark CSV (e.g., AI4I 2020) for real industrial analysis.")

    dark = _is_dark()
    active_ds_id = st.session_state.get("active_dataset_id")
    summary = compute_eda_summary(df)
    preds = st.session_state.get("last_predictions") or list_predictions(limit=100, dataset_id=active_ds_id)
    latest_by_machine: dict[str, dict[str, Any]] = {}
    for p in preds:
        mid = str(p["machine_id"])
        if mid not in latest_by_machine:
            latest_by_machine[mid] = p
    m_preds = list(latest_by_machine.values())

    high_cnt = sum(1 for p in m_preds if (p.get("human_override_risk") or p.get("risk_level")) == "HIGH RISK")
    crit_cnt = sum(1 for p in m_preds if (p.get("human_override_risk") or p.get("risk_level")) == "CRITICAL RISK")
    healthy_cnt = max(0, summary["total_machines"] - high_cnt - crit_cnt)
    open_alerts = len(list_alerts(status_filter="open", dataset_id=active_ds_id))
    sched = st.session_state.get("last_schedule")
    pending_insp = sched["pending_count"] if sched else 0
    tech_count = int(get_setting("default_technicians", str(DEFAULT_TECHNICIANS)))

    st.markdown(
        f"""
        <div class="wmff-kpi-grid">
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">Total Machines</span><span class="wmff-kpi-dot dot-blue"></span></div>
                <div class="wmff-kpi-value">{summary['total_machines']}</div>
                <div class="wmff-kpi-sub">{summary['total_records']} telemetry records</div>
            </div>
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">Healthy / Routine</span><span class="wmff-kpi-dot dot-green"></span></div>
                <div class="wmff-kpi-value">{healthy_cnt}</div>
                <div class="wmff-kpi-sub">Low or medium risk</div>
            </div>
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">High Risk</span><span class="wmff-kpi-dot dot-orange"></span></div>
                <div class="wmff-kpi-value">{high_cnt}</div>
                <div class="wmff-kpi-sub">Queue for inspection</div>
            </div>
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">Critical Risk</span><span class="wmff-kpi-dot dot-red"></span></div>
                <div class="wmff-kpi-value">{crit_cnt}</div>
                <div class="wmff-kpi-sub">Immediate review</div>
            </div>
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">Failure Events</span><span class="wmff-kpi-dot dot-red"></span></div>
                <div class="wmff-kpi-value">{summary['failure_records']}</div>
                <div class="wmff-kpi-sub">{summary['maintenance_events']} maintenance resets</div>
            </div>
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">Open Alerts</span><span class="wmff-kpi-dot dot-cyan"></span></div>
                <div class="wmff-kpi-value">{open_alerts}</div>
                <div class="wmff-kpi-sub">{pending_insp} unscheduled</div>
            </div>
            <div class="wmff-kpi-card">
                <div class="wmff-kpi-top"><span class="wmff-kpi-label">Technicians</span><span class="wmff-kpi-dot dot-blue"></span></div>
                <div class="wmff-kpi-value">{tech_count}</div>
                <div class="wmff-kpi-sub">Configured capacity</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive Quick Navigation Strip
    qa_cols = st.columns([1, 1, 1, 1, 1, 1.5])
    if qa_cols[0].button("📁 Upload CSV", key="qa_upload", width="stretch"):
        st.session_state["current_page"] = "Dataset Upload"
        st.rerun()
    if qa_cols[1].button("📈 Explore EDA", key="qa_eda", width="stretch"):
        st.session_state["current_page"] = "EDA & Insights"
        st.rerun()
    if qa_cols[2].button("🔮 Predict Risk", key="qa_pred", width="stretch"):
        st.session_state["current_page"] = "Failure Prediction"
        st.rerun()
    if qa_cols[3].button("🚨 Alerts", key="qa_alerts", width="stretch"):
        st.session_state["current_page"] = "Alerts Center"
        st.rerun()
    if qa_cols[4].button("📄 Reports", key="qa_reports", width="stretch"):
        st.session_state["current_page"] = "Reports"
        st.rerun()
    with qa_cols[5]:
        machines_list = sorted(df["machine_id"].unique().tolist())
        mc1, mc2 = st.columns([1.4, 1])
        picked_m = mc1.selectbox("Inspect", options=machines_list, label_visibility="collapsed", key="dash_pick_m")
        if mc2.button("Trace →", key="dash_go_maint", type="primary", width="stretch"):
            st.session_state["selected_machine_inspect"] = picked_m
            st.session_state["current_page"] = "Maintenance History"
            st.rerun()

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.45, 1.0], gap="medium")
    with c1:
        st.plotly_chart(plot_failure_trend_over_time(df, dark=dark), width="stretch", key="dash_trend")
    with c2:
        st.plotly_chart(plot_machine_health_distribution(df, dark=dark), width="stretch", key="dash_health")

    c3, c4 = st.columns([1.35, 1.0], gap="medium")
    with c3:
        st.plotly_chart(plot_machine_failures(df, dark=dark), width="stretch", key="dash_machine_failures")
    with c4:
        st.markdown('<div class="wmff-section-title">Active Model &amp; Recent Alerts</div>', unsafe_allow_html=True)
        active_model = get_active_model()
        if active_model:
            mt = active_model["metrics"]
            st.markdown(
                f"""
                <div class="wmff-card">
                    <span class="wmff-pill">Active Model</span>
                    <div class="wmff-text-strong" style="font-size:1.12rem;font-weight:800;margin-top:0.4rem;">{active_model['model_name']}</div>
                    <div class="wmff-text-muted" style="font-size:0.82rem;margin-top:0.25rem;line-height:1.55;">
                        Split: <b>{active_model['split_strategy']}</b> · Horizon: <b>{active_model['horizon_hours']:.0f}h</b><br/>
                        F1 Score: <b>{mt.get('f1', 0):.3f}</b> · Event Recall: <b>{mt.get('event_level_recall', 0):.3f}</b> · FA/day: <b>{mt.get('false_alarms_per_day', 0):.2f}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No trained model yet. Admins can train models in **Model Lab**.")

        recent_alerts = list_alerts(dataset_id=active_ds_id, limit=3)
        if recent_alerts:
            for a in recent_alerts:
                st.markdown(
                    f"""
                    <div class="wmff-card" style="padding:0.7rem 0.95rem;margin-bottom:0.42rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong class="wmff-text-strong" style="font-size:0.86rem;">{a['machine_id']} · {a['alert_code']}</strong>
                            {_risk_badge_html(a['risk_level'])}
                        </div>
                        <div class="wmff-text-muted" style="font-size:0.76rem;margin-top:0.2rem;">
                            Status: <b>{a['status'].title()}</b> · Probability: <b>{a['failure_probability']*100:.1f}%</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if st.button("Open Alerts Center →", key="dash_open_alerts", width="stretch"):
                st.session_state["current_page"] = "Alerts Center"
                st.rerun()
        else:
            st.caption("No alerts yet. Run Failure Prediction to generate actionable alerts.")


# ---------------------------------------------------------------------------
# PAGE: DATASET UPLOAD
# ---------------------------------------------------------------------------
def page_dataset_upload(user: dict[str, Any]) -> None:
    _render_hero(
        "CSV Dataset Upload & Quality Audit",
        "Upload real operational CSV datasets, map flexible column names, inspect quality metrics, and preserve untouched raw data separately from processed data.",
    )
    tab_upload, tab_history = st.tabs(["Upload New CSV", "Dataset History & Active Selection"])

    with tab_upload:
        col_src1, col_src2 = st.columns(2, gap="medium")
        with col_src1:
            ds_name = st.text_input("Dataset Name", value="Workshop Telemetry Upload")
            source_type = st.selectbox(
                "Source Classification",
                options=["user_uploaded", "public_benchmark", "synthetic_demo"],
                format_func=lambda x: {
                    "user_uploaded": "User-Uploaded Industrial Data",
                    "public_benchmark": "Public Benchmark Dataset (e.g., AI4I 2020)",
                    "synthetic_demo": "Synthetic Demonstration Data",
                }[x],
            )
        with col_src2:
            source_note = st.text_area(
                "Provenance / Licensing Note",
                placeholder="Describe dataset origin, sensor units, and collection period...",
                height=108,
            )

        uploaded = st.file_uploader("Drop your CSV file here", type=["csv"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                raw_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Unable to parse CSV: {exc}")
                return

            st.subheader("1. Raw Dataset Preview (Untouched)")
            st.dataframe(raw_df.head(10), width="stretch")
            st.caption(f"Detected **{len(raw_df)}** rows and **{len(raw_df.columns)}** columns.")

            st.subheader("2. Column Mapping")
            suggested = suggest_column_mapping(raw_df.columns.tolist())
            options = ["— None —"] + raw_df.columns.tolist()
            mapping: dict[str, str | None] = {}
            map_cols = st.columns(3)
            for idx, req in enumerate(REQUIRED_COLUMNS):
                with map_cols[idx % 3]:
                    default_src = suggested.get(req)
                    default_idx = options.index(default_src) if default_src in options else 0
                    chosen = st.selectbox(f"`{req}`", options=options, index=default_idx, key=f"map_{req}")
                    mapping[req] = None if chosen == "— None —" else chosen

            if st.button("Validate, Clean & Analyze CSV", type="primary", width="stretch"):
                try:
                    with st.spinner("Cleaning CSV, running ML risk analysis, detecting faults & generating alerts..."):
                        ds_id, proc_df, report = save_raw_and_processed_dataset(
                            raw_bytes=raw_bytes,
                            raw_df=raw_df,
                            mapping=mapping,
                            dataset_name=ds_name,
                            source_type=source_type,
                            source_note=source_note,
                            uploaded_by=user["username"],
                        )
                        meta = next((d for d in list_datasets() if d["id"] == ds_id), None)
                        st.session_state["active_dataset_id"] = ds_id
                        st.session_state["active_dataset_meta"] = meta
                        st.session_state["active_df"] = proc_df
                        preds, alerts_created, note = _run_full_csv_analysis(ds_id, proc_df, user)
                        record_event(
                            user,
                            action="dataset_uploaded",
                            entity_type="dataset",
                            entity_id=str(ds_id),
                            details=f"Uploaded '{ds_name}' ({source_type}), {report['cleaned_rows']} clean rows, {alerts_created} alerts",
                        )
                    st.success(
                        f"Analyzed CSV #{ds_id} (**{ds_name}**): {report['cleaned_rows']} clean rows, "
                        f"{report['failure_events']} fault(s), {report['maintenance_events']} maintenance event(s), "
                        f"{len(preds)} risk prediction(s), and {alerts_created} alert(s) generated!"
                    )
                    if note:
                        st.info(note)
                    dq_md = generate_data_quality_markdown(report, ds_name, source_type)
                    with st.expander("View Data Quality Report"):
                        st.markdown(dq_md)
                        st.download_button(
                            "Download Data Quality Report (.md)",
                            data=dq_md.encode("utf-8"),
                            file_name=f"data_quality_report_{ds_id}.md",
                            mime="text/markdown",
                        )
                    _render_uploaded_csv_breakdown(ds_id, proc_df, ds_name, dark=_is_dark(), key_prefix="upload")
                except Exception as exc:
                    st.error(f"Validation/cleaning failed: {exc}")

    with tab_history:
        datasets = list_datasets()
        if not datasets:
            st.info("No datasets uploaded yet.")
            if st.button("Load Documented Synthetic Demo Dataset", type="primary"):
                _load_sample_demo_dataset(user)
                st.rerun()
        else:
            active_id = st.session_state.get("active_dataset_id")
            ds_table = pd.DataFrame(
                [
                    {
                        "Active": "● ACTIVE" if d["id"] == active_id else "",
                        "ID": d["id"],
                        "CSV Name": d["name"],
                        "Source Type": d["source_type"],
                        "Rows": d["row_count"],
                        "Machines": d["machine_count"],
                        "Faults": d["failure_count"],
                        "Uploaded By": d["uploaded_by"],
                        "Uploaded At": d["uploaded_at"],
                    }
                    for d in datasets
                ]
            )
            st.dataframe(ds_table, width="stretch", hide_index=True)

            hc1, hc2, hc3 = st.columns([2.4, 1.1, 1.1])
            chosen_id = hc1.selectbox(
                "Choose Uploaded CSV from History",
                options=[d["id"] for d in datasets],
                format_func=lambda i: next(
                    f"#{d['id']} — {d['name']} ({d['failure_count']} faults · {d['uploaded_at'][:10]})"
                    for d in datasets
                    if d["id"] == i
                ),
            )
            target_meta = next(d for d in datasets if d["id"] == chosen_id)
            if hc2.button("Activate CSV", type="primary", width="stretch"):
                _load_dataset_into_session(target_meta)
                st.success(f"Activated CSV #{chosen_id}: {target_meta['name']}")
                st.rerun()
            if hc3.button("Re-Run Analysis", width="stretch"):
                loaded_df = _load_dataset_into_session(target_meta)
                if loaded_df is not None:
                    preds, alerts_created, note = _run_full_csv_analysis(chosen_id, loaded_df, user)
                    st.success(f"Re-analyzed CSV #{chosen_id}: {len(preds)} prediction(s), {alerts_created} alert(s).")
                    if note:
                        st.info(note)

            # Inline full breakdown of the selected historical CSV
            proc_path = target_meta.get("processed_path")
            if proc_path and Path(proc_path).exists():
                hist_df = pd.read_csv(proc_path)
                hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"], errors="coerce")
                if "fault_date" in hist_df.columns:
                    hist_df["fault_date"] = pd.to_datetime(hist_df["fault_date"], errors="coerce")
                _render_uploaded_csv_breakdown(chosen_id, hist_df, target_meta["name"], dark=_is_dark(), key_prefix="history")


# ---------------------------------------------------------------------------
# PAGE: EDA & INSIGHTS
# ---------------------------------------------------------------------------
def page_eda(user: dict[str, Any]) -> None:
    _render_hero(
        "Exploratory Data Analysis & Event Timeline",
        "Inspect sensor distributions, correlations, maintenance events, and right-censoring timelines (CP-1) before modeling.",
    )
    df = _ensure_active_dataset()
    if df is None or df.empty:
        st.info("Load or upload a dataset first.")
        return

    dark = _is_dark()
    s = compute_eda_summary(df)
    k = st.columns(6)
    k[0].metric("Machines", s["total_machines"])
    k[1].metric("Records", s["total_records"])
    k[2].metric("Failures", s["failure_records"])
    k[3].metric("Normal", s["normal_records"])
    k[4].metric("Maintenance", s["maintenance_events"])
    k[5].metric("Censored", s["censored_records"])

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(plot_metric_vs_failure(df, "temperature", "Temperature", dark=dark), width="stretch", key="eda_temp")
    with c2:
        st.plotly_chart(plot_metric_vs_failure(df, "vibration", "Vibration", dark=dark), width="stretch", key="eda_vib")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.plotly_chart(plot_metric_vs_failure(df, "operating_hours", "Operating Hours", dark=dark), width="stretch", key="eda_hours")
    with c4:
        st.plotly_chart(plot_metric_vs_failure(df, "load", "Machine Load", dark=dark), width="stretch", key="eda_load")

    c5, c6 = st.columns(2, gap="medium")
    with c5:
        st.plotly_chart(plot_machine_failures(df, dark=dark), width="stretch", key="eda_mfail")
    with c6:
        st.plotly_chart(plot_correlation_heatmap(df, dark=dark), width="stretch", key="eda_corr")

    st.plotly_chart(plot_failure_trend_over_time(df, dark=dark), width="stretch", key="eda_trend")
    st.plotly_chart(plot_event_timeline_censoring(df, dark=dark), width="stretch", key="eda_timeline")

    with st.expander("Preview Processed Data Table & Summary Statistics"):
        st.dataframe(df.describe(include="all").T.round(3).astype(str), width="stretch")
        st.dataframe(df.head(30), width="stretch")


# ---------------------------------------------------------------------------
# PAGE: MODEL LAB (ADMIN ONLY)
# ---------------------------------------------------------------------------
def page_model_lab(user: dict[str, Any]) -> None:
    _render_hero(
        "Model Training, Leakage Audit & Comparison",
        "Train real ML pipelines with time-ordered or machine-held-out validation. Compare event-level recall, lead time, and false alarms per day against the Usage-Age Baseline (CP-2 & CP-3).",
        badge="ADMIN · MODEL LAB",
    )
    df = _ensure_active_dataset()
    if df is None or df.empty:
        st.info("Load or upload a dataset first.")
        return

    audit_info = inspect_leakage_audit(df)
    st.markdown(
        f"""
        <div class="wmff-card" style="border-left:4px solid #059669;">
            <div class="wmff-text-strong" style="font-weight:700;font-size:0.9rem;">
                CP-2 · Automated Leakage Prevention Audit &nbsp;<span class="risk-badge risk-low">{audit_info['status']}</span>
            </div>
            <div class="wmff-text-muted" style="font-size:0.83rem;margin-top:0.28rem;">
                Features: <b>{audit_info['feature_count']}</b> ·
                <code>fault_date</code> excluded: <b>{audit_info['fault_date_excluded']}</b> ·
                Post-fault rows excluded: <b>{audit_info['post_fault_rows_detected']}</b> ·
                Maintenance cycle isolation: <b>{audit_info['maintenance_cycle_isolation']}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    split_strategy = c1.selectbox(
        "Validation Split Strategy",
        options=["time_ordered", "machine_held_out"],
        format_func=lambda x: "Time-Ordered (No Leakage)" if x == "time_ordered" else "Machine Held-Out",
    )
    horizon = c2.number_input("Prediction Horizon (hours)", min_value=6, max_value=500, value=DEFAULT_HORIZON_HOURS, step=6)
    test_frac = c3.slider("Test Fraction", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
    threshold = c4.slider("Decision Threshold", min_value=0.15, max_value=0.85, value=0.50, step=0.05)

    model_choices = st.multiselect(
        "Models to Train & Compare",
        options=["usage_age_baseline", "logistic_regression", "random_forest", "gradient_boosting"],
        default=["usage_age_baseline", "logistic_regression", "random_forest", "gradient_boosting"],
        format_func=lambda k: {
            "usage_age_baseline": "Model 1: Usage-Age Baseline",
            "logistic_regression": "Model 2a: Logistic Regression",
            "random_forest": "Model 2b: Random Forest",
            "gradient_boosting": "Model 3: Gradient Boosting",
        }[k],
    )

    if st.button("Train & Evaluate Selected Models", type="primary", width="stretch"):
        if not model_choices:
            st.error("Select at least one model.")
        else:
            with st.spinner("Training scikit-learn pipelines & computing event-level metrics..."):
                try:
                    results = train_and_compare_models(
                        processed_df=df,
                        dataset_id=st.session_state.get("active_dataset_id"),
                        trained_by=user["username"],
                        split_strategy=split_strategy,
                        horizon_hours=float(horizon),
                        test_fraction=float(test_frac),
                        threshold=float(threshold),
                        model_keys=model_choices,
                    )
                    record_event(
                        user,
                        action="models_trained",
                        entity_type="model_version",
                        entity_id=",".join(str(r["id"]) for r in results),
                        details=f"Trained {len(results)} models ({split_strategy}, horizon={horizon}h)",
                    )
                    st.success(f"Trained and persisted {len(results)} Joblib model artifact(s). Best non-baseline model activated.")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    versions = list_model_versions()
    if not versions:
        st.info("No trained models saved yet. Click **Train & Evaluate Selected Models** above.")
        return

    st.markdown('<div class="wmff-section-title" style="margin-top:0.9rem;">Model Version Comparison (CP-3)</div>', unsafe_allow_html=True)
    comp_rows = [
        {
            "ID": mv["id"],
            "Active": "Active" if mv["is_active"] else "",
            "Model": mv["model_name"],
            "Split": mv["split_strategy"],
            "Horizon (h)": mv["horizon_hours"],
            "Accuracy": mv["metrics"].get("accuracy"),
            "Precision": mv["metrics"].get("precision"),
            "Recall": mv["metrics"].get("recall"),
            "F1 Score": mv["metrics"].get("f1"),
            "ROC-AUC": mv["metrics"].get("roc_auc"),
            "Event Recall": mv["metrics"].get("event_level_recall"),
            "False Alarms/Day": mv["metrics"].get("false_alarms_per_day"),
            "Avg Lead (h)": mv["metrics"].get("avg_lead_time_hours"),
        }
        for mv in versions
    ]
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    c_sel, c_btn = st.columns([3.2, 1])
    chosen_mv = c_sel.selectbox(
        "Inspect Model Version",
        options=[mv["id"] for mv in versions],
        format_func=lambda i: next(
            f"#{mv['id']} · {mv['model_name']} ({mv['split_strategy']}, F1={mv['metrics'].get('f1', 0):.3f})"
            for mv in versions
            if mv["id"] == i
        ),
    )
    if c_btn.button("Set Active Model", type="primary", width="stretch"):
        set_active_model(chosen_mv)
        record_event(user, "set_active_model", "model_version", str(chosen_mv), "Updated active prediction model")
        st.success(f"Model version #{chosen_mv} is now active.")
        st.rerun()

    selected = next(mv for mv in versions if mv["id"] == chosen_mv)
    mt = selected["metrics"]
    col_cm, col_fi = st.columns(2, gap="medium")
    dark = _is_dark()
    with col_cm:
        cm = np.array(mt.get("confusion_matrix", [[0, 0], [0, 0]]))
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred Normal", "Pred Failure"],
                y=["Actual Normal", "Actual Failure"],
                text=cm,
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=18),
                colorscale=[[0.0, "#EFF6FF" if not dark else "#1E293B"], [1.0, "#2563EB"]],
                xgap=4,
                ygap=4,
                showscale=False,
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(_chart_layout(fig_cm, f"Confusion Matrix — {selected['model_name']}", height=350), width="stretch", key=f"ml_cm_{chosen_mv}")
    with col_fi:
        fi = mt.get("feature_importances", {})
        if fi:
            fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"]).sort_values("Importance").tail(10)
            fig_fi = go.Figure(
                go.Bar(
                    x=fi_df["Importance"],
                    y=fi_df["Feature"],
                    orientation="h",
                    marker=dict(color="#2563EB", cornerradius=5),
                    text=fi_df["Importance"].map(lambda v: f"{v:.3f}"),
                    textposition="outside",
                )
            )
            st.plotly_chart(_chart_layout(fig_fi, f"Top Feature Importance — {selected['model_name']}", height=350), width="stretch", key=f"ml_fi_{chosen_mv}")


# ---------------------------------------------------------------------------
# PAGE: FAILURE PREDICTION
# ---------------------------------------------------------------------------
def page_failure_prediction(user: dict[str, Any]) -> None:
    _render_hero(
        "Failure Risk Prediction & Uncertainty View",
        "Run real inference on the active fleet or upload a new machine trace CSV (CP-5 / AT-02) with honest uncertainty communication and human override controls (NFR-03).",
    )
    _render_disclaimer()

    active_model = get_active_model()
    if not active_model:
        st.warning("No trained model is currently active. An administrator must train a model in **Model Lab** first.")
        return

    df = _ensure_active_dataset()
    source_tab1, source_tab2 = st.tabs(["Predict from Active Dataset", "Upload New Machine Trace CSV (AT-02 / CP-5)"])

    with source_tab1:
        if df is None or df.empty:
            st.info("No active dataset loaded.")
        else:
            all_machines = sorted(df["machine_id"].unique().tolist())
            selected_machines = st.multiselect("Select Machines", options=all_machines, default=all_machines)
            horizon_in = st.number_input(
                "Prediction Horizon (operating hours)",
                min_value=6,
                max_value=500,
                value=int(active_model["horizon_hours"]),
                step=6,
            )
            auto_alerts = st.checkbox("Automatically generate alerts for HIGH & CRITICAL risk machines", value=True)
            replay_flag = bool(st.session_state.get("replay_mode", False))

            if st.button("Run Failure Risk Predictions", type="primary", width="stretch"):
                try:
                    bundle = load_model_bundle(active_model["artifact_path"])
                    preds = predict_machines(
                        processed_df=df,
                        model_bundle=bundle,
                        dataset_id=st.session_state.get("active_dataset_id"),
                        model_version_id=active_model["id"],
                        machine_ids=selected_machines or all_machines,
                        horizon_hours=float(horizon_in),
                        created_by=user["username"],
                        is_replay=replay_flag,
                        persist=True,
                    )
                    st.session_state["last_predictions"] = preds
                    if auto_alerts and not replay_flag:
                        created_cnt = generate_alerts_from_predictions(
                            preds,
                            dataset_id=st.session_state.get("active_dataset_id"),
                        )
                        if created_cnt:
                            st.info(f"Created {created_cnt} actionable alert(s) in Alerts Center.")
                    record_event(
                        user,
                        action="predictions_generated",
                        entity_type="prediction",
                        entity_id=f"{len(preds)}_machines",
                        details=f"Model {active_model['model_name']}, horizon={horizon_in}h, replay={replay_flag}",
                        is_replay=replay_flag,
                    )
                    st.success(f"Generated {len(preds)} probabilistic failure risk prediction(s).")
                except Exception as exc:
                    st.error(f"Prediction error: {exc}")

    with source_tab2:
        st.caption("Supply a new machine trace CSV to test AT-02 (machines with no failure history show explicit applicability limitations).")
        trace_file = st.file_uploader("Upload New Machine Trace CSV", type=["csv"], key="trace_csv")
        if trace_file is not None:
            try:
                raw_trace = pd.read_csv(trace_file)
                clean_trace, _ = clean_dataset(raw_trace)
                st.dataframe(clean_trace.head(10), width="stretch")
                if st.button("Score Uploaded Trace", type="primary"):
                    bundle = load_model_bundle(active_model["artifact_path"])
                    preds = predict_machines(
                        processed_df=clean_trace,
                        model_bundle=bundle,
                        model_version_id=active_model["id"],
                        horizon_hours=float(active_model["horizon_hours"]),
                        created_by=user["username"],
                        is_replay=bool(st.session_state.get("replay_mode", False)),
                        persist=True,
                    )
                    st.session_state["last_predictions"] = preds
                    st.success(f"Scored {len(preds)} machine(s) from uploaded trace.")
            except Exception as exc:
                st.error(f"Could not score uploaded trace: {exc}")

    preds = st.session_state.get("last_predictions") or []
    if preds:
        st.markdown('<div class="wmff-section-title" style="margin-top:0.8rem;">Latest Prediction Results</div>', unsafe_allow_html=True)
        for idx, p in enumerate(preds):
            eff_risk = p.get("human_override_risk") or p["risk_level"]
            factors_str = " · ".join(f["label"] for f in p.get("top_factors", []))
            hist_warn = (
                f"<div style='color:#B45309;background:#FFFBEB;border:1px solid #FDE68A;border-radius:8px;padding:0.45rem 0.7rem;font-size:0.8rem;margin-top:0.45rem;'>"
                f"<b>Applicability Limitation (AT-02):</b> {p['history_note']}</div>"
                if p.get("insufficient_history")
                else ""
            )
            st.markdown(
                f"""
                <div class="wmff-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <div>
                            <strong class="wmff-text-strong" style="font-size:1.02rem;">MACHINE {p['machine_id']}</strong>
                            <span class="wmff-text-muted" style="font-size:0.82rem;margin-left:0.65rem;">Op Hours: {p['operating_hours']}h · Horizon: {p['horizon_hours']:.0f}h</span>
                        </div>
                        <div>{_risk_badge_html(eff_risk)}</div>
                    </div>
                    <div class="wmff-text-body" style="margin-top:0.48rem;font-size:0.86rem;line-height:1.58;">
                        <b>Failure Probability:</b> {p['failure_probability']*100:.1f}% &nbsp;|&nbsp;
                        <b>Est. Lead Time:</b> ~{p['estimated_lead_hours']:.1f}h &nbsp;|&nbsp;
                        <b>Confidence:</b> {p['confidence_note']}<br/>
                        <b>Key Factors:</b> {factors_str}<br/>
                        <b>Recommended Action:</b> {p['recommended_action']}
                    </div>
                    {hist_warn}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if p.get("id"):
                with st.expander(f"Human Override — {p['machine_id']} (NFR-03)"):
                    oc1, oc2, oc3 = st.columns([1.2, 2.2, 1.0])
                    new_risk = oc1.selectbox(
                        "Override Risk",
                        ["LOW RISK", "MEDIUM RISK", "HIGH RISK", "CRITICAL RISK"],
                        index=["LOW RISK", "MEDIUM RISK", "HIGH RISK", "CRITICAL RISK"].index(eff_risk),
                        key=f"ovr_risk_{p['id']}_{idx}",
                    )
                    reason = oc2.text_input("Engineering Justification", key=f"ovr_rsn_{p['id']}_{idx}")
                    if oc3.button("Apply Override", key=f"ovr_btn_{p['id']}_{idx}"):
                        apply_human_override(p["id"], new_risk, reason or "Manual engineering override", user["username"])
                        p["human_override_risk"] = new_risk
                        record_event(
                            user,
                            action="human_override",
                            entity_type="prediction",
                            entity_id=str(p["id"]),
                            details=f"Machine {p['machine_id']}: {p['risk_level']} -> {new_risk}. Reason: {reason}",
                        )
                        st.success("Override recorded and audited.")
                        st.rerun()

    with st.expander("Stored Prediction History"):
        hist = list_predictions(limit=50)
        if hist:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": h["id"],
                            "Machine": h["machine_id"],
                            "Timestamp": h["prediction_timestamp"],
                            "Prob (%)": round(h["failure_probability"] * 100, 1),
                            "Model Risk": h["risk_level"],
                            "Override Risk": h.get("human_override_risk") or "",
                            "Insufficient History": bool(h["insufficient_history"]),
                            "Mode": "Replay" if h["is_replay"] else "Live",
                        }
                        for h in hist
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# PAGE: ALERTS CENTER
# ---------------------------------------------------------------------------
def page_alerts(user: dict[str, Any]) -> None:
    _render_hero(
        "Actionable Alerts Center",
        "Review predicted HIGH and CRITICAL risk alerts, inspect contributing factors, and acknowledge or resolve events with full audit logging.",
    )
    status_filter = st.selectbox("Filter by Status", ["all", "open", "acknowledged", "resolved"])
    scope_choice = st.radio(
        "Scope",
        ["Active CSV Only", "All Uploaded CSVs"],
        horizontal=True,
        key="alerts_scope_radio",
    )
    active_ds_id = st.session_state.get("active_dataset_id") if scope_choice == "Active CSV Only" else None
    alerts = list_alerts(status_filter=status_filter, dataset_id=active_ds_id)
    if not alerts:
        st.info("No alerts found for the selected filter.")
        return

    for a in alerts:
        factors = " · ".join(f["label"] for f in a.get("important_factors", []))
        st.markdown(
            f"""
            <div class="wmff-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                    <strong class="wmff-text-strong">{a['alert_code']} · MACHINE {a['machine_id']}</strong>
                    <div>{_risk_badge_html(a['risk_level'])} &nbsp;<span class="wmff-pill">{a['status'].upper()}</span></div>
                </div>
                <div class="wmff-text-body" style="font-size:0.85rem;margin-top:0.45rem;line-height:1.58;">
                    <b>Failure Risk:</b> {a['failure_probability']*100:.1f}% ·
                    <b>Est. Lead Time:</b> {a.get('estimated_lead_hours') or 'N/A'}h ·
                    <b>Created:</b> {a['created_at']}<br/>
                    <b>Factors:</b> {factors or 'See prediction details'}<br/>
                    <b>Recommended Action:</b> {a['recommended_action']}<br/>
                    <span class="wmff-text-muted"><i>{a.get('confidence_note', '')}</i></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if a["status"] != "resolved":
            ac1, ac2, ac3 = st.columns([2.5, 1, 1])
            note = ac1.text_input("Operator note", key=f"alt_note_{a['id']}", label_visibility="collapsed", placeholder="Add inspection or override note...")
            if a["status"] == "open" and ac2.button("Acknowledge", key=f"ack_{a['id']}", width="stretch"):
                acknowledge_alert(a["id"], user["username"], note)
                record_event(user, "alert_acknowledged", "alert", a["alert_code"], note)
                st.rerun()
            if ac3.button("Resolve", key=f"res_{a['id']}", type="primary", width="stretch"):
                resolve_alert(a["id"], user["username"], note)
                record_event(user, "alert_resolved", "alert", a["alert_code"], note)
                st.rerun()


# ---------------------------------------------------------------------------
# PAGE: INSPECTION SCHEDULER (ADMIN ONLY)
# ---------------------------------------------------------------------------
def page_inspection_scheduler(user: dict[str, Any]) -> None:
    _render_hero(
        "Capacity-Aware Inspection Scheduler",
        "Allocate limited technician hours across prioritized machines and inspect missed-event trade-offs when staffing capacity decreases (AT-03, CP-4, CP-5).",
        badge="ADMIN · SCHEDULING",
    )
    preds = st.session_state.get("last_predictions") or list_predictions(limit=50)
    if not preds:
        st.info("No predictions available yet. Run **Failure Prediction** first to populate risk scores.")
        return

    seen: dict[str, dict[str, Any]] = {}
    for p in preds:
        mid = str(p["machine_id"])
        if mid not in seen:
            seen[mid] = p
    machine_preds = list(seen.values())

    c1, c2, c3, c4 = st.columns(4)
    n_tech = c1.number_input("Total Technicians", min_value=0, max_value=50, value=int(get_setting("default_technicians", str(DEFAULT_TECHNICIANS))))
    avail_hrs = c2.number_input("Available Technician Hours", min_value=0.0, max_value=400.0, value=float(get_setting("default_tech_hours", str(DEFAULT_TECH_HOURS))), step=1.0)
    dur_hrs = c3.number_input("Inspection Duration (hrs)", min_value=0.5, max_value=24.0, value=float(get_setting("default_insp_duration", str(DEFAULT_INSPECTION_DURATION))), step=0.5)
    include_low = c4.checkbox("Include LOW RISK machines", value=False)

    schedule = build_inspection_schedule(
        predictions=machine_preds,
        total_technicians=int(n_tech),
        available_hours=float(avail_hrs),
        inspection_duration_hours=float(dur_hrs),
        include_low_risk=include_low,
    )
    st.session_state["last_schedule"] = schedule

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Scheduled Inspections", schedule["scheduled_count"])
    k2.metric("Unscheduled / Pending", schedule["pending_count"])
    k3.metric("Capacity Utilization", f"{schedule['capacity_utilization_pct']:.1f}%")
    k4.metric("Unscheduled High/Critical", schedule["unscheduled_high_risk_count"])

    if schedule["unscheduled_high_risk_count"] > 0:
        st.warning(schedule["tradeoff_summary"])
    else:
        st.success(schedule["tradeoff_summary"])

    st.subheader("Recommended Inspection Schedule")
    if schedule["scheduled"]:
        st.dataframe(pd.DataFrame(schedule["scheduled"]), width="stretch", hide_index=True)
    else:
        st.info("No machines scheduled within current capacity.")

    if schedule["unscheduled"]:
        st.subheader("Unscheduled High-Priority / Pending Machines (Capacity Shortfall)")
        st.dataframe(pd.DataFrame(schedule["unscheduled"]), width="stretch", hide_index=True)

    if schedule["technician_load"]:
        load_df = pd.DataFrame(list(schedule["technician_load"].items()), columns=["Technician", "Assigned Hours"])
        fig = go.Figure(
            go.Bar(
                x=load_df["Technician"],
                y=load_df["Assigned Hours"],
                text=load_df["Assigned Hours"].map(lambda v: f"{v:.1f}h"),
                textposition="outside",
                marker=dict(color="#2563EB", cornerradius=6),
            )
        )
        fig.update_yaxes(title="Assigned Hours", rangemode="tozero")
        st.plotly_chart(_chart_layout(fig, "Technician Workload Balance", height=310), width="stretch", key="sched_workload")

    if st.button("Save Schedule Snapshot to Database", type="primary"):
        cfg_id = save_schedule_to_db(schedule, user["username"])
        set_setting("default_technicians", str(int(n_tech)), user["username"])
        set_setting("default_tech_hours", str(float(avail_hrs)), user["username"])
        set_setting("default_insp_duration", str(float(dur_hrs)), user["username"])
        record_event(user, "inspection_schedule_saved", "inspection_config", str(cfg_id), schedule["tradeoff_summary"])
        st.success(f"Saved inspection schedule configuration #{cfg_id}.")


# ---------------------------------------------------------------------------
# PAGE: MAINTENANCE HISTORY
# ---------------------------------------------------------------------------
def page_maintenance_history(user: dict[str, Any]) -> None:
    _render_hero(
        "Maintenance History & Reset Boundary Verification",
        "Verify that post-maintenance vibration readings start a fresh isolated cycle instead of blending with pre-maintenance wear trends (AT-01).",
    )
    df = _ensure_active_dataset()
    if df is None or df.empty:
        st.info("Load or upload a dataset first.")
        return

    machines = sorted(df["machine_id"].unique().tolist())
    preselect = st.session_state.get("selected_machine_inspect")
    default_idx = machines.index(preselect) if preselect in machines else 0
    chosen = st.selectbox("Select Machine to Inspect", options=machines, index=default_idx)
    st.session_state["selected_machine_inspect"] = chosen
    ver = verify_reset_boundary(df[df["machine_id"] == chosen])

    st.markdown(
        f"""
        <div class="wmff-card" style="border-left:4px solid #2563EB;">
            <div class="wmff-text-strong" style="font-weight:700;">AT-01 Reset Boundary Verification — {ver['machine_id']}</div>
            <div class="wmff-text-body" style="font-size:0.86rem;margin-top:0.25rem;">{ver['message']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(plot_maintenance_vibration_trace(df, chosen, dark=_is_dark()), width="stretch", key=f"maint_trace_{chosen}")

    st.subheader("Maintenance Event Log (Selected Machine)")
    st.dataframe(summarize_maintenance_history(df, chosen), width="stretch", hide_index=True)

    with st.expander("View All Fleet Maintenance Events"):
        st.dataframe(summarize_maintenance_history(df), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE: AUDIT & REPLAY (ADMIN ONLY)
# ---------------------------------------------------------------------------
def page_audit_replay(user: dict[str, Any]) -> None:
    _render_hero(
        "Audit Trail & Offline Replay Mode",
        "Full event audit history covering logins, dataset uploads, model training, human overrides, alert acknowledgements, and explicit offline replay runs (NFR-03).",
        badge="ADMIN · GOVERNANCE",
    )
    replay = st.toggle("Enable Explicit Offline Replay Mode", value=bool(st.session_state.get("replay_mode", False)))
    st.session_state["replay_mode"] = replay
    if replay:
        st.warning("OFFLINE REPLAY MODE IS ACTIVE. Predictions run in replay mode are tagged `is_replay=True` and do not generate live alerts.")

    audit_df = get_audit_dataframe(limit=300)
    st.subheader("Event Audit Log")
    if audit_df.empty:
        st.info("No audit events recorded yet.")
    else:
        st.dataframe(
            audit_df[["id", "event_time", "username", "role", "action", "entity_type", "entity_id", "mode", "details"]],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download Audit Log CSV",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name="wmff_audit_log.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# PAGE: REPORTS
# ---------------------------------------------------------------------------
def page_reports(user: dict[str, Any]) -> None:
    _render_hero(
        "PDF & Analytical Reports",
        "Generate a comprehensive ReportLab PDF report containing project overview, dataset quality, EDA summary, model comparison, predictions, inspection schedule, and limitations.",
    )
    df = _ensure_active_dataset()
    meta = st.session_state.get("active_dataset_meta")
    eda_sum = compute_eda_summary(df) if df is not None else None
    models = list_model_versions()
    preds = st.session_state.get("last_predictions") or list_predictions(limit=50)
    sched = st.session_state.get("last_schedule")

    report_title = st.text_input("Report Title", value="Predictive Maintenance Report")
    if st.button("Generate PDF Report", type="primary"):
        with st.spinner("Rendering PDF report with ReportLab..."):
            pdf_bytes = generate_full_pdf_report(
                dataset_info=meta,
                eda_summary=eda_sum,
                model_versions=models,
                predictions=preds,
                schedule=sched,
                report_title=report_title,
            )
            record_event(user, "pdf_report_generated", "report", "full_pdf", f"Generated '{report_title}'")
            st.success("PDF report ready for download.")
            st.download_button(
                "Download Full PDF Report (.pdf)",
                data=pdf_bytes,
                file_name="workshop_machine_failure_forecaster_report.pdf",
                mime="application/pdf",
                width="stretch",
            )

    if meta and meta.get("quality_summary"):
        dq_md = generate_data_quality_markdown(meta["quality_summary"], meta["name"], meta["source_type"])
        st.download_button(
            "Download Dataset Quality Report (.md)",
            data=dq_md.encode("utf-8"),
            file_name="dataset_quality_report.md",
            mime="text/markdown",
        )


# ---------------------------------------------------------------------------
# PAGE: ADMIN PANEL (ADMIN ONLY)
# ---------------------------------------------------------------------------
def page_admin_panel(user: dict[str, Any]) -> None:
    _render_hero(
        "Administration & System Settings",
        "Manage registered user accounts, roles, password resets, and platform default parameters.",
        badge="ADMIN · SETTINGS",
    )
    tab_users, tab_settings = st.tabs(["User Management", "System Defaults"])

    with tab_users:
        users = list_users()
        st.dataframe(pd.DataFrame(users), width="stretch", hide_index=True)

        st.subheader("Manage Selected Account")
        target_id = st.selectbox(
            "Select User",
            options=[u["id"] for u in users],
            format_func=lambda i: next(f"#{u['id']} · {u['username']} ({u['role']})" for u in users if u["id"] == i),
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            new_role = st.selectbox("Role", ["user", "admin"])
            if st.button("Update Role", width="stretch"):
                update_user_role(target_id, new_role, user["username"])
                st.success("Role updated.")
                st.rerun()
        with c2:
            active_choice = st.selectbox("Account Status", ["Active", "Disabled"])
            if st.button("Update Status", width="stretch"):
                set_user_active(target_id, active_choice == "Active", user["username"])
                st.success("Status updated.")
                st.rerun()
        with c3:
            temp_pw = st.text_input("New Temporary Password", type="password", placeholder="Min 6 chars")
            if st.button("Reset Password", type="primary", width="stretch"):
                try:
                    admin_reset_password(target_id, temp_pw, user["username"])
                    st.success("Password reset successfully.")
                except ValueError as exc:
                    st.error(str(exc))

    with tab_settings:
        st.subheader("Default Scheduling & Horizon Parameters")
        with st.form("sys_settings_form"):
            s_tech = st.number_input("Default Technicians", 1, 50, int(get_setting("default_technicians", str(DEFAULT_TECHNICIANS))))
            s_hrs = st.number_input("Default Available Hours", 1.0, 400.0, float(get_setting("default_tech_hours", str(DEFAULT_TECH_HOURS))))
            s_dur = st.number_input("Default Inspection Duration (h)", 0.5, 24.0, float(get_setting("default_insp_duration", str(DEFAULT_INSPECTION_DURATION))))
            if st.form_submit_button("Save Settings", width="stretch"):
                set_setting("default_technicians", str(int(s_tech)), user["username"])
                set_setting("default_tech_hours", str(float(s_hrs)), user["username"])
                set_setting("default_insp_duration", str(float(s_dur)), user["username"])
                record_event(user, "settings_updated", "system_settings", "defaults", f"tech={s_tech}, hrs={s_hrs}, dur={s_dur}")
                st.success("System defaults updated.")


# ---------------------------------------------------------------------------
# MAIN SHELL
# ---------------------------------------------------------------------------
def main() -> None:
    _init_app_state()
    _load_css()

    user = st.session_state.get("user")
    if not user:
        render_auth_page()
        return

    allowed_pages = get_allowed_pages(user)
    if st.session_state.get("current_page") not in allowed_pages:
        st.session_state["current_page"] = allowed_pages[0]

    short_labels = {
        "Dashboard": "📊 Dashboard",
        "Dataset Upload": "📁 Dataset",
        "EDA & Insights": "📈 EDA",
        "Model Lab": "🧪 Model Lab",
        "Failure Prediction": "🔮 Failure Risk",
        "Alerts Center": "🚨 Alerts",
        "Inspection Scheduler": "🛠️ Scheduler",
        "Maintenance History": "🔄 Maintenance",
        "Audit & Replay": "🛡️ Audit",
        "Reports": "📄 Reports",
        "Admin Panel": "⚙️ Admin",
    }

    # --- FULL-WIDTH TOP NAVIGATION BAR ---
    with st.container():
        top_brand, top_spacer, top_dark, top_user, top_logout = st.columns([2.6, 1.8, 1.0, 1.6, 0.9], vertical_alignment="center")
        with top_brand:
            st.markdown(
                f"""
                <div class="wmff-topbar-brand">
                    <div class="wmff-brand-icon">MF</div>
                    <div>
                        <div class="wmff-brand-title">{APP_SHORT_NAME}</div>
                        <div class="wmff-brand-sub">Predictive Maintenance Workspace</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_spacer:
            if st.session_state.get("replay_mode"):
                st.markdown('<span class="risk-badge risk-medium">OFFLINE REPLAY ACTIVE</span>', unsafe_allow_html=True)
            else:
                active_meta = st.session_state.get("active_dataset_meta")
                if active_meta:
                    st.markdown(
                        f'<span class="wmff-pill">ACTIVE CSV · {active_meta["name"][:28]}</span>',
                        unsafe_allow_html=True,
                    )
        with top_dark:
            dark_on = st.toggle("Dark Mode", value=_is_dark(), key="top_dark_toggle")
            new_mode = "dark" if dark_on else "light"
            if new_mode != st.session_state.get("theme_mode"):
                st.session_state["theme_mode"] = new_mode
                st.rerun()
        with top_user:
            st.markdown(
                f'<div style="text-align:right;font-size:0.82rem;"><strong class="wmff-text-strong">{user["username"]}</strong> &nbsp;<span class="wmff-pill">{user["role"].upper()}</span></div>',
                unsafe_allow_html=True,
            )
        with top_logout:
            if st.button("Sign Out", key="top_sign_out", width="stretch"):
                record_event(user, "user_logout", "user", str(user["id"]), "User signed out")
                st.session_state["user"] = None
                st.session_state["current_page"] = "Dashboard"
                st.rerun()

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

        # Horizontal navigation tabs across the full width
        nav_cols = st.columns(len(allowed_pages), gap="small")
        for idx, p in enumerate(allowed_pages):
            is_active = st.session_state["current_page"] == p
            if nav_cols[idx].button(
                short_labels.get(p, p),
                key=f"topnav_{p}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["current_page"] = p
                st.rerun()

    selected_page = st.session_state["current_page"]
    st.markdown("<div style='border-bottom:1px solid #E2E8F0;margin:0.45rem 0 0.95rem 0;'></div>", unsafe_allow_html=True)

    if not can_access_page(user, selected_page):
        st.error("Access denied: administrator privileges required.")
        return

    dispatch = {
        "Dashboard": page_dashboard,
        "Dataset Upload": page_dataset_upload,
        "EDA & Insights": page_eda,
        "Model Lab": page_model_lab,
        "Failure Prediction": page_failure_prediction,
        "Alerts Center": page_alerts,
        "Inspection Scheduler": page_inspection_scheduler,
        "Maintenance History": page_maintenance_history,
        "Audit & Replay": page_audit_replay,
        "Reports": page_reports,
        "Admin Panel": page_admin_panel,
    }
    dispatch[selected_page](user)


if __name__ == "__main__":
    main()
