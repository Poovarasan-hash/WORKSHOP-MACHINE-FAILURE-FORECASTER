"""Executive-grade Plotly visualizations for Workshop Machine Failure Forecaster."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "slate": "#0F172A",
    "cobalt": "#2563EB",
    "sky": "#0EA5E9",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "orange": "#EA580C",
    "rose": "#E11D48",
    "muted": "#64748B",
    "grid_light": "#E2E8F0",
    "grid_dark": "rgba(148,163,184,0.16)",
}


def _apply_theme(
    fig: go.Figure,
    title: str,
    subtitle: str = "",
    height: int = 360,
    dark: bool = False,
) -> go.Figure:
    title_color = "#F1F5F9" if dark else "#0F172A"
    sub_color = "#94A3B8" if dark else "#64748B"
    font_color = "#CBD5E1" if dark else "#334155"
    grid_color = PALETTE["grid_dark"] if dark else PALETTE["grid_light"]
    hover_bg = "#0F172A" if dark else "#FFFFFF"
    hover_border = "#334155" if dark else "#CBD5E1"

    full_title = (
        f"<b>{title}</b><br><span style='font-size:11.5px;color:{sub_color};font-weight:400;'>{subtitle}</span>"
        if subtitle
        else f"<b>{title}</b>"
    )

    fig.update_layout(
        title=dict(
            text=full_title,
            x=0.01,
            xanchor="left",
            y=0.95,
            font=dict(size=14.5, color=title_color, family="Inter, Segoe UI, sans-serif"),
        ),
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=font_color, size=12, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=46, r=24, t=72 if subtitle else 58, b=46),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            title_text="",
            font=dict(size=11.5),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=hover_bg,
            bordercolor=hover_border,
            font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=title_color),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=grid_color,
        linewidth=1,
        tickfont=dict(size=11, color=sub_color),
        title_font=dict(size=11.5, color=sub_color),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=grid_color,
        gridwidth=1,
        griddash="dot",
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(size=11, color=sub_color),
        title_font=dict(size=11.5, color=sub_color),
    )
    return fig


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "total_machines": 0,
            "total_records": 0,
            "failure_records": 0,
            "normal_records": 0,
            "missing_values": 0,
            "maintenance_events": 0,
            "censored_records": 0,
        }
    failure_col = (
        df["failure_event"]
        if "failure_event" in df.columns
        else pd.to_datetime(df["fault_date"], errors="coerce").notna().astype(int)
    )
    failures = int(failure_col.sum())
    return {
        "total_machines": int(df["machine_id"].nunique()),
        "total_records": int(len(df)),
        "failure_records": failures,
        "normal_records": int(len(df) - failures),
        "missing_values": int(df.isna().sum().sum()),
        "maintenance_events": int(df["maintenance_event"].sum()) if "maintenance_event" in df.columns else 0,
        "censored_records": int(df["censoring_flag"].sum()) if "censoring_flag" in df.columns else 0,
    }


def _with_status(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "failure_event" not in out.columns:
        out["failure_event"] = pd.to_datetime(out["fault_date"], errors="coerce").notna().astype(int)
    out["Status"] = out["failure_event"].map({1: "Failure", 0: "Normal"})
    return out


def plot_metric_vs_failure(df: pd.DataFrame, metric: str, label: str, dark: bool = False) -> go.Figure:
    """Clean violin + box distribution comparing Normal vs Failure readings."""
    work = _with_status(df)
    fig = go.Figure()
    for status, color, fill in [
        ("Normal", PALETTE["cobalt"], "rgba(37, 99, 235, 0.16)"),
        ("Failure", PALETTE["rose"], "rgba(225, 29, 72, 0.18)"),
    ]:
        sub = work[work["Status"] == status][metric].dropna()
        if sub.empty:
            continue
        fig.add_trace(
            go.Violin(
                x=[status] * len(sub),
                y=sub,
                name=status,
                line_color=color,
                fillcolor=fill,
                box_visible=True,
                meanline_visible=True,
                points="outliers",
                opacity=0.95,
                hovertemplate=f"<b>{status}</b><br>{label}: %{{y:.2f}}<extra></extra>",
            )
        )
    fig.update_yaxes(title=label)
    return _apply_theme(
        fig,
        f"{label}: Normal vs Failure",
        subtitle="Distribution shape, interquartile range, and mean comparison",
        height=350,
        dark=dark,
    )


def plot_machine_failures(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Clean sorted bar chart of recorded failures per machine with direct labels."""
    work = _with_status(df)
    agg = (
        work.groupby("machine_id", as_index=False)
        .agg(
            failures=("failure_event", "sum"),
            records=("failure_event", "count"),
            avg_vib=("vibration", "mean"),
        )
        .sort_values(["failures", "avg_vib"], ascending=[False, False])
    )
    bar_colors = [
        PALETTE["rose"] if f >= 2 else (PALETTE["amber"] if f == 1 else PALETTE["teal"])
        for f in agg["failures"]
    ]
    fig = go.Figure(
        go.Bar(
            x=agg["machine_id"],
            y=agg["failures"],
            text=agg["failures"],
            textposition="outside",
            marker=dict(color=bar_colors, line=dict(width=0), cornerradius=6),
            customdata=agg[["records", "avg_vib"]].values,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Failure events: <b>%{y}</b><br>"
                "Records: %{customdata[0]}<br>"
                "Avg vibration: %{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_yaxes(title="Failure Events", rangemode="tozero")
    return _apply_theme(
        fig,
        "Machine-wise Failure Breakdown",
        subtitle="Rose = 2+ faults · Amber = 1 fault · Teal = 0 faults",
        height=350,
        dark=dark,
    )


def plot_failure_trend_over_time(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Smooth spline area trend of weekly failures and maintenance resets."""
    work = _with_status(df)
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["timestamp"])
    work["period"] = work["timestamp"].dt.to_period("W").dt.start_time
    trend = work.groupby("period", as_index=False).agg(
        failures=("failure_event", "sum"),
        maintenance=("maintenance_event", "sum"),
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend["period"],
            y=trend["failures"],
            mode="lines+markers",
            name="Failures",
            line=dict(color=PALETTE["rose"], width=2.8, shape="spline", smoothing=0.5),
            marker=dict(size=7, color=PALETTE["rose"], line=dict(color="#FFFFFF", width=1.5)),
            fill="tozeroy",
            fillcolor="rgba(225, 29, 72, 0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["period"],
            y=trend["maintenance"],
            mode="lines+markers",
            name="Maintenance Resets",
            line=dict(color=PALETTE["emerald"], width=2.4, shape="spline", smoothing=0.5, dash="dash"),
            marker=dict(size=6, color=PALETTE["emerald"], line=dict(color="#FFFFFF", width=1.5)),
        )
    )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title="Weekly Count", rangemode="tozero")
    return _apply_theme(
        fig,
        "Failure & Maintenance Trend",
        subtitle="Weekly event volume across the active fleet",
        height=350,
        dark=dark,
    )


def plot_correlation_heatmap(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Crisp diverging correlation matrix with clean typography and borders."""
    cols = [
        c
        for c in ["operating_hours", "temperature", "vibration", "load", "maintenance_event", "failure_event"]
        if c in df.columns
    ]
    pretty = {
        "operating_hours": "Op. Hours",
        "temperature": "Temp.",
        "vibration": "Vibration",
        "load": "Load",
        "maintenance_event": "Maint.",
        "failure_event": "Failure",
    }
    corr = df[cols].corr(numeric_only=True).round(2)
    labels = [pretty.get(c, c) for c in cols]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, "#2563EB"], [0.5, "#F8FAFC" if not dark else "#1E293B"], [1.0, "#E11D48"]],
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont=dict(size=11.5),
            xgap=2,
            ygap=2,
            colorbar=dict(thickness=12, len=0.85, outlinewidth=0),
            hovertemplate="%{x} × %{y}: <b>%{z:.2f}</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="bottom", showgrid=False)
    return _apply_theme(
        fig,
        "Sensor Correlation Matrix",
        subtitle="Pearson correlation between operational signals and faults",
        height=370,
        dark=dark,
    )


def plot_machine_health_distribution(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Modern donut chart with centered total machines count."""
    work = _with_status(df)
    agg = work.groupby("machine_id", as_index=False).agg(failures=("failure_event", "sum"))

    def bucket(f: int) -> str:
        if f >= 2:
            return "Frequent Faults (2+)"
        if f == 1:
            return "Prior Fault (1)"
        return "No Recorded Faults"

    agg["Category"] = agg["failures"].apply(bucket)
    counts = agg["Category"].value_counts().reset_index()
    counts.columns = ["Category", "Machines"]

    color_map = {
        "No Recorded Faults": PALETTE["emerald"],
        "Prior Fault (1)": PALETTE["amber"],
        "Frequent Faults (2+)": PALETTE["rose"],
    }
    colors = [color_map.get(c, PALETTE["cobalt"]) for c in counts["Category"]]
    total_m = int(counts["Machines"].sum())

    fig = go.Figure(
        go.Pie(
            labels=counts["Category"],
            values=counts["Machines"],
            hole=0.66,
            marker=dict(colors=colors, line=dict(color="#0F172A" if dark else "#FFFFFF", width=3)),
            textinfo="value",
            textfont=dict(size=12, color="#FFFFFF"),
            hovertemplate="<b>%{label}</b><br>Machines: %{value} (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{total_m}</b><br><span style='font-size:11px;color:#64748B;'>Machines</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=22, color="#F8FAFC" if dark else "#0F172A"),
    )
    fig = _apply_theme(
        fig,
        "Fleet Historical Health",
        subtitle="Grouped by recorded fault frequency",
        height=350,
        dark=dark,
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5))
    return fig


def plot_event_timeline_censoring(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """CP-1 visualization: crisp horizontal swimlanes for maintenance & censoring."""
    work = _with_status(df)
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    fig = go.Figure()

    # Horizontal span lines per machine
    for mid, grp in work.groupby("machine_id"):
        fig.add_trace(
            go.Scatter(
                x=[grp["timestamp"].min(), grp["timestamp"].max()],
                y=[mid, mid],
                mode="lines",
                line=dict(color="rgba(148,163,184,0.45)", width=4),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    specs = [
        ("Maintenance Reset", work[work["maintenance_event"] == 1], PALETTE["emerald"], "diamond", 10),
        ("Failure Event", work[work["failure_event"] == 1], PALETTE["rose"], "x", 11),
        ("Right-Censored End", work[work["censoring_flag"] == 1], PALETTE["cobalt"], "circle", 10),
    ]
    for name, sub, color, symbol, size in specs:
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["timestamp"],
                y=sub["machine_id"],
                mode="markers",
                name=name,
                marker=dict(color=color, size=size, symbol=symbol, line=dict(color="#FFFFFF", width=1)),
                hovertemplate=f"<b>%{{y}}</b><br>{name}<br>%{{x|%Y-%m-%d %H:%M}}<extra></extra>",
            )
        )

    fig.update_xaxes(title="Observation Timeline")
    fig.update_yaxes(title="", showgrid=True, griddash="solid")
    return _apply_theme(
        fig,
        "CP-1 · Machine Event Timeline & Censoring Map",
        subtitle="Grey bar = observation window · Green = maintenance reset · Rose = fault · Blue = right-censored",
        height=390,
        dark=dark,
    )


def plot_maintenance_vibration_trace(df: pd.DataFrame, machine_id: str, dark: bool = False) -> go.Figure:
    """Smooth vibration trajectory with vertical dashed maintenance reset markers (AT-01)."""
    mdf = df[df["machine_id"] == machine_id].copy()
    mdf["timestamp"] = pd.to_datetime(mdf["timestamp"], errors="coerce")
    mdf = mdf.sort_values("timestamp")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=mdf["timestamp"],
            y=mdf["vibration"],
            mode="lines+markers",
            name="Vibration",
            line=dict(color=PALETTE["cobalt"], width=2.6, shape="spline", smoothing=0.35),
            marker=dict(size=5.5, color=PALETTE["cobalt"]),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Vibration: %{y:.3f}<extra></extra>",
        )
    )

    maint = mdf[mdf["maintenance_event"] == 1]
    for _, row in maint.iterrows():
        fig.add_vline(
            x=row["timestamp"],
            line_width=1.8,
            line_dash="dash",
            line_color=PALETTE["emerald"],
        )
    if not maint.empty:
        fig.add_trace(
            go.Scatter(
                x=maint["timestamp"],
                y=maint["vibration"],
                mode="markers",
                name="Maintenance Reset",
                marker=dict(color=PALETTE["emerald"], size=11, symbol="diamond", line=dict(color="#FFFFFF", width=1.6)),
            )
        )

    if "failure_event" in mdf.columns:
        faults = mdf[mdf["failure_event"] == 1]
        if not faults.empty:
            fig.add_trace(
                go.Scatter(
                    x=faults["timestamp"],
                    y=faults["vibration"],
                    mode="markers",
                    name="Failure Event",
                    marker=dict(color=PALETTE["rose"], size=12, symbol="x", line=dict(color="#FFFFFF", width=1)),
                )
            )

    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title="Vibration Amplitude")
    return _apply_theme(
        fig,
        f"Vibration Trajectory & Reset Boundaries — {machine_id}",
        subtitle="Vertical dashed green lines indicate AT-01 maintenance reset boundaries",
        height=370,
        dark=dark,
    )
