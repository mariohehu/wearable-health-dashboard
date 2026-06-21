"""Interactive Plotly Dash dashboard for wearable health monitoring."""

import logging

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dash_table, dcc, html
from plotly.subplots import make_subplots

from .config import Config

logger = logging.getLogger(__name__)


def _create_vital_card(title: str, value: str, unit: str, status: str, card_id: str) -> dbc.Card:
    """Create a metric card for dashboard header."""
    color_map = {"normal": "success", "warning": "warning", "critical": "danger", "info": "info"}
    return dbc.Card(
        dbc.CardBody([
            html.H6(title, className="card-subtitle text-muted mb-1", style={"fontSize": "0.8rem"}),
            html.H3(
                [html.Span(value, id=card_id), html.Small(f" {unit}", className="text-muted")],
                className="mb-0",
            ),
            dbc.Badge(status.upper(), color=color_map.get(status, "secondary"), className="mt-1"),
        ]),
        className="shadow-sm",
    )


def _build_timeline_figure(df: pd.DataFrame, signal: str, title: str,
                           anomaly_col: str = "detected_anomaly",
                           alert_high: float = None, alert_low: float = None) -> go.Figure:
    """Build an interactive time series plot with anomaly highlighting."""
    fig = go.Figure()

    fig.add_trace(go.Scattergl(
        x=df["timestamp"], y=df[signal],
        mode="lines", name=signal.replace("_", " ").title(),
        line=dict(color="#3498db", width=1),
        opacity=0.8,
    ))

    if anomaly_col in df.columns:
        anomaly_mask = df[anomaly_col] == 1
        if anomaly_mask.any():
            fig.add_trace(go.Scattergl(
                x=df.loc[anomaly_mask, "timestamp"],
                y=df.loc[anomaly_mask, signal],
                mode="markers", name="Anomaly",
                marker=dict(color="red", size=4, symbol="circle"),
            ))

    if alert_high is not None:
        fig.add_hline(y=alert_high, line_dash="dash", line_color="red",
                      annotation_text=f"Alert: {alert_high}", annotation_position="top right")
    if alert_low is not None:
        fig.add_hline(y=alert_low, line_dash="dash", line_color="orange",
                      annotation_text=f"Alert: {alert_low}", annotation_position="bottom right")

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title=signal.replace("_", " ").title(),
        template="plotly_white",
        height=300,
        margin=dict(l=50, r=20, t=40, b=30),
        xaxis=dict(rangeslider=dict(visible=False)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _build_daily_summary(df: pd.DataFrame) -> go.Figure:
    """Build daily summary heatmap (hour of day vs day of week)."""
    df_copy = df.copy()
    df_copy["hour"] = pd.to_datetime(df_copy["timestamp"]).dt.hour
    df_copy["day_name"] = pd.to_datetime(df_copy["timestamp"]).dt.day_name()

    pivot = df_copy.pivot_table(values="heart_rate", index="day_name", columns="hour", aggfunc="mean")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[f"{h:02d}:00" for h in pivot.columns],
        y=pivot.index,
        colorscale="RdYlBu_r",
        colorbar_title="Avg HR",
    ))
    fig.update_layout(
        title="Heart Rate Pattern (Day x Hour)",
        template="plotly_white",
        height=280,
        margin=dict(l=100, r=20, t=40, b=30),
    )
    return fig


def _build_correlation_figure(df: pd.DataFrame) -> go.Figure:
    """Build correlation matrix of vital signs."""
    signals = ["heart_rate", "hrv_rmssd", "spo2", "skin_temp", "stress_level", "steps"]
    existing = [s for s in signals if s in df.columns]
    corr = df[existing].corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=[s.replace("_", " ").title() for s in corr.columns],
        y=[s.replace("_", " ").title() for s in corr.index],
        colorscale="RdBu_r",
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        colorbar_title="r",
    ))
    fig.update_layout(
        title="Vital Sign Correlations",
        template="plotly_white",
        height=350,
        margin=dict(l=100, r=20, t=40, b=30),
    )
    return fig


def _build_alert_table(alerts_df: pd.DataFrame) -> dbc.Table:
    """Build an HTML table of recent alerts."""
    if alerts_df.empty:
        return html.P("No alerts.", className="text-muted")

    severity_badges = {
        "critical": "danger",
        "warning": "warning",
        "info": "info",
    }

    rows = []
    for _, alert in alerts_df.head(20).iterrows():
        rows.append(html.Tr([
            html.Td(str(alert.get("timestamp", ""))[:16]),
            html.Td(dbc.Badge(
                alert.get("severity", "info").upper(),
                color=severity_badges.get(alert.get("severity", "info"), "secondary"),
            )),
            html.Td(alert.get("type", "")),
            html.Td(alert.get("message", "")),
        ]))

    return dbc.Table(
        [html.Thead(html.Tr([
            html.Th("Time"), html.Th("Severity"), html.Th("Type"), html.Th("Details"),
        ]))] + [html.Tbody(rows)],
        bordered=True, hover=True, striped=True, size="sm",
    )


def _build_confidence_figure(df: pd.DataFrame) -> go.Figure:
    """Distribution of model anomaly-score for normal vs detected readings."""
    fig = go.Figure()
    if "anomaly_score" not in df.columns:
        return fig
    detected = df["detected_anomaly"] == 1 if "detected_anomaly" in df.columns else pd.Series(False, index=df.index)
    fig.add_trace(go.Histogram(
        x=df.loc[~detected, "anomaly_score"], name="Normal",
        marker_color="#95a5a6", opacity=0.7, nbinsx=40,
    ))
    fig.add_trace(go.Histogram(
        x=df.loc[detected, "anomaly_score"], name="Detected anomaly",
        marker_color="#e74c3c", opacity=0.7, nbinsx=40,
    ))
    fig.update_layout(
        title="Detector Confidence (anomaly score)", barmode="overlay",
        template="plotly_white", height=300, margin=dict(l=50, r=20, t=40, b=30),
        xaxis_title="Anomaly score", yaxis_title="Count", yaxis_type="log",
    )
    return fig


def _anomaly_records(df: pd.DataFrame, anomaly_type: str = "all") -> pd.DataFrame:
    """Detected-anomaly rows, optionally filtered by ground-truth type."""
    if "detected_anomaly" not in df.columns:
        return pd.DataFrame()
    cols = ["timestamp", "heart_rate", "spo2", "skin_temp", "stress_level"]
    if "anomaly_score" in df.columns:
        cols.append("anomaly_score")
    if "anomaly_type" in df.columns:
        cols.append("anomaly_type")
    out = df.loc[df["detected_anomaly"] == 1, [c for c in cols if c in df.columns]].copy()
    if anomaly_type != "all" and "anomaly_type" in out.columns:
        out = out[out["anomaly_type"] == anomaly_type]
    out["timestamp"] = out["timestamp"].astype(str)
    if "anomaly_score" in out.columns:
        out["anomaly_score"] = out["anomaly_score"].round(3)
    return out.sort_values("anomaly_score", ascending=False) if "anomaly_score" in out.columns else out


def create_dashboard(
    df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    config: Config,
) -> dash.Dash:
    """Create the full Plotly Dash application."""
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.FLATLY],
        title="Wearable Health Monitor",
    )

    # Compute current vitals (latest readings)
    latest = df.iloc[-1]
    daily_df = df.set_index("timestamp").resample("D").agg({
        "heart_rate": "mean", "steps": "sum", "sleep_score": "first",
        "stress_level": "mean", "spo2": "mean",
    }).reset_index()

    # Status logic
    hr_status = "critical" if latest["heart_rate"] > config.hr_alert_high else \
                "warning" if latest["heart_rate"] > 100 else "normal"
    spo2_status = "critical" if latest["spo2"] < config.spo2_alert_low else \
                  "warning" if latest["spo2"] < 95 else "normal"
    temp_status = "warning" if latest["skin_temp"] > config.temp_alert_high else "normal"
    stress_status = "warning" if latest["stress_level"] > 70 else "normal"

    app.layout = dbc.Container([
        # Header
        dbc.Row([
            dbc.Col(html.H2("Wearable Health Monitor", className="mb-0"), width=8),
            dbc.Col(html.P(
                f"Last updated: {latest['timestamp']}",
                className="text-muted text-end mb-0 mt-2",
            ), width=4),
        ], className="my-3"),

        # Vital cards
        dbc.Row([
            dbc.Col(_create_vital_card("Heart Rate", f"{latest['heart_rate']:.0f}", "bpm", hr_status, "hr-val"), md=2),
            dbc.Col(_create_vital_card("SpO2", f"{latest['spo2']:.1f}", "%", spo2_status, "spo2-val"), md=2),
            dbc.Col(_create_vital_card("Temperature", f"{latest['skin_temp']:.1f}", "C", temp_status, "temp-val"), md=2),
            dbc.Col(_create_vital_card("HRV", f"{latest['hrv_rmssd']:.0f}", "ms", "info", "hrv-val"), md=2),
            dbc.Col(_create_vital_card("Steps Today", f"{int(daily_df.iloc[-1]['steps']):,}", "", "normal", "steps-val"), md=2),
            dbc.Col(_create_vital_card("Stress", f"{latest['stress_level']:.0f}", "/100", stress_status, "stress-val"), md=2),
        ], className="mb-3"),

        # Date range selector
        dbc.Row([
            dbc.Col([
                dcc.DatePickerRange(
                    id="date-range",
                    start_date=df["timestamp"].iloc[0],
                    end_date=df["timestamp"].iloc[-1],
                    display_format="YYYY-MM-DD",
                ),
            ], width=4),
            dbc.Col([
                dbc.ButtonGroup([
                    dbc.Button("7d", id="btn-7d", color="outline-primary", size="sm"),
                    dbc.Button("30d", id="btn-30d", color="outline-primary", size="sm"),
                    dbc.Button("90d", id="btn-90d", color="primary", size="sm"),
                ]),
            ], width=2),
        ], className="mb-3"),

        # Main charts
        dbc.Tabs([
            dbc.Tab([
                dcc.Graph(figure=_build_timeline_figure(
                    df, "heart_rate", "Heart Rate", alert_high=config.hr_alert_high, alert_low=config.hr_alert_low)),
                dcc.Graph(figure=_build_timeline_figure(
                    df, "spo2", "Blood Oxygen (SpO2)", alert_low=config.spo2_alert_low)),
                dcc.Graph(figure=_build_timeline_figure(
                    df, "skin_temp", "Skin Temperature", alert_high=config.temp_alert_high)),
                dcc.Graph(figure=_build_timeline_figure(df, "hrv_rmssd", "Heart Rate Variability")),
            ], label="Vital Signs", tab_id="vitals"),

            dbc.Tab([
                dcc.Graph(figure=_build_timeline_figure(df, "stress_level", "Stress Level")),
                dcc.Graph(figure=px.bar(
                    daily_df, x="timestamp", y="steps", title="Daily Steps",
                    template="plotly_white", color_discrete_sequence=["#2ecc71"],
                ).update_layout(height=300, margin=dict(l=50, r=20, t=40, b=30))),
                dcc.Graph(figure=px.line(
                    daily_df, x="timestamp", y="sleep_score", title="Sleep Score",
                    template="plotly_white", markers=True,
                ).update_layout(height=300, margin=dict(l=50, r=20, t=40, b=30))),
            ], label="Activity & Sleep", tab_id="activity"),

            dbc.Tab([
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=_build_daily_summary(df)), md=7),
                    dbc.Col(dcc.Graph(figure=_build_correlation_figure(df)), md=5),
                ]),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=px.histogram(
                        df, x="heart_rate", nbins=50, title="Heart Rate Distribution",
                        template="plotly_white", color_discrete_sequence=["#3498db"],
                    ).update_layout(height=300, margin=dict(l=50, r=20, t=40, b=30))), md=6),
                    dbc.Col(dcc.Graph(figure=px.histogram(
                        df, x="stress_level", nbins=50, title="Stress Distribution",
                        template="plotly_white", color_discrete_sequence=["#e74c3c"],
                    ).update_layout(height=300, margin=dict(l=50, r=20, t=40, b=30))), md=6),
                ]),
            ], label="Analytics", tab_id="analytics"),

            dbc.Tab([
                html.H5("Recent Alerts", className="mt-3 mb-2"),
                _build_alert_table(alerts_df),
                html.Hr(),
                html.H5("Anomaly Detection Summary", className="mb-2"),
                html.P([
                    f"Total anomalous readings: ",
                    html.Strong(f"{df['detected_anomaly'].sum():,}"),
                    f" out of {len(df):,} ({df['detected_anomaly'].mean()*100:.1f}%)",
                ]) if "detected_anomaly" in df.columns else html.P("No anomaly data."),

                dcc.Graph(figure=_build_confidence_figure(df)),
                html.Hr(),

                html.H5("Detected-Anomaly Explorer", className="mb-2"),
                dbc.Row([
                    dbc.Col([
                        html.Label("Filter by type:", className="me-2"),
                        dcc.Dropdown(
                            id="type-filter",
                            options=[{"label": "All types", "value": "all"}] + [
                                {"label": t.title(), "value": t}
                                for t in ["tachycardia", "desaturation", "fever", "stress", "none"]
                            ],
                            value="all", clearable=False,
                        ),
                    ], md=4),
                    dbc.Col([
                        dbc.Button("Export CSV", id="export-btn", color="primary", size="sm", className="mt-4"),
                        dcc.Download(id="download-csv"),
                    ], md=3),
                ], className="mb-2"),
                dash_table.DataTable(
                    id="anomaly-table",
                    data=_anomaly_records(df, "all").head(200).to_dict("records"),
                    columns=[{"name": c.replace("_", " ").title(), "id": c}
                             for c in _anomaly_records(df, "all").columns],
                    page_size=12, sort_action="native",
                    style_cell={"fontSize": "0.8rem", "padding": "4px"},
                    style_header={"fontWeight": "bold"},
                    style_table={"overflowX": "auto"},
                ),
            ], label="Alerts", tab_id="alerts"),
        ], id="tabs", active_tab="vitals"),

    ], fluid=True)

    # ── Interactivity ──
    @app.callback(
        Output("anomaly-table", "data"),
        Input("type-filter", "value"),
    )
    def _filter_table(anomaly_type):
        return _anomaly_records(df, anomaly_type).head(200).to_dict("records")

    @app.callback(
        Output("download-csv", "data"),
        Input("export-btn", "n_clicks"),
        State("type-filter", "value"),
        prevent_initial_call=True,
    )
    def _export(n_clicks, anomaly_type):
        records = _anomaly_records(df, anomaly_type)
        fname = f"anomalies_{anomaly_type}.csv"
        return dcc.send_data_frame(records.to_csv, fname, index=False)

    return app
