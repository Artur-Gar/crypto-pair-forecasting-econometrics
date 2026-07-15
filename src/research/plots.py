from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def convergence_panel_plot(
    frame: pd.DataFrame,
    *,
    panel_column: str,
    line_column: str,
    panel_order: list[str],
    title: str,
    yaxis_title: str,
) -> go.Figure:
    """Plot coefficient convergence in vertically stacked independent panels."""
    colors = px.colors.qualitative.Dark24 + px.colors.qualitative.Plotly
    fig = make_subplots(
        rows=len(panel_order),
        cols=1,
        subplot_titles=panel_order,
        shared_xaxes=False,
        shared_yaxes=False,
    )

    for row, panel in enumerate(panel_order, start=1):
        panel_frame = frame.loc[frame[panel_column] == panel]
        for line_number, (line_name, line_frame) in enumerate(panel_frame.groupby(line_column, sort=False)):
            line_frame = line_frame.sort_values("iteration")
            color = colors[line_number % len(colors)]
            fig.add_trace(
                go.Scatter(
                    x=line_frame["iteration"],
                    y=line_frame["coefficient"],
                    mode="lines",
                    line={"color": color, "width": 1.4},
                    name=str(line_name),
                    showlegend=False,
                ),
                row=row,
                col=1,
            )
            first = line_frame.iloc[0]
            fig.add_annotation(
                x=first["iteration"],
                y=first["coefficient"],
                text=str(line_name),
                showarrow=False,
                xanchor="left",
                xshift=5,
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor=color,
                borderwidth=1,
                font={"size": 9, "color": color},
                row=row,
                col=1,
            )
        fig.update_xaxes(title_text="iteration", matches=None, row=row, col=1)
        fig.update_yaxes(title_text=yaxis_title, matches=None, row=row, col=1)

    fig.update_layout(
        height=max(320, 240 * len(panel_order)),
        title=title,
    )
    fig.update_xaxes(matches=None)
    fig.update_yaxes(matches=None)
    return fig


def plot_kalman_ar_convergence(ar_convergence: pd.DataFrame, *, iterations: int) -> go.Figure:
    """Plot convergence of AR(1) coefficients for DFM factor processes."""
    plot_data = ar_convergence.copy()
    plot_data["panel"] = plot_data["factor_type"]
    plot_data["line_label"] = np.where(
        plot_data["factor_type"] == "idiosyncratic",
        plot_data["asset"],
        plot_data["factor"],
    )
    panel_order = [
        panel
        for panel in ["global", "block", "idiosyncratic"]
        if panel in set(plot_data["panel"])
    ]
    return convergence_panel_plot(
        plot_data,
        panel_column="panel",
        line_column="line_label",
        panel_order=panel_order,
        title=f"Convergence Of DFM AR(1) Process Coefficients Over {iterations} Kalman Iterations",
        yaxis_title="AR(1) coefficient",
    )


def plot_kalman_loading_convergence(loading_convergence: pd.DataFrame, *, iterations: int) -> go.Figure:
    """Plot convergence of OLS loading coefficients relating returns to DFM factors."""
    plot_data = loading_convergence.copy()
    plot_data["panel"] = np.where(
        plot_data["factor_type"] == "idiosyncratic",
        "idiosyncratic",
        plot_data["factor"],
    )
    panel_order = (
        plot_data.loc[plot_data["factor_type"] == "global", "panel"].drop_duplicates().tolist()
        + plot_data.loc[plot_data["factor_type"] == "block", "panel"].drop_duplicates().tolist()
        + ["idiosyncratic"]
    )
    panel_order = [panel for panel in panel_order if panel in set(plot_data["panel"])]
    return convergence_panel_plot(
        plot_data,
        panel_column="panel",
        line_column="asset",
        panel_order=panel_order,
        title=(
            "Convergence Of OLS Loading Coefficients Relating Log Returns To DFM Factors "
            f"Over {iterations} Kalman Iterations"
        ),
        yaxis_title="OLS loading coefficient",
    )


def plot_predicted_vs_realized_returns(
    comparison: pd.DataFrame,
    *,
    model_name: str,
    max_series: int = 6,
) -> go.Figure:
    """Plot predicted and realized return lines for the first selected asset series."""
    selected_series = comparison["series"].drop_duplicates().head(max_series).tolist()
    if not selected_series:
        raise ValueError("No forecast series available for plotting.")

    plot_data = comparison.loc[comparison["series"].isin(selected_series)].copy()
    n_rows = len(selected_series)
    fig = make_subplots(rows=n_rows, cols=1, subplot_titles=selected_series, shared_xaxes=False)
    for row, series_name in enumerate(selected_series, start=1):
        series_data = plot_data.loc[plot_data["series"] == series_name]
        fig.add_trace(
            go.Scatter(
                x=series_data["date"],
                y=series_data["realized_return"],
                mode="lines",
                name="realized",
                line={"color": "black", "width": 1.5},
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=series_data["date"],
                y=series_data["predicted_return"],
                mode="lines",
                name="predicted",
                line={"color": "royalblue", "width": 1.5},
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="log return", row=row, col=1)
        fig.update_xaxes(title_text="date", showticklabels=True, row=row, col=1)

    fig.update_layout(
        height=max(400, 300 * n_rows),
        title=f"{model_name}: Predicted vs Realized Returns Over Time",
    )
    return fig
