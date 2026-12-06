from __future__ import annotations

import math
import plotly.graph_objects as go


def cell_xy(position: int, size: int, columns: int = 10):
    rows = math.ceil(size / columns)
    idx = position - 1
    row = idx // columns
    col_in_row = idx % columns
    col = col_in_row if row % 2 == 0 else columns - 1 - col_in_row
    return float(col), float(row)


def board_figure(engine, show_opponent: bool = True):
    n = engine.size
    columns = 10
    rows = math.ceil(n / columns)
    fig = go.Figure()

    for pos in range(1, n + 1):
        x, y = cell_xy(pos, n, columns)
        fig.add_shape(
            type="rect", x0=x - 0.46, x1=x + 0.46, y0=y - 0.46, y1=y + 0.46,
            line=dict(color="#CBD5E1", width=1),
            fillcolor="#F8FAFC" if (pos + (pos // columns)) % 2 else "#EAF2F8",
            layer="below",
        )
        fig.add_annotation(x=x - 0.33, y=y + 0.31, text=str(pos), showarrow=False,
                           font=dict(size=8, color="#475569"))

    # Ladders and snakes are drawn before player markers.
    for origin, destination in engine.board.ladders.items():
        x0, y0 = cell_xy(origin, n, columns)
        x1, y1 = cell_xy(destination, n, columns)
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines+markers",
            line=dict(color="#16A34A", width=4), marker=dict(size=5, color="#16A34A"),
            name="Ladder", legendgroup="ladder", showlegend=origin == next(iter(engine.board.ladders)),
            hovertemplate=f"Ladder {origin} → {destination}<extra></extra>",
        ))
    for origin, destination in engine.board.snakes.items():
        x0, y0 = cell_xy(origin, n, columns)
        x1, y1 = cell_xy(destination, n, columns)
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines+markers",
            line=dict(color="#DC2626", width=3, dash="dash"), marker=dict(size=5, color="#DC2626"),
            name="Snake", legendgroup="snake", showlegend=origin == next(iter(engine.board.snakes)),
            hovertemplate=f"Snake {origin} → {destination}<extra></extra>",
        ))

    px, py = cell_xy(engine.position, n, columns)
    fig.add_trace(go.Scatter(
        x=[px], y=[py], mode="markers+text", text=["PLAYER"], textposition="top center",
        marker=dict(size=20, color="#2563EB", line=dict(color="white", width=2)),
        name="Player", hovertemplate=f"Player at {engine.position}<extra></extra>",
    ))
    if show_opponent and engine.mode == "competitive":
        ox, oy = cell_xy(engine.opponent_position, n, columns)
        fig.add_trace(go.Scatter(
            x=[ox], y=[oy], mode="markers+text", text=["OPP"], textposition="bottom center",
            marker=dict(size=17, color="#F59E0B", symbol="diamond", line=dict(color="white", width=2)),
            name="Opponent", hovertemplate=f"Opponent at {engine.opponent_position}<extra></extra>",
        ))

    fig.update_layout(
        height=540 if n < 100 else 720,
        margin=dict(l=10, r=10, t=25, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        xaxis=dict(visible=False, range=[-0.6, 9.6], scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False, range=[-0.6, rows - 0.4]),
    )
    return fig
