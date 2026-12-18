"""
CS Analytics — Tactical War Room (Streamlit + DuckDB + Plotly)
Abas:
  1. Coach & Anti-Strat (KPIs macro, cards acionáveis, mapa de callouts e jogadores)
  2. Replay Tático 2D (Play / Pause + timeline por segundo, rastros e utility ativa)
  3. Heatmaps de Combate (Abates, Mortes, Opening Duels com Callouts)
  4. Utility & Execs (Smokes, Molotovs, Flashes, HE por callout e timing)

Uso:
    streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from src.coach_insights import TacticalInsight, compute_coach_report
from src.map_utils import (
    RADAR_SIZE,
    load_map_meta,
    load_radar_image,
    resolve_callouts,
    world_to_plot_coords,
)
from src.replay_viz import build_canvas_replay_html, list_rounds_for_map, load_round_replay_data

DB_PATH = Path("data/warehouse/cs_analytics.duckdb")

GRENADE_STYLES: dict[str, dict[str, str]] = {
    "smoke": {"label": "Smoke", "color": "#CBD5E1", "symbol": "circle"},
    "molotov": {"label": "Molotov / Inc.", "color": "#F97316", "symbol": "diamond"},
    "flashbang": {"label": "Flashbang", "color": "#FACC15", "symbol": "star"},
    "he": {"label": "HE Grenade", "color": "#EF4444", "symbol": "triangle-up"},
    "decoy": {"label": "Decoy", "color": "#A855F7", "symbol": "square"},
}


def _render_html(markup: str) -> None:
    """Remove indentação inicial de todas as linhas para evitar que o Markdown interprete HTML como bloco de código."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_custom_css() -> None:
    _render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 12% 0%, #111C33 0%, #090D16 48%, #070A12 100%);
            color: #F1F5F9;
        }

        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1460px;
        }

        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #0C1220 !important;
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stRadio label,
        section[data-testid="stSidebar"] .stSlider label {
            color: #94A3B8 !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.75) 100%);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 14px;
            padding: 18px 24px;
            margin-bottom: 18px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }
        .hero-title {
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .hero-sub {
            font-size: 0.85rem;
            color: #94A3B8;
            margin-top: 3px;
        }
        .hero-badges {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .pill-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 5px 11px;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(30, 41, 59, 0.75);
            color: #E2E8F0;
        }
        .pill-cyan { border-color: rgba(56, 189, 248, 0.45); color: #38BDF8; background: rgba(14, 165, 233, 0.12); }
        .pill-amber { border-color: rgba(245, 158, 11, 0.45); color: #FBBF24; background: rgba(245, 158, 11, 0.12); }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(15, 23, 42, 0.65);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.12);
            margin-bottom: 18px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 9px 18px;
            color: #94A3B8;
            font-weight: 600;
            font-size: 0.88rem;
            border: none !important;
            background: transparent;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 14px rgba(14, 165, 233, 0.32);
        }
        .stTabs [data-baseweb="tab-highlight"] { display: none; }

        /* KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 18px;
        }
        @media (max-width: 1000px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .kpi-card {
            background: rgba(17, 24, 39, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-top: 3px solid var(--accent, #38BDF8);
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 4px 0 2px 0;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #94A3B8;
        }

        /* Tactical Insight Cards */
        .insight-card {
            background: rgba(15, 23, 42, 0.86);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-left: 4px solid var(--stripe, #38BDF8);
            border-radius: 12px;
            padding: 15px 18px;
            margin-bottom: 12px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        }
        .insight-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }
        .insight-tag {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            padding: 3px 9px;
            border-radius: 999px;
            background: var(--tag-bg);
            color: var(--stripe);
        }
        .insight-metric {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            color: #E2E8F0;
            background: rgba(30, 41, 59, 0.9);
            padding: 3px 10px;
            border-radius: 6px;
        }
        .insight-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 4px 0;
        }
        .insight-evidence {
            font-size: 0.84rem;
            color: #94A3B8;
            margin-bottom: 9px;
        }
        .insight-action {
            font-size: 0.85rem;
            color: #E2E8F0;
            background: rgba(30, 41, 59, 0.55);
            border-radius: 8px;
            padding: 9px 12px;
            border: 1px solid rgba(148, 163, 184, 0.10);
        }

        /* Kill Feed HUD */
        .killfeed-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 8px 11px;
            margin-bottom: 6px;
            border-radius: 8px;
            background: rgba(17, 24, 39, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.12);
            font-size: 0.82rem;
        }
        .kf-ct { color: #38BDF8; font-weight: 700; }
        .kf-t { color: #FBBF24; font-weight: 700; }
        .kf-time {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: #94A3B8;
            min-width: 42px;
        }
        .kf-weapon {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            padding: 2px 7px;
            border-radius: 5px;
            background: rgba(51, 65, 85, 0.7);
            color: #CBD5E1;
        }
        .kf-callout {
            font-size: 0.74rem;
            color: #94A3B8;
        }
        .section-heading {
            font-size: 0.95rem;
            font-weight: 700;
            color: #E2E8F0;
            letter-spacing: 0.02em;
            margin: 6px 0 12px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        </style>
        """
    )


@st.cache_data(ttl=30)
def run_query(sql: str, params: list | None = None) -> pd.DataFrame:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return con.execute(sql, params or []).df()


def _kpi_color(value: float, good: float, bad: float) -> str:
    if value >= good:
        return "#10B981"
    if value <= bad:
        return "#EF4444"
    return "#F59E0B"


def render_kpi_strip(cards: list[tuple[str, str, str, str]]) -> None:
    items = []
    for label, val, sub, accent in cards:
        items.append(
            f'<div class="kpi-card" style="--accent:{accent};">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(val)}</div>'
            f'<div class="kpi-sub">{html.escape(sub)}</div>'
            f'</div>'
        )
    _render_html(f'<div class="kpi-grid">{"".join(items)}</div>')


def render_insight_card(ins: TacticalInsight) -> None:
    palette = {
        "critical": ("#EF4444", "rgba(239, 68, 68, 0.16)"),
        "warning": ("#F59E0B", "rgba(245, 158, 11, 0.16)"),
        "strength": ("#10B981", "rgba(16, 185, 129, 0.16)"),
    }
    stripe, tag_bg = palette.get(ins.severity, ("#38BDF8", "rgba(56, 189, 248, 0.16)"))
    _render_html(
        f"""
        <div class="insight-card" style="--stripe:{stripe};--tag-bg:{tag_bg};">
        <div class="insight-top">
        <span class="insight-tag">{html.escape(ins.tag)}</span>
        <span class="insight-metric">{html.escape(ins.metric)}</span>
        </div>
        <div class="insight-title">{html.escape(ins.title)}</div>
        <div class="insight-evidence">{html.escape(ins.evidence)}</div>
        <div class="insight-action"><b>Ação sugerida (Coach/IGL):</b> {html.escape(ins.recommendation)}</div>
        </div>
        """
    )


def _base_radar_figure(radar_img: Image.Image | None, title: str, size: int = 700) -> go.Figure:
    fig = go.Figure()
    if radar_img is not None:
        fig.add_layout_image(
            dict(
                source=radar_img,
                xref="x",
                yref="y",
                x=0,
                y=RADAR_SIZE,
                sizex=RADAR_SIZE,
                sizey=RADAR_SIZE,
                sizing="stretch",
                xanchor="left",
                yanchor="top",
                layer="below",
                opacity=0.92,
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E2E8F0")),
        width=size,
        height=size,
        margin=dict(l=8, r=8, t=44, b=8),
        paper_bgcolor="#090D16",
        plot_bgcolor="#090D16",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(color="#CBD5E1")),
        xaxis=dict(range=[0, RADAR_SIZE], visible=False, fixedrange=False),
        yaxis=dict(range=[0, RADAR_SIZE], visible=False, scaleanchor="x", scaleratio=1),
    )
    return fig


def build_heatmap_figure(df: pd.DataFrame, radar_img: Image.Image | None, title: str, show_points: bool = True) -> go.Figure:
    fig = _base_radar_figure(radar_img, title)
    if not df.empty:
        fig.add_trace(
            go.Histogram2dContour(
                x=df["px"],
                y=df["py"],
                ncontours=14,
                contours=dict(coloring="heatmap", showlines=False),
                colorscale=[
                    [0.0, "rgba(0, 0, 0, 0)"],
                    [0.25, "rgba(14, 165, 233, 0.35)"],
                    [0.55, "rgba(250, 204, 21, 0.55)"],
                    [0.80, "rgba(249, 115, 22, 0.75)"],
                    [1.0, "rgba(239, 68, 68, 0.90)"],
                ],
                showscale=False,
                hoverinfo="skip",
                name="Densidade",
            )
        )
        if show_points:
            fig.add_trace(
                go.Scatter(
                    x=df["px"],
                    y=df["py"],
                    mode="markers",
                    marker=dict(size=7, color="#F8FAFC", line=dict(width=1.3, color="#090D16"), opacity=0.9),
                    text=df["hover_text"],
                    hovertemplate="%{text}<extra></extra>",
                    name="Eventos",
                )
            )
    return fig


def build_utility_figure(df: pd.DataFrame, radar_img: Image.Image | None, title: str, show_density: bool = True) -> go.Figure:
    fig = _base_radar_figure(radar_img, title)
    if df.empty:
        return fig

    if show_density and len(df) >= 3:
        fig.add_trace(
            go.Histogram2dContour(
                x=df["px"],
                y=df["py"],
                ncontours=12,
                contours=dict(coloring="heatmap", showlines=False),
                colorscale=[
                    [0.0, "rgba(0, 0, 0, 0)"],
                    [0.35, "rgba(56, 189, 248, 0.22)"],
                    [0.70, "rgba(250, 204, 21, 0.42)"],
                    [1.0, "rgba(249, 115, 22, 0.68)"],
                ],
                showscale=False,
                hoverinfo="skip",
                name="Densidade",
            )
        )

    for g_type, group in df.groupby("grenade_type"):
        style = GRENADE_STYLES.get(str(g_type), {"label": str(g_type).title(), "color": "#38BDF8", "symbol": "circle"})
        fig.add_trace(
            go.Scatter(
                x=group["px"],
                y=group["py"],
                mode="markers",
                name=f"{style['label']} ({len(group)})",
                marker=dict(
                    size=9,
                    color=style["color"],
                    symbol=style["symbol"],
                    line=dict(width=1.2, color="#090D16"),
                    opacity=0.92,
                ),
                text=group["hover_text"],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    return fig


def build_callout_bubble_figure(zone_df: pd.DataFrame, radar_img: Image.Image | None, title: str) -> go.Figure:
    fig = _base_radar_figure(radar_img, title, size=660)
    if zone_df.empty:
        return fig

    sizes = (zone_df["total_duels"].clip(lower=1) * 5 + 15).clip(upper=54)
    hover = zone_df.apply(
        lambda r: (
            f"<b>{r['callout']}</b><br>"
            f"Duelos: {r['total_duels']} (K: {r['kills']} / D: {r['deaths']})<br>"
            f"1st Deaths: {r['first_deaths']} | Sem Trade: {r['untraded_deaths']}<br>"
            f"Duel WR: {r['duel_win_rate_pct']:.1f}% | Round WR: {r['round_win_rate_pct']:.1f}%<br>"
            f"Tempo médio: {r['avg_sec']:.1f}s | Jogadores: {r['players']}"
        ),
        axis=1,
    )
    fig.add_trace(
        go.Scatter(
            x=zone_df["px"],
            y=zone_df["py"],
            mode="markers+text",
            text=zone_df["callout"],
            textposition="top center",
            textfont=dict(size=11, color="#F8FAFC"),
            marker=dict(
                size=sizes,
                color=zone_df["duel_win_rate_pct"],
                colorscale=[[0.0, "#EF4444"], [0.5, "#F59E0B"], [1.0, "#10B981"]],
                cmin=0,
                cmax=100,
                colorbar=dict(title=dict(text="Duel WR %", font=dict(color="#CBD5E1")), tickfont=dict(color="#94A3B8"), thickness=12, len=0.65),
                line=dict(width=1.6, color="#F8FAFC"),
                opacity=0.9,
            ),
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            name="Callouts",
        )
    )
    return fig


def render_coach_tab(
    selected_map: str,
    target_team: str,
    selected_side: str,
    time_window: tuple[int, int],
    perspective: str,
    meta: dict[str, float],
    radar_img: Image.Image | None,
) -> None:
    report = compute_coach_report(
        db_path=DB_PATH,
        map_name=selected_map,
        target_team=target_team,
        side_filter=selected_side,
        time_window=time_window,
        perspective=perspective,
    )
    kpis = report["kpis"]

    render_kpi_strip(
        [
            ("Round Win Rate", f"{kpis['round_wr']:.1f}%", f"{kpis['rounds_won']}/{kpis['rounds_played']} rounds", _kpi_color(kpis["round_wr"], 55, 45)),
            ("Opening Duel WR", f"{kpis['opening_wr']:.1f}%", f"{kpis['first_kills']} FK • {kpis['first_deaths']} FD (~{kpis['avg_fk_sec']}s)", _kpi_color(kpis["opening_wr"], 55, 45)),
            ("Conversão 5v4", f"{kpis['conv_5v4']:.1f}%", f"Após {kpis['first_kills']} first kills", _kpi_color(kpis["conv_5v4"], 75, 65)),
            ("Recovery 4v5", f"{kpis['conv_4v5']:.1f}%", f"Após {kpis['first_deaths']} first deaths", _kpi_color(kpis["conv_4v5"], 35, 20)),
            ("Trade Rate (≤5s)", f"{kpis['trade_rate']:.1f}%", "Mortes vingadas pelo time", _kpi_color(kpis["trade_rate"], 40, 28)),
        ]
    )

    col_left, col_right = st.columns([1.15, 1.05], gap="large")

    with col_left:
        st.markdown('<div class="section-heading">📋 Briefing Automático — Pontos a Trabalhar & Reforçar</div>', unsafe_allow_html=True)
        insights = report["insights"]
        if not insights:
            st.info("Amostra ainda pequena nos filtros atuais para gerar recomendações automáticas. Amplie a janela de tempo ou selecione 'Todos' no lado.")
        else:
            for ins in insights:
                render_insight_card(ins)

        st.markdown('<div class="section-heading">👤 Impacto & Abertura por Jogador</div>', unsafe_allow_html=True)
        pdf = report["player_df"]
        if not pdf.empty:
            st.dataframe(
                pdf.rename(
                    columns={
                        "player_name": "Jogador",
                        "kills": "K",
                        "deaths": "D",
                        "kd": "K/D",
                        "first_kills": "FK",
                        "first_deaths": "FD",
                        "opening_diff": "FK-FD",
                        "untraded_deaths": "Sem Trade",
                        "top_callout": "Zona Principal",
                    }
                )[["Jogador", "K", "D", "K/D", "FK", "FD", "FK-FD", "Sem Trade", "Zona Principal"]],
                width="stretch",
                hide_index=True,
            )

    with col_right:
        st.markdown(f'<div class="section-heading">🗺️ Mapa de Força vs Vulnerabilidade ({time_window[0]}–{time_window[1]}s)</div>', unsafe_allow_html=True)
        cdf = report["callout_df"]
        if cdf.empty:
            st.info("Nenhum duelo registrado na janela selecionada.")
        else:
            cdf_plot = world_to_plot_coords(cdf, "mean_x", "mean_y", meta)
            fig = build_callout_bubble_figure(
                cdf_plot,
                radar_img,
                title=f"{target_team} ({selected_side}) • Vermelho = Vulnerável | Verde = Forte",
            )
            st.plotly_chart(fig, width="stretch")

            st.dataframe(
                cdf[
                    ["callout", "total_duels", "kills", "deaths", "first_deaths", "untraded_deaths", "duel_win_rate_pct", "avg_sec"]
                ].rename(
                    columns={
                        "callout": "Callout",
                        "total_duels": "Duelos",
                        "kills": "K",
                        "deaths": "D",
                        "first_deaths": "1st D",
                        "untraded_deaths": "S/ Trade",
                        "duel_win_rate_pct": "Duel WR%",
                        "avg_sec": "Tempo(s)",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=260,
            )


def render_replay_tab(selected_map: str, meta: dict[str, float], radar_img: Image.Image | None) -> None:
    rounds_df = list_rounds_for_map(DB_PATH, selected_map)
    if rounds_df.empty:
        st.info("Nenhum round disponível para replay neste mapa.")
        return

    options = []
    for _, r in rounds_df.iterrows():
        fk_txt = f"1st Kill {r['first_kill_sec']}s" if pd.notna(r["first_kill_sec"]) else "Sem kills"
        winner_team = r["ct_team"] if r["winner_side"] == "CT" else r["t_team"]
        options.append(
            f"R{int(r['round_num']):02d} • {r['winner_side']} Win ({winner_team}) • {r['win_reason']} • {fk_txt}"
        )

    chosen_idx = st.selectbox("Selecione o Round para Replay 2D (60 FPS • Espaço = Play/Pause)", range(len(options)), format_func=lambda i: options[i])
    chosen = rounds_df.iloc[chosen_idx]

    ticks_df, kills_df, grenades_df = load_round_replay_data(
        DB_PATH, str(chosen["match_id"]), int(chosen["round_num"]), selected_map, meta
    )

    col_replay, col_feed = st.columns([1.8, 1.0], gap="large")
    with col_replay:
        replay_html = build_canvas_replay_html(
            ticks_df=ticks_df,
            kills_df=kills_df,
            grenades_df=grenades_df,
            radar_img=radar_img,
            meta=meta,
            ct_team=str(chosen["ct_team"]),
            t_team=str(chosen["t_team"]),
            round_num=int(chosen["round_num"]),
            winner_side=str(chosen["winner_side"]),
            win_reason=str(chosen["win_reason"]),
        )
        components.html(replay_html, height=845, scrolling=False)

    with col_feed:
        st.markdown('<div class="section-heading">⚡ Kill Feed Cronológico do Round</div>', unsafe_allow_html=True)
        if kills_df.empty:
            st.caption("Nenhum abate neste round.")
        else:
            for _, k in kills_df.iterrows():
                att_cls = "kf-ct" if k["attacker_side"] == "CT" else "kf-t"
                vic_cls = "kf-ct" if k["victim_side"] == "CT" else "kf-t"
                hs_icon = " 🎯" if k["is_headshot"] else ""
                fk_badge = " <b>[1st]</b>" if k["is_first_kill"] else ""
                _render_html(
                    f"""
                    <div class="killfeed-row">
                    <span class="kf-time">{k['sec']:.1f}s</span>
                    <div style="flex:1;">
                    <span class="{att_cls}">{html.escape(str(k['attacker_name']))}</span>
                    <span class="kf-weapon">{html.escape(str(k['weapon']))}{hs_icon}</span>
                    <span class="{vic_cls}">{html.escape(str(k['victim_name']))}</span>{fk_badge}
                    <div class="kf-callout">📍 {html.escape(str(k['callout']))}</div>
                    </div>
                    </div>
                    """
                )

        st.markdown('<div class="section-heading" style="margin-top:18px;">💨 Granadas Usadas no Round</div>', unsafe_allow_html=True)
        if grenades_df.empty:
            st.caption("Nenhuma granada registrada neste round.")
        else:
            st.dataframe(
                grenades_df[["sec", "thrower_name", "thrower_side", "grenade_type", "callout"]].rename(
                    columns={"sec": "s", "thrower_name": "Jogador", "thrower_side": "Lado", "grenade_type": "Tipo", "callout": "Callout"}
                ),
                width="stretch",
                hide_index=True,
                height=340,
            )


def render_kills_tab(
    selected_map: str,
    selected_team: str,
    selected_side: str,
    time_window: tuple[int, int],
    meta: dict[str, float],
    radar_img: Image.Image | None,
) -> None:
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        metric_mode = st.selectbox(
            "Camada de Combate",
            [
                "Mortes sofridas (onde o time morre)",
                "Abates realizados (de onde o time mata)",
                "First Kills (Opening Duels)",
            ],
        )
    with col_ctrl2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        show_points = st.checkbox("Exibir pontos individuais", value=True, key="kills_pts")

    is_death_view = metric_mode.startswith("Mortes")
    x_col, y_col, z_col = (
        ("victim_x", "victim_y", "victim_z") if is_death_view else ("attacker_x", "attacker_y", "attacker_z")
    )
    team_col = "victim_team" if is_death_view else "attacker_team"
    side_col = "victim_side" if is_death_view else "attacker_side"

    conditions = [
        "map_name = ?",
        "round_time_sec BETWEEN ? AND ?",
        f"{x_col} IS NOT NULL AND {y_col} IS NOT NULL",
    ]
    params: list = [selected_map, time_window[0], time_window[1]]
    if selected_team != "Todos":
        conditions.append(f"{team_col} = ?")
        params.append(selected_team)
    if selected_side != "Todos":
        conditions.append(f"{side_col} = ?")
        params.append(selected_side)
    if metric_mode.startswith("First Kills"):
        conditions.append("is_first_kill = TRUE")

    events_df = run_query(
        f"""
        SELECT
            round_num, ROUND(round_time_sec, 1) AS sec,
            attacker_name, attacker_team, attacker_side,
            victim_name, victim_team, victim_side,
            weapon, is_headshot, is_first_kill,
            {x_col} AS world_x, {y_col} AS world_y, {z_col} AS world_z
        FROM kills
        WHERE {' AND '.join(conditions)}
        ORDER BY round_num, sec
        """,
        params,
    )

    if not events_df.empty:
        events_df["callout"] = resolve_callouts(selected_map, events_df["world_x"], events_df["world_y"], events_df["world_z"])
        plot_df = world_to_plot_coords(events_df, "world_x", "world_y", meta)
        plot_df["hover_text"] = plot_df.apply(
            lambda r: (
                f"<b>R{r['round_num']} ({r['sec']}s) — {r['callout']}</b><br>"
                f"{r['attacker_name']} ({r['attacker_side']}) → {r['victim_name']} ({r['victim_side']})<br>"
                f"Arma: {r['weapon']} | HS: {'Sim' if r['is_headshot'] else 'Não'}"
            ),
            axis=1,
        )
    else:
        events_df["callout"] = []
        plot_df = pd.DataFrame(columns=["px", "py", "hover_text"])

    col_map, col_tbl = st.columns([1.8, 1.0], gap="large")
    with col_map:
        fig = build_heatmap_figure(
            plot_df,
            radar_img,
            title=f"{selected_map} • {selected_team} ({selected_side}) • {time_window[0]}–{time_window[1]}s",
            show_points=show_points,
        )
        st.plotly_chart(fig, width="stretch")

    with col_tbl:
        st.markdown('<div class="section-heading">🎯 Registro de Eventos</div>', unsafe_allow_html=True)
        if events_df.empty:
            st.caption("Nenhum evento para os filtros selecionados.")
        else:
            st.dataframe(
                events_df[["round_num", "sec", "callout", "attacker_name", "victim_name", "weapon", "is_first_kill"]].rename(
                    columns={"round_num": "R", "sec": "s", "callout": "Callout", "attacker_name": "Atacante", "victim_name": "Vítima", "weapon": "Arma", "is_first_kill": "1st"}
                ),
                width="stretch",
                hide_index=True,
                height=640,
            )


def render_utility_tab(
    selected_map: str,
    selected_team: str,
    selected_side: str,
    time_window: tuple[int, int],
    meta: dict[str, float],
    radar_img: Image.Image | None,
) -> None:
    col_u1, col_u2 = st.columns([3, 1])
    with col_u1:
        selected_types = st.multiselect(
            "Tipos de granada",
            options=["smoke", "molotov", "flashbang", "he", "decoy"],
            default=["smoke", "molotov", "flashbang", "he"],
            format_func=lambda t: GRENADE_STYLES.get(t, {}).get("label", t.title()),
        )
    with col_u2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        show_density = st.checkbox("Camada de densidade", value=True, key="util_density")

    if not selected_types:
        st.info("Selecione ao menos um tipo de granada.")
        return

    placeholders = ", ".join(["?"] * len(selected_types))
    conditions = [
        "map_name = ?",
        "round_time_sec BETWEEN ? AND ?",
        f"grenade_type IN ({placeholders})",
        "x IS NOT NULL AND y IS NOT NULL",
    ]
    params: list = [selected_map, time_window[0], time_window[1], *selected_types]
    if selected_team != "Todos":
        conditions.append("thrower_team = ?")
        params.append(selected_team)
    if selected_side != "Todos":
        conditions.append("thrower_side = ?")
        params.append(selected_side)

    util_df = run_query(
        f"""
        SELECT round_num, ROUND(round_time_sec, 1) AS sec, thrower_name, thrower_team, thrower_side, grenade_type, x, y, z
        FROM grenades
        WHERE {' AND '.join(conditions)}
        ORDER BY round_num, sec
        """,
        params,
    )

    if not util_df.empty:
        util_df["callout"] = resolve_callouts(selected_map, util_df["x"], util_df["y"], util_df["z"])
        plot_df = world_to_plot_coords(util_df, "x", "y", meta)
        plot_df["hover_text"] = plot_df.apply(
            lambda r: (
                f"<b>{GRENADE_STYLES.get(r['grenade_type'], {}).get('label', r['grenade_type'])} — {r['callout']}</b><br>"
                f"R{r['round_num']} ({r['sec']}s) • {r['thrower_name']} ({r['thrower_team']} / {r['thrower_side']})"
            ),
            axis=1,
        )
    else:
        util_df["callout"] = []
        plot_df = pd.DataFrame(columns=["px", "py", "grenade_type", "hover_text"])

    col_map, col_tbl = st.columns([1.8, 1.0], gap="large")
    with col_map:
        fig = build_utility_figure(
            plot_df,
            radar_img,
            title=f"Utility Map • {selected_map} • {selected_team} ({selected_side}) • {time_window[0]}–{time_window[1]}s",
            show_density=show_density,
        )
        st.plotly_chart(fig, width="stretch")

    with col_tbl:
        st.markdown('<div class="section-heading">💨 Top Callouts com Utility</div>', unsafe_allow_html=True)
        if util_df.empty:
            st.caption("Nenhuma granada encontrada para os filtros selecionados.")
        else:
            agg = (
                util_df.groupby(["callout", "grenade_type"], as_index=False)
                .agg(
                    qtd=("round_num", "count"),
                    tempo_s=("sec", "mean"),
                    jogadores=("thrower_name", lambda s: ", ".join(sorted(set(s)))),
                )
                .sort_values("qtd", ascending=False)
            )
            agg["tempo_s"] = agg["tempo_s"].round(1)
            st.dataframe(
                agg.rename(columns={"callout": "Callout", "grenade_type": "Granada", "qtd": "Qtd", "tempo_s": "Média (s)", "jogadores": "Jogadores"}),
                width="stretch",
                hide_index=True,
                height=640,
            )


def main() -> None:
    st.set_page_config(page_title="CS Analytics — Tactical War Room", page_icon="🎯", layout="wide")
    inject_custom_css()

    if not DB_PATH.exists():
        st.warning(f"Banco DuckDB não encontrado em `{DB_PATH}`. Execute `python src/ingest.py data/raw/`.")
        return

    maps_df = run_query("SELECT DISTINCT map_name FROM matches ORDER BY map_name")
    if maps_df.empty:
        st.info("Nenhuma partida ingerida ainda.")
        return

    with st.sidebar:
        st.markdown("### 🎯 CS ANALYTICS")
        st.caption("Tactical War Room • CS2 Pro Demos")
        st.divider()

        selected_map = st.selectbox("Mapa", maps_df["map_name"].tolist())

        teams_df = run_query(
            """
            SELECT DISTINCT team FROM (
                SELECT attacker_team AS team FROM kills WHERE map_name = ?
                UNION
                SELECT victim_team AS team FROM kills WHERE map_name = ?
            ) WHERE team IS NOT NULL AND team <> '' AND team NOT LIKE 'Side_%'
            ORDER BY team
            """,
            [selected_map, selected_map],
        )
        teams_list = teams_df["team"].tolist()
        selected_team = st.selectbox("Time em foco", teams_list if teams_list else ["Todos"])

        perspective_label = st.radio(
            "Modo de Análise",
            ["Meu Time (Coach / Melhorar)", "Adversário (Anti-Strat)"],
            help="Ajusta as recomendações táticas para corrigir falhas do próprio time ou explorar fraquezas do adversário.",
        )
        perspective = "meu_time" if perspective_label.startswith("Meu Time") else "adversario"

        selected_side = st.radio("Lado", ["Todos", "CT", "T"], horizontal=True)

        time_window = st.slider(
            "Janela do Round (segundos)",
            min_value=0,
            max_value=115,
            value=(0, 30),
            help="0–30s foca em controle inicial de mapa, defaults e opening duels.",
        )

    meta = load_map_meta(selected_map)
    if meta is None:
        st.error(f"Metadados de coordenadas não encontrados para `{selected_map}`.")
        return
    radar_img = load_radar_image(selected_map)

    # Hero Header
    mode_badge = "COACH REVIEW" if perspective == "meu_time" else "ANTI-STRAT"
    _render_html(
        f"""
        <div class="hero-banner">
        <div>
        <div class="hero-title">CS ANALYTICS // TACTICAL WAR ROOM</div>
        <div class="hero-sub">Inteligência tática, replay 2D (60 FPS) e diagnóstico automatizado de demos profissionais de CS2</div>
        </div>
        <div class="hero-badges">
        <span class="pill-badge pill-cyan">{html.escape(selected_map.upper())}</span>
        <span class="pill-badge pill-amber">{html.escape(selected_team)} • {html.escape(selected_side)}</span>
        <span class="pill-badge">{mode_badge} • {time_window[0]}–{time_window[1]}s</span>
        </div>
        </div>
        """
    )

    tab_coach, tab_replay, tab_kills, tab_util = st.tabs(
        [
            "🧠 Coach & Anti-Strat",
            "▶️ Replay Tático 2D",
            "🎯 Heatmaps de Combate",
            "💨 Utility & Execs",
        ]
    )

    with tab_coach:
        render_coach_tab(selected_map, selected_team, selected_side, time_window, perspective, meta, radar_img)

    with tab_replay:
        render_replay_tab(selected_map, meta, radar_img)

    with tab_kills:
        render_kills_tab(selected_map, selected_team, selected_side, time_window, meta, radar_img)

    with tab_util:
        render_utility_tab(selected_map, selected_team, selected_side, time_window, meta, radar_img)


if __name__ == "__main__":
    main()
