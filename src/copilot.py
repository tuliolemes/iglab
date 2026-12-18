"""
PRESENTE — Motor de IA Tática Neuro-Simbólica ("O Professor" & "Modo Bad FalleN").

Combina:
  1. 5 Tools determinísticas sobre o DuckDB (zero alucinação numérica)
  2. Hybrid Local Playbook RAG sobre data/playbook/*.md (BM25/TF-IDF + boost de mapa/callout)
  3. Geração de ui_actions[] para controlar o Replay 2D diretamente (abrir round, seek -3s, zoom no callout)
  4. 100% funcional offline/local (e preparado para plugar LLM via GEMINI_API_KEY se configurado)
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from src.coach_insights import compute_coach_report
from src.map_utils import load_map_meta

PLAYBOOK_DIR = Path(__file__).resolve().parent.parent / "data" / "playbook"


def _norm_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", _norm_text(text)) if len(t) >= 2]


@dataclass
class PlaybookChunk:
    source: str
    title: str
    content: str
    tokens: list[str]


def _load_playbook_chunks() -> list[PlaybookChunk]:
    chunks: list[PlaybookChunk] = []
    if not PLAYBOOK_DIR.exists():
        return chunks

    for md_file in sorted(PLAYBOOK_DIR.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        sections = re.split(r"\n(?=## )", raw)
        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("## "):
                continue
            lines = sec.splitlines()
            title = lines[0].replace("## ", "").strip()
            body = "\n".join(lines[1:]).strip()
            chunks.append(
                PlaybookChunk(
                    source=md_file.name,
                    title=title,
                    content=body,
                    tokens=_tokenize(f"{md_file.stem} {title} {body}"),
                )
            )
    return chunks


def retrieve_playbook(query: str, map_name: str, top_k: int = 2) -> list[dict[str, str]]:
    """Retriever léxico estilo BM25 local sobre os protocolos do Playbook."""
    chunks = _load_playbook_chunks()
    if not chunks:
        return []

    q_tokens = _tokenize(f"{query} {map_name.replace('de_', '')}")
    if not q_tokens:
        return []

    n_docs = len(chunks)
    df: dict[str, int] = {}
    for c in chunks:
        for tok in set(c.tokens):
            df[tok] = df.get(tok, 0) + 1

    avgdl = sum(len(c.tokens) for c in chunks) / max(1, n_docs)
    map_short = map_name.replace("de_", "").lower()

    scored: list[tuple[float, PlaybookChunk]] = []
    for c in chunks:
        dl = max(1, len(c.tokens))
        tf_map: dict[str, int] = {}
        for tok in c.tokens:
            tf_map[tok] = tf_map.get(tok, 0) + 1

        score = 0.0
        for qt in set(q_tokens):
            tf = tf_map.get(qt, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
            score += idf * ((tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / avgdl)))

        # Boost para protocolos do próprio mapa ou doutrina macro
        if map_short in c.source.lower():
            score *= 1.45
        elif "macro" in c.source.lower():
            score *= 1.15
        else:
            score *= 0.35

        if score > 0:
            scored.append((score, c))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {"source": c.source, "title": c.title, "content": c.content}
        for _, c in scored[:top_k]
    ]


def _world_to_canvas(x: float | None, y: float | None, meta: dict[str, float] | None) -> tuple[float | None, float | None]:
    if x is None or y is None or meta is None:
        return None, None
    return round((float(x) - meta["pos_x"]) / meta["scale"], 1), round((meta["pos_y"] - float(y)) / meta["scale"], 1)


def _buy_sql_clause(buy_filter: str, side_expr: str) -> str:
    if buy_filter == "gun_rounds":
        return f"AND (CASE WHEN {side_expr} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'full'"
    if buy_filter == "pistol":
        return f"AND (CASE WHEN {side_expr} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'pistol'"
    if buy_filter == "eco_force":
        return f"AND (CASE WHEN {side_expr} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) IN ('eco', 'force')"
    return ""


def tool_find_matching_rounds(
    db_path: Path,
    map_name: str,
    team: str,
    side: str = "Todos",
    buy_filter: str = "Todos",
    callout_hint: str | None = None,
    player_hint: str | None = None,
    deaths_only: bool = True,
    untraded_only: bool = False,
    t_min: int = 0,
    t_max: int = 160,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Tool determinística no DuckDB: localiza os rounds e lances exatos para abrir no Replay 2D."""
    meta = load_map_meta(map_name)
    conds = [
        "k.map_name = ?",
        "k.is_teamkill = FALSE",
        "k.is_world_kill = FALSE",
        "k.is_post_round = FALSE",
        "k.round_time_sec BETWEEN ? AND ?",
    ]
    params: list[Any] = [map_name, t_min, t_max]

    if deaths_only:
        conds.append("k.victim_team = ?")
        params.append(team)
        side_expr = "k.victim_side"
        callout_expr = "k.victim_callout"
        player_expr = "k.victim_name"
        x_expr, y_expr = "k.victim_x", "k.victim_y"
    else:
        conds.append("k.attacker_team = ?")
        params.append(team)
        side_expr = "k.attacker_side"
        callout_expr = "k.attacker_callout"
        player_expr = "k.attacker_name"
        x_expr, y_expr = "k.attacker_x", "k.attacker_y"

    if side != "Todos":
        conds.append(f"{side_expr} = ?")
        params.append(side)
    if untraded_only and deaths_only:
        conds.append("k.was_traded = FALSE")
    if callout_hint:
        conds.append(f"LOWER({callout_expr}) LIKE ?")
        params.append(f"%{callout_hint.lower()}%")
    if player_hint:
        conds.append(f"LOWER({player_expr}) LIKE ?")
        params.append(f"%{player_hint.lower()}%")

    buy_clause = _buy_sql_clause(buy_filter, side_expr)

    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute(
            f"""
            SELECT
                k.match_id,
                k.map_name,
                k.round_num,
                ROUND(k.round_time_sec, 1) AS sec,
                k.attacker_name,
                k.victim_name,
                k.weapon,
                k.is_first_kill,
                k.was_traded,
                {callout_expr} AS callout,
                {x_expr} AS x,
                {y_expr} AS y,
                r.winner_side,
                r.ct_buy_type,
                r.t_buy_type
            FROM kills k
            JOIN rounds r ON k.match_id = r.match_id AND k.round_num = r.round_num
            WHERE {' AND '.join(conds)}
              {buy_clause}
            ORDER BY k.is_first_kill DESC, k.round_time_sec ASC
            LIMIT ?
            """,
            [*params, limit],
        ).df()

    clips: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        cx, cy = _world_to_canvas(r["x"], r["y"], meta)
        sec = float(r["sec"])
        clips.append(
            {
                "type": "open_replay",
                "match_id": str(r["match_id"]),
                "map_name": str(r["map_name"]),
                "round_num": int(r["round_num"]),
                "sec": sec,
                "seek_sec": max(0.0, round(sec - 3.0, 1)),
                "zoom_cx": cx,
                "zoom_cy": cy,
                "callout": str(r["callout"]),
                "attacker": str(r["attacker_name"]),
                "victim": str(r["victim_name"]),
                "weapon": str(r["weapon"]),
                "is_first_kill": bool(r["is_first_kill"]),
                "label": f"▶ R{int(r['round_num']):02d} ({sec:.1f}s) {r['callout']}: {r['attacker_name']} -> {r['victim_name']}",
            }
        )
    return clips


def tool_utility_top(
    db_path: Path,
    map_name: str,
    team: str,
    side: str = "Todos",
    buy_filter: str = "Todos",
    t_min: int = 0,
    t_max: int = 35,
) -> list[dict[str, Any]]:
    conds = ["g.map_name = ?", "g.thrower_team = ?", "g.round_time_sec BETWEEN ? AND ?"]
    params: list[Any] = [map_name, team, t_min, t_max]
    if side != "Todos":
        conds.append("g.thrower_side = ?")
        params.append(side)
    buy_clause = _buy_sql_clause(buy_filter, "g.thrower_side")

    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute(
            f"""
            SELECT
                g.callout,
                g.grenade_type,
                COUNT(*) AS qtd,
                ROUND(AVG(g.round_time_sec), 1) AS avg_sec
            FROM grenades g
            JOIN rounds r ON g.match_id = r.match_id AND g.round_num = r.round_num
            WHERE {' AND '.join(conds)}
              {buy_clause}
            GROUP BY g.callout, g.grenade_type
            ORDER BY qtd DESC
            LIMIT 5
            """,
            params,
        ).df()

    return df.to_dict(orient="records") if not df.empty else []


def ask_professor_copilot(
    db_path: Path,
    question: str,
    map_name: str,
    team: str,
    side: str = "Todos",
    buy_filter: str = "Todos",
    t_min: int = 0,
    t_max: int = 160,
    persona: str = "professor",
    match_id: str | None = None,
    lang: str = "pt",
) -> dict[str, Any]:
    en = lang.lower().startswith("en")
    q_norm = _norm_text(question)
    perspective = (
        "adversario"
        if (persona == "bad_fallen" or "anti-strat" in q_norm or "antistrat" in q_norm or "punir" in q_norm or "explorar" in q_norm or "punish" in q_norm or "exploit" in q_norm)
        else "meu_time"
    )

    eff_buy = buy_filter
    if "gun round" in q_norm or "full buy" in q_norm or "armado" in q_norm:
        eff_buy = "gun_rounds"
    elif "pistol" in q_norm:
        eff_buy = "pistol"

    eff_tmin, eff_tmax = t_min, t_max
    if any(k in q_norm for k in ("30s", "inicio", "abertura", "opening", "default", "early")):
        eff_tmin, eff_tmax = 0, 30

    report = compute_coach_report(
        db_path=db_path,
        map_name=map_name,
        target_team=team,
        side_filter=side,
        time_window=(eff_tmin, eff_tmax),
        perspective=perspective,
        buy_filter=eff_buy,
        match_id=match_id,
        lang=lang,
    )
    kpis = report["kpis"]
    callout_df = report["callout_df"]
    player_df = report["player_df"]
    insights = report["insights"]

    tool_trace: list[str] = [
        f"get_team_kpis(map={map_name}, team={team}, side={side}, buy={eff_buy})",
        f"get_callout_stats(window={eff_tmin}-{eff_tmax}s)",
    ]

    # Detecta se a pergunta cita um jogador específico do roster (match por palavra inteira para evitar 'iM' em 'time')
    mentioned_player: str | None = None
    if not player_df.empty:
        for pname in player_df["player_name"].tolist():
            p_norm = _norm_text(str(pname))
            if p_norm and re.search(rf"\b{re.escape(p_norm)}\b", q_norm):
                mentioned_player = str(pname)
                break

    # Detecta se a pergunta cita um callout específico
    mentioned_callout: str | None = None
    if not callout_df.empty:
        for cname in callout_df["callout"].tolist():
            if _norm_text(str(cname)) in q_norm:
                mentioned_callout = str(cname)
                break

    # Classifica intenção principal
    ask_trade_player = any(k in q_norm for k in ("trade", "sem trade", "isolad", "jogador", "quem mais", "expost")) or mentioned_player is not None
    ask_utility = any(k in q_norm for k in ("granada", "smoke", "molotov", "flash", "utility", "utilitaria", "timing"))
    ask_antistrat = perspective == "adversario"

    # 2. Busca rounds reais (ui_actions) no DuckDB
    ui_actions: list[dict[str, Any]] = []
    rag_query = question

    if ask_trade_player:
        target_player = mentioned_player
        if not target_player and not player_df.empty:
            target_player = str(player_df.sort_values(["untraded_deaths", "first_deaths"], ascending=False).iloc[0]["player_name"])
        ui_actions = tool_find_matching_rounds(
            db_path, map_name, team, side, eff_buy,
            callout_hint=mentioned_callout, player_hint=target_player,
            deaths_only=True, untraded_only=("trade" in q_norm), t_min=eff_tmin, t_max=eff_tmax, limit=4,
        )
        tool_trace.append(f"find_matching_rounds(player={target_player}, untraded={'trade' in q_norm})")
        rag_query += f" trade spacing {mentioned_callout or ''}"
    else:
        target_callout = mentioned_callout
        if not target_callout and not callout_df.empty:
            leaks = callout_df[callout_df["deaths"] >= 1].sort_values(["first_deaths", "deaths", "duel_win_rate_pct"], ascending=[False, False, True])
            if not leaks.empty:
                target_callout = str(leaks.iloc[0]["callout"])
        ui_actions = tool_find_matching_rounds(
            db_path, map_name, team, side, eff_buy,
            callout_hint=target_callout, deaths_only=True, t_min=eff_tmin, t_max=eff_tmax, limit=4,
        )
        if not ui_actions:
            ui_actions = tool_find_matching_rounds(
                db_path, map_name, team, side, eff_buy,
                callout_hint=target_callout, deaths_only=True, t_min=0, t_max=160, limit=4,
            )
        tool_trace.append(f"find_matching_rounds(callout={target_callout}, window={eff_tmin}-{eff_tmax}s)")
        if target_callout:
            rag_query += f" {target_callout}"

    util_top = tool_utility_top(db_path, map_name, team, side, eff_buy, eff_tmin, max(eff_tmax, 35))
    if ask_utility or util_top:
        tool_trace.append(f"get_utility_timings(map={map_name}, team={team})")

    # 3. Hybrid Local RAG no Playbook
    playbook_refs = retrieve_playbook(rag_query, map_name, top_k=2)

    # 4. Síntese curta e direta (português natural ou inglês, sem travessões)
    is_bad = persona == "bad_fallen"
    map_label = map_name.replace("de_", "").upper()
    if en:
        buy_label = {"Todos": "All rounds", "gun_rounds": "Gun Rounds", "pistol": "Pistols", "eco_force": "Eco/Force"}.get(eff_buy, eff_buy)
    else:
        buy_label = {"Todos": "Todos os rounds", "gun_rounds": "Gun Rounds", "pistol": "Pistols", "eco_force": "Eco/Force"}.get(eff_buy, eff_buy)

    if ask_trade_player and not player_df.empty:
        p_row = (
            player_df[player_df["player_name"] == mentioned_player].iloc[0]
            if mentioned_player and (player_df["player_name"] == mentioned_player).any()
            else player_df.sort_values(["untraded_deaths", "first_deaths"], ascending=False).iloc[0]
        )
        if en:
            headline = (
                f"**{p_row['player_name']}** has **{int(p_row['untraded_deaths'])} untraded deaths** "
                f"({int(p_row['first_kills'])} FK / {int(p_row['first_deaths'])} FD) around **{p_row['top_callout']}**."
            )
            short_action = (
                f"Target his timing at **{p_row['top_callout']}** with a fast double-peek. He rarely has trade cover."
                if is_bad
                else f"Pair a support player closer to him at **{p_row['top_callout']}** to guarantee trades."
            )
        else:
            headline = (
                f"**{p_row['player_name']}** concentra **{int(p_row['untraded_deaths'])} mortes sem trade** "
                f"({int(p_row['first_kills'])} FK / {int(p_row['first_deaths'])} FD) em **{p_row['top_callout']}**."
            )
            short_action = (
                f"Marque o timing dele em **{p_row['top_callout']}** com double-peek, pois ele quase sempre fica sem cobertura."
                if is_bad
                else f"Aproxime um suporte dele em **{p_row['top_callout']}** para transformar baixas isoladas em trocas."
            )
    elif not callout_df.empty:
        c_row = (
            callout_df[callout_df["callout"] == mentioned_callout].iloc[0]
            if mentioned_callout and (callout_df["callout"] == mentioned_callout).any()
            else callout_df.sort_values(["first_deaths", "deaths", "duel_win_rate_pct"], ascending=[False, False, True]).iloc[0]
        )
        if en:
            if is_bad or ask_antistrat:
                headline = (
                    f"Attack **{c_row['callout']}** (~{c_row['avg_sec']:.0f}s): **{team}** loses "
                    f"**{100 - c_row['duel_win_rate_pct']:.0f}% of duels** there ({int(c_row['deaths'])}D, {int(c_row['untraded_deaths'])} untraded)."
                )
                short_action = f"Run a pop-flash or fast split into **{c_row['callout']}** against {c_row['players']}."
            else:
                headline = (
                    f"**{c_row['callout']}** is the main weakness: **{int(c_row['deaths'])} deaths** "
                    f"({c_row['duel_win_rate_pct']:.0f}% WR, {int(c_row['untraded_deaths'])} untraded, ~{c_row['avg_sec']:.0f}s)."
                )
                short_action = f"Adjust **{c_row['callout']}** with a support flash before {c_row['avg_sec']:.0f}s or concede early space for trades."
        else:
            if is_bad or ask_antistrat:
                headline = (
                    f"Ataque **{c_row['callout']}** (~{c_row['avg_sec']:.0f}s): **{team}** perde "
                    f"**{100 - c_row['duel_win_rate_pct']:.0f}% dos duelos** ali ({int(c_row['deaths'])}D, {int(c_row['untraded_deaths'])} sem trade)."
                )
                short_action = f"Force pop-flash ou split rapido em **{c_row['callout']}** contra {c_row['players']}."
            else:
                headline = (
                    f"**{c_row['callout']}** e o principal ponto fraco: **{int(c_row['deaths'])} deaths** "
                    f"({c_row['duel_win_rate_pct']:.0f}% WR, {int(c_row['untraded_deaths'])} sem trade, ~{c_row['avg_sec']:.0f}s)."
                )
                short_action = f"Ajuste **{c_row['callout']}** com flash de suporte antes dos {c_row['avg_sec']:.0f}s ou ceda o primeiro contato para jogar trade."
    else:
        if en:
            headline = f"**{team}** on **{map_label}**: **{kpis['round_wr']:.0f}% WR** ({kpis['rounds_won']}/{kpis['rounds_played']} rounds)."
            short_action = insights[0].recommendation if insights else "Switch window to Full Round to inspect more patterns."
        else:
            headline = f"**{team}** em **{map_label}**: **{kpis['round_wr']:.0f}% WR** ({kpis['rounds_won']}/{kpis['rounds_played']} rounds)."
            short_action = insights[0].recommendation if insights else "Amplie a janela para Round Inteiro para ver padroes detalhados."

    if en:
        details_bullets = [
            f"- **Scope:** {team}, {map_label} ({side}, {buy_label}, {eff_tmin}-{eff_tmax}s)",
            f"- **Macro:** {kpis['round_wr']:.1f}% WR ({kpis['rounds_won']}/{kpis['rounds_played']}), Opening {kpis['first_kills']} FK / {kpis['first_deaths']} FD, 5v4: {kpis['conv_5v4']:.0f}%, Trade: {kpis['trade_rate']:.0f}%",
        ]
        if kpis.get("plants", 0) > 0:
            details_bullets.append(
                f"- **Bomb / Post-Plant:** {kpis['plants']} plants (A: {kpis.get('plants_a', 0)}, B: {kpis.get('plants_b', 0)}, avg {kpis.get('avg_plant_sec', 0):.0f}s)"
            )
        if util_top:
            u0 = util_top[0]
            details_bullets.append(f"- **Utility:** {int(u0['qtd'])}x {u0['grenade_type']} at **{u0['callout']}** (~{u0['avg_sec']}s)")
        if playbook_refs:
            refs = ", ".join(f"**{r['title']}**" for r in playbook_refs)
            details_bullets.append(f"- **Playbook:** {refs}")
    else:
        details_bullets = [
            f"- **Contexto:** {team}, {map_label} ({side}, {buy_label}, {eff_tmin}-{eff_tmax}s)",
            f"- **Macro:** {kpis['round_wr']:.1f}% WR ({kpis['rounds_won']}/{kpis['rounds_played']}), Opening {kpis['first_kills']} FK / {kpis['first_deaths']} FD, 5v4: {kpis['conv_5v4']:.0f}%, Trade: {kpis['trade_rate']:.0f}%",
        ]
        if kpis.get("plants", 0) > 0:
            details_bullets.append(
                f"- **C4 / Pos-Plant:** {kpis['plants']} plants (Site A: {kpis.get('plants_a', 0)}, Site B: {kpis.get('plants_b', 0)}, media {kpis.get('avg_plant_sec', 0):.0f}s)"
            )
        if util_top:
            u0 = util_top[0]
            details_bullets.append(f"- **Granadas:** {int(u0['qtd'])}x {u0['grenade_type']} em **{u0['callout']}** (~{u0['avg_sec']}s)")
        if playbook_refs:
            refs = ", ".join(f"**{r['title']}**" for r in playbook_refs)
            details_bullets.append(f"- **Playbook:** {refs}")

    answer_md = f"{headline}\n\n{short_action}"
    details_md = "\n".join(details_bullets)

    return {
        "persona": persona,
        "persona_label": ("Bad FalleN Mode" if en else "Modo Bad FalleN") if is_bad else "O Professor",
        "answer_md": answer_md,
        "details_md": details_md,
        "playbook_refs": playbook_refs,
        "tool_trace": tool_trace,
        "ui_actions": ui_actions,
    }
