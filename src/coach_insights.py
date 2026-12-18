"""
Motor de insights táticos para Analistas, Coaches e IGLs de CS2.
Usa colunas materializadas (callout, was_traded, buy_type, bomb_planted) e exclui
teamkills, mortes por C4 (World) e abates pós-round para máxima precisão estatística.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from src.map_utils import callout_prep, localize_callout


@dataclass
class TacticalInsight:
    severity: str  # "critical" | "warning" | "strength"
    tag: str
    title: str
    metric: str
    evidence: str
    recommendation: str


def _buy_clause(buy_filter: str, side_col: str) -> str:
    if buy_filter == "gun_rounds":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'full'"
    if buy_filter == "pistol":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'pistol'"
    if buy_filter == "eco_force":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) IN ('eco', 'force')"
    return ""


def compute_coach_report(
    db_path: Path,
    map_name: str,
    target_team: str,
    side_filter: str = "Todos",
    time_window: tuple[int, int] = (0, 30),
    perspective: str = "meu_time",
    buy_filter: str = "Todos",
    match_id: str | None = None,
    lang: str = "pt",
) -> dict:
    en = lang.lower().startswith("en")
    has_match = bool(match_id and match_id != "all")
    m_r_clause = "AND r.match_id = ?" if has_match else ""
    m_k_clause = "AND k.match_id = ?" if has_match else ""
    m_g_clause = "AND g.match_id = ?" if has_match else ""

    with duckdb.connect(str(db_path), read_only=True) as con:
        side_clause = "AND ts.side = ?" if side_filter != "Todos" else ""
        buy_r_clause = _buy_clause(buy_filter, "ts.side")
        r_params: list = [map_name, target_team]
        if has_match:
            r_params.append(match_id)
        if side_filter != "Todos":
            r_params.append(side_filter)

        rounds_df = con.execute(
            f"""
            WITH team_sides AS (
                SELECT DISTINCT match_id, round_num, team_name, side
                FROM player_ticks
                WHERE map_name = ? AND team_name = ?
            ),
            first_kills AS (
                SELECT
                    match_id,
                    round_num,
                    attacker_team AS fk_team,
                    victim_team AS fd_team,
                    round_time_sec AS fk_sec
                FROM kills
                WHERE is_first_kill = TRUE
                  AND is_teamkill = FALSE
                  AND is_world_kill = FALSE
                  AND is_post_round = FALSE
            )
            SELECT
                r.match_id,
                r.round_num,
                ts.side AS team_side,
                r.winner_side,
                r.win_reason,
                r.ct_buy_type,
                r.t_buy_type,
                r.bomb_planted,
                r.bomb_site,
                r.bomb_plant_sec,
                (r.winner_side = ts.side) AS won_round,
                (fk.fk_team = ts.team_name) AS got_first_kill,
                (fk.fd_team = ts.team_name) AS suffered_first_death,
                fk.fk_sec
            FROM rounds r
            JOIN team_sides ts
              ON r.match_id = ts.match_id AND r.round_num = ts.round_num
            LEFT JOIN first_kills fk
              ON r.match_id = fk.match_id AND r.round_num = fk.round_num
            WHERE 1=1
              {m_r_clause}
              {side_clause}
              {buy_r_clause}
            ORDER BY r.match_id, r.round_num
            """,
            r_params,
        ).df()

        team_side_expr = "CASE WHEN k.attacker_team = ? THEN k.attacker_side ELSE k.victim_side END"
        k_side_clause = f"AND ({team_side_expr}) = ?" if side_filter != "Todos" else ""
        buy_k_clause = _buy_clause(buy_filter, f"({team_side_expr})")

        k_params: list = [
            target_team, target_team, target_team,
            target_team, target_team, target_team, target_team,
            map_name, target_team, target_team,
        ]
        if has_match:
            k_params.append(match_id)
        if side_filter != "Todos":
            k_params.extend([target_team, side_filter])
        if buy_filter != "Todos":
            k_params.append(target_team)

        all_kills_df = con.execute(
            f"""
            SELECT
                k.match_id,
                k.round_num,
                k.tick,
                k.round_time_sec,
                k.is_first_kill,
                k.is_headshot,
                k.was_traded,
                k.weapon,
                r.winner_side,
                CASE WHEN k.attacker_team = ? THEN 'KILL' ELSE 'DEATH' END AS outcome,
                CASE WHEN k.attacker_team = ? THEN k.attacker_name ELSE k.victim_name END AS player_name,
                CASE WHEN k.attacker_team = ? THEN k.attacker_side ELSE k.victim_side END AS team_side,
                CASE WHEN k.attacker_team = ? THEN k.attacker_x ELSE k.victim_x END AS x,
                CASE WHEN k.attacker_team = ? THEN k.attacker_y ELSE k.victim_y END AS y,
                CASE WHEN k.attacker_team = ? THEN k.attacker_z ELSE k.victim_z END AS z,
                CASE WHEN k.attacker_team = ? THEN k.attacker_callout ELSE k.victim_callout END AS callout
            FROM kills k
            JOIN rounds r
              ON k.match_id = r.match_id AND k.round_num = r.round_num
            WHERE k.map_name = ?
              AND k.is_teamkill = FALSE
              AND k.is_world_kill = FALSE
              AND k.is_post_round = FALSE
              AND (k.attacker_team = ? OR k.victim_team = ?)
              {m_k_clause}
              {k_side_clause}
              {buy_k_clause}
            """,
            k_params,
        ).df()

        g_side_clause = "AND g.thrower_side = ?" if side_filter != "Todos" else ""
        buy_g_clause = _buy_clause(buy_filter, "g.thrower_side")
        g_params: list = [map_name, target_team, time_window[0], time_window[1]]
        if has_match:
            g_params.append(match_id)
        if side_filter != "Todos":
            g_params.append(side_filter)

        util_df = con.execute(
            f"""
            SELECT g.round_num, g.round_time_sec, g.thrower_name, g.grenade_type, g.callout
            FROM grenades g
            JOIN rounds r ON g.match_id = r.match_id AND g.round_num = r.round_num
            WHERE g.map_name = ?
              AND g.thrower_team = ?
              AND g.round_time_sec BETWEEN ? AND ?
              {m_g_clause}
              {g_side_clause}
              {buy_g_clause}
            """,
            g_params,
        ).df()

    # --- KPIs MACRO ---
    n_rounds = len(rounds_df)
    rounds_won = int(rounds_df["won_round"].sum()) if n_rounds else 0
    round_wr = (100.0 * rounds_won / n_rounds) if n_rounds else 0.0

    fk_rounds = rounds_df[rounds_df["got_first_kill"].fillna(False)]
    fd_rounds = rounds_df[rounds_df["suffered_first_death"].fillna(False)]
    n_fk, n_fd = len(fk_rounds), len(fd_rounds)
    opening_wr = (100.0 * n_fk / (n_fk + n_fd)) if (n_fk + n_fd) else 0.0
    conv_5v4 = (100.0 * fk_rounds["won_round"].mean()) if n_fk else 0.0
    conv_4v5 = (100.0 * fd_rounds["won_round"].mean()) if n_fd else 0.0
    avg_fk_sec = (
        float(rounds_df["fk_sec"].dropna().mean())
        if not rounds_df.empty and rounds_df["fk_sec"].notna().any()
        else 0.0
    )

    planted_rounds = rounds_df[rounds_df["bomb_planted"].fillna(False)] if not rounds_df.empty else pd.DataFrame()
    n_plants = len(planted_rounds)
    plants_a = int((planted_rounds["bomb_site"] == "A").sum()) if n_plants else 0
    plants_b = int((planted_rounds["bomb_site"] == "B").sum()) if n_plants else 0
    avg_plant_sec = (
        float(planted_rounds["bomb_plant_sec"].dropna().mean())
        if n_plants and planted_rounds["bomb_plant_sec"].notna().any()
        else 0.0
    )

    deaths_all = all_kills_df[all_kills_df["outcome"] == "DEATH"] if not all_kills_df.empty else pd.DataFrame()
    trade_rate = (100.0 * deaths_all["was_traded"].mean()) if not deaths_all.empty else 0.0

    kpis = {
        "rounds_played": n_rounds,
        "rounds_won": rounds_won,
        "round_wr": round(round_wr, 1),
        "first_kills": n_fk,
        "first_deaths": n_fd,
        "opening_wr": round(opening_wr, 1),
        "conv_5v4": round(float(conv_5v4), 1),
        "conv_4v5": round(float(conv_4v5), 1),
        "trade_rate": round(float(trade_rate), 1),
        "avg_fk_sec": round(avg_fk_sec, 1),
        "plants": n_plants,
        "plants_a": plants_a,
        "plants_b": plants_b,
        "avg_plant_sec": round(avg_plant_sec, 1),
    }

    # --- CALLOUT MATRIX (na janela de tempo) ---
    window_kills = (
        all_kills_df[all_kills_df["round_time_sec"].between(time_window[0], time_window[1])].copy()
        if not all_kills_df.empty
        else pd.DataFrame()
    )

    callout_df = pd.DataFrame()
    if not window_kills.empty:
        window_kills["is_kill"] = window_kills["outcome"] == "KILL"
        window_kills["is_death"] = window_kills["outcome"] == "DEATH"
        window_kills["is_first_death"] = window_kills["is_first_kill"] & window_kills["is_death"]
        window_kills["is_untraded_death"] = window_kills["is_death"] & (~window_kills["was_traded"].fillna(False))
        window_kills["won_round"] = window_kills["winner_side"] == window_kills["team_side"]

        callout_df = (
            window_kills.groupby("callout", as_index=False)
            .agg(
                total_duels=("outcome", "count"),
                kills=("is_kill", "sum"),
                deaths=("is_death", "sum"),
                first_deaths=("is_first_death", "sum"),
                untraded_deaths=("is_untraded_death", "sum"),
                round_wins=("won_round", "sum"),
                avg_sec=("round_time_sec", "mean"),
                mean_x=("x", "mean"),
                mean_y=("y", "mean"),
                players=("player_name", lambda s: ", ".join(sorted(set(s)))),
            )
        )
        callout_df["duel_win_rate_pct"] = (100.0 * callout_df["kills"] / callout_df["total_duels"]).round(1)
        callout_df["round_win_rate_pct"] = (100.0 * callout_df["round_wins"] / callout_df["total_duels"]).round(1)
        callout_df["avg_sec"] = callout_df["avg_sec"].round(1)
        callout_df = callout_df.sort_values(["deaths", "total_duels"], ascending=[False, False])

    # --- PLAYER BREAKDOWN ---
    player_df = pd.DataFrame()
    if not all_kills_df.empty:
        ak = all_kills_df.copy()
        ak["is_kill"] = ak["outcome"] == "KILL"
        ak["is_death"] = ak["outcome"] == "DEATH"
        ak["is_fk"] = ak["is_first_kill"] & ak["is_kill"]
        ak["is_fd"] = ak["is_first_kill"] & ak["is_death"]
        ak["is_untraded"] = ak["is_death"] & (~ak["was_traded"].fillna(False))

        player_df = (
            ak.groupby("player_name", as_index=False)
            .agg(
                kills=("is_kill", "sum"),
                deaths=("is_death", "sum"),
                first_kills=("is_fk", "sum"),
                first_deaths=("is_fd", "sum"),
                untraded_deaths=("is_untraded", "sum"),
                top_callout=("callout", lambda s: s.value_counts().index[0] if len(s) else "—"),
            )
        )
        player_df["kd"] = (player_df["kills"] / player_df["deaths"].clip(lower=1)).round(2)
        player_df["opening_diff"] = player_df["first_kills"] - player_df["first_deaths"]
        player_df = player_df.sort_values(["opening_diff", "kills"], ascending=[False, False])

    # --- INSIGHTS ACIONÁVEIS (SEM TRAVESSÕES, SUPORTE PT-BR / EN) ---
    insights: list[TacticalInsight] = []
    is_enemy = perspective == "adversario"

    if not callout_df.empty:
        leaks = callout_df[(callout_df["deaths"] >= 2) & (callout_df["duel_win_rate_pct"] <= 45.0)]
        if not leaks.empty:
            top_leak = leaks.sort_values(
                ["first_deaths", "deaths", "duel_win_rate_pct"], ascending=[False, False, True]
            ).iloc[0]
            raw_c = str(top_leak["callout"])
            c_em = callout_prep(raw_c, "em", lang)
            c_de = callout_prep(raw_c, "de", lang)
            c_art = callout_prep(raw_c, "art", lang)
            if en:
                title = f"Exploitable Target at {raw_c}" if is_enemy else f"Critical Weakness at {raw_c}"
                tag = "EXPLOIT (BAD FALLEN)" if is_enemy else "FIX PRIORITY"
                ev = f"{int(top_leak['total_duels'])} duels between {time_window[0]} and {time_window[1]}s ({int(top_leak['first_deaths'])} first deaths, avg {top_leak['avg_sec']:.1f}s)."
                rec = (
                    f"Attack {raw_c} before {top_leak['avg_sec']:.0f}s. They lose {100 - top_leak['duel_win_rate_pct']:.0f}% of duels there ({top_leak['players']}). Use a pop-flash or fast split."
                    if is_enemy
                    else f"Adjust your {raw_c} setup around {top_leak['avg_sec']:.0f}s ({int(top_leak['untraded_deaths'])} untraded deaths). Pair a support flash or concede early space to play for trades."
                )
            else:
                title = f"Alvo Explorável {c_em}" if is_enemy else f"Ponto Fraco Crítico {c_em}"
                tag = "EXPLORAR (BAD FALLEN)" if is_enemy else "TRABALHAR URGENTE"
                ev = f"{int(top_leak['total_duels'])} duelos entre {time_window[0]}s e {time_window[1]}s ({int(top_leak['first_deaths'])} primeiras mortes, média {top_leak['avg_sec']:.1f}s)."
                rec = (
                    f"Ataque {c_art} antes dos {top_leak['avg_sec']:.0f}s: eles perdem {100 - top_leak['duel_win_rate_pct']:.0f}% dos duelos ali ({top_leak['players']}). Prepare pop-flash ou split rápido."
                    if is_enemy
                    else f"Ajuste o protocolo {c_de} (~{top_leak['avg_sec']:.0f}s): {top_leak['players']} sofreram {int(top_leak['untraded_deaths'])} baixas sem trade. Use flash de suporte ou ceda o primeiro contato."
                )
            insights.append(
                TacticalInsight(
                    severity="critical",
                    tag=tag,
                    title=title,
                    metric=(
                        f"{int(top_leak['deaths'])} Deaths | {top_leak['duel_win_rate_pct']:.0f}% WR"
                        if en
                        else f"{int(top_leak['deaths'])} Mortes | {top_leak['duel_win_rate_pct']:.0f}% Duelos"
                    ),
                    evidence=ev,
                    recommendation=rec,
                )
            )

    if n_fk >= 3:
        if conv_5v4 < 68.0:
            insights.append(
                TacticalInsight(
                    severity="critical",
                    tag="5v4 DISCIPLINE" if en else "DISCIPLINA 5v4",
                    title="Low 5v4 conversion after First Kill" if en else "Baixa conversao apos abrir 5v4",
                    metric=f"{conv_5v4:.0f}% WR ({n_fk} rounds)",
                    evidence=(
                        f"{target_team} frequently gets the opening kill but drops man-advantage rounds."
                        if en
                        else f"{target_team} abre vantagem numerica, mas cede rounds apos a primeira baixa."
                    ),
                    recommendation=(
                        "Freeze dry peeks after getting 5v4, group into trade pairs, and play the clock."
                        if (en and not is_enemy)
                        else "Keep controlled aggression even when 4v5. They often give away free re-peeks."
                        if en
                        else "Congele peeks secos apos abrir 5v4, jogue em duplas de trade e controle o relogio."
                        if not is_enemy
                        else "Mesmo saindo 4v5, mantenha pressao controlada: o adversario costuma ceder re-peeks."
                    ),
                )
            )
        elif conv_5v4 >= 75.0:
            insights.append(
                TacticalInsight(
                    severity="strength",
                    tag=("OPPONENT STRENGTH" if is_enemy else "KEY STRENGTH") if en else ("PERIGO DO ADVERSARIO" if is_enemy else "FORCA A MANTER"),
                    title="Strong 5v4 man-advantage conversion" if en else "Alta conversao de vantagem (5v4)",
                    metric=f"{conv_5v4:.0f}% WR ({n_fk} rounds)",
                    evidence=(
                        f"When {target_team} gets the first kill, they close the round {conv_5v4:.0f}% of the time."
                        if en
                        else f"Quando {target_team} conquista a primeira baixa, fecha o round em {conv_5v4:.0f}% das vezes."
                    ),
                    recommendation=(
                        "Avoid dry 50/50 opening duels. Giving them the first pick usually costs the round."
                        if (en and is_enemy)
                        else "Keep your mid-round structure after opening kills and invest utility for safe first picks."
                        if en
                        else "Evite duelos secos 50/50 no inicio: ceder o primeiro abate contra esse time custa quase sempre o round."
                        if is_enemy
                        else "Mantenha a estrutura atual de mid-round e priorize granadas para garantir o primeiro abate seguro."
                    ),
                )
            )

    if not deaths_all.empty and trade_rate < 32.0:
        insights.append(
            TacticalInsight(
                severity="warning",
                tag="TRADE SPACING" if en else "ESPACAMENTO / TRADE",
                title="High rate of isolated deaths (no trade in 5s)" if en else "Alto indice de mortes isoladas (sem trade)",
                metric=f"{trade_rate:.1f}% Trade Rate",
                evidence=(
                    f"Only {trade_rate:.1f}% of {target_team}'s deaths were traded within 5 seconds."
                    if en
                    else f"Apenas {trade_rate:.1f}% das mortes de {target_team} foram vingadas em ate 5 segundos."
                ),
                recommendation=(
                    "Punish isolated lurkers and solo entries with fast double-peeks."
                    if (en and is_enemy)
                    else "Tighten spacing between entry and support players (buddy system) to guarantee refrags."
                    if en
                    else "Puna jogadores isolados nas pontas com double-peek rapido."
                    if is_enemy
                    else "Aproxime o jogador de suporte nas disputas de controle para transformar duelos solo em trocas."
                ),
            )
        )

    if not util_df.empty:
        top_u = (
            util_df.groupby("callout", as_index=False)
            .agg(
                qtd=("round_num", "count"),
                avg_sec=("round_time_sec", "mean"),
                top_type=("grenade_type", lambda s: s.value_counts().index[0]),
            )
            .sort_values("qtd", ascending=False)
        )
        if not top_u.empty and top_u.iloc[0]["qtd"] >= 4:
            u0 = top_u.iloc[0]
            u_raw = str(u0["callout"])
            u_em = callout_prep(u_raw, "em", lang)
            insights.append(
                TacticalInsight(
                    severity="warning",
                    tag="UTILITY TIMING" if en else "TIMING DE GRANADAS",
                    title=(
                        f"Predictable utility dump at {u_raw}"
                        if en
                        else f"Concentração previsível de granadas {u_em}"
                    ),
                    metric=f"{int(u0['qtd'])}x {u0['top_type']} (~{u0['avg_sec']:.1f}s)",
                    evidence=(
                        f"Most frequent nade is {u0['top_type']}, landing around {u0['avg_sec']:.1f}s."
                        if en
                        else f"Granada dominante: {u0['top_type']}, caindo em média aos {u0['avg_sec']:.1f}s."
                    ),
                    recommendation=(
                        f"Wait out the {u0['top_type']} wave at {u_raw} (~{u0['avg_sec']:.0f}s) or punish with counter-HE."
                        if (en and is_enemy)
                        else f"Add timing variations and fakes at {u_raw} so opponents cannot read your {u0['avg_sec']:.0f}s utility."
                        if en
                        else f"Espere a onda de {u0['top_type']} {u_em} (~{u0['avg_sec']:.0f}s) ou puna com counter-HE."
                        if is_enemy
                        else f"Crie variações de timing {u_em} para não deixar o gasto aos {u0['avg_sec']:.0f}s previsível."
                    ),
                )
            )

    if not callout_df.empty:
        strong = callout_df[(callout_df["kills"] >= 2) & (callout_df["duel_win_rate_pct"] >= 60.0)]
        if not strong.empty:
            s0 = strong.sort_values(["duel_win_rate_pct", "kills"], ascending=[False, False]).iloc[0]
            s_raw = str(s0["callout"])
            s_em = callout_prep(s_raw, "em", lang)
            s_art = callout_prep(s_raw, "art", lang)
            insights.append(
                TacticalInsight(
                    severity="strength",
                    tag=("DANGER ZONE" if is_enemy else "CORE PILLAR") if en else ("ZONA DE PERIGO" if is_enemy else "REFORÇAR PILAR"),
                    title=f"Consistent control at {s_raw}" if en else f"Domínio consistente {s_em}",
                    metric=f"{s0['duel_win_rate_pct']:.0f}% Duel WR | {s0['round_win_rate_pct']:.0f}% Round WR",
                    evidence=(
                        f"{int(s0['kills'])} kills vs {int(s0['deaths'])} deaths ({s0['players']})."
                        if en
                        else f"{int(s0['kills'])} abates contra {int(s0['deaths'])} mortes ({s0['players']})."
                    ),
                    recommendation=(
                        f"Avoid dry fights at {s_raw} against {s0['players']}. Break their setup with smoke or molotov first."
                        if (en and is_enemy)
                        else f"Reinforce {s_raw} as a win condition and build rotations around {s0['players']}."
                        if en
                        else f"Evite contato seco {s_em} contra {s0['players']}. Quebre o setup deles com smoke ou molotov antes."
                        if is_enemy
                        else f"Reforce {s_art} como condição de vitória e construa rotações em volta de {s0['players']}."
                    ),
                )
            )

    if not player_df.empty:
        worst_fd = player_df.sort_values(["first_deaths", "opening_diff"], ascending=[False, True]).iloc[0]
        if worst_fd["first_deaths"] >= 3 and worst_fd["opening_diff"] <= -2:
            w_raw = str(worst_fd["top_callout"])
            w_loc = localize_callout(w_raw, lang)
            w_em = callout_prep(w_raw, "em", lang)
            insights.append(
                TacticalInsight(
                    severity="warning",
                    tag="PLAYER FOCUS" if en else "AJUSTE INDIVIDUAL",
                    title=(
                        f"High opening-duel exposure for {worst_fd['player_name']}"
                        if en
                        else f"Alta exposição de {worst_fd['player_name']} em duelos iniciais"
                    ),
                    metric=f"{int(worst_fd['first_kills'])} FK / {int(worst_fd['first_deaths'])} FD",
                    evidence=(
                        f"Main zone: {w_loc} ({int(worst_fd['untraded_deaths'])} untraded deaths)."
                        if en
                        else f"Zona principal: {w_loc} ({int(worst_fd['untraded_deaths'])} mortes sem trade)."
                    ),
                    recommendation=(
                        f"Target {worst_fd['player_name']}'s timing at {w_loc} to open 5v4 rounds."
                        if (en and is_enemy)
                        else f"Reduce dry duels for {worst_fd['player_name']} at {w_loc} with support flashes or by rotating the entry."
                        if en
                        else f"Marque o timing de {worst_fd['player_name']} {w_em} para abrir rounds em 5v4."
                        if is_enemy
                        else f"Reduza duelos secos de {worst_fd['player_name']} {w_em} com flash de suporte ou alternando o primeiro contato."
                    ),
                )
            )

    severity_rank = {"critical": 0, "warning": 1, "strength": 2}
    insights.sort(key=lambda item: severity_rank.get(item.severity, 9))

    if not callout_df.empty:
        callout_df["callout"] = callout_df["callout"].map(lambda c: localize_callout(str(c), lang))
    if not player_df.empty:
        player_df["top_callout"] = player_df["top_callout"].map(lambda c: localize_callout(str(c), lang))

    return {
        "kpis": kpis,
        "callout_df": callout_df,
        "player_df": player_df,
        "insights": insights,
    }
