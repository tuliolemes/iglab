"""
Motor do Dossiê Pré-Jogo (One-Pager A4 Paisagem) — IGLab.
Gera todos os blocos executivos + coordenadas dos 2 mini-radares (Default CT vs Default TR aos 20s),
granadas iniciais com timestamp, First Deaths, Zona Principal por jogador e 3 Regras do Jogo.
Suporta idiomas PT-BR ("pt") e Inglês ("en"), além de filtro opcional por match_id.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.map_utils import callout_prep, load_map_meta, localize_callout


def _buy_clause(buy_filter: str, side_col: str) -> str:
    if buy_filter == "gun_rounds":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'full'"
    if buy_filter == "pistol":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'pistol'"
    if buy_filter == "eco_force":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) IN ('eco', 'force')"
    return ""


def _world_to_canvas(x: float, y: float, meta: dict[str, float]) -> tuple[float, float]:
    return round((float(x) - meta["pos_x"]) / meta["scale"], 1), round((meta["pos_y"] - float(y)) / meta["scale"], 1)


def _match_clause(alias: str, match_id: str | None) -> tuple[str, list[Any]]:
    if match_id and match_id != "all":
        return f"AND {alias}.match_id = ?", [match_id]
    return "", []


def _format_match_label(match_id: str) -> str:
    """Converte 'furia-vs-natus-vincere-m2-inferno' em 'FURIA vs Natus Vincere (M2 Inferno)'."""
    clean = match_id.replace("_", "-").strip("-")
    parts = clean.split("-")
    tokens = []
    for p in parts:
        up = p.upper()
        if up in ("FURIA", "NAVI", "G2", "MOUZ", "MIBR", "PAIN", "M1", "M2", "M3", "BO3", "BO1", "BO5", "PGL", "IEM", "ESL"):
            tokens.append(up)
        elif p.lower() == "vs":
            tokens.append("vs")
        else:
            tokens.append(p.capitalize())
    return " ".join(tokens)


def compute_dossier(
    db_path: Path,
    map_name: str,
    team: str,
    side: str = "Todos",
    buy_filter: str = "Todos",
    perspective: str = "meu_time",
    match_id: str | None = None,
    lang: str = "pt",
) -> dict[str, Any]:
    en = lang.lower().startswith("en")
    meta = load_map_meta(map_name) or {"pos_x": -3000.0, "pos_y": 3000.0, "scale": 5.0}

    m_r_sql, m_r_p = _match_clause("r", match_id)
    m_p_sql, m_p_p = _match_clause("p", match_id)
    m_g_sql, m_g_p = _match_clause("g", match_id)
    m_d_sql, m_d_p = _match_clause("d", match_id)
    m_b_sql, m_b_p = _match_clause("b", match_id)
    m_k_sql, m_k_p = _match_clause("k", match_id)

    with duckdb.connect(str(db_path), read_only=True) as con:
        # Lista de partidas incluídas no escopo
        matches_df = con.execute(
            f"""
            SELECT DISTINCT r.match_id
            FROM rounds r
            JOIN matches m ON r.match_id = m.match_id
            WHERE m.map_name = ? {m_r_sql}
            ORDER BY r.match_id
            """,
            [map_name, *m_r_p],
        ).df()

        side_clause = "AND ts.side = ?" if side != "Todos" else ""
        buy_r_clause = _buy_clause(buy_filter, "ts.side")
        r_params: list[Any] = [map_name, team, *m_r_p] + ([side] if side != "Todos" else [])

        # 1. Tabela mestre de rounds
        rounds_df = con.execute(
            f"""
            WITH team_sides AS (
                SELECT DISTINCT match_id, round_num, team_name, side
                FROM player_ticks
                WHERE map_name = ? AND team_name = ?
            ),
            first_kills AS (
                SELECT
                    match_id, round_num,
                    attacker_team AS fk_team,
                    victim_team AS fd_team,
                    attacker_callout AS fk_callout,
                    victim_callout AS fd_callout,
                    victim_side AS fd_side,
                    victim_x AS fd_x,
                    victim_y AS fd_y,
                    round_time_sec AS fk_sec
                FROM kills
                WHERE is_first_kill = TRUE
                  AND is_teamkill = FALSE AND is_world_kill = FALSE AND is_post_round = FALSE
            )
            SELECT
                r.match_id, r.round_num, ts.side AS team_side,
                r.winner_side, r.win_reason,
                CASE WHEN ts.side = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END AS team_buy_type,
                r.bomb_planted, r.bomb_site, r.bomb_plant_sec,
                (r.winner_side = ts.side) AS won_round,
                (fk.fk_team = ts.team_name) AS got_fk,
                (fk.fd_team = ts.team_name) AS got_fd,
                CASE WHEN fk.fk_team = ts.team_name THEN fk.fk_callout ELSE fk.fd_callout END AS opening_callout,
                fk.fd_side, fk.fd_x, fk.fd_y, fk.fk_sec
            FROM rounds r
            JOIN team_sides ts ON r.match_id = ts.match_id AND r.round_num = ts.round_num
            LEFT JOIN first_kills fk ON r.match_id = fk.match_id AND r.round_num = fk.round_num
            WHERE 1=1
              {m_r_sql}
              {side_clause}
              {buy_r_clause}
            """,
            r_params,
        ).df()

        # 2. Formação padrão SEPARADA para CT e TR (aos 17–23s) com (mean_x, mean_y) para os 2 Mini-Radares
        def _query_side_default(target_side: str) -> list[dict[str, Any]]:
            p_buy = _buy_clause(buy_filter, "p.side")
            df = con.execute(
                f"""
                WITH per_rp AS (
                    SELECT p.match_id, p.round_num, p.player_name, p.callout,
                           AVG(p.x) AS px, AVG(p.y) AS py
                    FROM player_ticks p
                    JOIN rounds r ON p.match_id = r.match_id AND p.round_num = r.round_num
                    WHERE p.map_name = ? AND p.team_name = ? AND p.side = ?
                      AND p.round_time_sec BETWEEN 17 AND 23
                      {m_p_sql}
                      {p_buy}
                    GROUP BY p.match_id, p.round_num, p.player_name, p.callout
                ),
                tot AS (
                    SELECT COUNT(DISTINCT (match_id || ':' || CAST(round_num AS VARCHAR))) AS n_r
                    FROM per_rp
                )
                SELECT
                    pr.callout,
                    ROUND(COUNT(*) * 1.0 / GREATEST(tot.n_r, 1), 2) AS avg_players,
                    COUNT(DISTINCT (pr.match_id || ':' || CAST(pr.round_num AS VARCHAR))) AS rounds_present,
                    tot.n_r AS total_rounds,
                    AVG(pr.px) AS mx,
                    AVG(pr.py) AS my
                FROM per_rp pr, tot
                GROUP BY pr.callout, tot.n_r
                ORDER BY avg_players DESC
                LIMIT 5
                """,
                [map_name, team, target_side, *m_p_p],
            ).df()
            out = []
            for _, r in df.iterrows():
                cx, cy = _world_to_canvas(r["mx"], r["my"], meta)
                out.append(
                    {
                        "callout": str(r["callout"]),
                        "avg_players": float(r["avg_players"]),
                        "rounds_present": int(r["rounds_present"]),
                        "total_rounds": int(r["total_rounds"]),
                        "cx": cx,
                        "cy": cy,
                    }
                )
            return out

        ct_default_zones = _query_side_default("CT")
        t_default_zones = _query_side_default("T")

        # 3. Granadas iniciais (0–35s) separadas por CT e TR com (cx, cy) para plotar nos 2 Mini-Radares
        def _query_side_nades(target_side: str) -> list[dict[str, Any]]:
            g_buy = _buy_clause(buy_filter, "g.thrower_side")
            df = con.execute(
                f"""
                SELECT
                    g.callout, g.grenade_type,
                    COUNT(*) AS qtd,
                    ROUND(AVG(g.round_time_sec), 1) AS avg_sec,
                    AVG(g.x) AS mx, AVG(g.y) AS my
                FROM grenades g
                JOIN rounds r ON g.match_id = r.match_id AND g.round_num = r.round_num
                WHERE g.map_name = ? AND g.thrower_team = ? AND g.thrower_side = ?
                  AND g.round_time_sec BETWEEN 0 AND 35
                  AND g.grenade_type IN ('smoke', 'molotov', 'he')
                  {m_g_sql}
                  {g_buy}
                GROUP BY g.callout, g.grenade_type
                ORDER BY qtd DESC
                LIMIT 5
                """,
                [map_name, team, target_side, *m_g_p],
            ).df()
            out = []
            for _, r in df.iterrows():
                cx, cy = _world_to_canvas(r["mx"], r["my"], meta)
                out.append(
                    {
                        "callout": localize_callout(str(r["callout"]), lang),
                        "grenade_type": str(r["grenade_type"]),
                        "qtd": int(r["qtd"]),
                        "avg_sec": float(r["avg_sec"]),
                        "cx": cx,
                        "cy": cy,
                    }
                )
            return out

        ct_nades = _query_side_nades("CT")
        t_nades = _query_side_nades("T")

        # Default filtrado pelo lado selecionado (para a aba web Dossiê)
        p_side = "AND p.side = ?" if side != "Todos" else ""
        p_buy = _buy_clause(buy_filter, "p.side")
        p_params: list[Any] = [map_name, team, *m_p_p] + ([side] if side != "Todos" else [])
        default_df = con.execute(
            f"""
            WITH per_rp AS (
                SELECT DISTINCT p.match_id, p.round_num, p.player_name, p.callout
                FROM player_ticks p
                JOIN rounds r ON p.match_id = r.match_id AND p.round_num = r.round_num
                WHERE p.map_name = ? AND p.team_name = ?
                  AND p.round_time_sec BETWEEN 17 AND 23
                  {m_p_sql} {p_side} {p_buy}
            ),
            tot AS (
                SELECT COUNT(DISTINCT (match_id || ':' || CAST(round_num AS VARCHAR))) AS n_r FROM per_rp
            )
            SELECT pr.callout,
                   ROUND(COUNT(*) * 1.0 / GREATEST(tot.n_r, 1), 2) AS avg_players,
                   COUNT(DISTINCT (pr.match_id || ':' || CAST(pr.round_num AS VARCHAR))) AS rounds_present,
                   tot.n_r AS total_rounds
            FROM per_rp pr, tot
            GROUP BY pr.callout, tot.n_r
            ORDER BY avg_players DESC
            LIMIT 6
            """,
            p_params,
        ).df()

        # Zona principal por jogador (callout mais frequente entre 15s e 60s)
        main_zone_df = con.execute(
            f"""
            SELECT p.player_name, p.callout, COUNT(*) AS n
            FROM player_ticks p
            JOIN rounds r ON p.match_id = r.match_id AND p.round_num = r.round_num
            WHERE p.map_name = ? AND p.team_name = ?
              AND p.round_time_sec BETWEEN 15 AND 65
              AND p.callout NOT IN ('T Spawn', 'CT Spawn', 'Outro / Transição')
              {m_p_sql} {p_side} {p_buy}
            GROUP BY p.player_name, p.callout
            """,
            p_params,
        ).df()
        player_main_zone: dict[str, str] = {}
        if not main_zone_df.empty:
            for pname, grp in main_zone_df.groupby("player_name"):
                player_main_zone[str(pname)] = localize_callout(str(grp.sort_values("n", ascending=False).iloc[0]["callout"]), lang)

        # Relógio de granadas filtrado
        g_side = "AND g.thrower_side = ?" if side != "Todos" else ""
        g_buy = _buy_clause(buy_filter, "g.thrower_side")
        g_params: list[Any] = [map_name, team, *m_g_p] + ([side] if side != "Todos" else [])
        nade_clock_df = con.execute(
            f"""
            SELECT g.callout, g.grenade_type, COUNT(*) AS qtd, ROUND(AVG(g.round_time_sec), 1) AS avg_sec
            FROM grenades g
            JOIN rounds r ON g.match_id = r.match_id AND g.round_num = r.round_num
            WHERE g.map_name = ? AND g.thrower_team = ? AND g.round_time_sec BETWEEN 0 AND 35
              {m_g_sql} {g_side} {g_buy}
            GROUP BY g.callout, g.grenade_type
            ORDER BY qtd DESC
            LIMIT 6
            """,
            g_params,
        ).df()

        # Dano por jogador (ADR + Utility Damage)
        d_side = "AND d.attacker_side = ?" if side != "Todos" else ""
        d_buy = _buy_clause(buy_filter, "d.attacker_side")
        d_params: list[Any] = [map_name, team, *m_d_p] + ([side] if side != "Todos" else [])
        dmg_player_df = con.execute(
            f"""
            SELECT d.attacker_name AS player_name,
                   SUM(d.dmg_effective) AS total_dmg,
                   SUM(CASE WHEN d.is_utility THEN d.dmg_effective ELSE 0 END) AS util_dmg
            FROM damages d
            JOIN rounds r ON d.match_id = r.match_id AND d.round_num = r.round_num
            WHERE d.map_name = ? AND d.attacker_team = ?
              AND d.is_team_damage = FALSE AND d.is_post_round = FALSE
              {m_d_sql} {d_side} {d_buy}
            GROUP BY d.attacker_name
            """,
            d_params,
        ).df()

        # Flashes por jogador
        b_side = "AND b.attacker_side = ?" if side != "Todos" else ""
        b_buy = _buy_clause(buy_filter, "b.attacker_side")
        b_params: list[Any] = [map_name, team, *m_b_p] + ([side] if side != "Todos" else [])
        blinds_player_df = con.execute(
            f"""
            SELECT b.attacker_name AS player_name,
                   COUNT(*) FILTER (WHERE NOT b.is_teamflash AND NOT b.is_self_flash AND b.duration_sec >= 1.5) AS enemies_flashed,
                   ROUND(COALESCE(SUM(b.duration_sec) FILTER (WHERE NOT b.is_teamflash AND NOT b.is_self_flash), 0), 1) AS enemy_blind_sec,
                   COUNT(*) FILTER (WHERE b.is_teamflash AND b.duration_sec >= 1.5) AS teamflashes
            FROM blinds b
            JOIN rounds r ON b.match_id = r.match_id AND b.round_num = r.round_num
            WHERE b.map_name = ? AND b.attacker_team = ?
              {m_b_sql} {b_side} {b_buy}
            GROUP BY b.attacker_name
            """,
            b_params,
        ).df()

        # Kills por jogador
        k_side_expr = "CASE WHEN k.attacker_team = ? THEN k.attacker_side ELSE k.victim_side END"
        k_side_clause = f"AND ({k_side_expr}) = ?" if side != "Todos" else ""
        k_buy_clause = _buy_clause(buy_filter, f"({k_side_expr})")
        k_params: list[Any] = [team, team, team, map_name, team, team, *m_k_p]
        if side != "Todos":
            k_params.extend([team, side])
        if buy_filter != "Todos":
            k_params.append(team)

        kills_player_df = con.execute(
            f"""
            WITH ev AS (
                SELECT
                    CASE WHEN k.attacker_team = ? THEN k.attacker_name ELSE k.victim_name END AS player_name,
                    CASE WHEN k.attacker_team = ? THEN 'KILL' ELSE 'DEATH' END AS outcome,
                    CASE WHEN k.attacker_team = ? THEN k.attacker_callout ELSE k.victim_callout END AS callout,
                    k.is_first_kill, k.was_traded
                FROM kills k
                JOIN rounds r ON k.match_id = r.match_id AND k.round_num = r.round_num
                WHERE k.map_name = ?
                  AND k.is_teamkill = FALSE AND k.is_world_kill = FALSE AND k.is_post_round = FALSE
                  AND (k.attacker_team = ? OR k.victim_team = ?)
                  {m_k_sql} {k_side_clause} {k_buy_clause}
            )
            SELECT player_name,
                   COUNT(*) FILTER (WHERE outcome = 'KILL') AS kills,
                   COUNT(*) FILTER (WHERE outcome = 'DEATH') AS deaths,
                   COUNT(*) FILTER (WHERE outcome = 'KILL' AND is_first_kill) AS fk,
                   COUNT(*) FILTER (WHERE outcome = 'DEATH' AND is_first_kill) AS fd,
                   COUNT(*) FILTER (WHERE outcome = 'DEATH' AND NOT was_traded) AS untraded
            FROM ev
            GROUP BY player_name
            """,
            k_params,
        ).df()

    # --- RADIOGRAFIA ---
    n_r = max(1, len(rounds_df))
    overall_wr = round(float(100.0 * rounds_df["won_round"].mean()), 1) if len(rounds_df) else 0.0

    pistol_r = rounds_df[rounds_df["team_buy_type"] == "pistol"] if not rounds_df.empty else pd.DataFrame()
    gun_r = rounds_df[rounds_df["team_buy_type"] == "full"] if not rounds_df.empty else pd.DataFrame()
    pistol_wr = round(float(100.0 * pistol_r["won_round"].mean()), 1) if len(pistol_r) else None
    gun_wr = round(float(100.0 * gun_r["won_round"].mean()), 1) if len(gun_r) else None

    fk_r = rounds_df[rounds_df["got_fk"].fillna(False)] if not rounds_df.empty else pd.DataFrame()
    fd_r = rounds_df[rounds_df["got_fd"].fillna(False)] if not rounds_df.empty else pd.DataFrame()
    conv_5v4 = round(float(100.0 * fk_r["won_round"].mean()), 1) if len(fk_r) else 0.0
    conv_4v5 = round(float(100.0 * fd_r["won_round"].mean()), 1) if len(fd_r) else 0.0

    planted_r = rounds_df[rounds_df["bomb_planted"].fillna(False)] if not rounds_df.empty else pd.DataFrame()
    site_a = planted_r[planted_r["bomb_site"] == "A"] if len(planted_r) else pd.DataFrame()
    site_b = planted_r[planted_r["bomb_site"] == "B"] if len(planted_r) else pd.DataFrame()
    site_a_wr = round(float(100.0 * site_a["won_round"].mean()), 1) if len(site_a) else None
    site_b_wr = round(float(100.0 * site_b["won_round"].mean()), 1) if len(site_b) else None
    avg_plant = (
        round(float(planted_r["bomb_plant_sec"].dropna().mean()), 1)
        if len(planted_r) and planted_r["bomb_plant_sec"].notna().any()
        else None
    )

    total_util_dmg = int(dmg_player_df["util_dmg"].sum()) if not dmg_player_df.empty else 0
    util_dmg_per_round = round(float(total_util_dmg / n_r), 1)
    total_enemies_flashed = int(blinds_player_df["enemies_flashed"].sum()) if not blinds_player_df.empty else 0
    total_enemy_blind_sec = round(float(blinds_player_df["enemy_blind_sec"].sum()), 1) if not blinds_player_df.empty else 0.0
    total_teamflashes = int(blinds_player_df["teamflashes"].sum()) if not blinds_player_df.empty else 0

    # First deaths no radar por lado
    ct_fds, t_fds = [], []
    if not fd_r.empty:
        for _, r in fd_r.iterrows():
            if pd.notna(r["fd_x"]) and pd.notna(r["fd_y"]):
                cx, cy = _world_to_canvas(r["fd_x"], r["fd_y"], meta)
                pt = {"cx": cx, "cy": cy, "callout": localize_callout(str(r["opening_callout"] or ""), lang)}
                if r["team_side"] == "CT":
                    ct_fds.append(pt)
                else:
                    t_fds.append(pt)

    # --- 3 REGRAS DO JOGO (ZERO TRAVESSÕES, DIRETO AO PONTO, PT/EN) ---
    is_enemy = perspective == "adversario"
    conditional_rules: list[dict[str, Any]] = []

    if len(fk_r) >= 2 and len(fd_r) >= 2:
        delta = int(round(conv_5v4 - conv_4v5))
        if en:
            cond = f"IF {team} loses the opening duel (4v5)"
            res = f"Win rate drops from {conv_5v4:.0f}% to {conv_4v5:.0f}% (-{delta} pts)"
            call = (
                f"Hunt an early flash pick to force 5v4 against {team}."
                if is_enemy
                else "Avoid dry early duels. Protect the 5v5 and trade together."
            )
            sample = f"{len(fd_r)} rounds in 4v5 vs {len(fk_r)} in 5v4"
        else:
            cond = f"SE {team} perde o 1o duelo (sai 4v5)"
            res = f"Aproveitamento cai de {conv_5v4:.0f}% para {conv_4v5:.0f}% (-{delta} pp)"
            call = (
                f"Busque a primeira baixa com flash para forcar 5v4 contra {team}."
                if is_enemy
                else "Evite duelos secos no inicio. Preserve o 5v5 e jogue sempre para trade."
            )
            sample = f"{len(fd_r)} rounds em 4v5 vs {len(fk_r)} em 5v4"
        conditional_rules.append(
            {"condition": cond, "result": res, "call": call, "sample": sample, "tone": "danger" if conv_4v5 <= 38 else "warn"}
        )

    if len(site_a) >= 2 or len(site_b) >= 2:
        a_wr_v = site_a_wr if site_a_wr is not None else 0.0
        b_wr_v = site_b_wr if site_b_wr is not None else 0.0
        weak_site = "Site B" if b_wr_v <= a_wr_v else "Site A"
        weak_wr = min(a_wr_v, b_wr_v)
        strong_site = "Site A" if weak_site == "Site B" else "Site B"
        strong_wr = max(a_wr_v, b_wr_v)
        if en:
            cond = f"BOMBSITES: {strong_site} ({strong_wr:.0f}% WR) vs {weak_site} ({weak_wr:.0f}% WR)"
            res = f"Plants: A {len(site_a)}x, B {len(site_b)}x (avg plant {avg_plant}s)" if avg_plant else f"Plants: A {len(site_a)}x, B {len(site_b)}x"
            call = (
                f"Pressure {weak_site} where {team} converts only {weak_wr:.0f}%."
                if is_enemy
                else f"Reinforce {weak_site} setups and post-plants ({weak_wr:.0f}% WR)."
            )
            sample = f"{len(planted_r)} planted rounds analyzed"
        else:
            cond = f"BOMBSITES: {strong_site} ({strong_wr:.0f}% WR) vs {weak_site} ({weak_wr:.0f}% WR)"
            res = f"Plants: Site A {len(site_a)}x, Site B {len(site_b)}x (media {avg_plant}s)" if avg_plant else f"Plants: Site A {len(site_a)}x, Site B {len(site_b)}x"
            call = (
                f"Force o {weak_site}, onde {team} converte apenas {weak_wr:.0f}% dos rounds."
                if is_enemy
                else f"Reforce o protocolo do {weak_site} ({weak_wr:.0f}% WR) no pos-plant e retake."
            )
            sample = f"{len(planted_r)} rounds com C4 plantada"
        conditional_rules.append({"condition": cond, "result": res, "call": call, "sample": sample, "tone": "warn"})

    if not nade_clock_df.empty:
        top_n = nade_clock_df.iloc[0]
        tn_raw = str(top_n["callout"])
        tn_loc = localize_callout(tn_raw, lang)
        tn_em = callout_prep(tn_raw, "em", lang)
        if en:
            cond = f"UTILITY CLOCK: {tn_loc} ({int(top_n['qtd'])}x {top_n['grenade_type']})"
            res = f"Consistently thrown around {top_n['avg_sec']}s into the round"
            call = (
                f"Wait out the {top_n['avg_sec']}s wave at {tn_loc} or punish with counter-HE."
                if is_enemy
                else f"Vary {tn_loc} utility timing ({top_n['avg_sec']}s) to avoid predictable reads."
            )
            sample = f"Team utility dmg: {util_dmg_per_round} HP/round"
        else:
            cond = f"RELÓGIO DE GRANADAS: {tn_loc} ({int(top_n['qtd'])}x {top_n['grenade_type']})"
            res = f"Cai quase sempre por volta dos {top_n['avg_sec']}s do round"
            call = (
                f"Espere a onda de {top_n['avg_sec']}s {tn_em} ou puna com counter-HE."
                if is_enemy
                else f"Varie o timing {tn_em} ({top_n['avg_sec']}s) para não ficar previsível."
            )
            sample = f"Dano de granada do time: {util_dmg_per_round} HP por round"
        conditional_rules.append({"condition": cond, "result": res, "call": call, "sample": sample, "tone": "good"})

    # --- RAIO-X INDIVIDUAL COM ADR + ZONA PRINCIPAL ---
    roster = kills_player_df.copy()
    if not dmg_player_df.empty:
        roster = roster.merge(dmg_player_df, on="player_name", how="outer")
    else:
        roster["total_dmg"] = 0
        roster["util_dmg"] = 0

    if not blinds_player_df.empty:
        roster = roster.merge(blinds_player_df, on="player_name", how="outer")
    else:
        roster["enemies_flashed"] = 0
        roster["enemy_blind_sec"] = 0.0
        roster["teamflashes"] = 0

    roster_records: list[dict[str, Any]] = []
    if not roster.empty:
        for col in ("kills", "deaths", "fk", "fd", "untraded", "total_dmg", "util_dmg", "enemies_flashed", "teamflashes"):
            roster[col] = pd.to_numeric(roster[col], errors="coerce").fillna(0).astype(int)
        roster["enemy_blind_sec"] = pd.to_numeric(roster["enemy_blind_sec"], errors="coerce").fillna(0.0).round(1)
        roster["adr"] = (roster["total_dmg"] / n_r).round(1)
        roster["ud_r"] = (roster["util_dmg"] / n_r).round(1)
        roster["kd"] = (roster["kills"] / roster["deaths"].clip(lower=1)).round(2)
        roster["opening_diff"] = roster["fk"] - roster["fd"]
        roster["main_callout"] = roster["player_name"].map(player_main_zone).fillna("Mid" if en else "Meio")
        roster = roster.sort_values("adr", ascending=False)
        for row in roster.replace({np.nan: None}).to_dict(orient="records"):
            roster_records.append(
                {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v) for k, v in row.items()}
            )

    mvp_threat = roster_records[0] if roster_records else None
    most_exposed = (
        sorted(roster_records, key=lambda r: (r["untraded"] + r["fd"], -r["adr"]), reverse=True)[0]
        if roster_records
        else None
    )

    match_ids = matches_df["match_id"].tolist() if not matches_df.empty else []
    match_scope_label = (
        _format_match_label(match_ids[0])
        if len(match_ids) == 1
        else (f"{len(match_ids)} matches aggregated" if en else f"{len(match_ids)} partidas agregadas")
    )

    if not default_df.empty:
        default_df["callout"] = default_df["callout"].map(lambda c: localize_callout(str(c), lang))
    if not nade_clock_df.empty:
        nade_clock_df["callout"] = nade_clock_df["callout"].map(lambda c: localize_callout(str(c), lang))
    for z in ct_default_zones:
        z["callout"] = localize_callout(z["callout"], lang)
    for z in t_default_zones:
        z["callout"] = localize_callout(z["callout"], lang)

    return {
        "summary": {
            "map_name": map_name,
            "team": team,
            "side": side,
            "buy_filter": buy_filter,
            "match_scope": match_scope_label,
            "matches_count": len(match_ids),
            "rounds_played": int(len(rounds_df)),
            "overall_wr": overall_wr,
            "pistol_wr": pistol_wr,
            "pistol_rounds": int(len(pistol_r)),
            "gun_wr": gun_wr,
            "gun_rounds": int(len(gun_r)),
            "conv_5v4": conv_5v4,
            "conv_4v5": conv_4v5,
            "plants": int(len(planted_r)),
            "site_a_plants": int(len(site_a)),
            "site_a_wr": site_a_wr,
            "site_b_plants": int(len(site_b)),
            "site_b_wr": site_b_wr,
            "avg_plant_sec": avg_plant,
            "util_dmg_total": total_util_dmg,
            "util_dmg_per_round": util_dmg_per_round,
            "enemies_flashed": total_enemies_flashed,
            "enemy_blind_sec": total_enemy_blind_sec,
            "teamflashes": total_teamflashes,
        },
        "conditional_rules": conditional_rules[:3],
        "default_setup": default_df.replace({np.nan: None}).to_dict(orient="records") if not default_df.empty else [],
        "nade_clock": nade_clock_df.replace({np.nan: None}).to_dict(orient="records") if not nade_clock_df.empty else [],
        "radar_data": {
            "radar_url": f"/maps/{map_name}.png",
            "ct_default_zones": ct_default_zones,
            "t_default_zones": t_default_zones,
            "ct_nades": ct_nades,
            "t_nades": t_nades,
            "ct_first_deaths": ct_fds,
            "t_first_deaths": t_fds,
        },
        "roster": roster_records,
        "mvp_threat": mvp_threat,
        "most_exposed": most_exposed,
    }
