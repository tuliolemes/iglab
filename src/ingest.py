"""
Pipeline de ingestão enriquecida de demos CS2 (.dem) para DuckDB (awpy 3.x).
Inclui:
  - Economia por round (buy_type: pistol/eco/force/full + equipment_value)
  - Eventos de bomba (bomb_planted, bomb_site A/B, bomb_plant_sec, x/y)
  - Kills enriquecidos com steamid, callouts materializados, was_traded,
    is_teamkill, is_world_kill, is_post_round e is_first_kill limpo
  - Granadas com duração real (demo.smokes + demo.fires + flash/he) e callout materializado
  - Snapshots de jogadores em 2 Hz (every=32) com yaw (mira real), active_weapon, has_bomb e is_blinded

Uso:
    python src/ingest.py data/raw/
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd
import polars as pl
from awpy import Demo

# Permite rodar `python src/ingest.py` direto da raiz do repositório
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.map_utils import resolve_callouts

DEFAULT_TICK_RATE = 64.0
DEFAULT_DB_PATH = Path("data/warehouse/cs_analytics.duckdb")


def _to_pandas(df: pl.DataFrame | pd.DataFrame | None) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    if isinstance(df, pl.DataFrame):
        return df.to_pandas()
    return df.copy()


def _pick_col(df: pd.DataFrame, candidates: Iterable[str], default=None) -> pd.Series:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return df[cand]
        if cand.lower() in cols_lower:
            return df[cols_lower[cand.lower()]]
    return pd.Series([default] * len(df), index=df.index)


def _normalize_side(series: pd.Series) -> pd.Series:
    mapping = {
        "ct": "CT",
        "counterterrorist": "CT",
        "counter-terrorist": "CT",
        "3": "CT",
        "3.0": "CT",
        "t": "T",
        "terrorist": "T",
        "2": "T",
        "2.0": "T",
    }
    return series.astype(str).str.strip().str.lower().map(mapping).fillna("UNKNOWN")


def _attach_rounds(events_df: pd.DataFrame, rounds_df: pd.DataFrame) -> pd.DataFrame:
    if events_df.empty or rounds_df.empty:
        return pd.DataFrame()

    ev = events_df.copy()
    ev["tick"] = pd.to_numeric(ev["tick"], errors="coerce")
    ev = ev.dropna(subset=["tick"])
    ev["tick"] = ev["tick"].astype("int64")

    r_ref = (
        rounds_df[["round_num", "start_tick", "freeze_end_tick", "end_tick", "official_end_tick"]]
        .dropna(subset=["start_tick"])
        .copy()
    )
    r_ref["start_tick"] = r_ref["start_tick"].astype("int64")
    r_ref = r_ref.sort_values("start_tick")

    merged = pd.merge_asof(
        ev.sort_values("tick"),
        r_ref,
        left_on="tick",
        right_on="start_tick",
        direction="backward",
    )
    upper_bound = merged["official_end_tick"].fillna(merged["end_tick"])
    valid = merged["round_num"].notna() & (merged["tick"] <= upper_bound)
    out = merged.loc[valid].copy()
    out["round_num"] = out["round_num"].astype(int)
    return out


def init_schema(con: duckdb.DuckDBPyConnection, recreate: bool = False) -> None:
    if recreate:
        for tbl in ("matches", "rounds", "kills", "grenades", "player_ticks", "damages", "blinds"):
            con.execute(f"DROP TABLE IF EXISTS {tbl}")

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS matches (
            match_id VARCHAR PRIMARY KEY,
            demo_file VARCHAR,
            map_name VARCHAR,
            ingested_at TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS rounds (
            match_id VARCHAR,
            round_num INTEGER,
            start_tick INTEGER,
            freeze_end_tick INTEGER,
            end_tick INTEGER,
            official_end_tick INTEGER,
            winner_side VARCHAR,
            win_reason VARCHAR,
            ct_buy_type VARCHAR,
            t_buy_type VARCHAR,
            ct_equip_value INTEGER,
            t_equip_value INTEGER,
            bomb_planted BOOLEAN,
            bomb_site VARCHAR,
            bomb_plant_sec DOUBLE,
            bomb_plant_x DOUBLE,
            bomb_plant_y DOUBLE
        );

        CREATE TABLE IF NOT EXISTS kills (
            match_id VARCHAR,
            map_name VARCHAR,
            round_num INTEGER,
            tick INTEGER,
            round_time_sec DOUBLE,
            attacker_steamid VARCHAR,
            attacker_name VARCHAR,
            attacker_team VARCHAR,
            attacker_side VARCHAR,
            attacker_x DOUBLE,
            attacker_y DOUBLE,
            attacker_z DOUBLE,
            attacker_callout VARCHAR,
            victim_steamid VARCHAR,
            victim_name VARCHAR,
            victim_team VARCHAR,
            victim_side VARCHAR,
            victim_x DOUBLE,
            victim_y DOUBLE,
            victim_z DOUBLE,
            victim_callout VARCHAR,
            weapon VARCHAR,
            is_headshot BOOLEAN,
            is_first_kill BOOLEAN,
            was_traded BOOLEAN,
            is_teamkill BOOLEAN,
            is_world_kill BOOLEAN,
            is_post_round BOOLEAN
        );

        CREATE TABLE IF NOT EXISTS grenades (
            match_id VARCHAR,
            map_name VARCHAR,
            round_num INTEGER,
            tick INTEGER,
            round_time_sec DOUBLE,
            duration_sec DOUBLE,
            thrower_steamid VARCHAR,
            thrower_name VARCHAR,
            thrower_team VARCHAR,
            thrower_side VARCHAR,
            grenade_type VARCHAR,
            x DOUBLE,
            y DOUBLE,
            z DOUBLE,
            callout VARCHAR
        );

        CREATE TABLE IF NOT EXISTS player_ticks (
            match_id VARCHAR,
            map_name VARCHAR,
            round_num INTEGER,
            tick INTEGER,
            round_time_sec DOUBLE,
            steamid VARCHAR,
            player_name VARCHAR,
            team_name VARCHAR,
            side VARCHAR,
            x DOUBLE,
            y DOUBLE,
            z DOUBLE,
            yaw DOUBLE,
            health INTEGER,
            active_weapon VARCHAR,
            has_bomb BOOLEAN,
            is_blinded BOOLEAN,
            callout VARCHAR
        );

        CREATE TABLE IF NOT EXISTS damages (
            match_id VARCHAR,
            map_name VARCHAR,
            round_num INTEGER,
            tick INTEGER,
            round_time_sec DOUBLE,
            attacker_steamid VARCHAR,
            attacker_name VARCHAR,
            attacker_team VARCHAR,
            attacker_side VARCHAR,
            victim_steamid VARCHAR,
            victim_name VARCHAR,
            victim_team VARCHAR,
            victim_side VARCHAR,
            weapon VARCHAR,
            dmg_effective INTEGER,
            is_utility BOOLEAN,
            is_team_damage BOOLEAN,
            is_post_round BOOLEAN,
            victim_callout VARCHAR
        );

        CREATE TABLE IF NOT EXISTS blinds (
            match_id VARCHAR,
            map_name VARCHAR,
            round_num INTEGER,
            tick INTEGER,
            round_time_sec DOUBLE,
            attacker_steamid VARCHAR,
            attacker_name VARCHAR,
            attacker_team VARCHAR,
            attacker_side VARCHAR,
            victim_steamid VARCHAR,
            victim_name VARCHAR,
            victim_team VARCHAR,
            victim_side VARCHAR,
            duration_sec DOUBLE,
            is_teamflash BOOLEAN,
            is_self_flash BOOLEAN,
            victim_callout VARCHAR
        );
        """
    )


def _compute_was_traded(kills_df: pd.DataFrame, trade_window_sec: float = 5.0) -> pd.Series:
    """Marca se cada morte válida foi vingada por um companheiro em até 5s no mesmo round."""
    traded = np.zeros(len(kills_df), dtype=bool)
    if kills_df.empty:
        return pd.Series(traded, index=kills_df.index)

    valid_mask = (~kills_df["is_teamkill"]) & (~kills_df["is_world_kill"]) & (~kills_df["is_post_round"])
    valid_df = kills_df[valid_mask]

    for _, grp in valid_df.groupby("round_num"):
        idxs = grp.index.to_numpy()
        times = grp["round_time_sec"].to_numpy()
        att_names = grp["attacker_name"].to_numpy()
        att_teams = grp["attacker_team"].to_numpy()
        vic_names = grp["victim_name"].to_numpy()
        vic_teams = grp["victim_team"].to_numpy()

        for i in range(len(idxs)):
            killer = att_names[i]
            victim_team = vic_teams[i]
            t_death = times[i]
            for j in range(i + 1, len(idxs)):
                if times[j] - t_death > trade_window_sec:
                    break
                if att_teams[j] == victim_team and vic_names[j] == killer:
                    traded[kills_df.index.get_loc(idxs[i])] = True
                    break
    return pd.Series(traded, index=kills_df.index)


def ingest_demo(
    demo_path: str | Path,
    db_path: str | Path = DEFAULT_DB_PATH,
    tick_step: int = 32,
    match_id: str | None = None,
    recreate_schema: bool = False,
) -> dict[str, object]:
    demo_path = Path(demo_path)
    if not demo_path.exists():
        raise FileNotFoundError(f"Arquivo .dem não encontrado: {demo_path}")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    match_id = match_id or demo_path.stem

    print(f"[1/5] Lendo demo: {demo_path.name} ...")
    demo = Demo(str(demo_path))
    tick_rate = float(getattr(demo, "tick_rate", DEFAULT_TICK_RATE) or DEFAULT_TICK_RATE)
    header = getattr(demo, "header", {}) or {}
    map_name = str(header.get("map_name", "unknown")).lower()

    # --- 1. PLAYERS -> MAPA DE TIME (suporta LAN e fallback seguro para PUG/Scrim) ---
    raw_players = _to_pandas(getattr(demo, "players", None))
    steamid_to_team: dict[str, str] = {}
    name_to_team: dict[str, str] = {}
    if not raw_players.empty:
        # Se não houver team_clan_name em nenhum jogador (PUG/scrim), atribui Team_A / Team_B pelo lado inicial
        has_clans = any(
            str(v or "").strip() not in ("", "none", "None")
            for v in raw_players.get("team_clan_name", [])
        )
        for _, row in raw_players.iterrows():
            side_norm = str(row.get("side") or "").lower()
            if side_norm not in ("terrorist", "counter-terrorist", "t", "ct"):
                continue
            clan = str(row.get("team_clan_name") or "").strip()
            if not has_clans or not clan or clan.lower() == "none":
                clan = "Team_CT_Start" if "counter" in side_norm or side_norm == "ct" else "Team_T_Start"
            if pd.notna(row.get("steamid")):
                steamid_to_team[str(int(row["steamid"]))] = clan
            if pd.notna(row.get("name")):
                name_to_team[str(row["name"])] = clan

    # --- 2. ROUNDS + ECONOMIA + BOMBA ---
    print("[2/5] Extraindo rounds, economia (buy_type) e eventos de bomba...")
    raw_rounds = _to_pandas(getattr(demo, "rounds", None))
    if not raw_rounds.empty and "is_knife_round" in raw_rounds.columns:
        raw_rounds = raw_rounds[~raw_rounds["is_knife_round"].fillna(False).astype(bool)].copy()

    rounds_full = pd.DataFrame(
        {
            "match_id": match_id,
            "round_num": pd.to_numeric(_pick_col(raw_rounds, ["round_num", "round"]), errors="coerce"),
            "start_tick": pd.to_numeric(_pick_col(raw_rounds, ["start_tick", "start"]), errors="coerce"),
            "freeze_end_tick": pd.to_numeric(
                _pick_col(raw_rounds, ["freeze_end_tick", "freeze_end", "start_tick", "start"]),
                errors="coerce",
            ),
            "end_tick": pd.to_numeric(_pick_col(raw_rounds, ["end_tick", "end"]), errors="coerce"),
            "official_end_tick": pd.to_numeric(
                _pick_col(raw_rounds, ["official_end_tick", "end_tick", "end"]), errors="coerce"
            ),
            "winner_side": _normalize_side(_pick_col(raw_rounds, ["winner_side", "winner"])),
            "win_reason": _pick_col(raw_rounds, ["reason_name", "reason", "win_reason"], default="").astype(str),
        }
    ).dropna(subset=["round_num", "start_tick"])
    rounds_full["round_num"] = rounds_full["round_num"].astype(int)

    # Economia por round (ct_buy_type, t_buy_type, equip_value)
    raw_econ = _to_pandas(getattr(demo, "round_economy", None))
    if not raw_econ.empty:
        raw_econ["side_norm"] = _normalize_side(raw_econ["side"])
        ct_ec = raw_econ[raw_econ["side_norm"] == "CT"][["round_num", "buy_type", "equipment_value"]].rename(
            columns={"buy_type": "ct_buy_type", "equipment_value": "ct_equip_value"}
        )
        t_ec = raw_econ[raw_econ["side_norm"] == "T"][["round_num", "buy_type", "equipment_value"]].rename(
            columns={"buy_type": "t_buy_type", "equipment_value": "t_equip_value"}
        )
        rounds_full = rounds_full.merge(ct_ec, on="round_num", how="left").merge(t_ec, on="round_num", how="left")
    else:
        rounds_full["ct_buy_type"] = "unknown"
        rounds_full["t_buy_type"] = "unknown"
        rounds_full["ct_equip_value"] = 0
        rounds_full["t_equip_value"] = 0

    rounds_full["ct_buy_type"] = rounds_full["ct_buy_type"].fillna("unknown").astype(str)
    rounds_full["t_buy_type"] = rounds_full["t_buy_type"].fillna("unknown").astype(str)
    rounds_full["ct_equip_value"] = pd.to_numeric(rounds_full["ct_equip_value"], errors="coerce").fillna(0).astype(int)
    rounds_full["t_equip_value"] = pd.to_numeric(rounds_full["t_equip_value"], errors="coerce").fillna(0).astype(int)

    # Bomb plants por round
    raw_bomb = _to_pandas(getattr(demo, "bomb", None))
    rounds_full["bomb_planted"] = False
    rounds_full["bomb_site"] = None
    rounds_full["bomb_plant_sec"] = np.nan
    rounds_full["bomb_plant_x"] = np.nan
    rounds_full["bomb_plant_y"] = np.nan

    if not raw_bomb.empty and "event" in raw_bomb.columns:
        plants = raw_bomb[raw_bomb["event"].astype(str).str.contains("plant", case=False, na=False)].copy()
        if not plants.empty:
            plants_att = _attach_rounds(plants, rounds_full)
            if not plants_att.empty:
                plants_att = plants_att.sort_values("tick").drop_duplicates("round_num", keep="last")
                plants_att["bomb_plant_sec"] = (plants_att["tick"] - plants_att["freeze_end_tick"]) / tick_rate
                p_lkp = plants_att[["round_num", "bombsite", "bomb_plant_sec", "x", "y"]].rename(
                    columns={"bombsite": "_bs", "bomb_plant_sec": "_bps", "x": "_bx", "y": "_by"}
                )
                rounds_full = rounds_full.merge(p_lkp, on="round_num", how="left")
                rounds_full["bomb_planted"] = rounds_full["_bs"].notna()
                rounds_full["bomb_site"] = rounds_full["_bs"]
                rounds_full["bomb_plant_sec"] = rounds_full["_bps"]
                rounds_full["bomb_plant_x"] = rounds_full["_bx"]
                rounds_full["bomb_plant_y"] = rounds_full["_by"]
                rounds_full = rounds_full.drop(columns=["_bs", "_bps", "_bx", "_by"])

    rounds_df = rounds_full[
        [
            "match_id", "round_num", "start_tick", "freeze_end_tick", "end_tick", "official_end_tick",
            "winner_side", "win_reason", "ct_buy_type", "t_buy_type", "ct_equip_value", "t_equip_value",
            "bomb_planted", "bomb_site", "bomb_plant_sec", "bomb_plant_x", "bomb_plant_y",
        ]
    ].copy()

    # --- 3. SNAPSHOTS 2 Hz (com yaw real, active_weapon, has_bomb, is_blinded e callout materializado) ---
    print(f"[3/5] Extraindo snapshots de jogadores ({int(tick_rate / tick_step)} Hz) com yaw e callouts...")
    snaps_pl = demo.snapshots(every=tick_step).filter(
        pl.col("side").is_in(["terrorist", "counter-terrorist"]) & (pl.col("health") > 0)
    )
    raw_snaps = _to_pandas(snaps_pl)
    ticks_df = pd.DataFrame()
    if not raw_snaps.empty:
        raw_snaps["steamid_str"] = raw_snaps["steamid"].astype("Int64").astype(str)
        raw_snaps["side_norm"] = _normalize_side(raw_snaps["side"])
        raw_snaps["team_name"] = (
            raw_snaps["steamid_str"].map(steamid_to_team)
            .fillna(raw_snaps["name"].map(name_to_team))
            .fillna("Side_" + raw_snaps["side_norm"])
        )
        snaps_att = _attach_rounds(raw_snaps, rounds_full)
        if not snaps_att.empty:
            snaps_att["round_time_sec"] = (snaps_att["tick"] - snaps_att["freeze_end_tick"]) / tick_rate
            active = snaps_att[snaps_att["round_time_sec"] >= 0].copy()
            active = active.dropna(subset=["x", "y"])
            active["callout"] = resolve_callouts(map_name, active["x"], active["y"], active["z"])

            ticks_df = pd.DataFrame(
                {
                    "match_id": match_id,
                    "map_name": map_name,
                    "round_num": active["round_num"].astype(int),
                    "tick": active["tick"].astype(int),
                    "round_time_sec": active["round_time_sec"].astype(float),
                    "steamid": active["steamid_str"].astype(str),
                    "player_name": active["name"].astype(str),
                    "team_name": active["team_name"].astype(str),
                    "side": active["side_norm"].astype(str),
                    "x": pd.to_numeric(active["x"], errors="coerce"),
                    "y": pd.to_numeric(active["y"], errors="coerce"),
                    "z": pd.to_numeric(active["z"], errors="coerce"),
                    "yaw": pd.to_numeric(active["yaw"], errors="coerce").fillna(0.0),
                    "health": active["health"].fillna(0).astype(int),
                    "active_weapon": active["active_weapon"].fillna("").astype(str),
                    "has_bomb": active["has_bomb"].fillna(False).astype(bool),
                    "is_blinded": active["is_blinded"].fillna(False).astype(bool),
                    "callout": active["callout"].astype(str),
                }
            )

    # --- 4. KILLS ENRIQUECIDOS (callouts materializados + was_traded + filtros teamkill/world/post-round) ---
    print("[4/5] Extraindo kills (trades, teamkills, callouts) e granadas reais...")
    raw_kills = _to_pandas(getattr(demo, "kills", None))
    kills_df = pd.DataFrame()
    if not raw_kills.empty:
        k_base = pd.DataFrame(
            {
                "tick": pd.to_numeric(_pick_col(raw_kills, ["tick"]), errors="coerce"),
                "attacker_steamid": _pick_col(raw_kills, ["attacker_steamid"]).astype("Int64").astype(str),
                "attacker_name": _pick_col(raw_kills, ["attacker_name"], default="World").fillna("World").astype(str),
                "attacker_side": _normalize_side(_pick_col(raw_kills, ["attacker_side"])),
                "attacker_x": pd.to_numeric(_pick_col(raw_kills, ["attacker_x", "attacker_X"]), errors="coerce"),
                "attacker_y": pd.to_numeric(_pick_col(raw_kills, ["attacker_y", "attacker_Y"]), errors="coerce"),
                "attacker_z": pd.to_numeric(_pick_col(raw_kills, ["attacker_z", "attacker_Z"]), errors="coerce"),
                "victim_steamid": _pick_col(raw_kills, ["victim_steamid"]).astype("Int64").astype(str),
                "victim_name": _pick_col(raw_kills, ["victim_name", "user_name"], default="").fillna("").astype(str),
                "victim_side": _normalize_side(_pick_col(raw_kills, ["victim_side", "user_side"])),
                "victim_x": pd.to_numeric(_pick_col(raw_kills, ["victim_x", "victim_X", "user_x", "user_X"]), errors="coerce"),
                "victim_y": pd.to_numeric(_pick_col(raw_kills, ["victim_y", "victim_Y", "user_y", "user_Y"]), errors="coerce"),
                "victim_z": pd.to_numeric(_pick_col(raw_kills, ["victim_z", "victim_Z", "user_z", "user_Z"]), errors="coerce"),
                "weapon": _pick_col(raw_kills, ["weapon"], default="unknown").astype(str),
                "is_headshot": _pick_col(raw_kills, ["headshot", "is_headshot"], default=False).fillna(False).astype(bool),
            }
        ).dropna(subset=["tick"])

        k_att = _attach_rounds(k_base, rounds_full)
        if not k_att.empty:
            k_att["match_id"] = match_id
            k_att["map_name"] = map_name
            k_att["round_time_sec"] = (k_att["tick"] - k_att["freeze_end_tick"]) / tick_rate
            k_att["attacker_team"] = (
                k_att["attacker_steamid"].map(steamid_to_team)
                .fillna(k_att["attacker_name"].map(name_to_team))
                .fillna("Side_" + k_att["attacker_side"])
            )
            k_att["victim_team"] = (
                k_att["victim_steamid"].map(steamid_to_team)
                .fillna(k_att["victim_name"].map(name_to_team))
                .fillna("Side_" + k_att["victim_side"])
            )

            k_att["is_world_kill"] = (k_att["attacker_name"].str.lower() == "world") | (k_att["attacker_side"] == "UNKNOWN")
            k_att["is_teamkill"] = (~k_att["is_world_kill"]) & (
                (k_att["attacker_side"] == k_att["victim_side"]) | (k_att["attacker_team"] == k_att["victim_team"])
            )
            k_att["is_post_round"] = k_att["tick"] > k_att["end_tick"].fillna(k_att["tick"])

            # Callouts materializados (atacante e vítima)
            valid_att_pos = k_att["attacker_x"].notna() & k_att["attacker_y"].notna()
            k_att["attacker_callout"] = "Desconhecido"
            if valid_att_pos.any():
                k_att.loc[valid_att_pos, "attacker_callout"] = resolve_callouts(
                    map_name,
                    k_att.loc[valid_att_pos, "attacker_x"],
                    k_att.loc[valid_att_pos, "attacker_y"],
                    k_att.loc[valid_att_pos, "attacker_z"],
                )

            valid_vic_pos = k_att["victim_x"].notna() & k_att["victim_y"].notna()
            k_att["victim_callout"] = "Desconhecido"
            if valid_vic_pos.any():
                k_att.loc[valid_vic_pos, "victim_callout"] = resolve_callouts(
                    map_name,
                    k_att.loc[valid_vic_pos, "victim_x"],
                    k_att.loc[valid_vic_pos, "victim_y"],
                    k_att.loc[valid_vic_pos, "victim_z"],
                )

            k_att = k_att.sort_values(["round_num", "tick"]).reset_index(drop=True)
            # First Kill apenas entre combates válidos (exclui teamkill, C4/World e pós-round)
            combat_mask = (~k_att["is_teamkill"]) & (~k_att["is_world_kill"]) & (~k_att["is_post_round"])
            k_att["is_first_kill"] = False
            if combat_mask.any():
                first_idxs = k_att[combat_mask].groupby("round_num").head(1).index
                k_att.loc[first_idxs, "is_first_kill"] = True

            k_att["was_traded"] = _compute_was_traded(k_att, trade_window_sec=5.0)

            kills_df = k_att[
                [
                    "match_id", "map_name", "round_num", "tick", "round_time_sec",
                    "attacker_steamid", "attacker_name", "attacker_team", "attacker_side",
                    "attacker_x", "attacker_y", "attacker_z", "attacker_callout",
                    "victim_steamid", "victim_name", "victim_team", "victim_side",
                    "victim_x", "victim_y", "victim_z", "victim_callout",
                    "weapon", "is_headshot", "is_first_kill", "was_traded",
                    "is_teamkill", "is_world_kill", "is_post_round",
                ]
            ].copy()

    # --- 5. GRANADAS REAIS (smokes + fires com start/end reais + flash/he/decoy) ---
    grenade_parts: list[pd.DataFrame] = []

    raw_smokes = _to_pandas(getattr(demo, "smokes", None))
    if not raw_smokes.empty:
        s_part = pd.DataFrame(
            {
                "tick": pd.to_numeric(raw_smokes["start_tick"], errors="coerce"),
                "duration_sec": (
                    pd.to_numeric(raw_smokes["end_tick"], errors="coerce")
                    - pd.to_numeric(raw_smokes["start_tick"], errors="coerce")
                ).clip(lower=64) / tick_rate,
                "thrower_steamid": raw_smokes["thrower_steamid"].astype("Int64").astype(str),
                "thrower_name": raw_smokes["thrower_name"].fillna("").astype(str),
                "thrower_side": _normalize_side(raw_smokes["thrower_side"]),
                "grenade_type": "smoke",
                "x": pd.to_numeric(raw_smokes["x"], errors="coerce"),
                "y": pd.to_numeric(raw_smokes["y"], errors="coerce"),
                "z": pd.to_numeric(raw_smokes["z"], errors="coerce"),
            }
        )
        grenade_parts.append(s_part)

    raw_fires = _to_pandas(getattr(demo, "fires", None))
    if not raw_fires.empty:
        f_part = pd.DataFrame(
            {
                "tick": pd.to_numeric(raw_fires["start_tick"], errors="coerce"),
                "duration_sec": (
                    pd.to_numeric(raw_fires["end_tick"], errors="coerce")
                    - pd.to_numeric(raw_fires["start_tick"], errors="coerce")
                ).clip(lower=32) / tick_rate,
                "thrower_steamid": raw_fires["thrower_steamid"].astype("Int64").astype(str),
                "thrower_name": raw_fires["thrower_name"].fillna("").astype(str),
                "thrower_side": _normalize_side(raw_fires["thrower_side"]),
                "grenade_type": "molotov",
                "x": pd.to_numeric(raw_fires["x"], errors="coerce"),
                "y": pd.to_numeric(raw_fires["y"], errors="coerce"),
                "z": pd.to_numeric(raw_fires["z"], errors="coerce"),
            }
        )
        grenade_parts.append(f_part)

    raw_grenades = _to_pandas(getattr(demo, "grenades", None))
    if not raw_grenades.empty:
        g_type_col = _pick_col(raw_grenades, ["type", "grenade_type", "weapon"], default="unknown").astype(str)
        # Usa demo.grenades apenas para flashbang, he e decoy (smoke/molotov já vêm com duração exata acima)
        other_mask = g_type_col.isin(["flashbang", "he", "decoy"])
        g_other = raw_grenades[other_mask].copy()
        if not g_other.empty:
            g_other["g_type"] = g_type_col[other_mask].values
            g_other["tick_num"] = pd.to_numeric(g_other["tick"], errors="coerce")
            g_other = g_other.sort_values("tick_num").groupby(["entity_id", "g_type"], as_index=False).last()
            dur_map = {"flashbang": 1.6, "he": 1.8, "decoy": 10.0}
            o_part = pd.DataFrame(
                {
                    "tick": g_other["tick_num"],
                    "duration_sec": g_other["g_type"].map(dur_map).fillna(2.0),
                    "thrower_steamid": g_other["thrower_steamid"].astype("Int64").astype(str),
                    "thrower_name": g_other["thrower_name"].fillna("").astype(str),
                    "thrower_side": _normalize_side(g_other["thrower_side"]),
                    "grenade_type": g_other["g_type"],
                    "x": pd.to_numeric(g_other["x"], errors="coerce"),
                    "y": pd.to_numeric(g_other["y"], errors="coerce"),
                    "z": pd.to_numeric(g_other["z"], errors="coerce"),
                }
            )
            grenade_parts.append(o_part)

    grenades_df = pd.DataFrame()
    if grenade_parts:
        g_all = pd.concat(grenade_parts, ignore_index=True).dropna(subset=["tick", "x", "y"])
        g_att = _attach_rounds(g_all, rounds_full)
        if not g_att.empty:
            g_att["match_id"] = match_id
            g_att["map_name"] = map_name
            g_att["round_time_sec"] = (g_att["tick"] - g_att["freeze_end_tick"]) / tick_rate
            g_att["thrower_team"] = (
                g_att["thrower_steamid"].map(steamid_to_team)
                .fillna(g_att["thrower_name"].map(name_to_team))
                .fillna("Side_" + g_att["thrower_side"])
            )
            g_att["callout"] = resolve_callouts(map_name, g_att["x"], g_att["y"], g_att["z"])
            grenades_df = g_att[
                [
                    "match_id", "map_name", "round_num", "tick", "round_time_sec", "duration_sec",
                    "thrower_steamid", "thrower_name", "thrower_team", "thrower_side",
                    "grenade_type", "x", "y", "z", "callout",
                ]
            ].copy()

    # --- 5.5. DAMAGES (ADR real limitado a health_pre + dano de HE/Molotov) ---
    raw_damages = _to_pandas(getattr(demo, "damages", None))
    damages_df = pd.DataFrame()
    if not raw_damages.empty:
        d_base = pd.DataFrame(
            {
                "tick": pd.to_numeric(_pick_col(raw_damages, ["tick"]), errors="coerce"),
                "attacker_steamid": _pick_col(raw_damages, ["attacker_steamid"]).astype("Int64").astype(str),
                "attacker_name": _pick_col(raw_damages, ["attacker_name"], default="World").fillna("World").astype(str),
                "attacker_side": _normalize_side(_pick_col(raw_damages, ["attacker_side"])),
                "victim_steamid": _pick_col(raw_damages, ["victim_steamid"]).astype("Int64").astype(str),
                "victim_name": _pick_col(raw_damages, ["victim_name"], default="").fillna("").astype(str),
                "victim_side": _normalize_side(_pick_col(raw_damages, ["victim_side"])),
                "victim_x": pd.to_numeric(_pick_col(raw_damages, ["victim_x"]), errors="coerce"),
                "victim_y": pd.to_numeric(_pick_col(raw_damages, ["victim_y"]), errors="coerce"),
                "victim_z": pd.to_numeric(_pick_col(raw_damages, ["victim_z"]), errors="coerce"),
                "weapon": _pick_col(raw_damages, ["weapon"], default="").fillna("").astype(str),
                "dmg_health": pd.to_numeric(_pick_col(raw_damages, ["dmg_health"]), errors="coerce").fillna(0),
                "health_pre": pd.to_numeric(_pick_col(raw_damages, ["health_pre"]), errors="coerce").fillna(100),
            }
        ).dropna(subset=["tick"])

        d_att = _attach_rounds(d_base, rounds_full)
        if not d_att.empty:
            d_att["match_id"] = match_id
            d_att["map_name"] = map_name
            d_att["round_time_sec"] = (d_att["tick"] - d_att["freeze_end_tick"]) / tick_rate
            d_att["attacker_team"] = (
                d_att["attacker_steamid"].map(steamid_to_team)
                .fillna(d_att["attacker_name"].map(name_to_team))
                .fillna("Side_" + d_att["attacker_side"])
            )
            d_att["victim_team"] = (
                d_att["victim_steamid"].map(steamid_to_team)
                .fillna(d_att["victim_name"].map(name_to_team))
                .fillna("Side_" + d_att["victim_side"])
            )
            # Dano efetivo real (cap em health_pre para não inflar ADR com overkill de AWP)
            d_att["dmg_effective"] = np.minimum(d_att["dmg_health"], d_att["health_pre"]).clip(lower=0).astype(int)
            d_att["is_utility"] = d_att["weapon"].str.lower().isin(["hegrenade", "molotov", "inferno", "incgrenade"])
            d_att["is_team_damage"] = (
                (d_att["attacker_side"] == d_att["victim_side"])
                | (d_att["attacker_team"] == d_att["victim_team"])
                | (d_att["attacker_side"] == "UNKNOWN")
            )
            d_att["is_post_round"] = d_att["tick"] > d_att["end_tick"].fillna(d_att["tick"])

            valid_pos = d_att["victim_x"].notna() & d_att["victim_y"].notna()
            d_att["victim_callout"] = "Desconhecido"
            if valid_pos.any():
                d_att.loc[valid_pos, "victim_callout"] = resolve_callouts(
                    map_name,
                    d_att.loc[valid_pos, "victim_x"],
                    d_att.loc[valid_pos, "victim_y"],
                    d_att.loc[valid_pos, "victim_z"],
                )

            damages_df = d_att[
                [
                    "match_id", "map_name", "round_num", "tick", "round_time_sec",
                    "attacker_steamid", "attacker_name", "attacker_team", "attacker_side",
                    "victim_steamid", "victim_name", "victim_team", "victim_side",
                    "weapon", "dmg_effective", "is_utility", "is_team_damage", "is_post_round", "victim_callout",
                ]
            ].copy()

    # --- 5.6. BLINDS (Impacto real de Flashbangs: inimigos cegos vs teamflashes) ---
    raw_blinds = _to_pandas(getattr(demo, "blinds", None))
    blinds_df = pd.DataFrame()
    if not raw_blinds.empty:
        b_base = pd.DataFrame(
            {
                "tick": pd.to_numeric(_pick_col(raw_blinds, ["tick"]), errors="coerce"),
                "attacker_steamid": _pick_col(raw_blinds, ["attacker_steamid"]).astype("Int64").astype(str),
                "attacker_name": _pick_col(raw_blinds, ["attacker_name"], default="").fillna("").astype(str),
                "attacker_side": _normalize_side(_pick_col(raw_blinds, ["attacker_side"])),
                "victim_steamid": _pick_col(raw_blinds, ["victim_steamid"]).astype("Int64").astype(str),
                "victim_name": _pick_col(raw_blinds, ["victim_name"], default="").fillna("").astype(str),
                "victim_side": _normalize_side(_pick_col(raw_blinds, ["victim_side"])),
                "victim_x": pd.to_numeric(_pick_col(raw_blinds, ["victim_x"]), errors="coerce"),
                "victim_y": pd.to_numeric(_pick_col(raw_blinds, ["victim_y"]), errors="coerce"),
                "victim_z": pd.to_numeric(_pick_col(raw_blinds, ["victim_z"]), errors="coerce"),
                "duration_sec": pd.to_numeric(_pick_col(raw_blinds, ["duration"]), errors="coerce").fillna(0.0),
            }
        ).dropna(subset=["tick"])

        b_att = _attach_rounds(b_base, rounds_full)
        if not b_att.empty:
            b_att["match_id"] = match_id
            b_att["map_name"] = map_name
            b_att["round_time_sec"] = (b_att["tick"] - b_att["freeze_end_tick"]) / tick_rate
            b_att["attacker_team"] = (
                b_att["attacker_steamid"].map(steamid_to_team)
                .fillna(b_att["attacker_name"].map(name_to_team))
                .fillna("Side_" + b_att["attacker_side"])
            )
            b_att["victim_team"] = (
                b_att["victim_steamid"].map(steamid_to_team)
                .fillna(b_att["victim_name"].map(name_to_team))
                .fillna("Side_" + b_att["victim_side"])
            )
            b_att["is_self_flash"] = b_att["attacker_name"] == b_att["victim_name"]
            b_att["is_teamflash"] = (~b_att["is_self_flash"]) & (
                (b_att["attacker_side"] == b_att["victim_side"]) | (b_att["attacker_team"] == b_att["victim_team"])
            )

            valid_pos = b_att["victim_x"].notna() & b_att["victim_y"].notna()
            b_att["victim_callout"] = "Desconhecido"
            if valid_pos.any():
                b_att.loc[valid_pos, "victim_callout"] = resolve_callouts(
                    map_name,
                    b_att.loc[valid_pos, "victim_x"],
                    b_att.loc[valid_pos, "victim_y"],
                    b_att.loc[valid_pos, "victim_z"],
                )

            blinds_df = b_att[
                [
                    "match_id", "map_name", "round_num", "tick", "round_time_sec",
                    "attacker_steamid", "attacker_name", "attacker_team", "attacker_side",
                    "victim_steamid", "victim_name", "victim_team", "victim_side",
                    "duration_sec", "is_teamflash", "is_self_flash", "victim_callout",
                ]
            ].copy()

    # --- 6. PERSISTÊNCIA IDEMPOTENTE NO DUCKDB ---
    print(f"[5/5] Gravando no DuckDB: {db_path} ...")
    with duckdb.connect(str(db_path)) as con:
        init_schema(con, recreate=recreate_schema)
        con.begin()
        try:
            for tbl in ("matches", "rounds", "kills", "grenades", "player_ticks", "damages", "blinds"):
                con.execute(f"DELETE FROM {tbl} WHERE match_id = ?", [match_id])

            con.execute(
                "INSERT INTO matches VALUES (?, ?, ?, ?)",
                [match_id, demo_path.name, map_name, datetime.now(timezone.utc).replace(tzinfo=None)],
            )

            for tbl, df in (
                ("rounds", rounds_df),
                ("kills", kills_df),
                ("grenades", grenades_df),
                ("player_ticks", ticks_df),
                ("damages", damages_df),
                ("blinds", blinds_df),
            ):
                if not df.empty:
                    con.register("_tmp_df", df)
                    con.execute(f"INSERT INTO {tbl} SELECT * FROM _tmp_df")
                    con.unregister("_tmp_df")

            con.commit()
        except Exception:
            con.rollback()
            raise

    summary = {
        "map_name": map_name,
        "rounds": len(rounds_df),
        "plants": int(rounds_df["bomb_planted"].sum()),
        "kills": len(kills_df),
        "grenades": len(grenades_df),
        "damages": len(damages_df),
        "blinds": len(blinds_df),
        "player_ticks": len(ticks_df),
    }
    print(f"Concluído [{match_id} | {map_name}]: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingestão enriquecida de demos CS2 (.dem) para DuckDB")
    parser.add_argument("demo_path", help="Arquivo .dem ou diretório contendo arquivos .dem")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Caminho do banco DuckDB")
    parser.add_argument("--tick-step", type=int, default=32, help="Intervalo de amostragem (32 = 2Hz, 64 = 1Hz)")
    parser.add_argument("--recreate", action="store_true", help="Recria o schema do DuckDB do zero")
    args = parser.parse_args()

    target = Path(args.demo_path)
    demo_files = sorted(target.glob("*.dem")) if target.is_dir() else [target]
    if not demo_files:
        raise SystemExit(f"Nenhum arquivo .dem encontrado em {target}")

    for idx, dem in enumerate(demo_files):
        ingest_demo(
            dem,
            db_path=args.db,
            tick_step=args.tick_step,
            recreate_schema=(args.recreate and idx == 0),
        )
