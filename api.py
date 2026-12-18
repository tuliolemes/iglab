"""
PRESENTE — FastAPI Backend sobre DuckDB.
Serve:
  - /api/meta, /api/coach, /api/rounds, /api/replay, /api/kills, /api/positions, /api/utility
  - /api/copilot (IA Tática "O Professor" & "Modo Bad FalleN" com RAG + DuckDB Tools + ui_actions)
  - /maps/* (radares 1024x1024) e /static/* (frontend web)

Uso:
    uvicorn api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.coach_insights import compute_coach_report
from src.copilot import ask_professor_copilot
from src.cs2_netcon import netcon_client
from src.dossier import _format_match_label, compute_dossier
from src.map_utils import RADAR_SIZE, load_map_meta, localize_callout
from src.similar_plays import find_similar_plays

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "warehouse" / "cs_analytics.duckdb"
RAW_DEMOS_DIR = BASE_DIR / "data" / "raw"
MAPS_DIR = BASE_DIR / "assets" / "maps"
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="PRESENTE — CS2 Tactical AI API", version="2.0.0")

if MAPS_DIR.exists():
    app.mount("/maps", StaticFiles(directory=str(MAPS_DIR)), name="maps")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class CopilotRequest(BaseModel):
    question: str
    map_name: str
    team: str
    side: str = "Todos"
    buy_filter: str = "Todos"
    match_id: str = "all"
    t_min: int = 0
    t_max: int = 160
    persona: str = "professor"
    lang: str = "pt"


class CS2LoadDemoRequest(BaseModel):
    demo_file: str


class CS2SyncRequest(BaseModel):
    tick: int
    playing: bool | None = None
    speed: float | None = None
    player_name: str | None = None


class CS2SpecRequest(BaseModel):
    player_name: str
    first_person: bool = True
    paused: bool = False


class CS2CameraRequest(BaseModel):
    mode: str
    paused: bool = False


class CS2PlaybackRequest(BaseModel):
    playing: bool
    speed: float | None = None
    tick: int | None = None


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out = df.replace({np.nan: None}).to_dict(orient="records")
    cleaned: list[dict[str, Any]] = []
    for row in out:
        item = {}
        for k, v in row.items():
            if isinstance(v, (np.integer,)):
                item[k] = int(v)
            elif isinstance(v, (np.floating,)):
                item[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                item[k] = bool(v)
            else:
                item[k] = v
        cleaned.append(item)
    return cleaned


def _world_to_canvas(x: float, y: float, meta: dict[str, float]) -> tuple[float, float]:
    cx = (float(x) - meta["pos_x"]) / meta["scale"]
    cy = (meta["pos_y"] - float(y)) / meta["scale"]
    return round(cx, 2), round(cy, 2)


def _buy_sql_clause(buy_filter: str, side_col: str) -> str:
    if buy_filter == "gun_rounds":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'full'"
    if buy_filter == "pistol":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) = 'pistol'"
    if buy_filter == "eco_force":
        return f"AND (CASE WHEN {side_col} = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END) IN ('eco', 'force')"
    return ""


def _require_db() -> None:
    if not DB_PATH.exists():
        raise HTTPException(status_code=503, detail=f"Banco DuckDB não encontrado em {DB_PATH}")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend web/index.html não encontrado")
    return FileResponse(str(index_path))


@app.get("/dossier/print", include_in_schema=False)
def serve_dossier_print() -> FileResponse:
    print_path = WEB_DIR / "dossier-print.html"
    if not print_path.exists():
        raise HTTPException(status_code=404, detail="Frontend web/dossier-print.html não encontrado")
    return FileResponse(str(print_path))


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    _require_db()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        maps_df = con.execute(
            """
            SELECT
                m.map_name,
                COUNT(DISTINCT (r.match_id || ':' || CAST(r.round_num AS VARCHAR))) AS rounds,
                COUNT(DISTINCT m.match_id) AS matches
            FROM matches m
            LEFT JOIN rounds r ON m.match_id = r.match_id
            GROUP BY m.map_name
            ORDER BY m.map_name
            """
        ).df()

        teams_df = con.execute(
            """
            SELECT DISTINCT map_name, team_name AS team
            FROM player_ticks
            WHERE team_name IS NOT NULL AND team_name <> '' AND team_name <> 'Side_UNKNOWN'
            ORDER BY map_name, team_name
            """
        ).df()

        matches_df = con.execute(
            """
            SELECT m.map_name, m.match_id, m.demo_file,
                   COUNT(DISTINCT r.round_num) AS rounds
            FROM matches m
            LEFT JOIN rounds r ON m.match_id = r.match_id
            GROUP BY m.map_name, m.match_id, m.demo_file
            ORDER BY m.map_name, m.match_id
            """
        ).df()

    teams_by_map: dict[str, list[str]] = {}
    for _, r in teams_df.iterrows():
        teams_by_map.setdefault(str(r["map_name"]), []).append(str(r["team"]))

    matches_by_map: dict[str, list[dict[str, Any]]] = {}
    for _, r in matches_df.iterrows():
        mid = str(r["match_id"])
        matches_by_map.setdefault(str(r["map_name"]), []).append(
            {
                "match_id": mid,
                "label": _format_match_label(mid),
                "rounds": int(r["rounds"]),
            }
        )

    maps_list = []
    for _, r in maps_df.iterrows():
        m = str(r["map_name"])
        maps_list.append(
            {
                "map_name": m,
                "label": m.replace("de_", "").upper(),
                "rounds": int(r["rounds"]),
                "matches": int(r["matches"]),
                "match_list": matches_by_map.get(m, []),
                "radar_url": f"/maps/{m}.png",
                "teams": teams_by_map.get(m, []),
            }
        )

    return {"maps": maps_list, "radar_size": RADAR_SIZE}


@app.get("/api/coach")
def get_coach_report(
    map_name: str,
    team: str,
    side: str = "Todos",
    buy_filter: str = "Todos",
    match_id: str = "all",
    t_min: int = Query(0, ge=0, le=180),
    t_max: int = Query(30, ge=0, le=180),
    perspective: str = "meu_time",
    lang: str = "pt",
) -> dict[str, Any]:
    _require_db()
    meta = load_map_meta(map_name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Metadados não encontrados para {map_name}")

    rep = compute_coach_report(
        db_path=DB_PATH,
        map_name=map_name,
        target_team=team,
        side_filter=side,
        time_window=(t_min, t_max),
        perspective=perspective,
        buy_filter=buy_filter,
        match_id=match_id,
        lang=lang,
    )

    kpis = {
        k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
        for k, v in rep["kpis"].items()
    }

    callout_records = []
    cdf = rep["callout_df"]
    if not cdf.empty:
        for row in _clean_records(cdf):
            cx, cy = _world_to_canvas(row["mean_x"], row["mean_y"], meta)
            row["cx"] = cx
            row["cy"] = cy
            callout_records.append(row)

    return {
        "kpis": kpis,
        "insights": [asdict(i) for i in rep["insights"]],
        "callouts": callout_records,
        "players": _clean_records(rep["player_df"]),
    }


@app.get("/api/dossier")
def get_dossier(
    map_name: str,
    team: str,
    side: str = "Todos",
    buy_filter: str = "Todos",
    perspective: str = "meu_time",
    match_id: str = "all",
    lang: str = "pt",
) -> dict[str, Any]:
    _require_db()
    return compute_dossier(
        db_path=DB_PATH,
        map_name=map_name,
        team=team,
        side=side,
        buy_filter=buy_filter,
        perspective=perspective,
        match_id=match_id,
        lang=lang,
    )


@app.post("/api/copilot")
def post_copilot(req: CopilotRequest) -> dict[str, Any]:
    _require_db()
    return ask_professor_copilot(
        db_path=DB_PATH,
        question=req.question,
        map_name=req.map_name,
        team=req.team,
        side=req.side,
        buy_filter=req.buy_filter,
        t_min=req.t_min,
        t_max=req.t_max,
        persona=req.persona,
        match_id=req.match_id,
        lang=req.lang,
    )


@app.get("/api/rounds")
def get_rounds(map_name: str, match_id: str = "all") -> dict[str, Any]:
    _require_db()
    m_clause = "AND r.match_id = ?" if match_id and match_id != "all" else ""
    params: list[Any] = [map_name, map_name, map_name] + ([match_id] if m_clause else [])
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(
            f"""
            WITH side_teams AS (
                SELECT
                    match_id,
                    round_num,
                    MAX(CASE WHEN side = 'CT' THEN team_name END) AS ct_team,
                    MAX(CASE WHEN side = 'T' THEN team_name END) AS t_team
                FROM player_ticks
                WHERE map_name = ?
                GROUP BY match_id, round_num
            ),
            round_kills AS (
                SELECT
                    match_id,
                    round_num,
                    COUNT(*) AS n_kills,
                    MIN(round_time_sec) AS first_kill_sec
                FROM kills
                WHERE map_name = ?
                  AND is_teamkill = FALSE AND is_world_kill = FALSE AND is_post_round = FALSE
                GROUP BY match_id, round_num
            )
            SELECT
                r.match_id,
                r.round_num,
                r.winner_side,
                r.win_reason,
                r.ct_buy_type,
                r.t_buy_type,
                r.bomb_planted,
                r.bomb_site,
                ROUND(r.bomb_plant_sec, 1) AS bomb_plant_sec,
                COALESCE(st.ct_team, 'CT') AS ct_team,
                COALESCE(st.t_team, 'T') AS t_team,
                COALESCE(rk.n_kills, 0) AS n_kills,
                ROUND(rk.first_kill_sec, 1) AS first_kill_sec
            FROM rounds r
            JOIN matches m ON r.match_id = m.match_id
            LEFT JOIN side_teams st ON r.match_id = st.match_id AND r.round_num = st.round_num
            LEFT JOIN round_kills rk ON r.match_id = rk.match_id AND r.round_num = rk.round_num
            WHERE m.map_name = ? {m_clause}
            ORDER BY r.match_id, r.round_num
            """,
            params,
        ).df()
    return {"rounds": _clean_records(df)}


@app.get("/api/replay")
def get_replay(match_id: str, round_num: int, map_name: str, lang: str = "pt") -> dict[str, Any]:
    _require_db()
    meta = load_map_meta(map_name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Metadados não encontrados para {map_name}")

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        r_row = con.execute(
            """
            SELECT r.bomb_planted, r.bomb_site, ROUND(r.bomb_plant_sec, 2) AS bomb_plant_sec,
                   r.bomb_plant_x, r.bomb_plant_y, r.ct_buy_type, r.t_buy_type,
                   COALESCE(r.freeze_end_tick, r.start_tick, 0) AS freeze_end_tick,
                   m.demo_file
            FROM rounds r
            JOIN matches m ON r.match_id = m.match_id
            WHERE r.match_id = ? AND r.round_num = ?
            LIMIT 1
            """,
            [match_id, round_num],
        ).df()

        ticks = con.execute(
            """
            SELECT ROUND(round_time_sec, 2) AS sec, player_name, team_name, side,
                   x, y, yaw, health, active_weapon, has_bomb, is_blinded
            FROM player_ticks
            WHERE match_id = ? AND round_num = ? AND x IS NOT NULL AND y IS NOT NULL
            ORDER BY sec, player_name
            """,
            [match_id, round_num],
        ).df()

        kills = con.execute(
            """
            SELECT
                ROUND(round_time_sec, 2) AS sec,
                attacker_name, attacker_team, attacker_side, attacker_x, attacker_y,
                victim_name, victim_team, victim_side, victim_x, victim_y, victim_callout AS callout,
                weapon, is_headshot, is_first_kill, is_teamkill, is_world_kill
            FROM kills
            WHERE match_id = ? AND round_num = ?
            ORDER BY round_time_sec
            """,
            [match_id, round_num],
        ).df()

        grenades = con.execute(
            """
            SELECT ROUND(round_time_sec, 2) AS sec, ROUND(duration_sec, 2) AS dur,
                   thrower_name, thrower_team, thrower_side, grenade_type, x, y, callout
            FROM grenades
            WHERE match_id = ? AND round_num = ? AND x IS NOT NULL AND y IS NOT NULL
            ORDER BY round_time_sec
            """,
            [match_id, round_num],
        ).df()

    bomb_plant = None
    if not r_row.empty and bool(r_row.iloc[0]["bomb_planted"]) and pd.notna(r_row.iloc[0]["bomb_plant_x"]):
        bx, by = _world_to_canvas(r_row.iloc[0]["bomb_plant_x"], r_row.iloc[0]["bomb_plant_y"], meta)
        bomb_plant = {
            "t": float(r_row.iloc[0]["bomb_plant_sec"]),
            "site": str(r_row.iloc[0]["bomb_site"]),
            "x": bx,
            "y": by,
        }

    death_by_player: dict[str, dict[str, Any]] = {}
    kills_payload: list[dict[str, Any]] = []
    for _, k in kills.iterrows():
        if pd.isna(k["victim_x"]) or pd.isna(k["victim_y"]):
            continue
        vx, vy = _world_to_canvas(k["victim_x"], k["victim_y"], meta)
        ax, ay = (None, None)
        if pd.notna(k["attacker_x"]) and pd.notna(k["attacker_y"]) and not bool(k["is_world_kill"]):
            ax, ay = _world_to_canvas(k["attacker_x"], k["attacker_y"], meta)
        item = {
            "t": float(k["sec"]),
            "x": vx,
            "y": vy,
            "ax": ax,
            "ay": ay,
            "attacker": str(k["attacker_name"]),
            "attackerTeam": str(k["attacker_team"]),
            "attackerSide": str(k["attacker_side"]),
            "victim": str(k["victim_name"]),
            "victimTeam": str(k["victim_team"]),
            "victimSide": str(k["victim_side"]),
            "weapon": str(k["weapon"]),
            "hs": bool(k["is_headshot"]),
            "firstKill": bool(k["is_first_kill"]),
            "teamkill": bool(k["is_teamkill"]),
            "callout": localize_callout(str(k.get("callout", "")), lang),
        }
        kills_payload.append(item)
        death_by_player[str(k["victim_name"])] = item

    players_payload: list[dict[str, Any]] = []
    max_time = 10.0
    if not ticks.empty:
        max_time = max(max_time, float(ticks["sec"].max()))
        for pname, grp in ticks.groupby("player_name"):
            grp = grp.sort_values("sec")
            pts = []
            for _, r in grp.iterrows():
                cx, cy = _world_to_canvas(r["x"], r["y"], meta)
                pts.append(
                    {
                        "t": float(r["sec"]),
                        "x": cx,
                        "y": cy,
                        "yaw": round(float(r["yaw"]), 1),
                        "hp": int(r["health"]),
                        "bomb": bool(r["has_bomb"]),
                        "blind": bool(r["is_blinded"]),
                    }
                )
            death = death_by_player.get(str(pname))
            if death is not None:
                pts = [p for p in pts if p["t"] < death["t"]]
                last_yaw = pts[-1]["yaw"] if pts else 0.0
                pts.append({"t": death["t"], "x": death["x"], "y": death["y"], "yaw": last_yaw, "hp": 0, "bomb": False, "blind": False})
                max_time = max(max_time, death["t"] + 2.0)
            players_payload.append(
                {
                    "name": str(pname),
                    "side": str(grp["side"].iloc[0]),
                    "team": str(grp["team_name"].iloc[0]),
                    "points": pts,
                    "deathTime": death["t"] if death is not None else None,
                }
            )

    grenades_payload: list[dict[str, Any]] = []
    for _, g in grenades.iterrows():
        cx, cy = _world_to_canvas(g["x"], g["y"], meta)
        grenades_payload.append(
            {
                "t": float(g["sec"]),
                "dur": float(g["dur"]),
                "type": str(g["grenade_type"]),
                "x": cx,
                "y": cy,
                "thrower": str(g["thrower_name"]),
                "side": str(g["thrower_side"]),
                "callout": localize_callout(str(g.get("callout", "")), lang),
            }
        )

    demo_file = str(r_row.iloc[0]["demo_file"]) if not r_row.empty and pd.notna(r_row.iloc[0]["demo_file"]) else f"{match_id}.dem"
    freeze_end_tick = int(r_row.iloc[0]["freeze_end_tick"]) if not r_row.empty and pd.notna(r_row.iloc[0]["freeze_end_tick"]) else 0

    return {
        "radarSize": RADAR_SIZE,
        "radarUrl": f"/maps/{map_name}.png",
        "maxTime": round(max_time, 2),
        "demoFile": demo_file,
        "freezeEndTick": freeze_end_tick,
        "bombPlant": bomb_plant,
        "players": players_payload,
        "kills": kills_payload,
        "grenades": grenades_payload,
    }


@app.get("/api/similar-plays")
def get_similar_plays(
    map_name: str,
    match_id: str,
    round_num: int,
    category: str = "opening",
    focus_side: str = "T",
    scope: str = "all",
    min_similarity: float | None = Query(None, ge=0.0, le=100.0),
    sigma: float = Query(1.0, ge=0.25, le=3.0),
    top_k: int = Query(8, ge=1, le=15),
    lang: str = "pt",
) -> dict[str, Any]:
    _require_db()
    return find_similar_plays(
        db_path=DB_PATH,
        map_name=map_name,
        match_id=match_id,
        round_num=round_num,
        category=category,
        focus_side=focus_side,
        scope=scope,
        min_similarity=min_similarity,
        sigma=sigma,
        top_k=top_k,
        lang=lang,
    )


@app.get("/api/cs2/status")
def get_cs2_status() -> dict[str, Any]:
    return netcon_client.status()


@app.post("/api/cs2/load-demo")
def post_cs2_load_demo(req: CS2LoadDemoRequest) -> dict[str, Any]:
    fname = Path(req.demo_file).name
    candidate = RAW_DEMOS_DIR / fname
    if not candidate.exists():
        # fallback se caminho absoluto valido foi passado
        alt = Path(req.demo_file)
        if alt.exists() and alt.suffix.lower() == ".dem":
            candidate = alt
        else:
            raise HTTPException(status_code=404, detail=f"Arquivo .dem nao encontrado em {RAW_DEMOS_DIR}: {fname}")
    res = netcon_client.load_demo(candidate)
    res["demo_path"] = candidate.resolve().as_posix()
    return res


@app.post("/api/cs2/sync")
def post_cs2_sync(req: CS2SyncRequest) -> dict[str, Any]:
    return netcon_client.goto_tick(
        tick=req.tick,
        playing=req.playing,
        player_name=req.player_name,
        speed=req.speed,
    )


@app.post("/api/cs2/spec")
def post_cs2_spec(req: CS2SpecRequest) -> dict[str, Any]:
    return netcon_client.spec_player(
        player_name=req.player_name,
        first_person=req.first_person,
        paused=req.paused,
    )


@app.post("/api/cs2/camera")
def post_cs2_camera(req: CS2CameraRequest) -> dict[str, Any]:
    return netcon_client.set_camera(req.mode, paused=req.paused)


@app.post("/api/cs2/playback")
def post_cs2_playback(req: CS2PlaybackRequest) -> dict[str, Any]:
    return netcon_client.set_playback(playing=req.playing, speed=req.speed, tick=req.tick)


@app.get("/api/kills")
def get_kills(
    map_name: str,
    team: str = "Todos",
    side: str = "Todos",
    buy_filter: str = "Todos",
    match_id: str = "all",
    mode: str = "deaths",
    t_min: int = Query(0, ge=0, le=180),
    t_max: int = Query(160, ge=0, le=180),
    lang: str = "pt",
) -> dict[str, Any]:
    _require_db()
    meta = load_map_meta(map_name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Metadados não encontrados para {map_name}")

    is_death = mode == "deaths"
    x_col, y_col, callout_col = (
        ("k.victim_x", "k.victim_y", "k.victim_callout") if is_death else ("k.attacker_x", "k.attacker_y", "k.attacker_callout")
    )
    team_col = "k.victim_team" if is_death else "k.attacker_team"
    side_col = "k.victim_side" if is_death else "k.attacker_side"

    conds = [
        "k.map_name = ?",
        "k.is_teamkill = FALSE",
        "k.is_world_kill = FALSE",
        "k.is_post_round = FALSE",
        "k.round_time_sec BETWEEN ? AND ?",
        f"{x_col} IS NOT NULL AND {y_col} IS NOT NULL",
    ]
    params: list[Any] = [map_name, t_min, t_max]
    if match_id and match_id != "all":
        conds.append("k.match_id = ?")
        params.append(match_id)
    if team != "Todos":
        conds.append(f"{team_col} = ?")
        params.append(team)
    if side != "Todos":
        conds.append(f"{side_col} = ?")
        params.append(side)
    if mode == "first_kills":
        conds.append("k.is_first_kill = TRUE")
    buy_clause = _buy_sql_clause(buy_filter, side_col)

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(
            f"""
            SELECT
                k.match_id, k.round_num, ROUND(k.round_time_sec, 1) AS sec,
                k.attacker_name, k.attacker_team, k.attacker_side,
                k.victim_name, k.victim_team, k.victim_side,
                k.weapon, k.is_headshot, k.is_first_kill, k.was_traded,
                {x_col} AS wx, {y_col} AS wy, {callout_col} AS callout
            FROM kills k
            JOIN rounds r ON k.match_id = r.match_id AND k.round_num = r.round_num
            WHERE {' AND '.join(conds)}
              {buy_clause}
            ORDER BY k.match_id, k.round_num, sec
            """,
            params,
        ).df()

    events = []
    by_callout: dict[str, int] = {}
    n_rounds = 0
    if not df.empty:
        n_rounds = int(df[["match_id", "round_num"]].drop_duplicates().shape[0])
        for row in _clean_records(df):
            cx, cy = _world_to_canvas(row["wx"], row["wy"], meta)
            row["cx"] = cx
            row["cy"] = cy
            row["callout"] = localize_callout(str(row["callout"]), lang)
            events.append(row)
            c = row["callout"]
            by_callout[c] = by_callout.get(c, 0) + 1

    callout_summary = [{"callout": k, "count": v} for k, v in sorted(by_callout.items(), key=lambda kv: kv[1], reverse=True)]
    return {"events": events, "by_callout": callout_summary, "rounds_count": n_rounds, "radarUrl": f"/maps/{map_name}.png"}


@app.get("/api/positions")
def get_positions(
    map_name: str,
    team: str = "Todos",
    side: str = "Todos",
    buy_filter: str = "Todos",
    match_id: str = "all",
    t_min: int = Query(0, ge=0, le=180),
    t_max: int = Query(30, ge=0, le=180),
    lang: str = "pt",
) -> dict[str, Any]:
    """Heatmap denso de presença (usa callouts materializados e limita payload para escalar a 500+ demos)."""
    _require_db()
    meta = load_map_meta(map_name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Metadados não encontrados para {map_name}")

    conds = ["p.map_name = ?", "p.round_time_sec BETWEEN ? AND ?", "p.x IS NOT NULL AND p.y IS NOT NULL"]
    params: list[Any] = [map_name, t_min, t_max]
    if match_id and match_id != "all":
        conds.append("p.match_id = ?")
        params.append(match_id)
    if team != "Todos":
        conds.append("p.team_name = ?")
        params.append(team)
    if side != "Todos":
        conds.append("p.side = ?")
        params.append(side)
    buy_clause = _buy_sql_clause(buy_filter, "p.side")

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(
            f"""
            SELECT p.match_id, p.round_num, p.x, p.y, p.callout
            FROM player_ticks p
            JOIN rounds r ON p.match_id = r.match_id AND p.round_num = r.round_num
            WHERE {' AND '.join(conds)}
              {buy_clause}
            """,
            params,
        ).df()

    points = []
    callout_summary = []
    n_rounds = 0
    total_samples = len(df)
    if not df.empty:
        n_rounds = int(df[["match_id", "round_num"]].drop_duplicates().shape[0])
        counts = df["callout"].value_counts()
        # Em 2 Hz, dividir por 2 dá segundos-jogador aproximados
        callout_summary = [{"callout": localize_callout(str(k), lang), "count": int(round(v / 2.0))} for k, v in counts.items()]

        # Proteção de escala: amostra no máximo 5000 pontos no Canvas mesmo com 500 demos no DuckDB
        plot_df = df.sample(n=5000, random_state=42) if len(df) > 5000 else df
        cx = ((plot_df["x"] - meta["pos_x"]) / meta["scale"]).round(1).tolist()
        cy = ((meta["pos_y"] - plot_df["y"]) / meta["scale"]).round(1).tolist()
        points = [{"cx": a, "cy": b} for a, b in zip(cx, cy)]

    return {
        "points": points,
        "total_samples": total_samples,
        "rounds_count": n_rounds,
        "by_callout": callout_summary,
        "radarUrl": f"/maps/{map_name}.png",
    }


@app.get("/api/player-rounds")
def get_player_rounds(
    map_name: str,
    team: str = "Todos",
    player: str = "",
    side: str = "Todos",
    buy_filter: str = "Todos",
    result: str = "Todos",
    match_id: str = "all",
    at_sec: float = Query(20, ge=0, le=180),
    lang: str = "pt",
) -> dict[str, Any]:
    """Onde um jogador estava em um momento fixo de cada round, com o caminho ate ali."""
    _require_db()
    meta = load_map_meta(map_name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Metadados não encontrados para {map_name}")

    base_conds = ["p.map_name = ?"]
    base_params: list[Any] = [map_name]
    if match_id and match_id != "all":
        base_conds.append("p.match_id = ?")
        base_params.append(match_id)
    if team != "Todos":
        base_conds.append("p.team_name = ?")
        base_params.append(team)

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        roster = con.execute(
            f"""
            SELECT p.player_name, COUNT(DISTINCT p.match_id || '-' || p.round_num) AS n_rounds
            FROM player_ticks p
            WHERE {' AND '.join(base_conds)}
            GROUP BY p.player_name
            ORDER BY p.player_name
            """,
            base_params,
        ).df()
        players = [str(n) for n in roster["player_name"].tolist()] if not roster.empty else []
        if not player or player not in players:
            player = players[0] if players else ""

        conds = base_conds + ["p.player_name = ?", "p.round_time_sec <= ?", "p.x IS NOT NULL AND p.y IS NOT NULL", "p.health > 0"]
        params = base_params + [player, at_sec + 0.5]
        if side != "Todos":
            conds.append("p.side = ?")
            params.append(side)
        if result == "won":
            conds.append("r.winner_side = p.side")
        elif result == "lost":
            conds.append("r.winner_side <> p.side")
        buy_clause = _buy_sql_clause(buy_filter, "p.side")

        df = con.execute(
            f"""
            SELECT p.match_id, p.round_num, p.round_time_sec AS sec, p.side, p.x, p.y, p.callout,
                   p.active_weapon, p.health,
                   (r.winner_side = p.side) AS won,
                   CASE WHEN p.side = 'CT' THEN r.ct_buy_type ELSE r.t_buy_type END AS buy_type
            FROM player_ticks p
            JOIN rounds r ON p.match_id = r.match_id AND p.round_num = r.round_num
            WHERE {' AND '.join(conds)}
              {buy_clause}
            ORDER BY p.match_id, p.round_num, p.round_time_sec
            """,
            params,
        ).df()

        death_params: list[Any] = [map_name, player, at_sec + 0.5]
        death_match = ""
        if match_id and match_id != "all":
            death_match = "AND k.match_id = ?"
            death_params.append(match_id)
        deaths_df = con.execute(
            f"""
            SELECT k.match_id, k.round_num, k.round_time_sec AS death_sec, k.attacker_name, k.weapon
            FROM kills k
            WHERE k.map_name = ? AND k.victim_name = ? AND k.round_time_sec <= ?
              AND k.is_post_round = FALSE {death_match}
            """,
            death_params,
        ).df()
    deaths = {
        (str(d["match_id"]), int(d["round_num"])): d
        for d in (deaths_df.to_dict("records") if not deaths_df.empty else [])
    }

    rounds_out: list[dict[str, Any]] = []
    by_callout: dict[str, int] = {}
    if not df.empty:
        for (mid, rnum), g in df.groupby(["match_id", "round_num"], sort=True):
            last = g.iloc[-1]
            death = deaths.get((str(mid), int(rnum)))
            # Amostras a 2 Hz: se a ultima posicao viva ficou mais de 1s antes do momento, ele ja tinha morrido
            alive = death is None and bool(float(last["sec"]) >= at_sec - 1.0)
            cx, cy = _world_to_canvas(float(last["x"]), float(last["y"]), meta)
            trail_cx = ((g["x"] - meta["pos_x"]) / meta["scale"]).round(1).tolist()
            trail_cy = ((meta["pos_y"] - g["y"]) / meta["scale"]).round(1).tolist()
            callout = localize_callout(str(last["callout"]), lang)
            rounds_out.append(
                {
                    "match_id": str(mid),
                    "round_num": int(rnum),
                    "sec": round(float(last["sec"]), 1),
                    "side": str(last["side"]),
                    "won": bool(last["won"]),
                    "alive": alive,
                    "buy_type": None if pd.isna(last["buy_type"]) else str(last["buy_type"]),
                    "weapon": None if pd.isna(last["active_weapon"]) else str(last["active_weapon"]),
                    "health": int(last["health"]),
                    "callout": callout,
                    "death_sec": round(float(death["death_sec"]), 1) if death is not None else None,
                    "killer": str(death["attacker_name"]) if death is not None else None,
                    "death_weapon": str(death["weapon"]) if death is not None else None,
                    "cx": cx,
                    "cy": cy,
                    "trail": [[a, b] for a, b in zip(trail_cx, trail_cy)],
                }
            )
            if alive:
                by_callout[callout] = by_callout.get(callout, 0) + 1

    callout_summary = [{"callout": k, "count": v} for k, v in sorted(by_callout.items(), key=lambda kv: kv[1], reverse=True)]
    return {
        "player": player,
        "players": players,
        "at_sec": at_sec,
        "rounds": rounds_out,
        "by_callout": callout_summary,
        "radarUrl": f"/maps/{map_name}.png",
    }


@app.get("/api/utility")
def get_utility(
    map_name: str,
    team: str = "Todos",
    side: str = "Todos",
    buy_filter: str = "Todos",
    match_id: str = "all",
    t_min: int = Query(0, ge=0, le=180),
    t_max: int = Query(30, ge=0, le=180),
    types: str = "smoke,molotov,flashbang,he",
    lang: str = "pt",
) -> dict[str, Any]:
    _require_db()
    meta = load_map_meta(map_name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Metadados não encontrados para {map_name}")

    type_list = [t.strip() for t in types.split(",") if t.strip()]
    if not type_list:
        return {"events": [], "summary": [], "counts": {}, "rounds_count": 0, "radarUrl": f"/maps/{map_name}.png"}

    placeholders = ", ".join(["?"] * len(type_list))
    conds = [
        "g.map_name = ?",
        "g.round_time_sec BETWEEN ? AND ?",
        f"g.grenade_type IN ({placeholders})",
        "g.x IS NOT NULL AND g.y IS NOT NULL",
    ]
    params: list[Any] = [map_name, t_min, t_max, *type_list]
    if match_id and match_id != "all":
        conds.append("g.match_id = ?")
        params.append(match_id)
    if team != "Todos":
        conds.append("g.thrower_team = ?")
        params.append(team)
    if side != "Todos":
        conds.append("g.thrower_side = ?")
        params.append(side)
    buy_clause = _buy_sql_clause(buy_filter, "g.thrower_side")

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(
            f"""
            SELECT g.match_id, g.round_num, ROUND(g.round_time_sec, 1) AS sec,
                   g.thrower_name, g.thrower_team, g.thrower_side,
                   g.grenade_type, g.x, g.y, g.callout
            FROM grenades g
            JOIN rounds r ON g.match_id = r.match_id AND g.round_num = r.round_num
            WHERE {' AND '.join(conds)}
              {buy_clause}
            ORDER BY g.match_id, g.round_num, sec
            """,
            params,
        ).df()

    events = []
    counts: dict[str, int] = {}
    summary: list[dict[str, Any]] = []
    n_rounds = 0
    if not df.empty:
        n_rounds = int(df[["match_id", "round_num"]].drop_duplicates().shape[0])
        counts = {str(k): int(v) for k, v in df["grenade_type"].value_counts().to_dict().items()}
        for row in _clean_records(df):
            cx, cy = _world_to_canvas(row["x"], row["y"], meta)
            row["cx"] = cx
            row["cy"] = cy
            row["callout"] = localize_callout(str(row["callout"]), lang)
            events.append(row)

        df["callout"] = df["callout"].map(lambda c: localize_callout(str(c), lang))
        agg = (
            df.groupby(["callout", "grenade_type"], as_index=False)
            .agg(
                qtd=("round_num", "count"),
                avg_sec=("sec", "mean"),
                players=("thrower_name", lambda s: ", ".join(sorted(set(s)))),
            )
            .sort_values("qtd", ascending=False)
        )
        agg["avg_sec"] = agg["avg_sec"].round(1)
        summary = _clean_records(agg)

    # Impacto real de granadas (dano de HE/Molotov + inimigos cegos + teamflashes)
    impact_conds = ["map_name = ?", "round_time_sec BETWEEN ? AND ?"]
    impact_params: list[Any] = [map_name, t_min, t_max]
    if team != "Todos":
        impact_conds.append("attacker_team = ?")
        impact_params.append(team)
    if side != "Todos":
        impact_conds.append("attacker_side = ?")
        impact_params.append(side)
    impact_buy = _buy_sql_clause(buy_filter, "t.attacker_side")

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        dmg_row = con.execute(
            f"""
            SELECT COALESCE(SUM(t.dmg_effective), 0) AS util_dmg
            FROM damages t
            JOIN rounds r ON t.match_id = r.match_id AND t.round_num = r.round_num
            WHERE {' AND '.join('t.' + c for c in impact_conds)}
              AND t.is_utility = TRUE AND t.is_team_damage = FALSE AND t.is_post_round = FALSE
              {impact_buy}
            """,
            impact_params,
        ).fetchone()

        blind_row = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE NOT t.is_teamflash AND NOT t.is_self_flash AND t.duration_sec >= 1.5) AS enemies_flashed,
                ROUND(COALESCE(SUM(t.duration_sec) FILTER (WHERE NOT t.is_teamflash AND NOT t.is_self_flash), 0), 1) AS enemy_blind_sec,
                COUNT(*) FILTER (WHERE t.is_teamflash AND t.duration_sec >= 1.5) AS teamflashes
            FROM blinds t
            JOIN rounds r ON t.match_id = r.match_id AND t.round_num = r.round_num
            WHERE {' AND '.join('t.' + c for c in impact_conds)}
              {impact_buy}
            """,
            impact_params,
        ).fetchone()

    impact = {
        "util_dmg": int(dmg_row[0] or 0) if dmg_row else 0,
        "enemies_flashed": int(blind_row[0] or 0) if blind_row else 0,
        "enemy_blind_sec": float(blind_row[1] or 0.0) if blind_row else 0.0,
        "teamflashes": int(blind_row[2] or 0) if blind_row else 0,
    }

    return {
        "events": events,
        "summary": summary,
        "counts": counts,
        "impact": impact,
        "rounds_count": n_rounds,
        "radarUrl": f"/maps/{map_name}.png",
    }
