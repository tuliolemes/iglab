"""
Replay Tático 2D fluido em 60 FPS (HTML5 Canvas + interpolação linear entre ticks).
Renderiza o radar oficial do mapa, movimentação contínua dos 10 jogadores (CT/T),
barras de HP, rastros suaves, utility com duração real (Smoke 18s, Molotov 7s, Flash/HE)
e baixas (✖) sincronizadas com controles de vídeo (Play/Pause, Scrubber, 0.5x–4x).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import duckdb
import pandas as pd
from PIL import Image

from src.map_utils import RADAR_SIZE, resolve_callouts

UTILITY_DURATION_SEC: dict[str, float] = {
    "smoke": 18.0,
    "molotov": 7.0,
    "flashbang": 1.6,
    "he": 1.8,
    "decoy": 10.0,
}


def list_rounds_for_map(db_path: Path, map_name: str) -> pd.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute(
            """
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
                GROUP BY match_id, round_num
            )
            SELECT
                r.match_id,
                r.round_num,
                r.winner_side,
                r.win_reason,
                COALESCE(st.ct_team, 'CT') AS ct_team,
                COALESCE(st.t_team, 'T') AS t_team,
                COALESCE(rk.n_kills, 0) AS n_kills,
                ROUND(rk.first_kill_sec, 1) AS first_kill_sec
            FROM rounds r
            JOIN matches m ON r.match_id = m.match_id
            LEFT JOIN side_teams st ON r.match_id = st.match_id AND r.round_num = st.round_num
            LEFT JOIN round_kills rk ON r.match_id = rk.match_id AND r.round_num = rk.round_num
            WHERE m.map_name = ?
            ORDER BY r.match_id, r.round_num
            """,
            [map_name, map_name, map_name],
        ).df()


def _world_to_canvas(x: float, y: float, meta: dict[str, float]) -> tuple[float, float]:
    """Converte Hammer Units (X, Y) -> coordenadas de imagem/canvas [0..1024] (Y cresce para baixo)."""
    cx = (float(x) - meta["pos_x"]) / meta["scale"]
    cy = (meta["pos_y"] - float(y)) / meta["scale"]
    return round(cx, 2), round(cy, 2)


def _image_to_data_uri(radar_img: Image.Image | None) -> str:
    if radar_img is None:
        return ""
    buf = io.BytesIO()
    img = radar_img.convert("RGB")
    if img.size != (768, 768):
        img = img.resize((768, 768), Image.Resampling.LANCZOS)
    img.save(buf, format="JPEG", quality=88, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def load_round_replay_data(
    db_path: Path,
    match_id: str,
    round_num: int,
    map_name: str,
    meta: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with duckdb.connect(str(db_path), read_only=True) as con:
        ticks = con.execute(
            """
            SELECT
                ROUND(round_time_sec, 2) AS sec,
                player_name, team_name, side, x, y, z, health
            FROM player_ticks
            WHERE match_id = ? AND round_num = ?
              AND x IS NOT NULL AND y IS NOT NULL
            ORDER BY sec, player_name
            """,
            [match_id, round_num],
        ).df()

        kills = con.execute(
            """
            SELECT
                ROUND(round_time_sec, 2) AS sec,
                attacker_name, attacker_team, attacker_side,
                victim_name, victim_team, victim_side,
                victim_x, victim_y, victim_z,
                weapon, is_headshot, is_first_kill
            FROM kills
            WHERE match_id = ? AND round_num = ?
            ORDER BY round_time_sec
            """,
            [match_id, round_num],
        ).df()

        grenades = con.execute(
            """
            SELECT
                ROUND(round_time_sec, 2) AS sec,
                thrower_name, thrower_team, thrower_side,
                grenade_type, x, y, z
            FROM grenades
            WHERE match_id = ? AND round_num = ?
              AND x IS NOT NULL AND y IS NOT NULL
            ORDER BY round_time_sec
            """,
            [match_id, round_num],
        ).df()

    if not kills.empty:
        kills["callout"] = resolve_callouts(map_name, kills["victim_x"], kills["victim_y"], kills["victim_z"])
    if not grenades.empty:
        grenades["callout"] = resolve_callouts(map_name, grenades["x"], grenades["y"], grenades["z"])

    return ticks, kills, grenades


def build_canvas_replay_html(
    ticks_df: pd.DataFrame,
    kills_df: pd.DataFrame,
    grenades_df: pd.DataFrame,
    radar_img: Image.Image | None,
    meta: dict[str, float],
    ct_team: str,
    t_team: str,
    round_num: int,
    winner_side: str,
    win_reason: str,
) -> str:
    """Gera um player HTML5 Canvas 60 FPS completamente autocontido para embutir no Streamlit."""
    death_by_player: dict[str, dict] = {}
    kills_payload: list[dict] = []
    if not kills_df.empty:
        for _, k in kills_df.iterrows():
            if pd.isna(k["victim_x"]) or pd.isna(k["victim_y"]):
                continue
            cx, cy = _world_to_canvas(k["victim_x"], k["victim_y"], meta)
            item = {
                "t": float(k["sec"]),
                "x": cx,
                "y": cy,
                "attacker": str(k["attacker_name"]),
                "attackerSide": str(k["attacker_side"]),
                "victim": str(k["victim_name"]),
                "victimSide": str(k["victim_side"]),
                "weapon": str(k["weapon"]),
                "hs": bool(k["is_headshot"]),
                "callout": str(k.get("callout", "")),
            }
            kills_payload.append(item)
            death_by_player[str(k["victim_name"])] = item

    players_payload: list[dict] = []
    max_time = 10.0
    if not ticks_df.empty:
        max_time = max(max_time, float(ticks_df["sec"].max()))
        for pname, grp in ticks_df.groupby("player_name"):
            grp = grp.sort_values("sec")
            side = str(grp["side"].iloc[0])
            team = str(grp["team_name"].iloc[0])
            pts = []
            for _, r in grp.iterrows():
                cx, cy = _world_to_canvas(r["x"], r["y"], meta)
                pts.append({"t": float(r["sec"]), "x": cx, "y": cy, "hp": int(r["health"])})
            death = death_by_player.get(str(pname))
            if death is not None:
                # Garante interpolação suave até o exato ponto e instante da morte
                pts = [p for p in pts if p["t"] < death["t"]]
                pts.append({"t": death["t"], "x": death["x"], "y": death["y"], "hp": 0})
                max_time = max(max_time, death["t"] + 1.5)
            players_payload.append(
                {
                    "name": str(pname),
                    "side": side,
                    "team": team,
                    "points": pts,
                    "deathTime": death["t"] if death is not None else None,
                }
            )

    grenades_payload: list[dict] = []
    if not grenades_df.empty:
        for _, g in grenades_df.iterrows():
            cx, cy = _world_to_canvas(g["x"], g["y"], meta)
            g_type = str(g["grenade_type"])
            grenades_payload.append(
                {
                    "t": float(g["sec"]),
                    "dur": UTILITY_DURATION_SEC.get(g_type, 2.5),
                    "type": g_type,
                    "x": cx,
                    "y": cy,
                    "thrower": str(g["thrower_name"]),
                    "side": str(g["thrower_side"]),
                    "callout": str(g.get("callout", "")),
                }
            )

    payload = {
        "radarUri": _image_to_data_uri(radar_img),
        "radarSize": RADAR_SIZE,
        "maxTime": round(max_time, 2),
        "roundNum": int(round_num),
        "ctTeam": ct_team,
        "tTeam": t_team,
        "winnerSide": winner_side,
        "winReason": win_reason,
        "players": players_payload,
        "kills": kills_payload,
        "grenades": grenades_payload,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #090D16;
    color: #F1F5F9;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    overflow: hidden;
  }}
  .player-shell {{
    background: #0D1322;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 12px;
    max-width: 720px;
    margin: 0 auto;
  }}
  .hud-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 12px;
    margin-bottom: 10px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.14);
    font-size: 13px;
  }}
  .team-chip {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 700;
  }}
  .ct-color {{ color: #38BDF8; }}
  .t-color {{ color: #FBBF24; }}
  .alive-pill {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(30, 41, 59, 0.9);
  }}
  .clock-box {{
    text-align: center;
  }}
  .clock-time {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 17px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: 0.04em;
  }}
  .clock-sub {{
    font-size: 11px;
    color: #94A3B8;
  }}
  .canvas-wrap {{
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 10px;
    overflow: hidden;
    background: #070A12;
    border: 1px solid rgba(148, 163, 184, 0.14);
  }}
  canvas {{
    width: 100%;
    height: 100%;
    display: block;
  }}
  .controls {{
    margin-top: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .scrubber-row {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .btn {{
    background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    min-width: 92px;
    transition: opacity 0.15s;
  }}
  .btn:hover {{ opacity: 0.9; }}
  .btn-ghost {{
    background: #1E293B;
    color: #CBD5E1;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .btn-ghost.active {{
    background: rgba(56, 189, 248, 0.18);
    border-color: #38BDF8;
    color: #38BDF8;
  }}
  input[type="range"] {{
    flex: 1;
    accent-color: #38BDF8;
    cursor: pointer;
    height: 6px;
  }}
  .toolbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .btn-group {{
    display: flex;
    gap: 5px;
    align-items: center;
  }}
  .toggle-label {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: #CBD5E1;
    cursor: pointer;
    margin-left: 8px;
  }}
  .toggle-label input {{ accent-color: #38BDF8; }}
</style>
</head>
<body>
<div class="player-shell">
  <div class="hud-bar">
    <div class="team-chip ct-color">
      <span id="ctName">CT</span>
      <span class="alive-pill" id="ctAlive">5 vivos</span>
    </div>
    <div class="clock-box">
      <div class="clock-time" id="clockDisplay">00:00.0</div>
      <div class="clock-sub" id="roundMeta">Round</div>
    </div>
    <div class="team-chip t-color">
      <span class="alive-pill" id="tAlive">5 vivos</span>
      <span id="tName">T</span>
    </div>
  </div>

  <div class="canvas-wrap">
    <canvas id="radarCanvas" width="768" height="768"></canvas>
  </div>

  <div class="controls">
    <div class="scrubber-row">
      <button class="btn" id="playBtn">▶ Play</button>
      <input type="range" id="scrubber" min="0" max="100" step="0.05" value="0" />
      <button class="btn-ghost" id="resetBtn" title="Reiniciar">↺</button>
    </div>
    <div class="toolbar">
      <div class="btn-group">
        <span style="font-size:11px;color:#94A3B8;margin-right:4px;">VELOCIDADE:</span>
        <button class="btn-ghost speed-btn" data-speed="0.5">0.5x</button>
        <button class="btn-ghost speed-btn active" data-speed="1">1x</button>
        <button class="btn-ghost speed-btn" data-speed="2">2x</button>
        <button class="btn-ghost speed-btn" data-speed="4">4x</button>
      </div>
      <div>
        <label class="toggle-label"><input type="checkbox" id="chkTrails" checked /> Rastros</label>
        <label class="toggle-label"><input type="checkbox" id="chkNames" checked /> Nomes</label>
        <label class="toggle-label"><input type="checkbox" id="chkUtility" checked /> Utility</label>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};
const canvas = document.getElementById("radarCanvas");
const ctx = canvas.getContext("2d");
const SCALE = canvas.width / DATA.radarSize;

const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetBtn");
const scrubber = document.getElementById("scrubber");
const clockDisplay = document.getElementById("clockDisplay");
const ctAliveEl = document.getElementById("ctAlive");
const tAliveEl = document.getElementById("tAlive");
const chkTrails = document.getElementById("chkTrails");
const chkNames = document.getElementById("chkNames");
const chkUtility = document.getElementById("chkUtility");

document.getElementById("ctName").textContent = "CT • " + DATA.ctTeam;
document.getElementById("tName").textContent = DATA.tTeam + " • T";
document.getElementById("roundMeta").textContent =
  `R${{String(DATA.roundNum).padStart(2, "0")}} • ${{DATA.winnerSide}} Win (${{DATA.winReason}})`;

scrubber.max = DATA.maxTime;

let currentTime = 0;
let playing = false;
let speed = 1.0;
let lastTs = null;

const radarImg = new Image();
let radarReady = false;
if (DATA.radarUri) {{
  radarImg.onload = () => {{ radarReady = true; render(); }};
  radarImg.src = DATA.radarUri;
}}

function fmtTime(sec) {{
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const d = Math.floor((sec % 1) * 10);
  return `${{String(m).padStart(2, "0")}}:${{String(s).padStart(2, "0")}}.${{d}}`;
}}

function samplePlayer(player, t) {{
  const pts = player.points;
  if (!pts || pts.length === 0) return null;
  if (player.deathTime !== null && t >= player.deathTime) return null;
  if (t < pts[0].t - 0.5) return null;
  if (t <= pts[0].t) return pts[0];
  const last = pts[pts.length - 1];
  if (t >= last.t) {{
    // Se não morreu, mantém na última posição conhecida até o fim do round
    return last;
  }}
  // Busca binária para interpolação O(log N) suave a 60 FPS
  let lo = 0, hi = pts.length - 1;
  while (lo + 1 < hi) {{
    const mid = (lo + hi) >> 1;
    if (pts[mid].t <= t) lo = mid;
    else hi = mid;
  }}
  const a = pts[lo], b = pts[hi];
  const dt = b.t - a.t;
  const f = dt > 0 ? Math.max(0, Math.min(1, (t - a.t) / dt)) : 0;
  return {{
    x: a.x + (b.x - a.x) * f,
    y: a.y + (b.y - a.y) * f,
    hp: a.hp
  }};
}}

function drawUtility(t) {{
  if (!chkUtility.checked) return;
  for (const g of DATA.grenades) {{
    if (t < g.t || t > g.t + g.dur) continue;
    const age = t - g.t;
    const life = age / g.dur;
    const x = g.x * SCALE;
    const y = g.y * SCALE;

    if (g.type === "smoke") {{
      const alpha = life < 0.08 ? (life / 0.08) * 0.55 : (life > 0.85 ? ((1 - life) / 0.15) * 0.55 : 0.55);
      const radius = 21 + Math.sin(age * 1.5) * 1.2;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(203, 213, 225, ${{alpha.toFixed(3)}})`;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = `rgba(226, 232, 240, ${{(alpha + 0.2).toFixed(3)}})`;
      ctx.stroke();
      ctx.restore();
    }} else if (g.type === "molotov") {{
      const alpha = life > 0.8 ? ((1 - life) / 0.2) * 0.55 : 0.55;
      const radius = 17 + Math.sin(age * 9) * 1.6;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(249, 115, 22, ${{alpha.toFixed(3)}})`;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = `rgba(253, 186, 116, ${{(alpha + 0.25).toFixed(3)}})`;
      ctx.stroke();
      ctx.restore();
    }} else if (g.type === "flashbang") {{
      const alpha = (1 - life) * 0.85;
      const radius = 6 + life * 16;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(254, 240, 138, ${{(alpha * 0.45).toFixed(3)}})`;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = `rgba(250, 204, 21, ${{alpha.toFixed(3)}})`;
      ctx.stroke();
      ctx.restore();
    }} else if (g.type === "he") {{
      const alpha = (1 - life) * 0.85;
      const radius = 7 + life * 18;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(239, 68, 68, ${{(alpha * 0.4).toFixed(3)}})`;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = `rgba(248, 113, 113, ${{alpha.toFixed(3)}})`;
      ctx.stroke();
      ctx.restore();
    }}
  }}
}}

function drawTrails(t) {{
  if (!chkTrails.checked) return;
  const TRAIL_SEC = 4.5;
  for (const p of DATA.players) {{
    const curr = samplePlayer(p, t);
    if (!curr) continue;
    const trailPts = [];
    for (const pt of p.points) {{
      if (pt.t >= t - TRAIL_SEC && pt.t < t) trailPts.push(pt);
    }}
    trailPts.push(curr);
    if (trailPts.length < 2) continue;

    ctx.save();
    for (let i = 1; i < trailPts.length; i++) {{
      const frac = i / trailPts.length;
      ctx.beginPath();
      ctx.moveTo(trailPts[i - 1].x * SCALE, trailPts[i - 1].y * SCALE);
      ctx.lineTo(trailPts[i].x * SCALE, trailPts[i].y * SCALE);
      ctx.strokeStyle = p.side === "CT"
        ? `rgba(56, 189, 248, ${{(frac * 0.52).toFixed(2)}})`
        : `rgba(251, 191, 36, ${{(frac * 0.52).toFixed(2)}})`;
      ctx.lineWidth = 2.4;
      ctx.lineCap = "round";
      ctx.stroke();
    }}
    ctx.restore();
  }}
}}

function drawDeaths(t) {{
  for (const k of DATA.kills) {{
    if (t < k.t) continue;
    const x = k.x * SCALE;
    const y = k.y * SCALE;
    const r = 5.5;
    ctx.save();
    ctx.strokeStyle = k.victimSide === "CT" ? "#38BDF8" : "#FBBF24";
    ctx.lineWidth = 2.4;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x - r, y - r);
    ctx.lineTo(x + r, y + r);
    ctx.moveTo(x + r, y - r);
    ctx.lineTo(x - r, y + r);
    ctx.stroke();
    ctx.restore();
  }}
}}

function drawPlayers(t) {{
  let ctAlive = 0, tAlive = 0;
  for (const p of DATA.players) {{
    const pos = samplePlayer(p, t);
    if (!pos) continue;
    if (p.side === "CT") ctAlive++;
    else tAlive++;

    const x = pos.x * SCALE;
    const y = pos.y * SCALE;
    const baseColor = p.side === "CT" ? "#0EA5E9" : "#F59E0B";
    const glowColor = p.side === "CT" ? "rgba(56, 189, 248, 0.35)" : "rgba(251, 191, 36, 0.35)";

    ctx.save();
    // Halo suave
    ctx.beginPath();
    ctx.arc(x, y, 11.5, 0, Math.PI * 2);
    ctx.fillStyle = glowColor;
    ctx.fill();

    // Círculo principal do jogador
    ctx.beginPath();
    ctx.arc(x, y, 7.5, 0, Math.PI * 2);
    ctx.fillStyle = baseColor;
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = "#F8FAFC";
    ctx.stroke();

    // Arco de HP se < 100
    const hpFrac = Math.max(0, Math.min(1, (pos.hp || 100) / 100));
    if (hpFrac < 0.99) {{
      ctx.beginPath();
      ctx.arc(x, y, 10, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * hpFrac);
      ctx.strokeStyle = hpFrac > 0.4 ? "#22C55E" : "#EF4444";
      ctx.lineWidth = 2;
      ctx.stroke();
    }}

    if (chkNames.checked) {{
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(9, 13, 22, 0.9)";
      ctx.strokeText(p.name, x, y - 12);
      ctx.fillStyle = p.side === "CT" ? "#E0F2FE" : "#FEF3C7";
      ctx.fillText(p.name, x, y - 12);
    }}
    ctx.restore();
  }}
  ctAliveEl.textContent = `${{ctAlive}} vivos`;
  tAliveEl.textContent = `${{tAlive}} vivos`;
}}

function render() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (radarReady) {{
    ctx.drawImage(radarImg, 0, 0, canvas.width, canvas.height);
    // Leve vinheta escura para dar contraste aos jogadores e utility
    ctx.fillStyle = "rgba(7, 10, 18, 0.14)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }} else {{
    ctx.fillStyle = "#0B1120";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }}

  drawUtility(currentTime);
  drawTrails(currentTime);
  drawDeaths(currentTime);
  drawPlayers(currentTime);

  clockDisplay.textContent = fmtTime(currentTime);
  scrubber.value = currentTime;
}}

function tick(ts) {{
  if (!playing) {{ lastTs = null; return; }}
  if (lastTs !== null) {{
    const dt = (ts - lastTs) / 1000;
    currentTime += dt * speed;
    if (currentTime >= DATA.maxTime) {{
      currentTime = DATA.maxTime;
      playing = false;
      playBtn.textContent = "▶ Play";
    }}
  }}
  lastTs = ts;
  render();
  if (playing) requestAnimationFrame(tick);
}}

function togglePlay() {{
  if (currentTime >= DATA.maxTime) currentTime = 0;
  playing = !playing;
  playBtn.textContent = playing ? "⏸ Pause" : "▶ Play";
  if (playing) requestAnimationFrame(tick);
}}

playBtn.addEventListener("click", togglePlay);
resetBtn.addEventListener("click", () => {{
  playing = false;
  currentTime = 0;
  playBtn.textContent = "▶ Play";
  render();
}});
scrubber.addEventListener("input", (e) => {{
  currentTime = parseFloat(e.target.value);
  render();
}});
document.querySelectorAll(".speed-btn").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    speed = parseFloat(btn.dataset.speed);
    document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  }});
}});
[chkTrails, chkNames, chkUtility].forEach((el) => el.addEventListener("change", render));
window.addEventListener("keydown", (e) => {{
  if (e.code === "Space" && document.activeElement.tagName !== "INPUT") {{
    e.preventDefault();
    togglePlay();
  }}
}});

render();
</script>
</body>
</html>
"""
