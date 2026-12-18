"""
Motor de Busca de Jogadas Similares v2 (Similar Plays) - IGLab.
Compara rounds no mesmo mapa por categoria tatica usando matrizes espaco-temporais
16x16 com suavizacao Gaussiana explicita (sigma configuravel) + peso de granadas
(smokes/molotovs/flashes) + remocao de ruido de Spawn + corte minimo de similaridade.

Categorias taticas:
  - opening : Abertura / Default (6s a 24s, sem ruido de Spawn)
  - execute : Execucao de Bomb (Ataque T, ancorada na janela de entrada + granadas)
  - defense : Defesa / Setup (CT, 8s a 38s + utilitarios defensivos)
  - retake  : Retake / Pos-Plant (ancorada no plant de C4, apenas mesmo bombsite A/B)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.dossier import _format_match_label
from src.map_utils import RADAR_SIZE, load_map_meta, localize_callout

GRID_N = 16
DEFAULT_SIGMA = 1.0
SPAWN_CALLOUTS = {"T Spawn", "CT Spawn"}

CATEGORY_CONFIG: dict[str, dict[str, Any]] = {
    "opening": {"default_min_sim": 65.0, "util_weight": 0.35, "force_side": None},
    "execute": {"default_min_sim": 60.0, "util_weight": 0.85, "force_side": "T"},
    "defense": {"default_min_sim": 65.0, "util_weight": 0.70, "force_side": "CT"},
    "retake": {"default_min_sim": 58.0, "util_weight": 0.60, "force_side": None},
}


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    sigma = max(0.25, float(sigma))
    radius = max(1, int(np.ceil(2.5 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (offsets / sigma) ** 2)
    return k / k.sum()


def _gaussian_smooth_2d(grid: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolucao Gaussiana 2D separavel exata sobre a grade espacial."""
    if not np.any(grid):
        return grid
    r = len(kernel) // 2
    # Eixo Y
    pad_y = np.pad(grid, ((r, r), (0, 0)), mode="edge")
    out_y = np.zeros_like(grid, dtype=np.float64)
    for i, w in enumerate(kernel):
        out_y += w * pad_y[i : i + grid.shape[0], :]
    # Eixo X
    pad_x = np.pad(out_y, ((0, 0), (r, r)), mode="edge")
    out = np.zeros_like(grid, dtype=np.float64)
    for i, w in enumerate(kernel):
        out += w * pad_x[:, i : i + grid.shape[1]]
    return out


def _points_to_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    meta: dict[str, float],
    kernel: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    grid = np.zeros((GRID_N, GRID_N), dtype=np.float64)
    if len(xs) == 0:
        return grid
    cx = np.clip((xs - meta["pos_x"]) / meta["scale"], 0.0, RADAR_SIZE - 1.0)
    cy = np.clip((meta["pos_y"] - ys) / meta["scale"], 0.0, RADAR_SIZE - 1.0)
    bx = np.clip((cx / RADAR_SIZE * GRID_N).astype(np.int32), 0, GRID_N - 1)
    by = np.clip((cy / RADAR_SIZE * GRID_N).astype(np.int32), 0, GRID_N - 1)
    if weights is None:
        np.add.at(grid, (by, bx), 1.0)
    else:
        np.add.at(grid, (by, bx), weights)
    return _gaussian_smooth_2d(grid, kernel)


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return (v / norm) if norm > 1e-9 else v


def _window_for_round(category: str, rm: dict[str, Any]) -> tuple[float, float, float]:
    """Retorna (t_start, t_mid, t_end) para a categoria e metadados do round."""
    plant_sec = rm.get("bomb_plant_sec")
    if category == "opening":
        return 6.0, 14.0, 24.0
    if category == "defense":
        return 8.0, 20.0, 38.0
    if category == "execute":
        if rm.get("bomb_planted") and plant_sec is not None:
            t0 = max(6.0, float(plant_sec) - 22.0)
            t1 = float(plant_sec) + 4.0
            return t0, (t0 + t1) / 2.0, t1
        return 18.0, 34.0, 55.0
    # retake
    p0 = float(plant_sec) if plant_sec is not None else 40.0
    return p0, p0 + 10.0, p0 + 25.0


def _build_category_vector(
    ticks: pd.DataFrame,
    nades: pd.DataFrame,
    meta: dict[str, float],
    kernel: np.ndarray,
    category: str,
    rm: dict[str, Any],
    util_weight: float,
) -> tuple[np.ndarray, float, float]:
    """Constroi vetor L2-normalizado combinando 2 fatias de movimento + mapa de granadas."""
    t0, t_mid, t1 = _window_for_round(category, rm)

    sub = ticks[(ticks["round_time_sec"] >= t0) & (ticks["round_time_sec"] <= t1)]
    if category != "retake":
        sub = sub[~sub["callout"].isin(SPAWN_CALLOUTS)]

    if sub.empty:
        return np.zeros(GRID_N * GRID_N * 3, dtype=np.float64), t0, t1

    early = sub[sub["round_time_sec"] <= t_mid]
    late = sub[sub["round_time_sec"] > t_mid]

    g1 = _points_to_grid(
        early["x"].to_numpy(dtype=np.float64),
        early["y"].to_numpy(dtype=np.float64),
        meta,
        kernel,
    )
    g2 = _points_to_grid(
        late["x"].to_numpy(dtype=np.float64),
        late["y"].to_numpy(dtype=np.float64),
        meta,
        kernel,
    )

    # Mapa de granadas relevantes na janela da jogada
    nade_t0 = 0.0 if category in ("opening", "defense") else max(0.0, t0 - 4.0)
    nsub = nades[(nades["round_time_sec"] >= nade_t0) & (nades["round_time_sec"] <= t1)] if not nades.empty else nades
    if not nsub.empty:
        w_map = {"smoke": 1.4, "molotov": 1.2, "flashbang": 0.65, "he": 0.65}
        nw = np.array([w_map.get(str(gt), 0.4) for gt in nsub["grenade_type"]], dtype=np.float64)
        gu = _points_to_grid(
            nsub["x"].to_numpy(dtype=np.float64),
            nsub["y"].to_numpy(dtype=np.float64),
            meta,
            kernel,
            weights=nw,
        )
    else:
        gu = np.zeros((GRID_N, GRID_N), dtype=np.float64)

    # Normaliza cada bloco individualmente para equilibrar movimento vs granadas
    v_move = _l2_normalize(np.concatenate([g1.ravel(), g2.ravel()]))
    v_util = _l2_normalize(gu.ravel()) * util_weight
    return _l2_normalize(np.concatenate([v_move, v_util])), t0, t1


def _extract_ghost_paths(
    df: pd.DataFrame,
    meta: dict[str, float],
    t0: float,
    t1: float,
) -> list[dict[str, Any]]:
    """Retorna trajetorias leves (~1 Hz) na janela da categoria para o Ghost Overlay."""
    start_sec = 0.0 if t0 <= 8.0 else max(0.0, t0 - 2.0)
    sub = df[(df["round_time_sec"] >= start_sec) & (df["round_time_sec"] <= t1)].sort_values("round_time_sec")
    paths: list[dict[str, Any]] = []
    for pname, grp in sub.groupby("player_name"):
        grp = grp.iloc[::2] if len(grp) > 10 else grp
        cx = ((grp["x"].to_numpy(dtype=np.float64) - meta["pos_x"]) / meta["scale"]).round(1)
        cy = ((meta["pos_y"] - grp["y"].to_numpy(dtype=np.float64)) / meta["scale"]).round(1)
        pts = [{"x": float(a), "y": float(b)} for a, b in zip(cx, cy)]
        if len(pts) >= 2:
            paths.append({"player": str(pname), "points": pts})
    return paths


def find_similar_plays(
    db_path: Path,
    map_name: str,
    match_id: str,
    round_num: int,
    category: str = "opening",   # "opening" | "execute" | "defense" | "retake"
    focus_side: str = "T",       # "T" | "CT" (respeitado em opening e retake)
    scope: str = "all",          # "all" | "same_team" | "other_teams"
    min_similarity: float | None = None,
    sigma: float = DEFAULT_SIGMA,
    top_k: int = 8,
    lang: str = "pt",
) -> dict[str, Any]:
    meta = load_map_meta(map_name)
    if meta is None:
        return {"query": {}, "similar": []}

    cat = category if category in CATEGORY_CONFIG else "opening"
    cfg = CATEGORY_CONFIG[cat]
    effective_side = cfg["force_side"] or ("CT" if focus_side.upper() == "CT" else "T")
    threshold = float(cfg["default_min_sim"] if min_similarity is None else min_similarity)
    kernel = _gaussian_kernel_1d(sigma)

    with duckdb.connect(str(db_path), read_only=True) as con:
        ticks_df = con.execute(
            """
            SELECT match_id, round_num, round_time_sec, player_name, team_name, side, x, y, callout
            FROM player_ticks
            WHERE map_name = ?
              AND side = ?
              AND round_time_sec >= 0
              AND x IS NOT NULL AND y IS NOT NULL
            ORDER BY match_id, round_num, round_time_sec
            """,
            [map_name, effective_side],
        ).df()

        nades_df = con.execute(
            """
            SELECT match_id, round_num, round_time_sec, grenade_type, x, y, callout
            FROM grenades
            WHERE map_name = ?
              AND thrower_side = ?
              AND grenade_type IN ('smoke', 'molotov', 'flashbang', 'he')
              AND x IS NOT NULL AND y IS NOT NULL
            """,
            [map_name, effective_side],
        ).df()

        rounds_meta = con.execute(
            """
            WITH side_teams AS (
                SELECT
                    match_id, round_num,
                    MAX(CASE WHEN side = 'CT' THEN team_name END) AS ct_team,
                    MAX(CASE WHEN side = 'T' THEN team_name END) AS t_team
                FROM player_ticks
                WHERE map_name = ?
                GROUP BY match_id, round_num
            )
            SELECT
                r.match_id, r.round_num, r.winner_side, r.win_reason,
                r.ct_buy_type, r.t_buy_type, r.bomb_planted, r.bomb_site,
                ROUND(r.bomb_plant_sec, 1) AS bomb_plant_sec,
                COALESCE(st.ct_team, 'CT') AS ct_team,
                COALESCE(st.t_team, 'T') AS t_team
            FROM rounds r
            JOIN matches m ON r.match_id = m.match_id
            LEFT JOIN side_teams st ON r.match_id = st.match_id AND r.round_num = st.round_num
            WHERE m.map_name = ?
            """,
            [map_name, map_name],
        ).df()

    if ticks_df.empty:
        return {"query": {}, "similar": []}

    round_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for _, r in rounds_meta.iterrows():
        round_lookup[(str(r["match_id"]), int(r["round_num"]))] = {
            "winner_side": str(r["winner_side"]),
            "win_reason": str(r["win_reason"]),
            "ct_buy_type": str(r["ct_buy_type"] or ""),
            "t_buy_type": str(r["t_buy_type"] or ""),
            "bomb_planted": bool(r["bomb_planted"]),
            "bomb_site": str(r["bomb_site"]) if pd.notna(r["bomb_site"]) else None,
            "bomb_plant_sec": float(r["bomb_plant_sec"]) if pd.notna(r["bomb_plant_sec"]) else None,
            "ct_team": str(r["ct_team"]),
            "t_team": str(r["t_team"]),
        }

    query_key = (str(match_id), int(round_num))
    q_meta = round_lookup.get(query_key, {})
    q_team = q_meta.get("ct_team" if effective_side == "CT" else "t_team", "")

    # Retake / Pos-Plant exige que o round atual tenha C4 plantada
    if cat == "retake" and not q_meta.get("bomb_planted"):
        return {
            "query": {
                "match_id": match_id,
                "round_num": int(round_num),
                "category": cat,
                "focus_side": effective_side,
                "focus_team": q_team,
                "min_similarity": threshold,
                "sigma": float(sigma),
                "grid_size": GRID_N,
                "total_evaluated": 0,
                "not_applicable_reason": "no_bomb_plant",
            },
            "similar": [],
        }

    nade_groups: dict[tuple[str, int], pd.DataFrame] = {}
    if not nades_df.empty:
        for (mid, rnum), ngrp in nades_df.groupby(["match_id", "round_num"]):
            nade_groups[(str(mid), int(rnum))] = ngrp

    empty_nades = pd.DataFrame(columns=["round_time_sec", "grenade_type", "x", "y", "callout"])
    keys: list[tuple[str, int]] = []
    vectors: list[np.ndarray] = []
    windows: dict[tuple[str, int], tuple[float, float]] = {}
    tick_groups: dict[tuple[str, int], pd.DataFrame] = {}

    for (mid, rnum), grp in ticks_df.groupby(["match_id", "round_num"]):
        key = (str(mid), int(rnum))
        rm = round_lookup.get(key, {})
        if cat == "retake":
            if not rm.get("bomb_planted") or rm.get("bomb_site") != q_meta.get("bomb_site"):
                continue
        vec, t0, t1 = _build_category_vector(
            grp,
            nade_groups.get(key, empty_nades),
            meta,
            kernel,
            cat,
            rm,
            cfg["util_weight"],
        )
        if not np.any(vec):
            continue
        keys.append(key)
        vectors.append(vec)
        windows[key] = (t0, t1)
        tick_groups[key] = grp

    if query_key not in tick_groups:
        return {
            "query": {
                "match_id": match_id,
                "round_num": int(round_num),
                "category": cat,
                "focus_side": effective_side,
                "focus_team": q_team,
                "min_similarity": threshold,
                "sigma": float(sigma),
                "grid_size": GRID_N,
                "total_evaluated": 0,
                "not_applicable_reason": "no_ticks",
            },
            "similar": [],
        }

    q_idx = keys.index(query_key)
    q_vec = vectors[q_idx]
    q_t0, q_t1 = windows[query_key]

    mat = np.vstack(vectors)
    sims = mat @ q_vec

    evaluated = 0
    candidates: list[dict[str, Any]] = []
    for i, key in enumerate(keys):
        if key == query_key:
            continue
        rm = round_lookup.get(key, {})
        cand_team = rm.get("ct_team" if effective_side == "CT" else "t_team", "")
        opp_team = rm.get("t_team" if effective_side == "CT" else "ct_team", "")

        if scope == "same_team" and cand_team != q_team:
            continue
        if scope == "other_teams" and cand_team == q_team:
            continue

        evaluated += 1
        raw_sim = float(np.clip(sims[i], 0.0, 1.0))

        # Em execucoes, se ambos os rounds tiveram plant em sites opostos (A vs B), reduz peso
        if (
            cat == "execute"
            and q_meta.get("bomb_planted")
            and rm.get("bomb_planted")
            and q_meta.get("bomb_site")
            and rm.get("bomb_site")
            and q_meta.get("bomb_site") != rm.get("bomb_site")
        ):
            raw_sim *= 0.65

        sim_pct = round(raw_sim * 100.0, 1)
        if sim_pct < threshold:
            continue

        grp = tick_groups[key]
        ct0, ct1 = windows[key]
        win_grp = grp[(grp["round_time_sec"] >= ct0) & (grp["round_time_sec"] <= ct1)]
        non_spawn = win_grp[~win_grp["callout"].isin(SPAWN_CALLOUTS | {"Outro / Transição"})]
        top_callouts = (
            [localize_callout(str(c), lang) for c in non_spawn["callout"].value_counts().head(3).index.tolist()]
            if not non_spawn.empty
            else []
        )

        candidates.append(
            {
                "match_id": key[0],
                "match_label": _format_match_label(key[0]),
                "round_num": key[1],
                "similarity_pct": sim_pct,
                "category": cat,
                "focus_side": effective_side,
                "focus_team": cand_team,
                "opponent_team": opp_team,
                "same_team": cand_team == q_team,
                "winner_side": rm.get("winner_side", ""),
                "focus_won": rm.get("winner_side", "") == effective_side,
                "win_reason": rm.get("win_reason", ""),
                "buy_type": rm.get("ct_buy_type" if effective_side == "CT" else "t_buy_type", ""),
                "bomb_site": rm.get("bomb_site"),
                "bomb_plant_sec": rm.get("bomb_plant_sec"),
                "window_sec": [round(ct0, 1), round(ct1, 1)],
                "top_callouts": top_callouts,
                "ghost_paths": _extract_ghost_paths(grp, meta, ct0, ct1),
            }
        )

    candidates.sort(key=lambda c: c["similarity_pct"], reverse=True)

    return {
        "query": {
            "match_id": match_id,
            "round_num": int(round_num),
            "category": cat,
            "focus_side": effective_side,
            "focus_team": q_team,
            "bomb_site": q_meta.get("bomb_site"),
            "window_sec": [round(q_t0, 1), round(q_t1, 1)],
            "min_similarity": threshold,
            "sigma": float(sigma),
            "grid_size": GRID_N,
            "total_evaluated": evaluated,
            "not_applicable_reason": None,
        },
        "similar": candidates[:top_k],
    }
