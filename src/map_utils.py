"""
Utilitários espaciais para CS2:
- Carregamento de metadados e imagens de radar (1024x1024)
- Conversão Hammer Units (X, Y) -> pixels de radar / coordenadas Plotly
- Resolução de coordenadas 3D (X, Y, Z) -> Callouts oficiais (via assets/maps/callouts.json)
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LOCAL_MAPS_DIR = Path("assets/maps")
AWPY_ROOT = Path.home() / ".awpy"
RADAR_SIZE = 1024

DEFAULT_MAP_META: dict[str, dict[str, float]] = {
    "de_mirage": {"pos_x": -3230, "pos_y": 1713, "scale": 5.0},
    "de_inferno": {"pos_x": -2087, "pos_y": 3870, "scale": 4.9},
    "de_dust2": {"pos_x": -2476, "pos_y": 3239, "scale": 4.4},
    "de_ancient": {"pos_x": -2953, "pos_y": 2164, "scale": 5.0},
    "de_anubis": {"pos_x": -2796, "pos_y": 3328, "scale": 5.22},
    "de_nuke": {"pos_x": -3453, "pos_y": 2887, "scale": 7.0},
    "de_overpass": {"pos_x": -4831, "pos_y": 1781, "scale": 5.2},
    "de_vertigo": {"pos_x": -3168, "pos_y": 1762, "scale": 4.0},
    "de_train": {"pos_x": -2308, "pos_y": 2078, "scale": 4.08},
}


def _find_asset(filename: str, subdirs: tuple[str, ...] = ("", "radars", "maps", "images")) -> Path | None:
    """Procura um asset primeiro em assets/maps/ e depois nas pastas versionadas do ~/.awpy."""
    local = LOCAL_MAPS_DIR / filename
    if local.exists():
        return local

    if AWPY_ROOT.exists():
        # Procura direto em ~/.awpy/<subdir> e também em ~/.awpy/<release_id>/<subdir>
        search_roots = [AWPY_ROOT] + sorted(
            [p for p in AWPY_ROOT.iterdir() if p.is_dir()], reverse=True
        )
        for root in search_roots:
            for sub in subdirs:
                cand = (root / sub / filename) if sub else (root / filename)
                if cand.exists():
                    return cand
    return None


@lru_cache(maxsize=1)
def _load_all_map_meta() -> dict[str, dict]:
    path = _find_asset("map_data.json", subdirs=("", "maps"))
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_map_meta(map_name: str) -> dict[str, float] | None:
    all_meta = _load_all_map_meta()
    if map_name in all_meta:
        return all_meta[map_name]
    return DEFAULT_MAP_META.get(map_name)


def load_radar_image(map_name: str) -> Image.Image | None:
    path = _find_asset(f"{map_name}.png")
    if path is not None:
        return Image.open(path)
    return None


def world_to_plot_coords(df: pd.DataFrame, x_col: str, y_col: str, meta: dict[str, float]) -> pd.DataFrame:
    """Converte Hammer Units (X, Y) -> coordenadas cartesianas [0..1024] alinhadas ao radar."""
    out = df.copy()
    out["px"] = (out[x_col] - meta["pos_x"]) / meta["scale"]
    py_img = (meta["pos_y"] - out[y_col]) / meta["scale"]
    out["py"] = RADAR_SIZE - py_img
    return out


def format_callout_name(raw_name: str) -> str:
    """Formata 'BombsiteA' -> 'Bombsite A', 'TopofMid' -> 'Top of Mid', 'CTSpawn' -> 'CT Spawn'."""
    if not raw_name:
        return "Desconhecido"
    # Preserva prefixos CT / T maiúsculos antes de letras maiúsculas (ex: CTSpawn -> CT Spawn)
    text = re.sub(r"^(CT|T)(?=[A-Z])", r"\1 ", raw_name)
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    text = re.sub(r"\bof(?=[A-Z])", " of ", text)
    text = re.sub(r"(?<=[a-z])of\b", " of", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@lru_cache(maxsize=1)
def _load_callouts_raw() -> dict[str, list[dict]]:
    path = _find_asset("callouts.json", subdirs=("", "maps"))
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def _compiled_callouts(map_name: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Pré-compila os volumes convexos (brush planes) de um mapa para consulta rápida em NumPy.
    Cada volume é definido por n_x*x + n_y*y + n_z*z <= d para todos os seus planos.
    """
    raw = _load_callouts_raw().get(map_name, [])
    compiled: list[tuple[str, np.ndarray, np.ndarray]] = []
    for entry in raw:
        planes = np.asarray(entry.get("planes", []), dtype=np.float64)
        if planes.ndim != 2 or planes.shape[1] != 4:
            continue
        name = format_callout_name(str(entry.get("name", "")))
        normals = planes[:, :3]  # (P, 3)
        offsets = planes[:, 3]   # (P,)
        compiled.append((name, normals, offsets))
    return compiled


def resolve_callouts(
    map_name: str,
    xs: pd.Series | np.ndarray,
    ys: pd.Series | np.ndarray,
    zs: pd.Series | np.ndarray | None = None,
    max_nearest_dist: float = 250.0,
) -> list[str]:
    """
    Resolve vetorialmente um lote de pontos 3D (ou 2D) para o nome do callout oficial.
    - Se o ponto estiver dentro de um volume (max(n·p - d) <= 0), retorna esse callout.
    - Caso contrário (ex.: jogador pulando ou borda de parede), retorna o callout mais próximo
      até `max_nearest_dist` Hammer Units; se nenhum estiver próximo, retorna 'Fora de Callout'.
    """
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    n = len(x_arr)
    if n == 0:
        return []

    volumes = _compiled_callouts(map_name)
    if not volumes:
        return ["Sem callouts"] * n

    has_z = zs is not None
    if has_z:
        z_arr = np.asarray(zs, dtype=np.float64)
        pts = np.column_stack([x_arr, y_arr, np.nan_to_num(z_arr, nan=0.0)])
    else:
        pts = np.column_stack([x_arr, y_arr])

    best_dist = np.full(n, np.inf, dtype=np.float64)
    best_idx = np.full(n, -1, dtype=np.int32)

    for v_idx, (_, normals, offsets) in enumerate(volumes):
        if has_z:
            # Distância com sinal para cada plano: <= 0 significa dentro do semi-espaço
            signed = pts @ normals.T - offsets  # (N, P)
        else:
            # Modo 2D: usa apenas planos horizontais (|nz| < 0.5)
            horiz = np.abs(normals[:, 2]) < 0.5
            if not np.any(horiz):
                continue
            signed = pts @ normals[horiz, :2].T - offsets[horiz]

        max_violation = np.max(signed, axis=1)  # (N,)
        # Preferência absoluta para contenção exata (<= 0); entre volumes sobrepostos que contêm
        # o ponto, escolhe o mais profundo (mais negativo); se fora, escolhe a menor distância positiva.
        better = max_violation < best_dist
        best_dist = np.where(better, max_violation, best_dist)
        best_idx = np.where(better, v_idx, best_idx)

    names = [v[0] for v in volumes]
    results: list[str] = []
    for idx, dist in zip(best_idx, best_dist):
        if idx >= 0 and dist <= max_nearest_dist:
            results.append(names[idx])
        else:
            results.append("Outro / Transição")
    return results


# Traducao natural de callouts para portugues brasileiro de CS2: (nome_pt, genero)
# genero: "m" (o/no/do), "f" (a/na/da), "mp" (os/nos/dos), "fp" (as/nas/das), "n" (sem artigo)
CALLOUT_PT_MAP: dict[str, tuple[str, str]] = {
    "Middle": ("Meio", "m"),
    "Top of Mid": ("Topo Meio", "m"),
    "Lower Mid": ("Meio Baixo", "m"),
    "Second Mid": ("Segundo Meio", "m"),
    "Bombsite A": ("Bomb A", "m"),
    "Bombsite B": ("Bomb B", "m"),
    "Apartments": ("Apartamentos", "mp"),
    "Banana": ("Banana", "f"),
    "Arch": ("Arco", "m"),
    "Library": ("Biblioteca", "f"),
    "Balcony": ("Varanda", "f"),
    "Kitchen": ("Cozinha", "f"),
    "Pit": ("Areia", "f"),
    "Ruins": ("Ruínas", "fp"),
    "Bridge": ("Ponte", "f"),
    "Quad": ("Quad", "m"),
    "Deck": ("Deck", "m"),
    "Underpass": ("Sub", "m"),
    "Upstairs": ("Andar Superior", "m"),
    "T Ramp": ("Rampa TR", "f"),
    "Ramp": ("Rampa", "f"),
    "T Spawn": ("Base TR", "f"),
    "CT Spawn": ("Base CT", "f"),
    "Snipers Nest": ("Janelão", "m"),
    "Connector": ("Ligação", "f"),
    "Jungle": ("Jungle", "f"),
    "Stairs": ("Escada", "f"),
    "Catwalk": ("L / Passarela", "m"),
    "Ladder": ("Escadinha", "f"),
    "Palace Interior": ("Palácio", "m"),
    "Palace Alley": ("Entrada Palácio", "f"),
    "Shop": ("Mercado", "m"),
    "Scaffolding": ("Andaime", "m"),
    "Truck": ("Caminhão", "m"),
    "Water": ("Água", "f"),
    "House": ("Casa", "f"),
    "Main Hall": ("Caverna", "f"),
    "Tunnel": ("Túnel", "m"),
    "Side Hall": ("Corredor", "m"),
    "Side Entrance": ("Entrada Lateral", "f"),
    "Alley": ("Beco", "m"),
    "Back Alley": ("Fundo", "m"),
    "Side Alley": ("Beco Lateral", "m"),
    "Outside": ("Fora", "n"),
    "T Side Lower": ("Meio Baixo TR", "m"),
    "T Side Upper": ("Topo TR", "m"),
    "Outro / Transição": ("Outro / Transição", "n"),
}


def localize_callout(name: str, lang: str = "pt") -> str:
    """Retorna o nome do callout em PT-BR natural ou ingles padrao."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    if lang.lower().startswith("en"):
        if raw == "Outro / Transição":
            return "Other / Transition"
        return raw
    entry = CALLOUT_PT_MAP.get(raw)
    return entry[0] if entry else raw


def callout_prep(name: str, prep: str = "em", lang: str = "pt") -> str:
    """
    Formata callout com preposicao natural em PT-BR:
      - prep="em"  -> "no Meio", "na Banana", "nos Apartamentos", "em Fora"
      - prep="de"  -> "do Meio", "da Banana", "dos Apartamentos", "de Fora"
      - prep="art" -> "o Meio", "a Banana", "os Apartamentos", "Fora"
    Em ingles, retorna apenas o nome original (ou "at <name>" se prep="em").
    """
    loc = localize_callout(name, lang)
    if lang.lower().startswith("en"):
        return f"at {loc}" if prep == "em" else loc
    gender = CALLOUT_PT_MAP.get(str(name or "").strip(), (loc, "n"))[1]
    if prep == "em":
        table = {"m": "no", "f": "na", "mp": "nos", "fp": "nas", "n": "em"}
        return f"{table[gender]} {loc}"
    if prep == "de":
        table = {"m": "do", "f": "da", "mp": "dos", "fp": "das", "n": "de"}
        return f"{table[gender]} {loc}"
    if prep == "art":
        table = {"m": "o ", "f": "a ", "mp": "os ", "fp": "as ", "n": ""}
        return f"{table[gender]}{loc}"
    return loc
