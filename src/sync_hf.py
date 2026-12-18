"""
Pipeline de ingestão em streaming direto do Hugging Face (PriceWang/cs2dem) para DuckDB.
- Faz prefetch de 1 arquivo .rar enquanto o anterior é extraído e ingerido no DuckDB
- Apaga os arquivos temporários (.rar e .dem) logo após ingerir cada série (baixo uso de disco)
- Suporta checkpoint/resume via data/warehouse/synced_archives.json

Uso:
    python src/sync_hf.py --tournament pgl-major-singapore-2026
    python src/sync_hf.py --tournament pgl-major-singapore-2026 --limit 1 --recreate
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest import DEFAULT_DB_PATH, ingest_demo

HF_DATASET = "PriceWang/cs2dem"
TMP_ROOT = REPO_ROOT / "data" / "tmp_sync"
CHECKPOINT_FILE = REPO_ROOT / "data" / "warehouse" / "synced_archives.json"


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "IGLab/2.0"}
    token = os.environ.get("HF_TOKEN")
    if not token:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            token = tok_path.read_text(encoding="utf-8").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def list_tournament_archives(tournament: str, team_filter: str | None = None) -> list[dict]:
    api_url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/{urllib.parse.quote(tournament)}"
    req = urllib.request.Request(api_url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    archives = [
        it for it in items
        if it.get("type") == "file" and it["path"].lower().endswith((".rar", ".zip", ".dem"))
    ]
    if team_filter:
        tf = team_filter.lower()
        archives = [it for it in archives if tf in it["path"].lower()]
    return sorted(archives, key=lambda it: it["path"])


def _load_checkpoint() -> set[str]:
    if not CHECKPOINT_FILE.exists():
        return set()
    try:
        return set(json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8")))
    except Exception:
        return set()


def _save_checkpoint(done: set[str]) -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(json.dumps(sorted(done), indent=2), encoding="utf-8")


def _download_file(hf_path: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    encoded = "/".join(urllib.parse.quote(seg) for seg in hf_path.split("/"))
    url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{encoded}"

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=_hf_headers())
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)  # 1 MB chunks
                    if not chunk:
                        break
                    out.write(chunk)
            return dest
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"  [retry {attempt}/{retries}] Erro ao baixar {hf_path}: {exc}", flush=True)
            time.sleep(3 * attempt)
    return dest


def _extract_archive(archive_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix.lower() == ".dem":
        return [archive_path]

    # Windows 11 bsdtar (libarchive) extrai .rar e .zip nativamente
    res = subprocess.run(
        ["tar", "-xf", str(archive_path), "-C", str(out_dir)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Falha ao extrair {archive_path.name}: {res.stderr.strip()}")

    return sorted(out_dir.rglob("*.dem"))


def _clean_series_prefix(archive_name: str, tournament: str) -> str:
    """
    Transforma 'pgl-major-singapore-2026-furia-vs-natus-vincere-bo3-Q8BWsgKg...rar'
    em 'furia-vs-natus-vincere-bo3-Q8BW' (único mesmo com revanche no mesmo torneio).
    """
    stem = Path(archive_name).stem
    prefix = tournament.rstrip("-") + "-"
    if stem.lower().startswith(prefix.lower()):
        stem = stem[len(prefix):]
    # Mantém apenas os 4 primeiros caracteres do hash final para desambiguar revanches
    m = re.match(r"^(.+-bo[135])-([A-Za-z0-9_-]{4}).*$", stem, re.IGNORECASE)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return stem[:48]


def sync_tournament(
    tournament: str,
    db_path: Path = DEFAULT_DB_PATH,
    team_filter: str | None = None,
    limit: int | None = None,
    tick_step: int = 32,
    recreate: bool = False,
) -> None:
    t0 = time.time()
    archives = list_tournament_archives(tournament, team_filter=team_filter)
    if limit is not None:
        archives = archives[:limit]

    if recreate and CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
    done = _load_checkpoint()

    pending = [a for a in archives if a["path"] not in done]
    total_gb = sum(a.get("size", 0) for a in pending) / 1e9
    print(
        f"=== IGLab Streaming Sync | {tournament} ===\n"
        f"Total listados: {len(archives)} | Já sincronizados: {len(archives) - len(pending)} | "
        f"Pendentes: {len(pending)} ({total_gb:.2f} GB)",
        flush=True,
    )
    if not pending:
        print("Nada pendente para baixar.", flush=True)
        return

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    dl_queue: queue.Queue = queue.Queue(maxsize=1)
    SENTINEL = object()
    download_errors: list[tuple[str, str]] = []

    def downloader_worker() -> None:
        for idx, item in enumerate(pending, start=1):
            hf_path = item["path"]
            fname = Path(hf_path).name
            dest = TMP_ROOT / f"dl_{idx:03d}_{fname}"
            mb = item.get("size", 0) / 1e6
            print(f"[DL {idx}/{len(pending)}] Baixando {fname} ({mb:.0f} MB)...", flush=True)
            t_dl = time.time()
            try:
                _download_file(hf_path, dest)
                print(f"[DL {idx}/{len(pending)}] OK em {time.time() - t_dl:.1f}s", flush=True)
                dl_queue.put((idx, item, dest))
            except Exception as exc:
                print(f"[DL {idx}/{len(pending)}] ERRO: {exc}", flush=True)
                download_errors.append((hf_path, str(exc)))
                if dest.exists():
                    dest.unlink(missing_ok=True)
        dl_queue.put(SENTINEL)

    worker = threading.Thread(target=downloader_worker, daemon=True)
    worker.start()

    first_ingest = recreate
    ingested_maps = 0
    failed_series: list[tuple[str, str]] = []

    while True:
        payload = dl_queue.get()
        if payload is SENTINEL:
            break

        idx, item, archive_file = payload
        hf_path = item["path"]
        fname = Path(hf_path).name
        extract_dir = TMP_ROOT / f"ext_{idx:03d}"

        try:
            print(f"[ETL {idx}/{len(pending)}] Extraindo {fname}...", flush=True)
            dem_files = _extract_archive(archive_file, extract_dir)
            # Apaga o .rar imediatamente após extrair para manter disco baixo
            archive_file.unlink(missing_ok=True)

            if not dem_files:
                print(f"[ETL {idx}/{len(pending)}] AVISO: nenhum .dem encontrado em {fname}", flush=True)
            series_slug = _clean_series_prefix(fname, tournament)

            for dem in dem_files:
                # Extrai apenas sufixo m1-ancient / m2-inferno do nome do .dem se existir
                m_map = re.search(r"(m\d+-[a-z0-9_]+)$", dem.stem.lower())
                suffix = m_map.group(1) if m_map else dem.stem[-24:]
                match_id = f"{series_slug}-{suffix}"
                ingest_demo(
                    dem,
                    db_path=db_path,
                    tick_step=tick_step,
                    match_id=match_id,
                    recreate_schema=first_ingest,
                )
                first_ingest = False
                ingested_maps += 1

            done.add(hf_path)
            _save_checkpoint(done)
        except Exception as exc:
            print(f"[ETL {idx}/{len(pending)}] ERRO em {fname}: {exc}", flush=True)
            failed_series.append((hf_path, str(exc)))
        finally:
            archive_file.unlink(missing_ok=True)
            shutil.rmtree(extract_dir, ignore_errors=True)

    worker.join()
    shutil.rmtree(TMP_ROOT, ignore_errors=True)

    elapsed = (time.time() - t0) / 60.0
    print(
        f"\n=== SYNC FINALIZADO ({elapsed:.1f} min) ===\n"
        f"Séries concluídas: {len(done)}/{len(archives)} | Mapas ingeridos nesta execução: {ingested_maps}\n"
        f"Erros download: {len(download_errors)} | Erros ETL: {len(failed_series)}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Streaming sync de demos CS2 do Hugging Face para DuckDB")
    parser.add_argument("--tournament", default="pgl-major-singapore-2026", help="Pasta do torneio no PriceWang/cs2dem")
    parser.add_argument("--team", default=None, help="Filtrar por nome do time (ex: furia)")
    parser.add_argument("--limit", type=int, default=None, help="Limitar número de séries")
    parser.add_argument("--tick-step", type=int, default=32, help="32 = 2Hz, 64 = 1Hz")
    parser.add_argument("--recreate", action="store_true", help="Recria o banco do zero antes de ingerir")
    args = parser.parse_args()

    sync_tournament(
        tournament=args.tournament,
        team_filter=args.team,
        limit=args.limit,
        tick_step=args.tick_step,
        recreate=args.recreate,
    )
