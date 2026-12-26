"""
Ultra-Fast Sharded 512-D ArcFace Face Indexer (Local + GitHub Actions Ready)

Extracts L2-normalized 512-D ArcFace ResNet-50 embeddings (`w600k_r50.onnx` + RetinaFace `det_10g.onnx`)
using an overlapped Producer-Consumer pipeline, with:
  - Input auto-detection: people.db / people.db.gz / people.json / castandpesonfacename.json
  - Optional auto-download of people.db.gz from a GitHub Release (--source-repo / --source-release)
  - 12x+ parallel GitHub Actions sharding (--shard-index / --shard-total)
  - Live checkpointing every N faces + GitHub Release sync (up to 2 GB per asset)
  - Cancel-safe SIGTERM/SIGINT handling + --flush-only + --merge-shards

Usage (Local):
  python face_indexer.py --input ../tmdb_people/people.db --in-memory --workers 24 --batch-size 64

Usage (GitHub Actions Shard):
  python face_indexer.py --in-memory --shard-index 0 --shard-total 12 \
      --github-repo owner/repo --github-release face-index-latest --github-restore

Usage (Merge All Shards):
  python face_indexer.py --merge-shards 12 --github-repo owner/repo --github-release face-index-latest
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import signal
import sqlite3
import threading
import time
from typing import Any

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from face_engine import EMBEDDING_DIM, FaceEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.indexer")

GH_API = "https://api.github.com"
_SENTINEL = None


def _gh_token(env_name: str = "GITHUB_TOKEN") -> str:
    return (os.environ.get(env_name) or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


class GitHubReleaseClient:
    """Syncs large binary checkpoints (.npz / .db.gz, up to 2 GB) via GitHub Releases API."""

    def __init__(self, repo: str, tag: str, token: str):
        self.repo = repo.strip()
        self.tag = tag.strip()
        self.token = token.strip()
        self.session = requests.Session()
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "face-indexer-gh-sync",
        }
        if self.token:
            self.headers["Authorization"] = f"Bearer {self.token}"

    def get_release(self) -> dict[str, Any] | None:
        r = self.session.get(f"{GH_API}/repos/{self.repo}/releases/tags/{self.tag}", headers=self.headers, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        raise RuntimeError(f"GitHub release lookup failed ({r.status_code}): {r.text[:200]}")

    def get_or_create_release(self) -> dict[str, Any]:
        rel = self.get_release()
        if rel is not None:
            return rel
        payload = {
            "tag_name": self.tag,
            "name": f"ArcFace 512-D Face Index ({self.tag})",
            "body": "Auto-saved by sharded face_indexer.py.",
            "draft": False,
            "prerelease": False,
        }
        r = self.session.post(f"{GH_API}/repos/{self.repo}/releases", headers=self.headers, json=payload, timeout=30)
        if r.status_code in (200, 201):
            return r.json()
        rel = self.get_release()
        if rel is not None:
            return rel
        raise RuntimeError(f"GitHub release create failed ({r.status_code}): {r.text[:200]}")

    def download_asset(self, asset_name: str, dest: Path) -> bool:
        rel = self.get_release()
        if not rel:
            return False
        asset = next((a for a in rel.get("assets", []) if a["name"] == asset_name), None)
        if not asset:
            return False
        dl_headers = dict(self.headers)
        dl_headers["Accept"] = "application/octet-stream"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with self.session.get(asset["url"], headers=dl_headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
        return True

    def upload_assets(self, files: list[tuple[Path, str]]) -> None:
        rel = self.get_or_create_release()
        existing = {a["name"]: a["id"] for a in rel.get("assets", [])}
        upload_base = rel["upload_url"].split("{")[0]
        for path, content_type in files:
            if not path or not path.exists():
                continue
            name = path.name
            if name in existing:
                r = self.session.delete(
                    f"{GH_API}/repos/{self.repo}/releases/assets/{existing[name]}",
                    headers=self.headers,
                    timeout=30,
                )
                if r.status_code not in (200, 204, 404):
                    raise RuntimeError(f"Delete asset {name} failed ({r.status_code}): {r.text[:200]}")
            up_headers = dict(self.headers)
            up_headers["Content-Type"] = content_type
            up_headers["Content-Length"] = str(path.stat().st_size)
            with path.open("rb") as f:
                r = self.session.post(f"{upload_base}?name={name}", headers=up_headers, data=f, timeout=600)
            if r.status_code not in (200, 201):
                raise RuntimeError(f"Upload asset {name} failed ({r.status_code}): {r.text[:200]}")

    def delete_assets(self, names: list[str]) -> None:
        rel = self.get_release()
        if not rel:
            return
        name_set = set(names)
        for asset in rel.get("assets", []):
            if asset["name"] in name_set:
                self.session.delete(
                    f"{GH_API}/repos/{self.repo}/releases/assets/{asset['id']}",
                    headers=self.headers,
                    timeout=30,
                )


def load_face_analyzer(data_dir: Path = Path("data")) -> FaceEngine:
    engine = FaceEngine(models_dir=data_dir / "models")
    engine.ensure_loaded()
    return engine


def _extract_person_info(entry: dict[str, Any]) -> tuple[int | None, str, str | None]:
    if "slno,tmdb_id,imdb_id" in entry:
        ids = entry.get("slno,tmdb_id,imdb_id") or []
        npc = entry.get("name,profession,country") or []
        tid = int(ids[1]) if len(ids) > 1 and ids[1] is not None else None
        name = str(npc[0]) if len(npc) > 0 and npc[0] else "Unknown"
        return tid, name, entry.get("profile_url")
    if "actor/person name" in entry or "profile url" in entry:
        tid = int(entry["sl no"]) if entry.get("sl no") is not None else None
        name = str(entry.get("actor/person name") or "Unknown")
        return tid, name, entry.get("profile url")
    tid = int(entry["tmdb_id"]) if entry.get("tmdb_id") is not None else None
    return tid, str(entry.get("name") or "Unknown"), entry.get("profile_url")


def _load_people_entries(input_path: Path) -> list[tuple[int, str, str]]:
    """Loads (tmdb_id, name, profile_url) from .db, .db.gz, or .json."""
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    if input_path.name.endswith(".db.gz"):
        db_out = input_path.with_suffix("")
        if not db_out.exists() or db_out.stat().st_mtime < input_path.stat().st_mtime:
            log.info("Decompressing %s -> %s ...", input_path.name, db_out.name)
            tmp = db_out.with_name(db_out.name + ".part")
            with gzip.open(input_path, "rb") as f_in, tmp.open("wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            tmp.replace(db_out)
        input_path = db_out

    if input_path.suffix == ".db":
        conn = sqlite3.connect(f"file:{input_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                """
                SELECT p.id, p.name, p.image_url
                FROM people p
                LEFT JOIN ranks r ON r.id = p.id
                WHERE p.status = 'ok' AND p.image_url != ''
                ORDER BY r.pos IS NULL, r.pos, p.id
                """
            ).fetchall()
        finally:
            conn.close()
        return [(int(pid), str(name or "Unknown"), str(url)) for pid, name, url in rows if url]

    raw = json.loads(input_path.read_text(encoding="utf-8"))
    out: list[tuple[int, str, str]] = []
    for entry in raw:
        tid, name, url = _extract_person_info(entry)
        if tid is not None and url:
            out.append((tid, name, url))
    return out


def _load_npz_map(npz_path: Path) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    if not npz_path.exists():
        return result
    with np.load(npz_path) as loaded:
        embs = loaded["embeddings"]
        if embs.ndim == 2 and embs.shape[1] == EMBEDDING_DIM:
            for tid, emb in zip(loaded["tmdb_ids"], embs):
                result[int(tid)] = emb.astype(np.float32)
    return result


def _save_index(
    index_npz: Path,
    index_meta: Path,
    emb_map: dict[int, np.ndarray],
    total_people: int,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    index_npz.parent.mkdir(parents=True, exist_ok=True)
    if emb_map:
        ids_arr = np.array(list(emb_map.keys()), dtype=np.int64)
        emb_arr = np.stack(list(emb_map.values()), axis=0).astype(np.float32)
    else:
        ids_arr = np.empty((0,), dtype=np.int64)
        emb_arr = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    tmp_npz = index_npz.with_name(index_npz.stem + ".part.npz")
    np.savez_compressed(tmp_npz, tmdb_ids=ids_arr, embeddings=emb_arr)
    tmp_npz.replace(index_npz)

    meta = {
        "backend": "arcface_r50",
        "model": "retinaface_det10g+w600k_r50",
        "embedding_dim": int(EMBEDDING_DIM),
        "indexed_people": int(len(ids_arr)),
        "total_people_in_db": int(total_people),
    }
    if extra_meta:
        meta.update(extra_meta)
    tmp_meta = index_meta.with_name(index_meta.name + ".part")
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(index_meta)
    return meta


def _resolve_input_file(args: argparse.Namespace, data_dir: Path) -> Path:
    if args.input:
        if args.input.exists():
            return args.input
    for name in ("people.db", "people.db.gz", "people.json", "castandpesonfacename.json"):
        p = data_dir / name
        if p.exists():
            return p

    if args.source_repo:
        tok = _gh_token("SOURCE_GITHUB_TOKEN")
        src_client = GitHubReleaseClient(args.source_repo, args.source_release, tok)
        dest = data_dir / args.source_asset
        log.info("Downloading %s from %s release '%s' ...", args.source_asset, args.source_repo, args.source_release)
        if src_client.download_asset(args.source_asset, dest):
            return dest
        raise FileNotFoundError(
            f"Could not download {args.source_asset} from {args.source_repo} release '{args.source_release}'."
        )

    raise FileNotFoundError(
        f"No input file found in {data_dir}. Pass --input <path> or --source-repo <owner/repo>."
    )


def flush_only(args: argparse.Namespace) -> None:
    data_dir = args.data_dir
    is_sharded = args.shard_total > 1
    npz_path = data_dir / (f"shard_{args.shard_index}.npz" if is_sharded else "face_index.npz")
    meta_path = data_dir / (f"shard_{args.shard_index}_meta.json" if is_sharded else "face_index_meta.json")
    if not npz_path.exists():
        log.info("[flush] No %s found; nothing to upload.", npz_path.name)
        return
    tok = _gh_token("GITHUB_TOKEN")
    if args.github_repo and tok:
        gh = GitHubReleaseClient(args.github_repo, args.github_release, tok)
        assets = [(npz_path, "application/octet-stream")]
        if not is_sharded and meta_path.exists():
            assets.append((meta_path, "application/json"))
        gh.upload_assets(assets)
        log.info("[flush] Uploaded %s to release '%s'.", npz_path.name, args.github_release)


def merge_shards(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    index_npz = data_dir / "face_index.npz"
    index_meta = data_dir / "face_index_meta.json"

    tok = _gh_token("GITHUB_TOKEN")
    gh = GitHubReleaseClient(args.github_repo, args.github_release, tok) if (args.github_repo and tok) else None

    if gh:
        gh.download_asset("face_index.npz", index_npz)
        for i in range(args.merge_shards):
            gh.download_asset(f"shard_{i}.npz", data_dir / f"shard_{i}.npz")

    merged = _load_npz_map(index_npz)
    before = len(merged)
    merged_shards = 0
    for i in range(args.merge_shards):
        sp = data_dir / f"shard_{i}.npz"
        if not sp.exists():
            continue
        shard_map = _load_npz_map(sp)
        merged.update(shard_map)
        merged_shards += 1

    total_people = len(merged)
    try:
        inp = _resolve_input_file(args, data_dir)
        total_people = len(_load_people_entries(inp))
    except Exception:
        pass

    meta = _save_index(
        index_npz,
        index_meta,
        merged,
        total_people=total_people,
        extra_meta={"merged_shards": merged_shards, "added_this_merge": len(merged) - before},
    )
    log.info("[merge] Merged %d shards: %d -> %d faces (+%d).", merged_shards, before, len(merged), len(merged) - before)

    if gh:
        gh.upload_assets([
            (index_npz, "application/octet-stream"),
            (index_meta, "application/json"),
        ])
        gh.delete_assets([f"shard_{i}.npz" for i in range(args.merge_shards)])
        log.info("[merge] Uploaded unified face_index.npz + face_index_meta.json and cleaned shard assets.")
    return meta


def build_index(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    is_sharded = args.shard_total > 1
    shard_label = f"[shard {args.shard_index}/{args.shard_total}] " if is_sharded else ""

    base_npz = data_dir / "face_index.npz"
    out_npz = data_dir / (f"shard_{args.shard_index}.npz" if is_sharded else "face_index.npz")
    out_meta = data_dir / (f"shard_{args.shard_index}_meta.json" if is_sharded else "face_index_meta.json")

    tok = _gh_token("GITHUB_TOKEN")
    gh = GitHubReleaseClient(args.github_repo, args.github_release, tok) if (args.github_repo and tok) else None

    if gh and args.github_restore and not args.rebuild:
        try:
            if gh.download_asset("face_index.npz", base_npz):
                log.info("%sRestored base face_index.npz from release '%s'.", shard_label, args.github_release)
            if is_sharded and gh.download_asset(out_npz.name, out_npz):
                log.info("%sRestored %s from release '%s'.", shard_label, out_npz.name, args.github_release)
        except Exception as exc:
            log.warning("%sGitHub restore skipped: %s", shard_label, exc)

    input_path = _resolve_input_file(args, data_dir)
    people = _load_people_entries(input_path)
    log.info("%sLoaded %d people with profile URLs from %s.", shard_label, len(people), input_path.name)

    already_indexed_ids: set[int] = set()
    existing_map: dict[int, np.ndarray] = {}
    if not args.rebuild:
        if is_sharded:
            if base_npz.exists():
                with np.load(base_npz) as loaded:
                    already_indexed_ids.update(int(x) for x in loaded["tmdb_ids"])
            existing_map = _load_npz_map(out_npz)
            already_indexed_ids.update(existing_map.keys())
        else:
            existing_map = _load_npz_map(base_npz)
            already_indexed_ids.update(existing_map.keys())
        if already_indexed_ids:
            log.info("%sAlready indexed: %d (local shard: %d).", shard_label, len(already_indexed_ids), len(existing_map))

    faces_dir = data_dir / "faces"
    candidates: list[tuple[int, Path, str, str]] = []
    for tid, name, url in people:
        if is_sharded and (tid % args.shard_total) != args.shard_index:
            continue
        if tid in already_indexed_ids:
            continue
        photo_path = faces_dir / f"{tid}.jpg"
        if (photo_path.exists() and photo_path.stat().st_size > 0) or (not args.no_download and url):
            candidates.append((tid, photo_path, name, url))
            if args.limit > 0 and len(candidates) >= args.limit:
                break

    if not candidates:
        log.info("%sAll candidates in this shard are already indexed.", shard_label)
        if existing_map:
            return _save_index(out_npz, out_meta, existing_map, len(people))
        return {"indexed_people": 0}

    engine = load_face_analyzer(data_dir=data_dir)
    if not args.in_memory:
        faces_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EntFaceRec/1.0"})
    retry = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retry, pool_connections=args.workers * 2, pool_maxsize=args.workers * 2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    out_q: queue.Queue[tuple[int, np.ndarray | None] | None] = queue.Queue(maxsize=max(args.batch_size * 4, 256))
    stop_event = threading.Event()

    def _on_signal(signum, _frame):
        log.warning("%sReceived signal %s; stopping cleanly for final checkpoint...", shard_label, signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    if args.max_runtime_minutes > 0:
        def _watchdog():
            if not stop_event.wait(args.max_runtime_minutes * 60):
                log.info("%sReached max runtime (%d min); stopping cleanly...", shard_label, args.max_runtime_minutes)
                stop_event.set()
        threading.Thread(target=_watchdog, daemon=True).start()

    def _prep_one(item: tuple[int, Path, str, str]) -> None:
        if stop_event.is_set():
            return
        tid, photo_path, _name, url = item
        img: np.ndarray | None = None
        if photo_path.exists() and photo_path.stat().st_size > 0:
            img = cv2.imdecode(np.fromfile(str(photo_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        elif not args.no_download and url:
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200 and resp.content:
                    if not args.in_memory:
                        photo_path.write_bytes(resp.content)
                    img = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            except requests.RequestException:
                img = None
        aligned = engine.align_largest_face_112(img) if img is not None else None
        if not stop_event.is_set():
            out_q.put((tid, aligned))

    def _producer_runner() -> None:
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for _ in pool.map(_prep_one, candidates):
                    if stop_event.is_set():
                        break
        finally:
            out_q.put(_SENTINEL)

    t0 = time.perf_counter()
    added = 0
    no_face = 0
    processed = 0
    since_checkpoint = 0
    saves_done = 0

    log.info(
        "%sIndexing %d portraits (workers=%d, batch_size=%d, in_memory=%s)...",
        shard_label,
        len(candidates),
        args.workers,
        args.batch_size,
        args.in_memory,
    )

    prod_thread = threading.Thread(target=_producer_runner, daemon=True)
    prod_thread.start()

    batch_ids: list[int] = []
    batch_crops: list[np.ndarray] = []

    def _save_and_maybe_sync(force_sync: bool = False) -> None:
        nonlocal saves_done
        if not existing_map:
            return
        _save_index(out_npz, out_meta, existing_map, len(people))
        saves_done += 1
        gh_note = ""
        should_sync = bool(gh) and (
            force_sync or (args.github_sync_every > 0 and saves_done % args.github_sync_every == 0)
        )
        if should_sync and gh is not None:
            try:
                assets = [(out_npz, "application/octet-stream")]
                if not is_sharded:
                    assets.append((out_meta, "application/json"))
                gh.upload_assets(assets)
                gh_note = f" | synced to release '{args.github_release}'"
            except Exception as exc:
                gh_note = f" | github sync error: {exc}"
        elapsed = max(0.01, time.perf_counter() - t0)
        log.info(
            "%s[%d/%d] Save #%d | Indexed: %d (no-face: %d) | %.1f img/s | Shard total: %d%s",
            shard_label,
            processed,
            len(candidates),
            saves_done,
            added,
            no_face,
            processed / elapsed,
            len(existing_map),
            gh_note,
        )

    def _flush_batch() -> None:
        nonlocal added, since_checkpoint
        if not batch_crops:
            return
        embs = engine.embed_aligned_batch(batch_crops, use_flip_tta=False, batch_size=args.batch_size)
        for tid, emb in zip(batch_ids, embs):
            existing_map[tid] = emb
            added += 1
            since_checkpoint += 1
        batch_ids.clear()
        batch_crops.clear()

        if since_checkpoint >= args.checkpoint_every:
            since_checkpoint = 0
            _save_and_maybe_sync(force_sync=False)

    try:
        while True:
            try:
                item = out_q.get(timeout=0.5)
            except queue.Empty:
                if stop_event.is_set() and not prod_thread.is_alive():
                    break
                continue
            if item is _SENTINEL:
                break
            tid, crop = item
            processed += 1
            if crop is None:
                no_face += 1
            else:
                batch_ids.append(tid)
                batch_crops.append(crop)
                if len(batch_crops) >= args.batch_size:
                    _flush_batch()

            if processed % 250 == 0 and since_checkpoint < args.checkpoint_every:
                elapsed = max(0.01, time.perf_counter() - t0)
                log.info(
                    "%s[%d/%d] Indexed %d new faces (no-face: %d) | %.1f img/s",
                    shard_label,
                    processed,
                    len(candidates),
                    added,
                    no_face,
                    processed / elapsed,
                )

            if stop_event.is_set():
                break

        _flush_batch()
    except KeyboardInterrupt:
        stop_event.set()
        _flush_batch()
    finally:
        stop_event.set()
        prod_thread.join(timeout=5)
        if existing_map:
            _save_and_maybe_sync(force_sync=True)

    return _save_index(out_npz, out_meta, existing_map, len(people)) if existing_map else {"indexed_people": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ultra-fast sharded 512-D ArcFace face indexer.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data folder (default: ./data).")
    parser.add_argument("--input", type=Path, default=None, help="Path to people.db, people.db.gz, people.json, or castandpesonfacename.json.")
    parser.add_argument("--source-repo", type=str, default="", help="GitHub owner/repo to download people.db.gz from if input is missing.")
    parser.add_argument("--source-release", type=str, default="data-latest", help="Source GitHub Release tag.")
    parser.add_argument("--source-asset", type=str, default="people.db.gz", help="Source Release asset filename.")
    parser.add_argument("--limit", type=int, default=0, help="Max new people per shard in this run (0 = all).")
    parser.add_argument("--workers", type=int, default=24, help="Parallel download+alignment threads (default: 24).")
    parser.add_argument("--batch-size", type=int, default=64, help="ONNX ArcFace batch size (default: 64).")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Save .npz checkpoint every N faces (default: 1000).")
    parser.add_argument("--github-sync-every", type=int, default=5, help="Upload checkpoint to Release every N saves (default: 5).")
    parser.add_argument("--max-runtime-minutes", type=int, default=0, help="Graceful stop after N minutes (0 = unlimited).")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index.")
    parser.add_argument("--shard-total", type=int, default=1, help="Total parallel shards.")
    parser.add_argument("--merge-shards", type=int, default=0, help="Merge N shard_*.npz files into unified face_index.npz and exit.")
    parser.add_argument("--github-repo", type=str, default="", help="GitHub owner/repo for rolling face index Release checkpoints.")
    parser.add_argument("--github-release", type=str, default="face-index-latest", help="Release tag for face index assets.")
    parser.add_argument("--github-restore", action="store_true", help="Restore base + shard .npz from Release before starting.")
    parser.add_argument("--flush-only", action="store_true", help="Upload local .npz to Release and exit.")
    parser.add_argument("--in-memory", action="store_true", help="Stream portraits in RAM without saving data/faces/*.jpg.")
    parser.add_argument("--no-download", action="store_true", help="Only index already-downloaded data/faces/*.jpg files.")
    parser.add_argument("--rebuild", action="store_true", help="Recompute all embeddings from scratch.")
    args = parser.parse_args()
    args.workers = max(1, min(48, args.workers))
    args.batch_size = max(1, min(128, args.batch_size))
    args.checkpoint_every = max(100, args.checkpoint_every)

    if args.merge_shards > 0:
        merge_shards(args)
    elif args.flush_only:
        flush_only(args)
    else:
        build_index(args)


if __name__ == "__main__":
    main()
