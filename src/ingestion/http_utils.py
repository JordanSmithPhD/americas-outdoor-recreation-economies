"""Shared HTTP session, polite retry/backoff, immutable raw caching, and SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import load_settings

logger = logging.getLogger(__name__)

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


def build_http_session(use_browser_ua: bool = False) -> requests.Session:
    """Create a requests.Session with deterministic retry/backoff policy from settings.yaml."""
    settings = load_settings()
    api_cfg = settings["apis"]
    retry = Retry(
        total=int(api_cfg.get("max_retries", 4)),
        backoff_factor=float(api_cfg.get("backoff_factor", 1.5)),
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    ua = BROWSER_USER_AGENT if use_browser_ua else api_cfg.get("user_agent", "USU-IORT-ORSA-Pipeline/0.1")
    session.headers.update({"User-Agent": ua})
    return session


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_cached(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    params: dict[str, Any] | None = None,
    timeout: int = 90,
    force: bool = False,
    redacted_url: str | None = None,
) -> dict[str, Any]:
    """Download a raw file once and cache immutably under `data/raw/`, returning manifest metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force or not dest.exists():
        logger.info("Downloading %s -> %s", redacted_url or url, dest.name)
        resp = session.get(url, params=params, timeout=timeout)
        if not resp.ok:
            raise requests.HTTPError(
                f"HTTP {resp.status_code} fetching {redacted_url or url}: {resp.text[:250]}",
                response=resp,
            )
        dest.write_bytes(resp.content)
    else:
        logger.debug("Using cached raw file %s", dest.name)

    return {
        "filename": dest.name,
        "source_url": redacted_url or url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "downloaded_utc": datetime.fromtimestamp(dest.stat().st_mtime, tz=UTC).isoformat(),
    }


def write_manifest(raw_dir: Path, pipeline_name: str, files: list[dict[str, Any]], **extra: Any) -> Path:
    """Write a provenance manifest JSON inside a raw data subdirectory."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline_name,
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        **extra,
        "files": files,
    }
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path
