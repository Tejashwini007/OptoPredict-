"""Bounded, read-only integration with the public DANDI Archive API."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID
import os
import re
import requests

API_ROOT = "https://api.dandiarchive.org/api/"
TIMEOUT = (15, 120)
VERSION_RE = re.compile(r"^(draft|0\.\d{6}\.\d{4})$")


class DandiError(RuntimeError):
    pass


def _get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    if urlparse(url).hostname not in {"api.dandiarchive.org"}:
        raise DandiError("DANDI pagination returned an unexpected host; request stopped for safety.")
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise DandiError("DANDI Archive returned an unexpected JSON structure.")
        return payload
    except requests.RequestException as exc:
        raise DandiError(f"Could not contact DANDI Archive: {exc}") from exc
    except ValueError as exc:
        raise DandiError("DANDI Archive returned invalid JSON.") from exc


def _validate_dandiset(dandiset_id: str, version: str) -> tuple[str, str]:
    did, ver = str(dandiset_id).strip(), str(version).strip()
    if not did.isdigit() or len(did) > 6:
        raise DandiError("dandiset_id must be a numeric DANDI identifier, e.g. 001528.")
    if not VERSION_RE.fullmatch(ver):
        raise DandiError("version must be 'draft' or a DANDI version such as 0.000000.0000.")
    return did.zfill(6), ver


def _validate_asset_id(asset_id: str) -> str:
    try:
        return str(UUID(str(asset_id)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise DandiError("asset_id must be the UUID returned by the DANDI asset listing.") from exc


def list_nwb_assets(dandiset_id: str, version: str = "draft", max_pages: int = 50) -> list[dict[str, Any]]:
    did, ver = _validate_dandiset(dandiset_id, version)
    url = f"{API_ROOT}dandisets/{did}/versions/{ver}/assets/"
    params: dict[str, Any] = {"page_size": 100}
    found: list[dict[str, Any]] = []
    for _ in range(max_pages):
        payload = _get_json(url, params=params)
        for item in payload.get("results", []):
            path = str(item.get("path") or "")
            if not path.lower().endswith(".nwb"):
                continue
            asset_id = item.get("asset_id") or item.get("identifier") or item.get("id")
            if not asset_id:
                continue
            try:
                asset_id = _validate_asset_id(str(asset_id))
            except DandiError:
                continue
            try:
                size_bytes = int(item.get("size")) if item.get("size") is not None else None
            except (TypeError, ValueError):
                size_bytes = None
            found.append({
                "asset_id": asset_id, "path": path,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes is not None else None,
                "dandiset_id": did, "version": ver,
            })
        next_url = payload.get("next")
        if not next_url:
            break
        url, params = str(next_url), {}
    return found


def download_nwb_asset(dandiset_id: str, version: str, asset_id: str,
                       destination: Path, max_size_mb: int) -> tuple[int, str]:
    did, ver = _validate_dandiset(dandiset_id, version)
    aid = _validate_asset_id(asset_id)
    if not isinstance(max_size_mb, int) or max_size_mb < 1 or max_size_mb > 4096:
        raise DandiError("max_size_mb must be between 1 and 4096 MB.")
    base = f"{API_ROOT}dandisets/{did}/versions/{ver}/assets/{aid}/"
    metadata = _get_json(base)
    path = str(metadata.get("path") or "")
    if not path.lower().endswith(".nwb"):
        raise DandiError("The selected DANDI asset is not an NWB file.")
    try:
        expected_size = int(metadata.get("size")) if metadata.get("size") is not None else None
    except (TypeError, ValueError):
        expected_size = None
    limit = max_size_mb * 1024 * 1024
    if expected_size is not None and expected_size > limit:
        raise DandiError(f"Asset is {expected_size / (1024*1024):.1f} MB; configured import limit is {max_size_mb} MB.")

    destination = Path(destination)
    partial = destination.with_suffix(destination.suffix + ".part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with requests.get(base + "download/", stream=True, timeout=TIMEOUT, allow_redirects=True) as response:
            response.raise_for_status()
            length = response.headers.get("Content-Length")
            if length:
                try:
                    if int(length) > limit:
                        raise DandiError(f"Download exceeds configured {max_size_mb} MB import limit.")
                except ValueError:
                    pass
            with partial.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > limit:
                        raise DandiError(f"Download exceeded configured {max_size_mb} MB import limit.")
                    output.write(chunk)
        if written == 0:
            raise DandiError("DANDI returned an empty file.")
        if expected_size is not None and written != expected_size:
            raise DandiError(f"Downloaded size ({written}) does not match DANDI metadata ({expected_size}).")
        os.replace(partial, destination)
    except DandiError:
        partial.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise
    except (requests.RequestException, OSError) as exc:
        partial.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise DandiError(f"Could not download DANDI asset: {exc}") from exc
    return written, Path(path).name
