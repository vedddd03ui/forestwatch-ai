"""STAC catalogue search, scene metadata parsing and scene selection.

All catalogue specifics (URL, collection id, asset keys, signing) come from configuration.
Nothing here has been verified against live endpoints from the development sandbox
(network blocked): use ``scripts/check_data_access.py`` on a networked machine.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, TypeVar

from ..config import Config
from ..errors import (
    AuthError,
    CollectionUnavailableError,
    DataAccessError,
    EmptySearchError,
    MissingAssetError,
    NetworkError,
)

log = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class SceneRecord:
    id: str
    datetime: str
    cloud_cover: float | None
    bbox: tuple[float, float, float, float]
    catalog: str
    collection: str
    assets: dict[str, str]          # logical band name (B02..SCL) -> href
    processing_baseline: str | None = None
    boa_offset_applied: bool | None = None
    item_url: str | None = None
    mgrs_tile: str | None = None
    platform: str | None = None
    scale_offset: dict[str, tuple[float, float]] = field(default_factory=dict)  # STAC raster:bands
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def covers(self, bbox: tuple[float, float, float, float]) -> bool:
        w, s, e, n = self.bbox
        return w <= bbox[0] and s <= bbox[1] and e >= bbox[2] and n >= bbox[3]


def parse_item(item: dict[str, Any], catalog_name: str, catalog_cfg: dict[str, Any]) -> SceneRecord:
    """Convert a STAC item (dict) to a SceneRecord, enforcing that all required assets exist."""
    asset_map: dict[str, str] = catalog_cfg.get("assets", {})
    if not asset_map:
        raise MissingAssetError(f"Catalog '{catalog_name}' has no asset mapping (not downloadable)")
    item_assets = item.get("assets", {})
    missing = [logical for logical, key in asset_map.items() if key not in item_assets]
    if missing:
        raise MissingAssetError(f"Item {item.get('id')} lacks assets for {missing}; "
                                f"available: {sorted(item_assets)}")
    props = item.get("properties", {})
    hrefs = {logical: item_assets[key]["href"] for logical, key in asset_map.items()}
    baseline = props.get("s2:processing_baseline") or props.get("processing:baseline")
    offset = props.get("earthsearch:boa_offset_applied")
    self_link = next((lnk.get("href") for lnk in item.get("links", []) if lnk.get("rel") == "self"), None)
    scale_offset: dict[str, tuple[float, float]] = {}
    for logical, key in asset_map.items():
        if logical == "SCL":
            continue
        rb = (item_assets[key].get("raster:bands") or [{}])[0]
        if rb.get("scale") is not None and rb.get("offset") is not None:
            scale_offset[logical] = (float(rb["scale"]), float(rb["offset"]))
    return SceneRecord(
        id=item["id"],
        datetime=str(props.get("datetime", "")),
        cloud_cover=props.get("eo:cloud_cover"),
        bbox=tuple(item.get("bbox", (-180, -90, 180, 90)))[:4],
        catalog=catalog_name,
        collection=item.get("collection", catalog_cfg.get("collection", "")),
        assets=hrefs,
        processing_baseline=str(baseline) if baseline is not None else None,
        boa_offset_applied=offset,
        item_url=self_link,
        mgrs_tile=props.get("s2:mgrs_tile") or props.get("grid:code"),
        platform=props.get("platform"),
        scale_offset=scale_offset,
    )


def _with_retries(fn: Callable[[], T], retries: int, what: str) -> T:
    """Run ``fn`` with exponential backoff, translating errors to project exceptions."""
    import requests  # local import: optional dependency group "data"

    last: Exception | None = None
    for attempt in range(1, max(retries, 1) + 1):
        try:
            return fn()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (401, 403):
                raise AuthError(f"{what}: authentication/authorisation failed (HTTP {status})") from exc
            if status == 404:
                raise CollectionUnavailableError(f"{what}: not found (HTTP 404)") from exc
            last = exc
            if status is not None and status < 500 and status != 429:
                raise DataAccessError(f"{what}: HTTP {status}") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last = exc
        except Exception as exc:  # pystac-client APIError and friends
            text = str(exc)
            if "404" in text:
                raise CollectionUnavailableError(f"{what}: {text}") from exc
            if "401" in text or "403" in text:
                raise AuthError(f"{what}: {text}") from exc
            last = exc
        if attempt < retries:
            delay = 2 ** (attempt - 1)
            log.warning("%s failed (attempt %d/%d): %s; retrying in %ds", what, attempt, retries, last, delay)
            time.sleep(delay)
    raise NetworkError(f"{what} failed after {retries} attempt(s): {last}") from last


def open_client(cfg: Config, catalog_name: str):
    from pystac_client import Client

    c = cfg.catalog(catalog_name)
    return _with_retries(lambda: Client.open(c["stac_url"], timeout=cfg.search.timeout_s),
                         cfg.search.retries, f"open catalog {catalog_name}")


def search_scenes(cfg: Config, catalog_name: str, bbox: tuple[float, float, float, float],
                  start: str, end: str, max_items: int = 50) -> list[SceneRecord]:
    """Search one catalogue; returns parsed scenes (skipping items with missing assets)."""
    c = cfg.catalog(catalog_name)
    client = open_client(cfg, catalog_name)

    def _run() -> list[dict[str, Any]]:
        search = client.search(collections=[c["collection"]], bbox=list(bbox),
                               datetime=f"{start}/{end}",
                               query={"eo:cloud_cover": {"lt": cfg.search.max_cloud_cover}},
                               max_items=max_items)
        return [i.to_dict() for i in search.items()]

    items = _with_retries(_run, cfg.search.retries, f"search {catalog_name}/{c['collection']}")
    records: list[SceneRecord] = []
    for it in items:
        try:
            records.append(parse_item(it, catalog_name, c))
        except MissingAssetError as exc:
            log.warning("Skipping item: %s", exc)
    return records


def select_scenes(records: list[SceneRecord], n: int,
                  bbox: tuple[float, float, float, float] | None = None,
                  require_full_coverage: bool = True) -> list[SceneRecord]:
    """Choose up to n scenes: prefer full AOI coverage, then lowest cloud cover, then earliest."""
    pool = records
    if bbox is not None and require_full_coverage:
        pool = [r for r in records if r.covers(bbox)]
    pool = sorted(pool, key=lambda r: (r.cloud_cover if r.cloud_cover is not None else 101.0, r.datetime))
    return pool[:n]


def search_with_fallback(cfg: Config, bbox: tuple[float, float, float, float], start: str, end: str,
                         ) -> tuple[list[SceneRecord], str, list[str]]:
    """Try the primary catalogue then the fallback. Returns (records, catalog_used, notes)."""
    notes: list[str] = []
    names = [cfg.search.catalog] + ([cfg.search.fallback_catalog] if cfg.search.fallback_catalog else [])
    for name in names:
        try:
            recs = search_scenes(cfg, name, bbox, start, end)
        except DataAccessError as exc:
            notes.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if recs:
            return recs, name, notes
        notes.append(f"{name}: no scenes with cloud cover < {cfg.search.max_cloud_cover}% in {start}/{end}")
    raise EmptySearchError("No scenes found on any configured catalogue. " + " | ".join(notes))
