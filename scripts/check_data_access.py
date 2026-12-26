#!/usr/bin/env python
"""Diagnose access to the configured STAC catalogues (DNS, HTTPS, STAC validity, collection,
search, required assets, asset read). Exit code 0 only if at least one downloadable catalogue
passes every check."""
import argparse
import json
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common

from forestwatch.config import load_config


def check(name, fn):
    try:
        detail = fn()
        print(f"   [PASS] {name}" + (f": {detail}" if detail else ""))
        return {"check": name, "ok": True, "detail": str(detail or "")}
    except Exception as exc:  # diagnostics must never crash
        print(f"   [FAIL] {name}: {type(exc).__name__}: {exc}")
        return {"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"}


def diagnose(cfg, name, bbox, start, end):
    import requests

    from forestwatch.data.catalog import parse_item
    from forestwatch.data.download import sign_href

    c = cfg.catalog(name)
    host = urlparse(c["stac_url"]).hostname
    print(f"\n== {name}  {c['stac_url']}  collection={c['collection']}")
    results, state = [], {}
    results.append(check("DNS resolution", lambda: socket.getaddrinfo(host, 443)[0][4][0]))

    def root():
        r = requests.get(c["stac_url"], timeout=cfg.search.timeout_s)
        r.raise_for_status()
        state["root"] = r.json()
        return f"HTTP {r.status_code}"
    results.append(check("HTTPS GET landing page", root))
    results.append(check("STAC landing page valid", lambda: (
        state["root"].get("stac_version") and f"stac_version={state['root']['stac_version']}") or
        (_ for _ in ()).throw(ValueError("missing stac_version / not a STAC catalog"))) if "root" in state
        else {"check": "STAC landing page valid", "ok": False, "detail": "skipped (no response)"})
    for r in results:
        if r["detail"].startswith("skipped"):
            print(f"   [SKIP] {r['check']}: {r['detail']}")

    def coll():
        r = requests.get(f"{c['stac_url'].rstrip('/')}/collections/{c['collection']}", timeout=cfg.search.timeout_s)
        if r.status_code == 404:
            raise LookupError("collection not found (404)")
        if r.status_code in (401, 403):
            raise PermissionError(f"HTTP {r.status_code}: authentication required")
        r.raise_for_status()
        return r.json().get("id")
    results.append(check("Collection available", coll) if "root" in state else
                   {"check": "Collection available", "ok": False, "detail": "skipped"})

    def search():
        from forestwatch.data.catalog import open_client
        client = open_client(cfg, name)
        items = list(client.search(collections=[c["collection"]], bbox=list(bbox), datetime=f"{start}/{end}",
                                   max_items=3).items())
        if not items:
            raise LookupError("search returned 0 items (try wider dates / bbox)")
        state["item"] = items[0].to_dict()
        return f"{len(items)} item(s), first={items[0].id}"
    results.append(check("STAC search", search) if "root" in state else
                   {"check": "STAC search", "ok": False, "detail": "skipped"})

    if c.get("downloadable") and "item" in state:
        results.append(check("Required assets present", lambda: parse_item(state["item"], name, c).id))

        def offset_basis():
            """Report what the live item offers for the reflectance offset (the part that was unverifiable)."""
            import numpy as np

            from forestwatch.data.preprocessing import convert_dn
            rec = parse_item(state["item"], name, c)
            _, method = convert_dn(np.array([[2000.0]], np.float32), scale_offset=rec.scale_offset.get("B04"),
                                   processing_baseline=rec.processing_baseline,
                                   boa_offset_already_applied=rec.boa_offset_applied)
            print(f"        item {rec.id}: baseline={rec.processing_baseline} boa_offset_applied={rec.boa_offset_applied} "
                  f"raster:bands scale/offset(B04)={rec.scale_offset.get('B04')}")
            print(f"        asset keys on item: {sorted(state['item']['assets'])[:40]}")
            return method
        results.append(check("Reflectance offset determinable (no guessing)", offset_basis))

        def read():
            import rasterio
            rec = parse_item(state["item"], name, c)
            href = sign_href(rec.assets["B04"], c)
            with rasterio.Env(GDAL_HTTP_TIMEOUT=int(cfg.search.timeout_s)), rasterio.open(href) as src:
                win = src.read(1, window=((0, 16), (0, 16)))
                return f"read {win.shape} window from B04 (no auth error)"
        results.append(check("Asset read / signing", read))
    elif not c.get("downloadable"):
        print("   [INFO] diagnostics-only catalogue (asset access needs credentials; not used for download)")
    ok = all(r["ok"] for r in results) and bool(c.get("downloadable"))
    return {"catalog": name, "ok": ok, "results": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--catalog", default="configured", help="name, 'configured' (primary+fallback) or 'all'")
    ap.add_argument("--report", help="write JSON report to this path")
    a = ap.parse_args()
    cfg = load_config(a.config)
    bbox, _ = _common.resolve_aoi(cfg)
    p0 = cfg.search.periods[0] if cfg.search.periods else None
    start, end = (p0.start, p0.end) if p0 else ("2023-01-01", "2023-03-31")
    names = {"all": list(cfg.catalogs), "configured": [n for n in (cfg.search.catalog, cfg.search.fallback_catalog) if n]}.get(
        a.catalog, [a.catalog])
    reports = [diagnose(cfg, n, bbox, start, end) for n in names]
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(reports, indent=2), encoding="utf-8")
    good = [r["catalog"] for r in reports if r["ok"]]
    print("\nSUMMARY:", f"usable catalogue(s): {good}" if good else "NO catalogue passed all checks (data access NOT verified)")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
