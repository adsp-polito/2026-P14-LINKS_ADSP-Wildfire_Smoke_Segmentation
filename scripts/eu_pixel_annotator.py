"""Fast local browser-based polygon annotator for European MTG smoke tiles.

Usage:
    python scripts/eu_pixel_annotator.py --port 8765
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
UI_HTML = SCRIPTS_DIR / "annotator_ui.html"
ITEMS_JSON = REPO_ROOT / "data" / "annotator_cache" / "items.json"
ITEMS_IMG_DIR = REPO_ROOT / "data" / "annotator_cache" / "items"
LABELS_DIR = REPO_ROOT / "splits" / "mtg_pixel_labels"
MASKS_DIR = LABELS_DIR / "masks"
POLYGONS_DIR = LABELS_DIR / "polygons"
MANIFEST_CSV = LABELS_DIR / "manifest.csv"

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ALLOWED_IMAGES = {"rgb.png", "ref_primary.png", "ref_secondary.png"}
ALLOWED_STATUSES = {"annotated", "no_smoke", "unsure"}


def load_items() -> list[dict[str, Any]]:
    if not ITEMS_JSON.exists():
        raise FileNotFoundError(
            f"{ITEMS_JSON} not found. Run scripts/prepare_eu_pixel_annotator.py first."
        )
    return json.loads(ITEMS_JSON.read_text(encoding="utf-8"))


def rebuild_manifest(items: list[dict[str, Any]]) -> None:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "source",
        "group",
        "title",
        "status",
        "n_polygons",
        "smoke_px",
        "smoke_pct",
        "note",
        "updated_at",
    ]
    rows: list[dict[str, Any]] = []
    for it in items:
        item_id = it["id"]
        poly_path = POLYGONS_DIR / f"{item_id}.json"
        if poly_path.exists():
            saved = json.loads(poly_path.read_text(encoding="utf-8"))
            smoke_px = int(saved.get("smoke_px", 0))
            rows.append(
                {
                    "id": item_id,
                    "source": it.get("source", ""),
                    "group": it.get("group", ""),
                    "title": it.get("title", ""),
                    "status": saved.get("status", "annotated"),
                    "n_polygons": len(saved.get("polygons", [])),
                    "smoke_px": smoke_px,
                    "smoke_pct": f"{(smoke_px / (256 * 256)) * 100.0:.2f}",
                    "note": saved.get("note", ""),
                    "updated_at": saved.get("updated_at", ""),
                }
            )
        else:
            rows.append(
                {
                    "id": item_id,
                    "source": it.get("source", ""),
                    "group": it.get("group", ""),
                    "title": it.get("title", ""),
                    "status": "pending",
                    "n_polygons": 0,
                    "smoke_px": "",
                    "smoke_pct": "",
                    "note": "",
                    "updated_at": "",
                }
            )

    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def decode_and_binarize_mask(mask_b64: str) -> np.ndarray:
    if "," in mask_b64:
        mask_b64 = mask_b64.split(",", 1)[1]
    raw = base64.b64decode(mask_b64)
    img = Image.open(io.BytesIO(raw)).convert("L")
    if img.size != (256, 256):
        img = img.resize((256, 256), resample=Image.Resampling.NEAREST)
    arr = np.asarray(img, dtype=np.uint8)
    return np.where(arr > 127, np.uint8(255), np.uint8(0))


def make_handler(initial_items: list[dict[str, Any]]):
    state: dict[str, Any] = {
        "items": initial_items,
        "valid_ids": {it["id"] for it in initial_items},
    }

    def refresh_items() -> list[dict[str, Any]]:
        if ITEMS_JSON.exists():
            current = load_items()
            state["items"] = current
            state["valid_ids"] = {it["id"] for it in current}
        return state["items"]

    class AnnotatorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout quiet except for saves/errors
            if args and ("/api/save" in str(args[0]) or str(args[1]).startswith(("4", "5"))):
                super().log_message(format, *args)

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = UI_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/items":
                current_items = refresh_items()
                merged = []
                for it in current_items:
                    entry = dict(it)
                    poly_path = POLYGONS_DIR / f"{it['id']}.json"
                    if poly_path.exists():
                        saved = json.loads(poly_path.read_text(encoding="utf-8"))
                        entry["annotation"] = saved
                    else:
                        entry["annotation"] = None
                    merged.append(entry)
                self._send_json(200, {"items": merged})
                return

            if path.startswith("/img/"):
                parts = path.split("/")
                if len(parts) != 4:
                    self._send_json(404, {"error": "Invalid image path"})
                    return
                _, _, item_id, filename = parts
                if item_id not in state["valid_ids"]:
                    refresh_items()
                if not SAFE_ID_RE.match(item_id) or item_id not in state["valid_ids"] or filename not in ALLOWED_IMAGES:
                    self._send_json(404, {"error": "Image not found"})
                    return
                img_path = (ITEMS_IMG_DIR / item_id / filename).resolve()
                if ITEMS_IMG_DIR.resolve() not in img_path.parents or not img_path.exists():
                    self._send_json(404, {"error": "Image file missing"})
                    return
                body = img_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(body)
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/save":
                self._send_json(404, {"error": "Not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return

            item_id = str(payload.get("id", ""))
            if item_id not in state["valid_ids"]:
                refresh_items()
            if not SAFE_ID_RE.match(item_id) or item_id not in state["valid_ids"]:
                self._send_json(400, {"error": f"Unknown item id: {item_id}"})
                return

            status = str(payload.get("status", "annotated"))
            if status not in ALLOWED_STATUSES:
                self._send_json(400, {"error": f"Invalid status: {status}"})
                return

            polygons = payload.get("polygons", [])
            if not isinstance(polygons, list):
                self._send_json(400, {"error": "polygons must be a list"})
                return
            note = str(payload.get("note", "")).strip()
            mask_b64 = str(payload.get("mask_png_b64", ""))

            try:
                if status == "no_smoke" and not polygons:
                    mask_arr = np.zeros((256, 256), dtype=np.uint8)
                elif mask_b64:
                    mask_arr = decode_and_binarize_mask(mask_b64)
                else:
                    mask_arr = np.zeros((256, 256), dtype=np.uint8)
            except Exception as exc:
                self._send_json(400, {"error": f"Failed to decode mask: {exc}"})
                return

            MASKS_DIR.mkdir(parents=True, exist_ok=True)
            POLYGONS_DIR.mkdir(parents=True, exist_ok=True)

            mask_path = MASKS_DIR / f"{item_id}.png"
            Image.fromarray(mask_arr, mode="L").save(mask_path)

            smoke_px = int((mask_arr == 255).sum())
            updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            record = {
                "id": item_id,
                "status": status,
                "polygons": polygons,
                "smoke_px": smoke_px,
                "smoke_pct": round((smoke_px / (256 * 256)) * 100.0, 2),
                "note": note,
                "updated_at": updated_at,
            }
            poly_path = POLYGONS_DIR / f"{item_id}.json"
            poly_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            rebuild_manifest(refresh_items())

            print(
                f"Saved {item_id}: status={status}, polygons={len(polygons)}, "
                f"smoke_px={smoke_px} ({record['smoke_pct']:.2f}%)"
            )
            self._send_json(200, {"ok": True, "annotation": record})

    return AnnotatorHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local polygon annotator for EU MTG smoke tiles")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    items = load_items()
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    POLYGONS_DIR.mkdir(parents=True, exist_ok=True)
    rebuild_manifest(items)

    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), make_handler(items))
    print(f"EU Pixel Annotator running at {url} ({len(items)} tiles)")
    print(f"Masks saved to: {MASKS_DIR}")
    print("Press Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
