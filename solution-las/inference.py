from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import laspy
import numpy as np
import torch
import yaml
from rasterio.crs import CRS as RioCRS
from rasterio.features import shapes as rio_shapes
from rasterio.transform import from_bounds
from safetensors.torch import load_file
from shapely.geometry import mapping, shape

from dataset import _las_to_rio_crs, _stream_points_to_grid
from model import build_model
from paths import resolve_data_root


def _windows(
    tw: int,
    th: int,
    cw: int,
    ch: int,
    overlap: int,
) -> List[Tuple[int, int, int, int]]:
    if tw <= cw and th <= ch:
        return [(0, 0, tw, th)]
    out: List[Tuple[int, int, int, int]] = []
    step_y = max(1, ch - overlap)
    step_x = max(1, cw - overlap)
    y = 0
    while y < th:
        x = 0
        h_win = min(ch, th - y)
        while x < tw:
            w_win = min(cw, tw - x)
            out.append((x, y, w_win, h_win))
            if x + w_win >= tw:
                break
            x += step_x
        if y + h_win >= th:
            break
        y += step_y
    return out


@torch.no_grad()
def run_sliding(
    model: torch.nn.Module,
    las_path: Path,
    cfg: dict,
    device: torch.device,
    overlap: int,
) -> Tuple[np.ndarray, RioCRS, Any]:
    data_cfg = cfg.get("data", {})
    chunk_size = tuple(data_cfg.get("chunk_size", [512, 512]))
    ch, cw = int(chunk_size[0]), int(chunk_size[1])
    gsd = float(data_cfg.get("pixel_size_m", 0.5))
    override = data_cfg.get("override_epsg")
    override_epsg = int(override) if override is not None else None
    with laspy.open(las_path) as f:
        h = f.header
        x_min, x_max = float(h.x_min), float(h.x_max)
        y_min, y_max = float(h.y_min), float(h.y_max)
    tw = max(1, int(np.ceil((x_max - x_min) / gsd)))
    th = max(1, int(np.ceil((y_max - y_min) / gsd)))
    ref_crs = _las_to_rio_crs(h, override_epsg)
    num_classes = int(cfg.get("classes", {}).get("num_classes", 6))
    logits_sum = np.zeros((num_classes, th, tw), dtype=np.float32)
    weight = np.zeros((th, tw), dtype=np.float32)
    fp16 = cfg.get("training", {}).get("fp16", True)
    use_amp = fp16 and device.type == "cuda"
    try:
        from torch.amp import autocast
    except ImportError:
        from torch.cuda.amp import autocast

    for col0, row0, w_win, h_win in _windows(tw, th, cw, ch, overlap):
        west = x_min + col0 * gsd
        east = west + w_win * gsd
        north = y_max - row0 * gsd
        south = north - h_win * gsd
        transform = from_bounds(west, south, east, north, w_win, h_win)
        image = _stream_points_to_grid(
            las_path, transform, h_win, w_win, west, east, south, north
        )
        if w_win != cw or h_win != ch:
            try:
                import cv2

                image = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_LINEAR)
            except ImportError:
                from scipy.ndimage import zoom

                zf = (ch / h_win, cw / w_win, 1.0)
                image = zoom(image, zf, order=1)
        x = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
        with autocast(device_type=device.type, enabled=use_amp):
            pred = model(x)
        lo = torch.nn.functional.interpolate(
            pred, size=(h_win, w_win), mode="bilinear", align_corners=False
        )
        lo_np = lo.squeeze(0).float().cpu().numpy()
        rs = slice(row0, row0 + h_win)
        cs = slice(col0, col0 + w_win)
        logits_sum[:, rs, cs] += lo_np
        weight[rs, cs] += 1.0
    weight = np.maximum(weight, 1e-6)
    logits_sum /= weight[np.newaxis, :, :]
    pred_cls = np.argmax(logits_sum, axis=0).astype(np.uint8)
    transform_full = from_bounds(x_min, y_min, x_max, y_max, tw, th)
    return pred_cls, ref_crs, transform_full


def polygonize_to_geojson(
    mask: np.ndarray,
    transform: Any,
    crs: RioCRS,
    out_path: Path,
    class_names: List[str],
) -> None:
    feats: List[Dict[str, Any]] = []
    for geom, val in rio_shapes(mask, transform=transform):
        if int(val) == 0:
            continue
        cls_id = int(val)
        name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        g = shape(geom)
        if g.is_empty:
            continue
        feats.append(
            {
                "type": "Feature",
                "geometry": mapping(g),
                "properties": {"class": name, "class_id": cls_id},
            }
        )
    fc = {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {
                "name": (
                    f"urn:ogc:def:crs:EPSG::{crs.to_epsg()}"
                    if crs.to_epsg() is not None
                    else crs.to_wkt()
                )
            },
        },
        "features": feats,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fc, f, ensure_ascii=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", "-c", default="config.yaml")
    p.add_argument("--weights", "-w", required=True, help="path to .safetensors")
    p.add_argument("--las", "-l", required=True, type=Path)
    p.add_argument("--out", "-o", type=Path, default=Path("pred.geojson"))
    p.add_argument("--overlap", type=int, default=64)
    args = p.parse_args()
    cfg_path = Path(args.config).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg.setdefault("data", {})
    root_raw = str(data_cfg.get("root_dir", "."))
    data_cfg["root_dir"] = str(resolve_data_root(root_raw, cfg_path))
    dev_cfg = cfg.get("device", {})
    use_cuda = dev_cfg.get("use_cuda", True) and torch.cuda.is_available()
    gpu_id = dev_cfg.get("gpu_id", 0)
    device = torch.device(f"cuda:{gpu_id}" if use_cuda else "cpu")
    model = build_model(cfg).to(device)
    state = load_file(str(Path(args.weights)), device=device.type)
    model.load_state_dict(state)
    model.eval()
    mask, crs, transform = run_sliding(model, Path(args.las), cfg, device, args.overlap)
    names = cfg.get("classes", {}).get("names", [])
    polygonize_to_geojson(mask, transform, crs, args.out, names)


if __name__ == "__main__":
    main()
