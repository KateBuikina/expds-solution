from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.features import shapes as rio_shapes
from rasterio.windows import Window
from safetensors.torch import load_file
from shapely.geometry import mapping, shape

from model import build_model
from my_utils.file_scanner import LiHillshadeGroup, hillshade_group_from_anchor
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


def _read_stack_window(
    group: LiHillshadeGroup,
    window: Window,
) -> np.ndarray:
    bands: List[np.ndarray] = []
    ref_shape: Optional[Tuple[int, ...]] = None
    for p in (group.c_path, group.ch_path, group.g_path, group.i_path):
        with rasterio.open(p) as src:
            arr = src.read(1, window=window).astype(np.float32)
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            raise ValueError(f"{p.name}: окно {arr.shape} != {ref_shape}")
        bands.append(arr)
    image = np.stack(bands, axis=-1)
    vmin = image.min(axis=(0, 1), keepdims=True)
    vmax = image.max(axis=(0, 1), keepdims=True)
    denom = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
    return (image - vmin) / denom


@torch.no_grad()
def run_sliding(
    model: torch.nn.Module,
    group: LiHillshadeGroup,
    cfg: dict,
    device: torch.device,
    overlap: int,
) -> Tuple[np.ndarray, RioCRS, Any]:
    data_cfg = cfg.get("data", {})
    chunk_size = tuple(data_cfg.get("chunk_size", [512, 512]))
    ch, cw = int(chunk_size[0]), int(chunk_size[1])
    with rasterio.open(group.c_path) as src:
        transform_full = src.transform
        ref_crs = src.crs
        th, tw = src.height, src.width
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
        win = Window(col0, row0, w_win, h_win)
        image = _read_stack_window(group, win)
        if w_win != cw or h_win != ch:
            try:
                import cv2

                image = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_LINEAR)
            except ImportError:
                from scipy.ndimage import zoom

                image = zoom(image, (ch / h_win, cw / w_win, 1.0), order=1)
        x = (
            torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32))
            .unsqueeze(0)
            .to(device)
        )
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
    crs_name: str
    if crs is not None and crs.to_epsg() is not None:
        crs_name = f"urn:ogc:def:crs:EPSG::{crs.to_epsg()}"
    elif crs is not None:
        crs_name = crs.to_wkt()
    else:
        crs_name = "EPSG:4326"
    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs_name}},
        "features": feats,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fc, f, ensure_ascii=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", "-c", default="config.yaml")
    p.add_argument("--weights", "-w", required=True)
    p.add_argument(
        "--c",
        "-C",
        dest="c_path",
        required=True,
        type=Path,
        help="опорный *_c.tif (рядом _ch, _g, _i)",
    )
    p.add_argument("--out", "-o", type=Path, default=Path("pred.geojson"))
    p.add_argument("--overlap", type=int, default=64)
    args = p.parse_args()
    cfg_path = Path(args.config).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg.setdefault("data", {})
    root_raw = str(data_cfg.get("root_dir", "."))
    data_cfg["root_dir"] = str(resolve_data_root(root_raw, cfg_path))
    grp = hillshade_group_from_anchor(args.c_path)
    if grp is None:
        raise SystemExit(
            f"Нет полной четвёрки _c/_ch/_g/_i для {args.c_path}"
        )
    dev_cfg = cfg.get("device", {})
    use_cuda = dev_cfg.get("use_cuda", True) and torch.cuda.is_available()
    gpu_id = dev_cfg.get("gpu_id", 0)
    device = torch.device(f"cuda:{gpu_id}" if use_cuda else "cpu")
    model = build_model(cfg).to(device)
    state = load_file(str(Path(args.weights)), device=device.type)
    model.load_state_dict(state)
    model.eval()
    mask, crs, transform = run_sliding(model, grp, cfg, device, args.overlap)
    names = cfg.get("classes", {}).get("names", [])
    if crs is None:
        crs = RioCRS.from_epsg(4326)
    polygonize_to_geojson(mask, transform, crs, args.out, names)


if __name__ == "__main__":
    main()
