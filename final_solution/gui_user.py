from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import tkinter as tk
from tkinter import ttk

from gui_common import (
    FINAL_ROOT,
    MAIN_PY,
    build_inference_command,
    build_inference_env,
    filter_geotiffs,
    iter_input_files,
    parse_processing_progress,
    subprocess_creationflags,
    validate_output_geojson,
)

try:
    import numpy as np
except ImportError:
    np = None


CLASS_PALETTE: dict[str, tuple[int, int, int]] = {
    "kurgany_tselye": (220, 80, 80),
    "kurgany_povrezhdennye": (255, 145, 0),
    "gorodishcha": (80, 180, 120),
    "fortifikatsii": (100, 100, 220),
    "arkhitektury": (200, 100, 200),
    "object_poly": (140, 140, 60),
    "finds_points": (240, 220, 50),
}


def apply_sv_theme(root: tk.Tk) -> bool:
    try:
        import sv_ttk

        sv_ttk.set_theme("light")
        return True
    except Exception:
        return False


def configure_ui_fonts(root: tk.Tk) -> None:
    try:
        fam = "Segoe UI" if sys.platform == "win32" else ""
        if fam:
            for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont"):
                f = tkfont.nametofont(name)
                sz = 11 if name == "TkHeadingFont" else 10
                f.configure(family=fam, size=sz)
        mono_fam = "Consolas" if sys.platform == "win32" else ""
        if mono_fam:
            mf = tkfont.nametofont("TkFixedFont")
            mf.configure(family=mono_fam, size=10)
    except Exception:
        pass


def class_rgb(class_name: object) -> tuple[int, int, int]:
    key = str(class_name) if class_name is not None else ""
    for suf in ("_Mag", "_Las", "_Li", "_Sat", "_Orto"):
        if key.endswith(suf):
            key = key[: -len(suf)]
            break
    return CLASS_PALETTE.get(key, (140, 160, 200))


def geojson_class_summary(features: list) -> str:
    ctr: Counter[str] = Counter()
    for feat in features:
        props = feat.get("properties") or {}
        ctr[str(props.get("class_name", "?"))] += 1
    parts = [f"{k}: {v}" for k, v in sorted(ctr.items(), key=lambda x: (-x[1], x[0]))]
    return "Классы: " + (", ".join(parts) if parts else "—")


def _transformer_epsg3857_to_raster_crs(crs_out: object) -> object:
    from pyproj import CRS as PyCRS
    from pyproj import Transformer

    src = PyCRS.from_epsg(3857)
    dst_candidates: list[object] = []

    try:
        code = crs_out.to_epsg()
    except Exception:
        code = None
    if code:
        try:
            dst_candidates.append(PyCRS.from_epsg(int(code)))
        except Exception:
            pass

    try:
        wkt = crs_out.to_wkt()
        if wkt:
            dst_candidates.append(PyCRS.from_wkt(wkt))
    except Exception:
        pass

    try:
        pr = crs_out.to_proj4()
        if pr:
            dst_candidates.append(PyCRS.from_string(pr))
    except Exception:
        pass

    try:
        s = crs_out.to_string()
        if s:
            dst_candidates.append(PyCRS.from_user_input(s))
    except Exception:
        pass

    try:
        dst_candidates.append(PyCRS.from_user_input(crs_out))
    except Exception:
        pass

    last_exc: BaseException | None = None
    for dst in dst_candidates:
        try:
            return Transformer.from_crs(src, dst, always_xy=True)
        except Exception as ex:
            last_exc = ex
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("CRS")


def normalize_rgb_stack(arr: object, indexes_len: int) -> object:
    if np is None:
        raise RuntimeError("numpy required for preview")
    stack = []
    for bi in range(indexes_len):
        band = arr[bi].astype("float32")
        finite = band[np.isfinite(band)]
        if finite.size == 0:
            stack.append(np.zeros(band.shape, dtype=np.uint8))
            continue
        lo, hi = np.percentile(finite, [2.0, 98.0])
        if hi <= lo:
            hi = float(lo + 1.0)
        g = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
        stack.append((g * 255.0).astype(np.uint8))
    if indexes_len == 1:
        u = stack[0]
        rgb = np.stack([u, u, u], axis=0)
    else:
        rgb = np.stack(stack[:3], axis=0)
    return np.transpose(rgb, (1, 2, 0))


def feature_row_label(fi: int, feat: dict) -> str:
    props = feat.get("properties") or {}
    cn = str(props.get("class_name", "?"))
    conf = props.get("confidence", "")
    rn = str(props.get("region_name", ""))
    line = f"{fi + 1}. {cn}"
    if isinstance(conf, (int, float)):
        line += f"  {conf:.4g}"
    elif conf != "" and conf is not None:
        line += f"  {conf}"
    if "fid" in props:
        fv = props.get("fid")
        if fv is not None and fv != "":
            if isinstance(fv, float) and fv.is_integer():
                line += f"  fid={int(fv)}"
            else:
                line += f"  fid={fv}"
    if rn:
        line += f"  ({rn})"
    return line[:240]


class PreviewPack:
    __slots__ = ("base_rgb", "labels", "drawables", "summary")

    def __init__(self, base_rgb: object, labels: list[str], drawables: list[object], summary: str) -> None:
        self.base_rgb = base_rgb
        self.labels = labels
        self.drawables = drawables
        self.summary = summary


def draw_preview_overlays(base_rgb: object, drawables: list[object], selected_idx: int | None) -> object:
    from PIL import Image, ImageDraw

    overlay = Image.new("RGBA", base_rgb.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    hi_outline = (255, 220, 40)

    for i, d in enumerate(drawables):
        if d is None:
            continue
        kind = d[0]
        clr = d[-1]
        is_sel = selected_idx is not None and i == selected_idx
        fill_a = 130 if is_sel else 70
        ow = 5 if is_sel else 2
        outline = hi_outline if is_sel else (max(0, clr[0] - 40), max(0, clr[1] - 40), max(0, clr[2] - 40))
        fill_rgba = (clr[0], clr[1], clr[2], fill_a)

        if kind == "point":
            c, r = d[1]
            rad = 9 if is_sel else 4
            draw.ellipse((c - rad, r - rad, c + rad + 1, r + rad + 1), fill=fill_rgba, outline=outline, width=ow)
        elif kind == "line":
            for chain in d[1]:
                if len(chain) < 2:
                    continue
                flat: list[int] = []
                for c, r in chain:
                    flat.extend((c, r))
                draw.line(flat, fill=outline, width=ow)
        else:
            rings = d[1]
            for ring_xy in rings:
                draw.polygon(ring_xy, outline=outline, fill=fill_rgba, width=ow)

    return Image.alpha_composite(base_rgb.convert("RGBA"), overlay).convert("RGB")


def shrink_preview_pack_if_needed(pack: PreviewPack, tk_max: int = 8192) -> None:
    try:
        from PIL import Image as PILImage
    except ImportError:
        return
    ow, oh = pack.base_rgb.size
    if ow <= tk_max and oh <= tk_max:
        return
    k = tk_max / max(ow, oh)
    nw = max(1, int(ow * k))
    nh = max(1, int(oh * k))
    try:
        resample = PILImage.Resampling.LANCZOS
    except AttributeError:
        resample = PILImage.LANCZOS
    pack.base_rgb = pack.base_rgb.resize((nw, nh), resample)
    for i, d in enumerate(pack.drawables):
        if d is None:
            continue
        if d[0] == "point":
            c, r = d[1]
            pack.drawables[i] = ("point", (int(c * k), int(r * k)), d[2])
        elif d[0] == "line":
            new_chains = []
            for chain in d[1]:
                new_chains.append([(int(x * k), int(y * k)) for x, y in chain])
            pack.drawables[i] = ("line", new_chains, d[2])
        else:
            new_rings = []
            for ring in d[1]:
                new_rings.append([(int(x * k), int(y * k)) for x, y in ring])
            pack.drawables[i] = ("poly", new_rings, d[2])


def prepare_preview_pack(
    raster_path: Path,
    geojson_path: Path,
    max_side: int = 1200,
) -> tuple[PreviewPack | None, str]:
    try:
        from PIL import Image
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import Affine
        from shapely.geometry import shape
        from shapely.ops import transform as shp_transform
    except Exception as e:
        return None, f"Не удалось загрузить библиотеки предпросмотра: {e}"

    if np is None:
        return None, "Для предпросмотра нужен пакет numpy."

    if not geojson_path.is_file():
        return None, "Файл результатов не найден."

    try:
        with open(geojson_path, encoding="utf-8") as f:
            gj = json.load(f)
    except json.JSONDecodeError as e:
        return None, f"GeoJSON не прочитан: {e}"

    feats = gj.get("features")
    if not isinstance(feats, list):
        return None, "Неверная структура GeoJSON."

    try:
        ds = rasterio.open(raster_path)
    except Exception as e:
        return None, f"Не удалось открыть растр: {e}"

    try:
        with ds:
            if ds.crs is None:
                return None, "У растра не указана CRS — предпросмотр недоступен."
            h0, w0 = ds.height, ds.width
            scale = min(max_side / max(h0, w0), 1.0)
            new_h = max(1, int(h0 * scale))
            new_w = max(1, int(w0 * scale))
            count = int(ds.count)
            if count >= 3:
                idx = [1, 2, 3]
            else:
                idx = [1]
            arr = ds.read(indexes=idx, out_shape=(len(idx), new_h, new_w), resampling=Resampling.average)
            aff = ds.transform * Affine.scale(w0 / new_w, h0 / new_h)
            crs_out = ds.crs

            rgb = normalize_rgb_stack(arr, len(idx))
            pil_base = Image.fromarray(rgb, mode="RGB")

            tr = None
            crs_fallback = ""
            try:
                tr = _transformer_epsg3857_to_raster_crs(crs_out)
            except Exception as e:
                try:
                    crs_note = crs_out.to_string()
                except Exception:
                    crs_note = str(crs_out)
                crs_fallback = (
                    "Векторы не наложены: результат сохранён в EPSG:3857, "
                    "а этот TIFF использует локальную систему координат (LOCAL_CS и т.п.) без связи с глобальной системой — "
                    "программно построить перепроекцию нельзя. Показан только растр; для совмещения используйте QGIS или исправьте привязку TIFF (EPSG). "
                    f"({e}) CRS: {crs_note}"
                )

            labels: list[str] = []
            drawables: list[object] = []
            drawn = 0

            def xy_pixels_from_geom(geom_obj):
                if tr is None:
                    return None
                g3857 = shape(geom_obj)
                if g3857.is_empty:
                    return None
                gr = shp_transform(tr.transform, g3857)
                if gr.is_empty:
                    return None
                gt = gr.geom_type
                out_xy = []
                if gt == "Polygon":
                    polys = [gr]
                elif gt == "MultiPolygon":
                    polys = list(gr.geoms)
                elif gt == "Point":
                    x, y = float(gr.x), float(gr.y)
                    rc = rasterio.transform.rowcol(aff, x, y)
                    r, c = int(rc[0]), int(rc[1])
                    r = max(0, min(new_h - 1, r))
                    c = max(0, min(new_w - 1, c))
                    return ("point", [(c, r)])
                elif gt == "LineString":
                    chain = []
                    for x, y in gr.coords:
                        rc = rasterio.transform.rowcol(aff, float(x), float(y))
                        r, c = int(rc[0]), int(rc[1])
                        r = max(0, min(new_h - 1, r))
                        c = max(0, min(new_w - 1, c))
                        chain.append((c, r))
                    return ("line", [chain]) if len(chain) >= 2 else None
                elif gt == "MultiLineString":
                    chains = []
                    for ls in gr.geoms:
                        ch = []
                        for x, y in ls.coords:
                            rc = rasterio.transform.rowcol(aff, float(x), float(y))
                            r, c = int(rc[0]), int(rc[1])
                            r = max(0, min(new_h - 1, r))
                            c = max(0, min(new_w - 1, c))
                            ch.append((c, r))
                        if len(ch) >= 2:
                            chains.append(ch)
                    return ("line", chains) if chains else None
                else:
                    return None
                for poly in polys:
                    if poly.is_empty:
                        continue
                    xs = []
                    ring = list(poly.exterior.coords)
                    for x, y in ring:
                        rc = rasterio.transform.rowcol(aff, float(x), float(y))
                        r, c = int(rc[0]), int(rc[1])
                        r = max(0, min(new_h - 1, r))
                        c = max(0, min(new_w - 1, c))
                        xs.append((c, r))
                    if len(xs) >= 3:
                        out_xy.append(xs)
                if not out_xy:
                    return None
                return ("poly", out_xy)

            for fi, feat in enumerate(feats):
                labels.append(feature_row_label(fi, feat))
                geom = feat.get("geometry")
                dr = None
                if geom and tr is not None:
                    parsed = xy_pixels_from_geom(geom)
                    if parsed:
                        kind, payload = parsed
                        clr = class_rgb((feat.get("properties") or {}).get("class_name"))
                        if kind == "point":
                            dr = ("point", payload[0], clr)
                            drawn += 1
                        elif kind == "line":
                            dr = ("line", payload, clr)
                            drawn += sum(1 for ch in payload if len(ch) >= 2)
                        else:
                            dr = ("poly", payload, clr)
                            drawn += len(payload)
                drawables.append(dr)

            summary = (
                f"Растр: {raster_path.name} ({new_w}×{new_h}). "
                f"Объектов GeoJSON: {len(feats)}, отрисовано на карте: {drawn}. "
                f"{geojson_class_summary(feats)}"
            )
            if crs_fallback:
                summary = crs_fallback + " " + summary
            if drawn == 0 and tr is not None:
                summary += (
                    " Контуры не попали в экран растра или тип геометрии не поддерживается "
                    "(полигоны, линии и точки)."
                )

            pack = PreviewPack(pil_base, labels, drawables, summary)
            shrink_preview_pack_if_needed(pack)
            return pack, summary
    except Exception as e:
        return None, f"Ошибка предпросмотра: {e}"


class ExpeditionGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        apply_sv_theme(self)
        configure_ui_fonts(self)

        self.title("Экспедиция — распознавание объектов")
        self.geometry("1040x720")
        self.minsize(880, 600)

        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._msg_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._progress_has_steps = False
        self._preview_photo: tk.PhotoImage | None = None
        self._last_geojson: Path | None = None
        self._raster_paths: list[Path] = []
        self._pv_pack: PreviewPack | None = None
        self._pv_selected: int | None = None
        self._pv_zoom = 1.0

        self._build_ui()
        self.after(80, self._poll_queue)

    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self, padding=(8, 8))
        self.notebook.pack(fill=tk.BOTH, expand=True)

        tab_main = ttk.Frame(self.notebook, padding=8)
        tab_log = ttk.Frame(self.notebook, padding=8)
        self.tab_preview = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab_main, text="Обработка")
        self.notebook.add(tab_log, text="Подробный журнал")
        self.notebook.add(self.tab_preview, text="Предпросмотр")
        tab_prev = self.tab_preview

        tab_main.columnconfigure(1, weight=1)
        tab_main.rowconfigure(5, weight=1)

        hint = (
            "Выберите папку, где лежат данные регионов (можно как на платформе: подпапки "
            "например «001_Регион» с файлами внутри).\n"
            "Поддерживаются файлы: GeoTIFF (.tif, .tiff), облака LiDAR (.las, .laz).\n"
            "После завершения результат сохраняется в указанный файл GeoJSON "
            "(координаты в системе «Веб-Меркатор», EPSG:3857)."
        )
        ttk.Label(tab_main, text=hint, wraplength=920, justify=tk.LEFT).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        ttk.Label(tab_main, text="Папка с данными").grid(row=1, column=0, sticky="nw", padx=(0, 8), pady=4)
        folder_fr = ttk.Frame(tab_main)
        folder_fr.grid(row=1, column=1, columnspan=2, sticky="ew", pady=4)
        folder_fr.columnconfigure(0, weight=1)
        self.var_folder = tk.StringVar()
        ttk.Entry(folder_fr, textvariable=self.var_folder).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(folder_fr, text="Выбрать папку…", command=self._browse_folder).grid(row=0, column=1)

        ttk.Label(tab_main, text="Куда сохранить результат").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=4)
        out_fr = ttk.Frame(tab_main)
        out_fr.grid(row=2, column=1, columnspan=2, sticky="ew", pady=4)
        out_fr.columnconfigure(0, weight=1)
        default_out = Path.home() / "Documents" / "expedition_result.geojson"
        self.var_output = tk.StringVar(value=str(default_out))
        ttk.Entry(out_fr, textvariable=self.var_output).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(out_fr, text="Обзор…", command=self._browse_output).grid(row=0, column=1)

        opt_fr = ttk.LabelFrame(tab_main, text="Дополнительно", padding=8)
        opt_fr.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 8))
        opt_fr.columnconfigure(1, weight=1)

        ttk.Label(opt_fr, text="Число потоков CPU").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.var_threads = tk.StringVar(value=os.environ.get("INFERENCE_THREADS", "4"))
        ttk.Entry(opt_fr, textvariable=self.var_threads, width=8).grid(row=0, column=1, sticky="w")

        ttk.Label(opt_fr, text="Лимит времени (сек), пусто или 0 — без ограничения").grid(
            row=1, column=0, sticky="w", padx=(0, 12), pady=(6, 0)
        )
        self.var_budget = tk.StringVar(value=os.environ.get("INFERENCE_TIME_BUDGET_SEC", "1500"))
        ttk.Entry(opt_fr, textvariable=self.var_budget, width=8).grid(row=1, column=1, sticky="w", pady=(6, 0))

        dev_fr = ttk.Frame(opt_fr)
        dev_fr.grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.var_accel = tk.StringVar(value="gpu")
        ttk.Radiobutton(
            dev_fr,
            text="Использовать видеокарту при возможности (быстрее)",
            variable=self.var_accel,
            value="gpu",
        ).pack(anchor="w")
        ttk.Radiobutton(
            dev_fr,
            text="Только процессор — меньше нагрузка на видеопамять "
            "(для PyTorch всё равно нужна установленная CUDA-среда)",
            variable=self.var_accel,
            value="cpu",
        ).pack(anchor="w")

        ttk.Label(
            opt_fr,
            text="Технически: INFERENCE_THREADS, INFERENCE_TIME_BUDGET_SEC, INFERENCE_DEVICE=cpu.",
            foreground="#555",
            wraplength=900,
            justify=tk.LEFT,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

        cuda_warn = (
            "Внимание: модуль распознавания запускается только если PyTorch видит CUDA "
            "(torch.cuda.is_available()). На ПК без поддержки CUDA нужна отдельная сборка PyTorch."
        )
        ttk.Label(tab_main, text=cuda_warn, foreground="#666", wraplength=920, justify=tk.LEFT).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(6, 6)
        )

        found_fr = ttk.LabelFrame(tab_main, text="Найденные файлы", padding=6)
        found_fr.grid(row=5, column=0, columnspan=3, sticky="nsew", pady=(0, 8))
        found_fr.rowconfigure(1, weight=1)
        found_fr.columnconfigure(0, weight=1)
        self.lbl_found = ttk.Label(found_fr, text="Файлов: —")
        self.lbl_found.grid(row=0, column=0, sticky="w")
        wrap_l = ttk.Frame(found_fr)
        wrap_l.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        sb_l = ttk.Scrollbar(wrap_l)
        sb_l.pack(side=tk.RIGHT, fill=tk.Y)
        self.list_files = tk.Listbox(wrap_l, height=7, yscrollcommand=sb_l.set)
        self.list_files.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb_l.config(command=self.list_files.yview)
        ttk.Button(found_fr, text="Обновить список файлов", command=self._refresh_files).grid(
            row=2, column=0, sticky="w", pady=(6, 0)
        )

        bar_fr = ttk.Frame(tab_main)
        bar_fr.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        bar_fr.columnconfigure(2, weight=1)
        self.btn_start = ttk.Button(bar_fr, text="Запустить распознавание", command=self._start)
        self.btn_start.grid(row=0, column=0, padx=(0, 8))
        self.btn_stop = ttk.Button(bar_fr, text="Остановить", command=self._stop, state=tk.DISABLED)
        self.btn_stop.grid(row=0, column=1, padx=(0, 16))
        self.progress = ttk.Progressbar(bar_fr, mode="indeterminate", length=280)
        self.progress.grid(row=0, column=2, sticky="ew", padx=(0, 12))
        self.lbl_progress = ttk.Label(bar_fr, text="Готово.")
        self.lbl_progress.grid(row=0, column=3, sticky="w")

        tab_log.rowconfigure(1, weight=1)
        tab_log.columnconfigure(0, weight=1)
        log_bar = ttk.Frame(tab_log)
        log_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Button(log_bar, text="Копировать журнал", command=self._copy_log_all).pack(side=tk.LEFT)
        ttk.Button(log_bar, text="Выделить всё", command=self._log_select_all).pack(side=tk.LEFT, padx=(8, 0))
        log_sb = ttk.Scrollbar(tab_log)
        log_sb.grid(row=1, column=1, sticky="ns")
        mono = tkfont.nametofont("TkFixedFont")
        self.txt_log = tk.Text(
            tab_log,
            wrap=tk.WORD,
            font=mono,
            yscrollcommand=log_sb.set,
            undo=False,
        )
        self.txt_log.grid(row=1, column=0, sticky="nsew")
        log_sb.config(command=self.txt_log.yview)
        self.txt_log.bind("<Control-a>", self._log_on_ctrl_a)
        self.txt_log.bind("<Control-A>", self._log_on_ctrl_a)
        self._log_menu = tk.Menu(self.txt_log, tearoff=0)
        self._log_menu.add_command(label="Копировать", command=self._copy_log_selection_or_all)
        self._log_menu.add_command(label="Выделить всё", command=self._log_select_all)
        self._log_menu.add_separator()
        self._log_menu.add_command(label="Копировать весь журнал", command=self._copy_log_all)
        self.txt_log.bind("<Button-3>", self._log_popup_menu)

        tab_prev.columnconfigure(0, weight=1)
        self.lbl_prev_stats = ttk.Label(tab_prev, text="Статистика появится после расчёта.", wraplength=960)
        self.lbl_prev_stats.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.var_preview_geojson = tk.StringVar()
        top_prev = ttk.Frame(tab_prev)
        top_prev.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        top_prev.columnconfigure(1, weight=1)

        ttk.Label(top_prev, text="Растр для подложки").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.var_raster_pick = tk.StringVar()
        self.combo_raster = ttk.Combobox(top_prev, textvariable=self.var_raster_pick, width=62, state="readonly")
        self.combo_raster.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(top_prev, text="Обновить предпросмотр", command=self._refresh_preview).grid(row=0, column=2)

        ttk.Label(top_prev, text="GeoJSON для карты").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(8, 0))
        ttk.Entry(top_prev, textvariable=self.var_preview_geojson).grid(row=1, column=1, sticky="ew", padx=(0, 8), pady=(8, 0))
        gj_btns = ttk.Frame(top_prev)
        gj_btns.grid(row=1, column=2, sticky="w", pady=(8, 0))
        ttk.Button(gj_btns, text="Открыть…", command=self._browse_preview_geojson).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(gj_btns, text="К результату", command=self._reset_preview_geojson_override).pack(side=tk.LEFT)

        ttk.Label(
            tab_prev,
            text="Если путь к GeoJSON пуст, на карте используется файл результата с вкладки «Обработка».",
            foreground="#555",
            wraplength=920,
            justify=tk.LEFT,
        ).grid(row=2, column=0, sticky="w", pady=(0, 6))

        mid_fr = ttk.Frame(tab_prev)
        mid_fr.grid(row=3, column=0, sticky="nsew", pady=(0, 4))
        mid_fr.columnconfigure(1, weight=1)
        mid_fr.rowconfigure(0, weight=1)

        obj_fr = ttk.LabelFrame(mid_fr, text="Объекты", padding=4)
        obj_fr.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        obj_fr.rowconfigure(0, weight=1)
        obj_fr.columnconfigure(0, weight=1)
        obj_sb = ttk.Scrollbar(obj_fr)
        obj_sb.grid(row=0, column=1, sticky="ns")
        self.list_preview_objs = tk.Listbox(obj_fr, width=42, height=14, yscrollcommand=obj_sb.set)
        self.list_preview_objs.grid(row=0, column=0, sticky="nsew")
        obj_sb.config(command=self.list_preview_objs.yview)
        self.list_preview_objs.bind("<<ListboxSelect>>", lambda _e: self._on_preview_object_select())

        canvas_fr = ttk.Frame(mid_fr)
        canvas_fr.grid(row=0, column=1, sticky="nsew")
        canvas_fr.rowconfigure(0, weight=1)
        canvas_fr.columnconfigure(0, weight=1)
        cv_sb_y = ttk.Scrollbar(canvas_fr, orient=tk.VERTICAL)
        cv_sb_x = ttk.Scrollbar(canvas_fr, orient=tk.HORIZONTAL)
        self.canvas_prev = tk.Canvas(canvas_fr, bg="#2d2d2d", highlightthickness=0)
        self.canvas_prev.grid(row=0, column=0, sticky="nsew")
        cv_sb_y.grid(row=0, column=1, sticky="ns")
        cv_sb_x.grid(row=1, column=0, sticky="ew")
        self.canvas_prev.config(yscrollcommand=cv_sb_y.set, xscrollcommand=cv_sb_x.set)
        cv_sb_y.config(command=self.canvas_prev.yview)
        cv_sb_x.config(command=self.canvas_prev.xview)

        self.canvas_prev.bind("<Control-MouseWheel>", self._on_preview_wheel_ctrl)
        self.canvas_prev.bind("<Control-Button-4>", self._on_preview_wheel_ctrl)
        self.canvas_prev.bind("<Control-Button-5>", self._on_preview_wheel_ctrl)

        self.lbl_legend = ttk.Label(tab_prev, text="", wraplength=960, justify=tk.LEFT)
        self.lbl_legend.grid(row=4, column=0, sticky="w", pady=(8, 0))

        leg_txt = "Цвета классов: " + ", ".join(f"{k}" for k in sorted(CLASS_PALETTE.keys()))
        ttk.Label(tab_prev, text=leg_txt, foreground="#444", wraplength=960, justify=tk.LEFT).grid(
            row=5, column=0, sticky="w", pady=(4, 0)
        )

        tab_prev.rowconfigure(3, weight=1)

    def _browse_folder(self) -> None:
        d = filedialog.askdirectory(title="Папка с данными")
        if d:
            self.var_folder.set(d)
            self._refresh_files()

    def _browse_output(self) -> None:
        p = filedialog.asksaveasfilename(
            title="Сохранить результат как GeoJSON",
            defaultextension=".geojson",
            filetypes=[("GeoJSON", "*.geojson"), ("JSON", "*.json"), ("Все файлы", "*.*")],
        )
        if p:
            self.var_output.set(p)

    def _browse_preview_geojson(self) -> None:
        p = filedialog.askopenfilename(
            title="GeoJSON для предпросмотра на карте",
            filetypes=[("GeoJSON", "*.geojson"), ("JSON", "*.json"), ("Все файлы", "*.*")],
        )
        if p:
            self.var_preview_geojson.set(p)
            self._refresh_preview()

    def _reset_preview_geojson_override(self) -> None:
        self.var_preview_geojson.set("")
        self._refresh_preview()

    def _effective_preview_geojson_path(self) -> Path:
        raw = self.var_preview_geojson.get().strip()
        if raw:
            return Path(raw).resolve()
        if self._last_geojson is not None:
            return Path(self._last_geojson).resolve()
        return Path(self.var_output.get().strip()).resolve()

    def _refresh_files(self) -> None:
        raw = self.var_folder.get().strip()
        self.list_files.delete(0, tk.END)
        self._raster_paths = []
        self.combo_raster.set("")
        self.combo_raster.configure(values=[])
        if not raw:
            self.lbl_found.config(text="Файлов: выберите папку")
            return
        p = Path(raw)
        if not p.is_dir():
            self.lbl_found.config(text="Файлов: папка не найдена")
            return
        files = iter_input_files(p)
        rasters = filter_geotiffs(files)
        self._raster_paths = rasters
        self.lbl_found.config(text=f"Файлов подходящих: {len(files)} (растров GeoTIFF: {len(rasters)})")
        base = p.resolve()
        for fp in files[:500]:
            try:
                disp = str(fp.resolve().relative_to(base))
            except ValueError:
                disp = fp.name
            self.list_files.insert(tk.END, disp)
        if len(files) > 500:
            self.list_files.insert(tk.END, f"… и ещё {len(files) - 500} файлов")

        items = []
        for rp in rasters[:200]:
            try:
                items.append(str(rp.resolve().relative_to(base)))
            except ValueError:
                items.append(rp.name)
        self.combo_raster.configure(values=items)
        if items:
            self.combo_raster.current(0)
            self.var_raster_pick.set(items[0])

    def _append_log(self, line: str) -> None:
        self.txt_log.insert(tk.END, line)
        self.txt_log.see(tk.END)

    def _copy_log_all(self) -> None:
        text = self.txt_log.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()

    def _copy_log_selection_or_all(self) -> None:
        try:
            if self.txt_log.tag_ranges(tk.SEL):
                text = self.txt_log.get(tk.SEL_FIRST, tk.SEL_LAST)
            else:
                text = self.txt_log.get("1.0", "end-1c")
        except tk.TclError:
            text = self.txt_log.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()

    def _log_select_all(self, _event: object | None = None) -> str | None:
        self.txt_log.tag_remove(tk.SEL, "1.0", tk.END)
        self.txt_log.tag_add(tk.SEL, "1.0", tk.END)
        self.txt_log.mark_set(tk.INSERT, tk.END)
        self.txt_log.see(tk.END)
        return "break"

    def _log_on_ctrl_a(self, _event: object) -> str | None:
        return self._log_select_all()

    def _log_popup_menu(self, event: object) -> None:
        try:
            self._log_menu.tk_popup(int(getattr(event, "x_root", 0)), int(getattr(event, "y_root", 0)))
        finally:
            try:
                self._log_menu.grab_release()
            except tk.TclError:
                pass

    def _set_running(self, running: bool) -> None:
        if running:
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
            self._progress_has_steps = False
            self.progress.config(mode="indeterminate")
            self.progress.start(10)
            self.lbl_progress.config(text="Выполняется распознавание…")
        else:
            self.btn_start.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.DISABLED)
            self.progress.stop()

    def _apply_progress_line(self, line: str) -> None:
        parsed = parse_processing_progress(line)
        if not parsed:
            return
        i, n = parsed
        if n <= 0:
            return
        if not self._progress_has_steps:
            self.progress.stop()
            self.progress.config(mode="determinate", maximum=n, value=i)
            self._progress_has_steps = True
        else:
            cur_max = int(self.progress.cget("maximum") or n)
            if n > cur_max:
                self.progress.config(maximum=n)
            self.progress.config(value=min(i, int(self.progress.cget("maximum"))))
        self.lbl_progress.config(text=f"Файл {i} из {n}")

    def _reset_progress_idle(self) -> None:
        self._progress_has_steps = False
        self.progress.stop()
        self.progress.config(mode="indeterminate", value=0)

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            messagebox.showwarning("Занято", "Распознавание уже выполняется.")
            return
        if not MAIN_PY.is_file():
            messagebox.showerror("Ошибка", f"Не найден модуль распознавания:\n{MAIN_PY}")
            return
        raw_in = self.var_folder.get().strip()
        raw_out = self.var_output.get().strip()
        if not raw_in:
            messagebox.showerror("Ошибка", "Укажите папку с данными.")
            return
        if not raw_out:
            messagebox.showerror("Ошибка", "Укажите файл для сохранения результата.")
            return
        input_dir = Path(raw_in).resolve()
        output_path = Path(raw_out).resolve()
        if not input_dir.is_dir():
            messagebox.showerror("Ошибка", "Папка с данными не найдена.")
            return

        cmd = build_inference_command(input_dir, output_path, None)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        env = build_inference_env(
            threads=self.var_threads.get(),
            budget=self.var_budget.get(),
            device_cuda=self.var_accel.get() == "gpu",
        )

        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(FINAL_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess_creationflags(),
            )
        except OSError as e:
            messagebox.showerror("Ошибка запуска", str(e))
            self._proc = None
            return

        self._set_running(True)
        self._append_log("\n" + "=" * 50 + "\n")
        self._append_log(subprocess.list2cmdline(cmd) + "\n")

        proc_ref = self._proc

        def reader() -> None:
            assert proc_ref.stdout is not None
            try:
                for line in proc_ref.stdout:
                    self._msg_queue.put(("log", line))
                    if parse_processing_progress(line):
                        self._msg_queue.put(("prog", line))
            except Exception as exc:
                self._msg_queue.put(("log", f"\n[Ошибка чтения потока] {exc}\n"))
            finally:
                try:
                    proc_ref.wait(timeout=86400)
                except subprocess.TimeoutExpired:
                    pass
                rc = proc_ref.returncode if proc_ref.returncode is not None else -1
                self._msg_queue.put(("done", rc))

        self._reader_thread = threading.Thread(target=reader, daemon=True)
        self._reader_thread.start()

    def _stop(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        try:
            self._proc.terminate()
        except OSError:
            pass

    def _poll_queue(self) -> None:
        try:
            try:
                while True:
                    kind, payload = self._msg_queue.get_nowait()
                    if kind == "log":
                        self._append_log(str(payload))
                    elif kind == "prog":
                        self._apply_progress_line(str(payload))
                    elif kind == "done":
                        self._on_done(int(payload))
            except queue.Empty:
                pass
        finally:
            self.after(80, self._poll_queue)

    def _on_done(self, returncode: int) -> None:
        self._proc = None
        self.progress.stop()
        out_path = Path(self.var_output.get().strip()).resolve()
        self._last_geojson = out_path

        if self._progress_has_steps:
            try:
                m = int(self.progress.cget("maximum"))
                if returncode == 0:
                    self.progress.config(value=m)
                self.progress.config(mode="determinate")
            except tk.TclError:
                pass
        else:
            self._reset_progress_idle()

        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

        if returncode != 0:
            self._reset_progress_idle()
            self.lbl_progress.config(text=f"Остановлено или ошибка (код {returncode}).")
            messagebox.showerror("Распознавание", f"Процесс завершился с кодом {returncode}. Подробности — во вкладке «Журнал».")
            return

        ok, msg = validate_output_geojson(out_path)
        if ok:
            self.lbl_progress.config(text="Готово. " + msg.split(".")[0][:120])
            try:
                self._refresh_preview_after_result()
            except Exception as ex:
                messagebox.showerror("Предпросмотр", str(ex))
            try:
                self.notebook.select(self.tab_preview)
            except tk.TclError:
                pass
            self.after(150, lambda m=msg: messagebox.showinfo("Готово", m))
        else:
            self.lbl_progress.config(text="Проблема с файлом результата.")
            messagebox.showwarning("Результат", msg)

    def _resolve_raster_path(self) -> Path | None:
        sel = self.var_raster_pick.get().strip()
        base = self.var_folder.get().strip()
        if not sel or not base:
            return None
        p = Path(base).resolve() / sel
        if p.is_file():
            return p
        return None

    def _refresh_preview_after_result(self) -> None:
        gj = self._last_geojson
        if not gj or not gj.is_file():
            return
        try:
            with open(gj, encoding="utf-8") as f:
                data = json.load(f)
            feats = data.get("features")
            if isinstance(feats, list):
                self.lbl_prev_stats.config(text=geojson_class_summary(feats))
        except Exception:
            pass
        self._refresh_preview()

    def _on_preview_wheel_ctrl(self, event: object) -> None:
        if self._pv_pack is None:
            return
        mx = self.canvas_prev.canvasx(event.x)
        my = self.canvas_prev.canvasy(event.y)
        oz = self._pv_zoom
        if oz <= 0:
            oz = 1.0
        base_mx = mx / oz
        base_my = my / oz

        nz = oz
        if sys.platform == "win32":
            d = getattr(event, "delta", 0)
            if d == 0:
                return
            nz = oz * (1.12 if d > 0 else 1 / 1.12)
        elif getattr(event, "num", 0) == 4:
            nz = oz * 1.12
        elif getattr(event, "num", 0) == 5:
            nz = oz / 1.12
        else:
            d = getattr(event, "delta", 0)
            if d > 0:
                nz = oz * 1.12
            elif d < 0:
                nz = oz / 1.12
            else:
                return

        nz = max(0.15, min(12.0, nz))
        self._pv_zoom = nz
        self._render_preview_photo(
            zoom_wheel_event=event,
            zoom_base_mx=base_mx,
            zoom_base_my=base_my,
        )

    def _render_preview_photo(
        self,
        *,
        preserve_scroll: bool = False,
        zoom_wheel_event: object | None = None,
        zoom_base_mx: float | None = None,
        zoom_base_my: float | None = None,
    ) -> None:
        if self._pv_pack is None:
            self.canvas_prev.delete("all")
            self._preview_photo = None
            return

        sx_v = sy_v = 0.0
        if preserve_scroll:
            sx_v = float(self.canvas_prev.xview()[0])
            sy_v = float(self.canvas_prev.yview()[0])

        try:
            from PIL import Image as PILImage
            from PIL import ImageTk

            base_img = draw_preview_overlays(
                self._pv_pack.base_rgb, self._pv_pack.drawables, self._pv_selected
            )
            iw, ih = int(base_img.width), int(base_img.height)
            if iw <= 0 or ih <= 0:
                return

            zw = max(1, int(round(iw * self._pv_zoom)))
            zh = max(1, int(round(ih * self._pv_zoom)))

            try:
                resample = PILImage.Resampling.LANCZOS
            except AttributeError:
                resample = PILImage.LANCZOS

            if zw != iw or zh != ih:
                disp_img = base_img.resize((zw, zh), resample)
            else:
                disp_img = base_img

            self._preview_photo = ImageTk.PhotoImage(disp_img)
            self.canvas_prev.delete("all")
            self.canvas_prev.config(scrollregion=(0, 0, disp_img.width, disp_img.height))
            self.canvas_prev.create_image(0, 0, anchor=tk.NW, image=self._preview_photo)

            self.canvas_prev.update_idletasks()
            cw = max(1, self.canvas_prev.winfo_width())
            ch = max(1, self.canvas_prev.winfo_height())
            nw = disp_img.width
            nh = disp_img.height

            if zoom_wheel_event is not None and zoom_base_mx is not None and zoom_base_my is not None:
                tcx = (zoom_base_mx / iw) * nw
                tcy = (zoom_base_my / ih) * nh
                wx = int(getattr(zoom_wheel_event, "x", 0))
                wy = int(getattr(zoom_wheel_event, "y", 0))
                if nw > cw:
                    frac_x = (tcx - wx) / max(1, nw - cw)
                    self.canvas_prev.xview_moveto(max(0.0, min(1.0, frac_x)))
                else:
                    self.canvas_prev.xview_moveto(0.0)
                if nh > ch:
                    frac_y = (tcy - wy) / max(1, nh - ch)
                    self.canvas_prev.yview_moveto(max(0.0, min(1.0, frac_y)))
                else:
                    self.canvas_prev.yview_moveto(0.0)
            elif preserve_scroll:
                self.canvas_prev.xview_moveto(sx_v)
                self.canvas_prev.yview_moveto(sy_v)

        except ImportError:
            messagebox.showerror("Ошибка", "Установите пакет Pillow для предпросмотра.")
        except tk.TclError as ex:
            messagebox.showerror("Предпросмотр", str(ex))
        except Exception as ex:
            messagebox.showerror("Предпросмотр", str(ex))

    def _scroll_canvas_to_selection(self) -> None:
        pack = self._pv_pack
        if pack is None or self._pv_selected is None:
            return
        idx = self._pv_selected
        if idx < 0 or idx >= len(pack.drawables):
            return
        d = pack.drawables[idx]
        if d is None:
            return
        iw, ih = pack.base_rgb.size
        if iw <= 0 or ih <= 0:
            return
        zw = max(1, int(round(iw * self._pv_zoom)))
        zh = max(1, int(round(ih * self._pv_zoom)))

        if d[0] == "point":
            c, r = d[1]
            tcx = (c / iw) * zw
            tcy = (r / ih) * zh
        elif d[0] == "line":
            xs: list[float] = []
            ys: list[float] = []
            for chain in d[1]:
                for x, y in chain:
                    xs.append(float(x))
                    ys.append(float(y))
            if not xs:
                return
            tcx = ((min(xs) + max(xs)) / 2 / iw) * zw
            tcy = ((min(ys) + max(ys)) / 2 / ih) * zh
        else:
            xs: list[float] = []
            ys: list[float] = []
            for ring in d[1]:
                for x, y in ring:
                    xs.append(float(x))
                    ys.append(float(y))
            if not xs:
                return
            tcx = ((min(xs) + max(xs)) / 2 / iw) * zw
            tcy = ((min(ys) + max(ys)) / 2 / ih) * zh

        self.canvas_prev.update_idletasks()
        cw = max(1, self.canvas_prev.winfo_width())
        ch = max(1, self.canvas_prev.winfo_height())

        if zw > cw:
            frac_x = (tcx - cw / 2) / max(1, zw - cw)
            self.canvas_prev.xview_moveto(max(0.0, min(1.0, frac_x)))
        else:
            self.canvas_prev.xview_moveto(0.0)

        if zh > ch:
            frac_y = (tcy - ch / 2) / max(1, zh - ch)
            self.canvas_prev.yview_moveto(max(0.0, min(1.0, frac_y)))
        else:
            self.canvas_prev.yview_moveto(0.0)

    def _on_preview_object_select(self, _event: object | None = None) -> None:
        sel = self.list_preview_objs.curselection()
        if not sel:
            self._pv_selected = None
        else:
            self._pv_selected = int(sel[0])
        self._render_preview_photo(preserve_scroll=True)
        if self._pv_selected is not None:
            self.after_idle(self._scroll_canvas_to_selection)

    def _refresh_preview(self) -> None:
        gj = self._effective_preview_geojson_path()

        self._pv_pack = None
        self._pv_selected = None
        self._pv_zoom = 1.0
        self.list_preview_objs.delete(0, tk.END)

        if not gj.is_file():
            hint = (
                "Файл GeoJSON не найден: выберите файл кнопкой «Открыть…» "
                "или укажите путь к результату на вкладке «Обработка» и выполните распознавание."
            )
            messagebox.showinfo("Предпросмотр", hint)
            return

        feats: list = []
        try:
            with open(gj, encoding="utf-8") as f:
                data = json.load(f)
            feats = data.get("features")
            if not isinstance(feats, list):
                feats = []
        except Exception:
            feats = []

        if feats:
            self.lbl_prev_stats.config(text=f"{geojson_class_summary(feats)} (объектов {len(feats)})")

        rasters = self._raster_paths
        if not rasters:
            self.canvas_prev.delete("all")
            self._preview_photo = None
            self.lbl_legend.config(text="")
            for fi, feat in enumerate(feats):
                self.list_preview_objs.insert(tk.END, feature_row_label(fi, feat))
            messagebox.showinfo(
                "Предпросмотр",
                "В выбранной папке нет файлов GeoTIFF (.tif / .tiff). "
                "Наложение результата на карту доступно только при наличии растров.",
            )
            if feats:
                self.lbl_prev_stats.config(text=f"{geojson_class_summary(feats)} (объектов {len(feats)})")
            return

        rp = self._resolve_raster_path()
        if rp is None:
            rp = rasters[0]

        try:
            pack, info = prepare_preview_pack(rp, gj)
        except Exception as ex:
            messagebox.showerror("Предпросмотр", str(ex))
            for fi, feat in enumerate(feats):
                self.list_preview_objs.insert(tk.END, feature_row_label(fi, feat))
            return

        self.lbl_legend.config(text=info)

        if pack is None:
            messagebox.showwarning("Предпросмотр", info)
            for fi, feat in enumerate(feats):
                self.list_preview_objs.insert(tk.END, feature_row_label(fi, feat))
            self.canvas_prev.delete("all")
            self._preview_photo = None
            return

        self._pv_pack = pack
        for lb in pack.labels:
            self.list_preview_objs.insert(tk.END, lb)

        self._render_preview_photo()


def main() -> None:
    app = ExpeditionGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
