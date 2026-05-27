from __future__ import annotations

import os
import queue
import subprocess
import threading
from pathlib import Path

from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import tkinter as tk
from tkinter import ttk

from gui_common import (
    DEFAULT_CFG,
    FINAL_ROOT,
    MAIN_PY,
    build_inference_command,
    build_inference_env,
    iter_input_files,
    subprocess_creationflags,
    validate_output_geojson,
)


class InferenceGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Экспедиция — инференс final_solution (разработка)")
        self.geometry("920x640")
        self.minsize(720, 480)

        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._msg_queue: queue.Queue[tuple[str, object]] = queue.Queue()

        self._build_ui()
        self.after(80, self._poll_queue)

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}
        outer = ttk.Frame(self, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(outer, text="Входной каталог:").grid(row=row, column=0, sticky="w", **pad)
        self.var_input = tk.StringVar()
        ent_in = ttk.Entry(outer, textvariable=self.var_input, width=72)
        ent_in.grid(row=row, column=1, sticky="ew", **pad)
        ttk.Button(outer, text="Обзор…", command=self._browse_input).grid(row=row, column=2, **pad)
        row += 1

        ttk.Label(outer, text="Выходной GeoJSON:").grid(row=row, column=0, sticky="w", **pad)
        self.var_output = tk.StringVar(value=str(Path.cwd() / "result.geojson"))
        ent_out = ttk.Entry(outer, textvariable=self.var_output, width=72)
        ent_out.grid(row=row, column=1, sticky="ew", **pad)
        ttk.Button(outer, text="Обзор…", command=self._browse_output).grid(row=row, column=2, **pad)
        row += 1

        ttk.Label(outer, text="Конфиг пайплайна (необязательно):").grid(row=row, column=0, sticky="nw", **pad)
        self.var_config = tk.StringVar(value=str(DEFAULT_CFG))
        ent_cfg = ttk.Entry(outer, textvariable=self.var_config, width=72)
        ent_cfg.grid(row=row, column=1, sticky="ew", **pad)
        ttk.Button(outer, text="Обзор…", command=self._browse_config).grid(row=row, column=2, **pad)
        row += 1

        dev_fr = ttk.LabelFrame(outer, text="Устройство", padding=6)
        dev_fr.grid(row=row, column=0, columnspan=3, sticky="ew", **pad)
        self.var_device = tk.StringVar(value="cuda")
        ttk.Radiobutton(
            dev_fr,
            text="CUDA (как torch при отсутствии INFERENCE_DEVICE=cpu)",
            variable=self.var_device,
            value="cuda",
        ).pack(anchor="w")
        ttk.Radiobutton(
            dev_fr,
            text="Принудительно CPU (INFERENCE_DEVICE=cpu; нужна установленная CUDA в main.py)",
            variable=self.var_device,
            value="cpu",
        ).pack(anchor="w")
        row += 1

        adv = ttk.LabelFrame(outer, text="Переменные окружения", padding=6)
        adv.grid(row=row, column=0, columnspan=3, sticky="ew", **pad)
        g = ttk.Frame(adv)
        g.pack(fill=tk.X)
        ttk.Label(g, text="INFERENCE_THREADS").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.var_threads = tk.StringVar(value=os.environ.get("INFERENCE_THREADS", "4"))
        ttk.Entry(g, textvariable=self.var_threads, width=12).grid(row=0, column=1, sticky="w")
        ttk.Label(g, text="INFERENCE_TIME_BUDGET_SEC (≤0 — без лимита)").grid(row=0, column=2, sticky="w", padx=(16, 8))
        self.var_budget = tk.StringVar(value=os.environ.get("INFERENCE_TIME_BUDGET_SEC", "1500"))
        ttk.Entry(g, textvariable=self.var_budget, width=12).grid(row=0, column=3, sticky="w")
        row += 1

        files_fr = ttk.LabelFrame(outer, text="Входные файлы (.tif/.tiff/.las/.laz)", padding=6)
        files_fr.grid(row=row, column=0, columnspan=3, sticky="nsew", **pad)
        outer.rowconfigure(row, weight=1)
        self.lbl_file_count = ttk.Label(files_fr, text="Файлов: —")
        self.lbl_file_count.pack(anchor="w")
        list_wrap = ttk.Frame(files_fr)
        list_wrap.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        scroll_y = ttk.Scrollbar(list_wrap)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.list_files = tk.Listbox(list_wrap, height=8, yscrollcommand=scroll_y.set, font=tkfont.Font(size=9))
        self.list_files.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_y.config(command=self.list_files.yview)
        ttk.Button(files_fr, text="Обновить список", command=self._refresh_file_list).pack(anchor="w", pady=(4, 0))
        row += 1

        btn_fr = ttk.Frame(outer)
        btn_fr.grid(row=row, column=0, columnspan=3, sticky="ew", **pad)
        self.btn_start = ttk.Button(btn_fr, text="Старт", command=self._start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_stop = ttk.Button(btn_fr, text="Остановить", command=self._stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 16))
        self.progress = ttk.Progressbar(btn_fr, mode="indeterminate", length=220)
        self.progress.pack(side=tk.LEFT, padx=(0, 16))
        self.lbl_status = ttk.Label(btn_fr, text="Готово.")
        self.lbl_status.pack(side=tk.LEFT)
        row += 1

        cuda_note = (
            "Пайплайн inference/main.py завершает работу, если torch.cuda.is_available() ложен "
            "(нужен установленный CUDA-сборник PyTorch)."
        )
        ttk.Label(outer, text=cuda_note, foreground="#444", wraplength=880, justify=tk.LEFT).grid(
            row=row, column=0, columnspan=3, sticky="w", **pad
        )
        row += 1

        log_fr = ttk.LabelFrame(outer, text="Лог", padding=4)
        log_fr.grid(row=row, column=0, columnspan=3, sticky="nsew", **pad)
        outer.rowconfigure(row, weight=2)
        outer.columnconfigure(1, weight=1)

        log_scroll = ttk.Scrollbar(log_fr)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        mono = tkfont.nametofont("TkFixedFont")
        self.txt_log = tk.Text(log_fr, height=14, wrap=tk.WORD, yscrollcommand=log_scroll.set, font=mono)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.config(command=self.txt_log.yview)

    def _browse_input(self) -> None:
        d = filedialog.askdirectory(title="Входной каталог")
        if d:
            self.var_input.set(d)

    def _browse_output(self) -> None:
        p = filedialog.asksaveasfilename(
            title="Выходной GeoJSON",
            defaultextension=".geojson",
            filetypes=[("GeoJSON", "*.geojson"), ("JSON", "*.json"), ("Все файлы", "*.*")],
        )
        if p:
            self.var_output.set(p)

    def _browse_config(self) -> None:
        p = filedialog.askopenfilename(
            title="pipeline.yaml",
            filetypes=[("YAML", "*.yaml *.yml"), ("Все файлы", "*.*")],
        )
        if p:
            self.var_config.set(p)

    def _refresh_file_list(self) -> None:
        raw = self.var_input.get().strip()
        self.list_files.delete(0, tk.END)
        if not raw:
            self.lbl_file_count.config(text="Файлов: укажите каталог")
            return
        p = Path(raw)
        if not p.is_dir():
            self.lbl_file_count.config(text="Файлов: каталог не найден")
            return
        files = iter_input_files(p)
        self.lbl_file_count.config(text=f"Файлов: {len(files)}")
        rel_base = p.resolve()
        for fp in files:
            try:
                disp = str(fp.resolve().relative_to(rel_base))
            except ValueError:
                disp = fp.name
            self.list_files.insert(tk.END, disp)

    def _append_log(self, line: str) -> None:
        self.txt_log.insert(tk.END, line)
        self.txt_log.see(tk.END)

    def _set_running(self, running: bool) -> None:
        if running:
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
            self.progress.start(12)
            self.lbl_status.config(text="Идёт инференс…")
        else:
            self.btn_start.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.DISABLED)
            self.progress.stop()

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            messagebox.showwarning("Занято", "Инференс уже выполняется.")
            return
        if not MAIN_PY.is_file():
            messagebox.showerror("Ошибка", f"Не найден entry point:\n{MAIN_PY}")
            return
        raw_in = self.var_input.get().strip()
        raw_out = self.var_output.get().strip()
        if not raw_in or not raw_out:
            messagebox.showerror("Ошибка", "Укажите входной каталог и выходной файл.")
            return
        input_dir = Path(raw_in).resolve()
        output_path = Path(raw_out).resolve()
        if not input_dir.is_dir():
            messagebox.showerror("Ошибка", f"Входной каталог не найден:\n{input_dir}")
            return
        cfg_raw = self.var_config.get().strip()
        cfg_path = Path(cfg_raw).resolve() if cfg_raw else None

        cmd = build_inference_command(input_dir, output_path, cfg_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        env = build_inference_env(
            threads=self.var_threads.get(),
            budget=self.var_budget.get(),
            device_cuda=self.var_device.get() == "cuda",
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
        self._append_log("Команда: " + subprocess.list2cmdline(cmd) + "\n")
        self._append_log(f"CWD: {FINAL_ROOT}\n")

        proc_ref = self._proc

        def reader() -> None:
            assert proc_ref.stdout is not None
            try:
                for line in proc_ref.stdout:
                    self._msg_queue.put(("log", line))
            except Exception as exc:
                self._msg_queue.put(("log", f"\n[Ошибка чтения потока] {exc}\n"))
            finally:
                try:
                    proc_ref.wait(timeout=3600)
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
            while True:
                kind, payload = self._msg_queue.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "done":
                    rc = int(payload)
                    self._on_infer_done(rc)
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)

    def _on_infer_done(self, returncode: int) -> None:
        self._proc = None
        self._set_running(False)
        out_path = Path(self.var_output.get().strip()).resolve()
        if returncode != 0:
            self.lbl_status.config(text=f"Завершено с кодом {returncode}.")
            messagebox.showerror("Инференс", f"Процесс завершился с кодом {returncode}.")
            return
        ok, msg = validate_output_geojson(out_path)
        if ok:
            self.lbl_status.config(text=f"Успешно. {msg}")
            messagebox.showinfo("Результат", msg)
        else:
            self.lbl_status.config(text=f"Проблема выхода: {msg}")
            messagebox.showwarning("GeoJSON", msg)


def main() -> None:
    app = InferenceGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
