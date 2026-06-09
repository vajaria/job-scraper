from __future__ import annotations

import threading
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk

from utils import DetectionConfig, frame_to_photoimage, safe_float, safe_int


@dataclass
class DetectionResult:
    found: bool
    mask: np.ndarray
    cx: int
    cy: int
    x: int
    y: int
    w: int
    h: int
    score: float = 0.0


class DetectionEngine:
    """Laser dot detector used by the tuning and tracking pages."""

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self.config = config or DetectionConfig()

    @staticmethod
    def _find_best_blob(mask: np.ndarray, area_min: float, area_max: float) -> Tuple[bool, int, int, int, int, int, int, float]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, -1, -1, -1, -1, -1, -1, 0.0

        best = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(best))
        if not (area_min < area < area_max):
            return False, -1, -1, -1, -1, -1, -1, 0.0

        x, y, w, h = cv2.boundingRect(best)
        cx = x + w // 2
        cy = y + h // 2
        return True, cx, cy, x, y, w, h, area

    def _detect_diff(self, frame: np.ndarray) -> DetectionResult:
        cfg = self.config
        blur_ksize = max(1, int(cfg.blur_ksize))
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        blurred = cv2.GaussianBlur(frame, (blur_ksize, blur_ksize), 0) if blur_ksize > 1 else frame
        img = blurred.astype(np.float32)
        b, g, r = cv2.split(img)

        color = cfg.color.lower()
        if color == "red":
            d = 2 * r - g - b
            bright = r >= float(cfg.min_abs_brightness)
        elif color == "green":
            d = 2 * g - r - b
            bright = g >= float(cfg.min_abs_brightness)
        elif color == "blue":
            d = 2 * b - r - g
            bright = b >= float(cfg.min_abs_brightness)
        else:
            raise ValueError("color must be red, green, or blue")

        d_norm = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        max_val = int(d_norm.max())
        if max_val <= 0:
            return DetectionResult(False, np.zeros_like(d_norm), -1, -1, -1, -1, -1, -1, 0.0)

        thr = int((float(cfg.thresh_percent) / 100.0) * max_val)
        thr = max(0, min(255, thr))
        mask = (d_norm >= thr).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, (bright.astype(np.uint8) * 255).astype(np.uint8))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        found, cx, cy, x, y, w, h, score = self._find_best_blob(mask, cfg.area_min, cfg.area_max)
        return DetectionResult(found, mask, cx, cy, x, y, w, h, score)

    def _detect_hsv(self, frame: np.ndarray) -> DetectionResult:
        cfg = self.config
        blur_ksize = max(1, int(cfg.blur_ksize))
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        blurred = cv2.GaussianBlur(frame, (blur_ksize, blur_ksize), 0) if blur_ksize > 1 else frame
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        color = cfg.color.lower()

        if color == "red":
            mask1 = cv2.inRange(hsv, np.array([0, 120, 150]), np.array([15, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([170, 120, 150]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(mask1, mask2)
        elif color == "green":
            mask = cv2.inRange(hsv, np.array([35, 100, 120]), np.array([95, 255, 255]))
        elif color == "blue":
            mask = cv2.inRange(hsv, np.array([95, 100, 120]), np.array([140, 255, 255]))
        else:
            raise ValueError("color must be red, green, or blue")

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)
        found, cx, cy, x, y, w, h, score = self._find_best_blob(mask, cfg.area_min, cfg.area_max)
        return DetectionResult(found, mask, cx, cy, x, y, w, h, score)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        method = self.config.method.lower()
        if method == "diff":
            return self._detect_diff(frame)
        if method == "hsv":
            return self._detect_hsv(frame)
        raise ValueError("method must be 'diff' or 'hsv'")

    @staticmethod
    def overlay(frame: np.ndarray, result: DetectionResult, color: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
        view = frame.copy()
        if not result.found:
            return view
        cv2.rectangle(view, (result.x, result.y), (result.x + result.w, result.y + result.h), color, 2)
        cv2.circle(view, (result.cx, result.cy), 3, color, -1)
        cv2.putText(view, f"({result.cx}, {result.cy})", (result.x, max(0, result.y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return view


class DetectionTunerFrame(ttk.Frame):
    """Live preview and controls for tuning the laser detector."""

    def __init__(
        self,
        master,
        frame_provider: Callable[[], Optional[np.ndarray]],
        config: Optional[DetectionConfig] = None,
        on_change: Optional[Callable[[DetectionConfig], None]] = None,
        *args,
        **kwargs,
    ):
        super().__init__(master, *args, **kwargs)
        self.frame_provider = frame_provider
        self.on_change = on_change
        self.config = config or DetectionConfig()
        self.engine = DetectionEngine(self.config)
        self._running = False
        self._photo = None
        self._after_id = None

        self.columnconfigure(0, weight=4)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.preview = tk.Label(self, bd=2, relief="solid")
        self.preview.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        panel = ttk.Frame(self)
        panel.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        panel.columnconfigure(1, weight=1)

        self.var_color = tk.StringVar(value=self.config.color)
        self.var_method = tk.StringVar(value=self.config.method)
        self.var_blur = tk.IntVar(value=self.config.blur_ksize)
        self.var_min_abs = tk.IntVar(value=self.config.min_abs_brightness)
        self.var_thresh = tk.DoubleVar(value=self.config.thresh_percent)
        self.var_area_min = tk.StringVar(value=str(self.config.area_min))
        self.var_area_max = tk.StringVar(value=str(self.config.area_max))
        self.var_display = tk.StringVar(value=self.config.display)
        self.var_overlay = tk.StringVar(value=self.config.overlay)

        row = 0
        row = self._combo(panel, row, "Color", self.var_color, ["red", "green", "blue"])
        row = self._combo(panel, row, "Method", self.var_method, ["diff", "hsv"])
        row = self._slider(panel, row, "Blur", self.var_blur, 1, 31)
        row = self._slider(panel, row, "Min Brightness", self.var_min_abs, 0, 255)
        row = self._slider(panel, row, "Thresh %", self.var_thresh, 50, 100)
        row = self._pair(panel, row, "Area Min", self.var_area_min, "Area Max", self.var_area_max)
        row = self._combo(panel, row, "Display", self.var_display, ["image", "mask"])
        row = self._combo(panel, row, "Overlay", self.var_overlay, ["on", "off"])

        btns = ttk.Frame(panel)
        btns.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 4))
        ttk.Button(btns, text="Start", command=self.start).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(btns, text="Stop", command=self.stop).pack(side="left", fill="x", expand=True)

        self.status = ttk.Label(panel, text="Idle", justify="left")
        self.status.grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        self._bind_updates(panel)

    def _bind_updates(self, panel: ttk.Frame) -> None:
        for widget in panel.winfo_children():
            try:
                widget.bind("<KeyRelease>", lambda _e: self._sync_config())
            except Exception:
                pass

    def _combo(self, parent, row, label, var, values):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=(6, 2))
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        cb.grid(row=row, column=1, sticky="ew", padx=6, pady=(6, 2))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_config())
        return row + 1

    def _slider(self, parent, row, label, var, frm, to):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=(6, 2))
        s = ttk.Scale(parent, variable=var, from_=frm, to=to)
        s.grid(row=row, column=1, sticky="ew", padx=6, pady=(6, 2))
        s.bind("<Motion>", lambda _e: self._sync_config())
        s.bind("<ButtonRelease-1>", lambda _e: self._sync_config())
        return row + 1

    def _pair(self, parent, row, label1, var1, label2, var2):
        ttk.Label(parent, text=label1).grid(row=row, column=0, sticky="w", padx=6, pady=(6, 2))
        e1 = ttk.Entry(parent, textvariable=var1)
        e1.grid(row=row, column=1, sticky="ew", padx=6, pady=(6, 2))
        ttk.Label(parent, text=label2).grid(row=row + 1, column=0, sticky="w", padx=6, pady=(6, 2))
        e2 = ttk.Entry(parent, textvariable=var2)
        e2.grid(row=row + 1, column=1, sticky="ew", padx=6, pady=(6, 2))
        return row + 2

    def _sync_config(self) -> None:
        self.config.color = self.var_color.get().lower()
        self.config.method = self.var_method.get().lower()
        self.config.blur_ksize = safe_int(str(self.var_blur.get()), self.config.blur_ksize)
        self.config.min_abs_brightness = safe_int(str(self.var_min_abs.get()), self.config.min_abs_brightness)
        self.config.thresh_percent = safe_float(str(self.var_thresh.get()), self.config.thresh_percent)
        self.config.area_min = safe_float(self.var_area_min.get(), self.config.area_min)
        self.config.area_max = safe_float(self.var_area_max.get(), self.config.area_max)
        self.config.display = self.var_display.get().lower()
        self.config.overlay = self.var_overlay.get().lower()
        self.engine.config = self.config
        if self.on_change is not None:
            self.on_change(self.config)

    def set_config(self, config: DetectionConfig) -> None:
        self.config = config
        self.engine.config = self.config
        self.var_color.set(config.color)
        self.var_method.set(config.method)
        self.var_blur.set(config.blur_ksize)
        self.var_min_abs.set(config.min_abs_brightness)
        self.var_thresh.set(config.thresh_percent)
        self.var_area_min.set(str(config.area_min))
        self.var_area_max.set(str(config.area_max))
        self.var_display.set(config.display)
        self.var_overlay.set(config.overlay)
        self._sync_config()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._loop()

    def stop(self) -> None:
        self._running = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _loop(self) -> None:
        if not self._running:
            return
        frame = self.frame_provider()
        if frame is None:
            self.status.configure(text="No camera frame available")
            self._after_id = self.after(33, self._loop)
            return

        self._sync_config()
        result = self.engine.detect(frame)
        if self.config.display == "mask":
            show = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
        else:
            show = frame.copy()
        if self.config.overlay == "on":
            show = self.engine.overlay(show, result)

        if result.found:
            self.status.configure(text=f"Found: YES\nCentroid: ({result.cx}, {result.cy})\nScore: {result.score:.1f}")
        else:
            self.status.configure(text="Found: NO")

        self._photo = frame_to_photoimage(show, max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height()))
        self.preview.configure(image=self._photo)
        self._after_id = self.after(33, self._loop)


class DetectionControlsFrame(ttk.Frame):
    """Controls-only panel for one DetectionConfig — no preview, no Start/Stop."""

    def __init__(
        self,
        master,
        config: Optional[DetectionConfig] = None,
        on_change: Optional[Callable[[DetectionConfig], None]] = None,
        color_options: Optional[list] = None,
        **kwargs,
    ):
        super().__init__(master, **kwargs)
        self.on_change = on_change
        self.config = config or DetectionConfig()
        self.engine = DetectionEngine(self.config)
        color_options = color_options or ["red", "green", "blue"]

        self.columnconfigure(1, weight=1)

        self.var_color = tk.StringVar(value=self.config.color)
        self.var_method = tk.StringVar(value=self.config.method)
        self.var_blur = tk.IntVar(value=self.config.blur_ksize)
        self.var_min_abs = tk.IntVar(value=self.config.min_abs_brightness)
        self.var_thresh = tk.DoubleVar(value=self.config.thresh_percent)
        self.var_area_min = tk.StringVar(value=str(self.config.area_min))
        self.var_area_max = tk.StringVar(value=str(self.config.area_max))
        self.var_display = tk.StringVar(value=self.config.display)
        self.var_overlay = tk.StringVar(value=self.config.overlay)

        row = 0
        row = self._combo(row, "Color", self.var_color, color_options)
        row = self._combo(row, "Method", self.var_method, ["diff", "hsv"])
        row = self._slider(row, "Blur", self.var_blur, 1, 31)
        row = self._slider(row, "Min Brightness", self.var_min_abs, 0, 255)
        row = self._slider(row, "Thresh %", self.var_thresh, 50, 100)
        row = self._pair(row, "Area Min", self.var_area_min, "Area Max", self.var_area_max)
        row = self._combo(row, "Display", self.var_display, ["image", "mask"])
        row = self._combo(row, "Overlay", self.var_overlay, ["on", "off"])

        self.status = ttk.Label(self, text="", justify="left")
        self.status.grid(row=row, column=0, columnspan=2, sticky="ew", padx=6, pady=(6, 0))

    def _combo(self, row: int, label: str, var, values: list) -> int:
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=(4, 2))
        cb = ttk.Combobox(self, textvariable=var, values=values, state="readonly")
        cb.grid(row=row, column=1, sticky="ew", padx=6, pady=(4, 2))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_config())
        return row + 1

    def _slider(self, row: int, label: str, var, frm, to) -> int:
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=(4, 2))
        s = ttk.Scale(self, variable=var, from_=frm, to=to)
        s.grid(row=row, column=1, sticky="ew", padx=6, pady=(4, 2))
        s.bind("<Motion>", lambda _e: self._sync_config())
        s.bind("<ButtonRelease-1>", lambda _e: self._sync_config())
        return row + 1

    def _pair(self, row: int, label1: str, var1, label2: str, var2) -> int:
        ttk.Label(self, text=label1).grid(row=row, column=0, sticky="w", padx=6, pady=(4, 2))
        ttk.Entry(self, textvariable=var1).grid(row=row, column=1, sticky="ew", padx=6, pady=(4, 2))
        ttk.Label(self, text=label2).grid(row=row + 1, column=0, sticky="w", padx=6, pady=(4, 2))
        ttk.Entry(self, textvariable=var2).grid(row=row + 1, column=1, sticky="ew", padx=6, pady=(4, 2))
        return row + 2

    def _sync_config(self) -> None:
        self.config.color = self.var_color.get().lower()
        self.config.method = self.var_method.get().lower()
        self.config.blur_ksize = safe_int(str(self.var_blur.get()), self.config.blur_ksize)
        self.config.min_abs_brightness = safe_int(str(self.var_min_abs.get()), self.config.min_abs_brightness)
        self.config.thresh_percent = safe_float(str(self.var_thresh.get()), self.config.thresh_percent)
        self.config.area_min = safe_float(self.var_area_min.get(), self.config.area_min)
        self.config.area_max = safe_float(self.var_area_max.get(), self.config.area_max)
        self.config.display = self.var_display.get().lower()
        self.config.overlay = self.var_overlay.get().lower()
        self.engine.config = self.config
        if self.on_change is not None:
            self.on_change(self.config)

    def set_config(self, config: DetectionConfig) -> None:
        self.config = config
        self.engine.config = config
        self.var_color.set(config.color)
        self.var_method.set(config.method)
        self.var_blur.set(config.blur_ksize)
        self.var_min_abs.set(config.min_abs_brightness)
        self.var_thresh.set(config.thresh_percent)
        self.var_area_min.set(str(config.area_min))
        self.var_area_max.set(str(config.area_max))
        self.var_display.set(config.display)
        self.var_overlay.set(config.overlay)
        self._sync_config()

    def update_status(self, result: DetectionResult) -> None:
        if result.found:
            self.status.configure(text=f"Found  ({result.cx}, {result.cy})  score {result.score:.1f}")
        else:
            self.status.configure(text="Not found")


__all__ = ["DetectionConfig", "DetectionControlsFrame", "DetectionEngine", "DetectionResult", "DetectionTunerFrame"]
