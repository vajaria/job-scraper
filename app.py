from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional
from tkinter import ttk, messagebox
import cv2
import numpy as np

from utils import (
    AppState,
    AXIS_LIMIT_HIGH_MM,
    AXIS_LIMIT_LOW_MM,
    CONFIG_FILE,
    DetectionConfig,
    GalilController,
    MotionSettings,
    default_video_backend,
    find_connected_camera,
    frame_to_photoimage,
    get_usb_com_ports,
    load_state,
    open_camera,
    safe_float,
    safe_int,
    save_state,
)
from laserTracker_UI import DetectionControlsFrame, DetectionEngine, DetectionTunerFrame
from calibration import CalibrationSettings, collect_and_fit, inverse_predict, load_models_npz, save_models_npz, prescan_uniform_arm_values

class CameraService:
    def __init__(self, camera_index: Optional[int] = None) -> None:
        self.camera_index = camera_index if camera_index is not None else find_connected_camera() or 0
        self.backend = default_video_backend()
        self.cap: Optional[cv2.VideoCapture] = None
        self.lock = threading.Lock()
        self._open()

    def _open(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = open_camera(self.camera_index, self.backend)
        # Request minimum zoom (maximum wide angle). Silently ignored if camera doesn't support it.
        self.cap.set(cv2.CAP_PROP_ZOOM, 0)

    def set_index(self, camera_index: int) -> None:
        self.camera_index = int(camera_index)
        self._open()

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None or not self.cap.isOpened():
            return None
        with self.lock:
            ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


class SplashScreen(tk.Toplevel):
    def __init__(self, master: tk.Tk, title: str = "Laser Tracker") -> None:
        super().__init__(master)
        self.overrideredirect(True)
        self.configure(bg="#111111")
        self.geometry("420x220+400+250")
        frame = ttk.Frame(self, padding=24)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=title, font=("Helvetica", 24, "bold")).pack(pady=(24, 8))
        ttk.Label(frame, text="Setup -> Calibrate -> Tune Detection -> Track -> Settings").pack()
        ttk.Label(frame, text="Loading hardware and camera...", foreground="#666").pack(pady=(18, 0))


class BasePage(ttk.Frame):
    def __init__(self, master, app: "LaserTrackerApp", *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.app = app

    def show(self) -> None:
        self.tkraise()
        if hasattr(self, "on_show"):
            self.on_show()  # type: ignore[misc]


class SetupPage(BasePage):
    def __init__(self, master, app: "LaserTrackerApp") -> None:
        super().__init__(master, app)
        self.columnconfigure(0, weight=2)
        self.columnconfigure(1, weight=3)
        self.columnconfigure(2, weight=2)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=12)
        left.grid(row=0, column=0, sticky="nsew")
        center = ttk.Frame(self, padding=12)
        center.grid(row=0, column=1, sticky="nsew")
        right = ttk.Frame(self, padding=12)
        right.grid(row=0, column=2, sticky="nsew")

        # --- Left: settings form ---
        ttk.Label(left, text="Setup", font=("Helvetica", 18, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(left, text="Camera Index").grid(row=1, column=0, sticky="w", pady=(12, 2))
        self.camera_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.camera_var).grid(row=2, column=0, sticky="ew")

        ttk.Label(left, text="Board Connection").grid(row=3, column=0, sticky="w", pady=(12, 2))
        self.connection_var = tk.StringVar()
        ttk.Combobox(left, textvariable=self.connection_var, values=["USB", "Ethernet"], state="readonly").grid(row=4, column=0, sticky="ew")

        ttk.Label(left, text="USB COM Index").grid(row=5, column=0, sticky="w", pady=(12, 2))
        self.usb_index_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.usb_index_var).grid(row=6, column=0, sticky="ew")

        ttk.Label(left, text="Ethernet IP Address").grid(row=7, column=0, sticky="w", pady=(12, 2))
        self.ip_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.ip_var).grid(row=8, column=0, sticky="ew")

        ttk.Label(left, text="Ethernet Port").grid(row=9, column=0, sticky="w", pady=(12, 2))
        self.port_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.port_var).grid(row=10, column=0, sticky="ew")

        btns = ttk.Frame(left)
        btns.grid(row=11, column=0, sticky="ew", pady=(16, 4))
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)
        ttk.Button(btns, text="Detect", command=self.detect_devices).grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))
        ttk.Button(btns, text="Over-ride", command=self.override_settings).grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 4))
        ttk.Button(btns, text="Connect", command=self.connect).grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))
        ttk.Button(btns, text="Save Settings", command=self.save_settings).grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(0, 4))
        self.startup_button = ttk.Button(btns, text="Startup", command=self.run_startup)
        self.startup_button.grid(row=2, column=0, sticky="ew", padx=(0, 4))
        self.status = ttk.Label(left, text="Not connected", foreground="#555")
        self.status.grid(row=12, column=0, sticky="w", pady=(8, 0))
        left.columnconfigure(0, weight=1)

        # --- Center: live camera preview ---
        ttk.Label(center, text="Camera Image", font=("Helvetica", 16, "bold")).pack(anchor="w")
        center.rowconfigure(1, weight=1)
        center.columnconfigure(0, weight=1)
        self.preview = tk.Label(center, bd=2, relief="solid")
        self.preview.pack(fill="both", expand=True, pady=(10, 0))
        self._photo = None
        self._preview_after = None

        # --- Right: previous settings ---
        ttk.Label(right, text="Previous Settings", font=("Helvetica", 14, "bold")).pack(anchor="w")
        self.previous = tk.Text(right, height=18, width=42)
        self.previous.pack(fill="both", expand=True, pady=(10, 0))
        self.previous.configure(state="disabled")

        self.sync_from_state()

    def on_show(self) -> None:
        self._update_preview()

    def on_hide(self) -> None:
        if self._preview_after is not None:
            self.after_cancel(self._preview_after)
            self._preview_after = None

    def _update_preview(self) -> None:
        frame = self.app.camera_service.read()
        if frame is not None:
            self._photo = frame_to_photoimage(frame, max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height()))
            self.preview.configure(image=self._photo)
        self._preview_after = self.after(40, self._update_preview)

    def sync_from_state(self) -> None:
        device = self.app.state.device
        self.camera_var.set("" if device.camera_index is None else str(device.camera_index))
        self.connection_var.set(device.board_connection)
        self.usb_index_var.set("" if device.usb_com_index is None else str(device.usb_com_index))
        self.ip_var.set(device.ethernet_ip)
        self.port_var.set(str(device.ethernet_port))
        self.render_previous()

    def render_previous(self) -> None:
        data = json.dumps(self.app.state.to_dict(), indent=2)
        self.previous.configure(state="normal")
        self.previous.delete("1.0", "end")
        self.previous.insert("end", data)
        self.previous.configure(state="disabled")

    def detect_devices(self) -> None:
        camera = find_connected_camera()
        ports, active_port = get_usb_com_ports()
        self.camera_var.set(str(camera))
        if ports:
            self.usb_index_var.set(active_port)
            self.status.configure(text=f"Detected {len(ports)} USB ports, Active {active_port}, and camera Index {camera}")
        else:
            self.status.configure(text=f"Detected camera {camera}; no USB ports reported")

    def override_settings(self) -> None:
        new_camera_index = safe_int(self.camera_var.get(), 0)
        if new_camera_index != self.app.state.device.camera_index:
            self.app.camera_service.set_index(new_camera_index)
        self.app.state.device.camera_index = new_camera_index
        self.app.state.device.board_connection = self.connection_var.get() or "USB"
        self.app.state.device.usb_com_index = self.usb_index_var.get() or "COM-1"
        self.app.state.device.ethernet_ip = self.ip_var.get().strip() or self.app.state.device.ethernet_ip
        self.app.state.device.ethernet_port = safe_int(self.port_var.get(), 23)
        self.render_previous()
        self.status.configure(text="Override applied")
        self.app.set_step_completed("setup")

    def save_settings(self) -> None:
        self.override_settings()
        save_state(self.app.state)
        self.status.configure(text=f"Saved to {CONFIG_FILE}")

    def connect(self) -> None:
        self.override_settings()
        try:
            info = self.app.connect_controller()
            self.status.configure(text=f"Connected: {info}")
            self.app.set_step_completed("setup")
        except Exception as exc:
            messagebox.showerror("Connection failed", str(exc))
            self.status.configure(text=str(exc))

    def run_startup(self) -> None:
        if not self.app.controller.connected:
            messagebox.showwarning("Not connected", "Connect to the controller first.")
            return
        self.startup_button.configure(state="disabled")
        self.status.configure(text="Running startup (PID → calibration → stall → homing)...")

        def worker() -> None:
            try:
                self.app.startup_controller()
                self.after(0, lambda: self.status.configure(text="Startup complete"))
            except Exception as exc:
                msg = str(exc)
                self.after(0, lambda: messagebox.showerror("Startup failed", msg))
                self.after(0, lambda: self.status.configure(text=f"Startup failed: {msg}"))
            finally:
                self.after(0, lambda: self.startup_button.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()


class CalibratePage(BasePage):
    def __init__(self, master, app: "LaserTrackerApp") -> None:
        super().__init__(master, app)
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(self, padding=10)
        right.grid(row=0, column=1, sticky="nsew")

        ttk.Label(left, text="Calibration Video", font=("Helvetica", 16, "bold")).pack(anchor="w")
        self.preview = tk.Label(left, bd=2, relief="solid")
        self.preview.pack(fill="both", expand=True, pady=(10, 0))

        controls = ttk.Frame(right)
        controls.pack(fill="x")
        ttk.Label(controls, text="Calibration", font=("Helvetica", 16, "bold")).grid(row=0, column=0, sticky="w")
        self.start_button = ttk.Button(controls, text="Start", command=self.start_calibration)
        self.start_button.grid(row=0, column=1, sticky="e")
        controls.columnconfigure(0, weight=1)

        settings = ttk.LabelFrame(right, text="Sweep")
        settings.pack(fill="x", pady=(10, 8))
        self.steps_var = tk.StringVar(value="10")
        self.settle_var = tk.StringVar(value="0.25")
        self.poly_var = tk.StringVar(value="3")
        self.method_var = tk.StringVar(value=self.app.state.detection.method)

        for i, (label, var) in enumerate(
            [
                ("Steps", self.steps_var),
                ("Settle Seconds", self.settle_var),
                ("Polynomial Degree", self.poly_var),
                ("Detection Method", self.method_var),
            ]
        ):
            ttk.Label(settings, text=label).grid(row=i, column=0, sticky="w", padx=8, pady=4)
            widget = ttk.Entry(settings, textvariable=var) if label != "Detection Method" else ttk.Combobox(settings, textvariable=var, values=["diff", "hsv"], state="readonly")
            widget.grid(row=i, column=1, sticky="ew", padx=8, pady=4)
        settings.columnconfigure(1, weight=1)

        ttk.Label(right, text="Progress Log", font=("Helvetica", 14, "bold")).pack(anchor="w")
        self.log = tk.Text(right, height=16)
        self.log.pack(fill="both", expand=True, pady=(8, 0))
        self.status = ttk.Label(right, text="Idle")
        self.status.pack(anchor="w", pady=(8, 0))

        self._running = False
        self._preview_after = None
        self._photo = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._progress_queue: queue.Queue[tuple] = queue.Queue()
        self.after(100, self._drain_queues)

    def on_show(self) -> None:
        self._update_preview()

    def _update_preview(self) -> None:
        frame = self.app.camera_service.read()
        if frame is not None:
            self._photo = frame_to_photoimage(frame, max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height()))
            self.preview.configure(image=self._photo)
        self._preview_after = self.after(40, self._update_preview)

    def _drain_queues(self) -> None:
        while not self._queue.empty():
            self.log.insert("end", self._queue.get_nowait() + "\n")
            self.log.see("end")
        while not self._progress_queue.empty():
            count, total, x, y = self._progress_queue.get_nowait()
            self.status.configure(text=f"Acquiring {count}/{total}  Point Detected: ({x:.0f}, {y:.0f})")
        self.after(100, self._drain_queues)

    def log_message(self, message: str) -> None:
        self._queue.put(message)

    def _progress(self, count: int, total: int, x: float, y: float) -> None:
        self._progress_queue.put((count, total, x, y))

    def start_calibration(self) -> None:
        if self._running:
            return
        if self.app.controller is None:
            messagebox.showwarning("Not connected", "Connect the controller first.")
            return

        self._running = True
        self.start_button.configure(state="disabled")
        self.log_message("Calibration started")
        self.app.state.detection.method = self.method_var.get()

        def worker() -> None:
            try:
                steps = safe_int(self.steps_var.get(), 10)
                settle = safe_float(self.settle_var.get(), 0.25)
                degree = safe_int(self.poly_var.get(), 3)
                detection_cfg = self.app.state.calibration_detection
                n = max(2, steps)
                arm1_values, arm2_values = prescan_uniform_arm_values(
                    self.app.controller, self.app.camera_service.read, n,
                    detection_config=detection_cfg, settle_seconds=settle,
                    log=self.log_message,
                )
                settings = CalibrationSettings(
                    arm1_values=arm1_values,
                    arm2_values=arm2_values,
                    settle_seconds=settle,
                    poly_degree=degree,
                    out_csv=str(Path.cwd() / "calibration_data.csv"),
                )
                data, models = collect_and_fit(
                    controller=self.app.controller,
                    frame_provider=self.app.camera_service.read,
                    settings=settings,
                    detection_config=detection_cfg,
                    log=self.log_message,
                    progress=self._progress,
                    stop_event=self.app.stop_event,
                )
                model_path = Path(self.app.state.model_path)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                save_models_npz(models, str(model_path))
                self.log_message(f"Saved inverse models to {model_path}")
                self.app.models = models
                self.app.state.stage = "calibrated"
                n = len(data)
                self.after(0, lambda: self.app.set_step_completed("calibrate"))
                self.after(0, lambda: self.status.configure(text=f"Calibration complete: {n} samples"))
            except Exception as exc:
                self.log_message(f"Calibration failed: {exc}")
                msg = str(exc)
                self.after(0, lambda: messagebox.showerror("Calibration failed", msg))
            finally:
                self._running = False
                self.after(0, lambda: self.start_button.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()


class TunePage(BasePage):
    # Overlay colours (BGR): cyan for calibration laser, orange for target laser
    _CALIB_COLOR = (255, 255, 0)
    _TARGET_COLOR = (0, 165, 255)

    def __init__(self, master, app: "LaserTrackerApp") -> None:
        super().__init__(master, app)
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # --- Left: live preview ---
        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        ttk.Label(left, text="Tune Detection", font=("Helvetica", 16, "bold")).grid(row=0, column=0, sticky="w")
        self.preview = tk.Label(left, bd=2, relief="solid")
        self.preview.grid(row=1, column=0, sticky="nsew", pady=(10, 0))

        # --- Right: two control panels + save ---
        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        ttk.Label(right, text="Calibration", font=("Helvetica", 14, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 2))
        self.calib_controls = DetectionControlsFrame(
            right,
            config=self.app.state.calibration_detection,
            on_change=self._on_calib_change,
            color_options=["green", "red", "blue"],
        )
        self.calib_controls.grid(row=1, column=0, sticky="ew")

        ttk.Separator(right, orient="horizontal").grid(row=2, column=0, sticky="ew", pady=8)

        ttk.Label(right, text="Target", font=("Helvetica", 14, "bold")).grid(row=3, column=0, sticky="w", pady=(0, 2))
        self.target_controls = DetectionControlsFrame(
            right,
            config=self.app.state.detection,
            on_change=self._on_target_change,
            color_options=["red", "blue", "green"],
        )
        self.target_controls.grid(row=4, column=0, sticky="ew")

        ttk.Separator(right, orient="horizontal").grid(row=5, column=0, sticky="ew", pady=(8, 4))
        view_frame = ttk.Frame(right)
        view_frame.grid(row=6, column=0, sticky="ew")
        view_frame.columnconfigure(1, weight=1)
        self.var_display = tk.StringVar(value="image")
        self.var_overlay = tk.StringVar(value="on")
        ttk.Label(view_frame, text="Display").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        cb_display = ttk.Combobox(view_frame, textvariable=self.var_display, values=["image", "mask"], state="readonly")
        cb_display.grid(row=0, column=1, sticky="ew", padx=6, pady=4)
        ttk.Label(view_frame, text="Overlay").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        cb_overlay = ttk.Combobox(view_frame, textvariable=self.var_overlay, values=["on", "off"], state="readonly")
        cb_overlay.grid(row=1, column=1, sticky="ew", padx=6, pady=4)

        ttk.Button(right, text="Save", command=self._save).grid(row=7, column=0, sticky="ew", pady=(12, 0))

        self._photo = None
        self._after_id = None
        self._running = False
        self._calib_engine = DetectionEngine(self.app.state.calibration_detection)
        self._target_engine = DetectionEngine(self.app.state.detection)

    def _on_calib_change(self, config: DetectionConfig) -> None:
        self.app.state.calibration_detection = config
        self._calib_engine.config = config
        self.app.set_step_completed("tune")

    def _on_target_change(self, config: DetectionConfig) -> None:
        self.app.state.detection = config
        self._target_engine.config = config
        self.app.set_step_completed("tune")

    def _save(self) -> None:
        save_state(self.app.state)

    def on_show(self) -> None:
        self.calib_controls.set_config(self.app.state.calibration_detection)
        self.target_controls.set_config(self.app.state.detection)
        self._calib_engine.config = self.app.state.calibration_detection
        self._target_engine.config = self.app.state.detection
        self._running = True
        self._loop()

    def on_hide(self) -> None:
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
        frame = self.app.camera_service.read()
        if frame is not None:
            calib_result = self._calib_engine.detect(frame)
            target_result = self._target_engine.detect(frame)

            if self.var_display.get() == "mask":
                show = np.zeros_like(frame)
                show[calib_result.mask > 0] = self._CALIB_COLOR
                show[target_result.mask > 0] = self._TARGET_COLOR
            else:
                show = frame.copy()

            if self.var_overlay.get() == "on":
                show = DetectionEngine.overlay(show, calib_result, color=self._CALIB_COLOR)
                show = DetectionEngine.overlay(show, target_result, color=self._TARGET_COLOR)

            self.calib_controls.update_status(calib_result)
            self.target_controls.update_status(target_result)
            self._photo = frame_to_photoimage(show, max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height()))
            self.preview.configure(image=self._photo)
        self._after_id = self.after(33, self._loop)


class TrackPage(BasePage):
    def __init__(self, master, app: "LaserTrackerApp") -> None:
        super().__init__(master, app)
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(self, padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        ttk.Label(left, text="Live-View of Lasers", font=("Helvetica", 16, "bold")).grid(row=0, column=0, sticky="w")
        self.preview = tk.Label(left, bd=2, relief="solid")
        self.preview.grid(row=1, column=0, sticky="nsew", pady=(10, 0))

        box = ttk.LabelFrame(right, text="Mode")
        box.pack(fill="x")
        self.mode_var = tk.StringVar(value="continuous")
        self.target_var = tk.StringVar(value="red")
        ttk.Radiobutton(box, text="Continuous Tracking", variable=self.mode_var, value="continuous").pack(anchor="w", padx=8, pady=4)
        ttk.Radiobutton(box, text="Lock and Fire", variable=self.mode_var, value="lock_fire").pack(anchor="w", padx=8, pady=4)
        ttk.Label(box, text="Target Laser").pack(anchor="w", padx=8, pady=(8, 2))
        ttk.Combobox(box, textvariable=self.target_var, values=["red", "blue"], state="readonly").pack(fill="x", padx=8, pady=(0, 8))

        fire = ttk.Frame(right)
        fire.pack(fill="x", pady=(10, 0))
        ttk.Button(fire, text="Fire", command=self.fire).pack(side="left")
        ttk.Label(fire, text="Red/Blue only").pack(side="left", padx=(10, 0))

        settings = ttk.LabelFrame(right, text="Tracking")
        settings.pack(fill="x", pady=(10, 0))
        self.tolerance_var = tk.StringVar(value=str(self.app.state.motion.lock_tolerance_px))
        self.status_var = tk.StringVar(value="Idle")
        self.arm1_var = tk.StringVar(value="0")
        self.arm2_var = tk.StringVar(value="0")
        ttk.Label(settings, text="Lock tolerance px").grid(row=0, column=0, sticky="w", padx=8, pady=4)
        ttk.Entry(settings, textvariable=self.tolerance_var, width=8).grid(row=0, column=1, sticky="ew", padx=8, pady=4)
        ttk.Button(settings, text="Set", command=self._set_tolerance).grid(row=0, column=2, padx=(0, 8), pady=4)
        ttk.Label(settings, text="Arm 1").grid(row=1, column=0, sticky="w", padx=8, pady=4)
        ttk.Label(settings, textvariable=self.arm1_var).grid(row=1, column=1, sticky="w", padx=8, pady=4)
        ttk.Label(settings, text="Arm 2").grid(row=2, column=0, sticky="w", padx=8, pady=4)
        ttk.Label(settings, textvariable=self.arm2_var).grid(row=2, column=1, sticky="w", padx=8, pady=4)
        settings.columnconfigure(1, weight=1)

        ttk.Label(right, textvariable=self.status_var, justify="left").pack(anchor="w", pady=(10, 0))

        self._photo = None
        self._after_id = None
        self._running = False
        self._detector = DetectionEngine(self.app.state.detection)
        self._green_detector = DetectionEngine(self.app.state.calibration_detection)
        self._last_desired_arms: Optional[tuple] = None
        self._tracking_loop()

    def on_show(self) -> None:
        self._running = True

    def on_hide(self) -> None:
        self._running = False

    def _set_tolerance(self) -> None:
        self.app.state.motion.lock_tolerance_px = safe_float(self.tolerance_var.get(), self.app.state.motion.lock_tolerance_px)
        self.tolerance_var.set(str(self.app.state.motion.lock_tolerance_px))
        save_state(self.app.state)

    def fire(self) -> None:
        if self.app.controller is None:
            messagebox.showwarning("Not connected", "Connect the controller first.")
            return
        try:
            if self.mode_var.get() == "lock_fire" and self._last_desired_arms is not None:
                a1, a2 = self._last_desired_arms
                self.app.controller.safe_move_fast(a1, a2)
            self.app.controller.pulse_output(1, pulse_seconds=0.05)
            self.status_var.set("Fire pulse sent")
        except Exception as exc:
            messagebox.showerror("Fire failed", str(exc))

    def _tracking_loop(self) -> None:
        if self._running:
            frame = self.app.camera_service.read()
            if frame is not None:
                self._detector.config = self.app.state.detection
                self._detector.config.color = self.target_var.get()
                result = self._detector.detect(frame)
                show = self._detector.overlay(frame, result)
                green_result = self._green_detector.detect(frame)
                if result.found and self.app.models is not None and self.app.controller is not None:
                    desired_arms = inverse_predict(self.app.models, result.cx, result.cy, method=self.app.state.inverse_method)
                    self._last_desired_arms = (desired_arms[0], desired_arms[1])
                    self.arm1_var.set(f"{desired_arms[0]:.3f}")
                    self.arm2_var.set(f"{desired_arms[1]:.3f}")
                    if self.mode_var.get() == "continuous":
                        if green_result.found:
                            err = ((result.cx - green_result.cx) ** 2 + (result.cy - green_result.cy) ** 2) ** 0.5
                        else:
                            err = float("inf")
                        tolerance = self.app.state.motion.lock_tolerance_px
                        if err > tolerance:
                            try:
                                self.app.controller.safe_move_fast(desired_arms[0], desired_arms[1])
                            except Exception:
                                pass
                        if green_result.found:
                            self.status_var.set(
                                f"Mode: {self.mode_var.get()}\n"
                                f"Target: ({result.cx:.0f}, {result.cy:.0f})  "
                                f"Barrel: ({green_result.cx:.0f}, {green_result.cy:.0f})\n"
                                f"Error: {err:.1f} px  Tolerance: {tolerance:.0f} px"
                            )
                        else:
                            self.status_var.set(
                                f"Mode: {self.mode_var.get()}\n"
                                f"Target: ({result.cx:.0f}, {result.cy:.0f})  Barrel: not detected\n"
                                f"Model: {self.app.state.inverse_method}"
                            )
                    else:
                        # lock_fire mode — show target position, await Fire button
                        barrel = f"({green_result.cx:.0f}, {green_result.cy:.0f})" if green_result.found else "not detected"
                        self.status_var.set(
                            f"Mode: lock_fire  Target locked\n"
                            f"Target: ({result.cx:.0f}, {result.cy:.0f})  Barrel: {barrel}\n"
                            f"Press Fire to move and shoot"
                        )
                else:
                    self.status_var.set("Waiting for target")

                self._photo = frame_to_photoimage(show, max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height()))
                self.preview.configure(image=self._photo)

        self._after_id = self.after(33, self._tracking_loop)


class SettingsPage(BasePage):
    def __init__(self, master, app: "LaserTrackerApp") -> None:
        super().__init__(master, app)
        self.columnconfigure(0, weight=1)
        self._run_bases_stop = threading.Event()
        self._run_bases_running = False

        frame = ttk.Frame(self, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        ttk.Label(frame, text="Motion Controller Settings", font=("Helvetica", 18, "bold")).pack(anchor="w")

        grid = ttk.Frame(frame)
        grid.pack(fill="x", pady=(12, 0))
        self.vars = {
            "acceleration": tk.StringVar(value=str(self.app.state.motion.acceleration)),
            "deceleration": tk.StringVar(value=str(self.app.state.motion.deceleration)),
            "speed": tk.StringVar(value=str(self.app.state.motion.speed)),
            "model_path": tk.StringVar(value=str(self.app.state.model_path)),
            "inverse_method": tk.StringVar(value=self.app.state.inverse_method),
        }
        labels = [
            ("Acceleration", "acceleration"),
            ("Deceleration", "deceleration"),
            ("Speed", "speed"),
            ("Model Path", "model_path"),
            ("Inverse Method", "inverse_method"),
        ]
        for row, (label, key) in enumerate(labels):
            ttk.Label(grid, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
            if key == "inverse_method":
                ttk.Combobox(grid, textvariable=self.vars[key], values=["poly", "nn"], state="readonly").grid(row=row, column=1, sticky="ew", padx=8, pady=4)
            else:
                ttk.Entry(grid, textvariable=self.vars[key]).grid(row=row, column=1, sticky="ew", padx=8, pady=4)
        grid.columnconfigure(1, weight=1)

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=(10, 0))
        self._run_bases_btn = ttk.Button(btn_row, text="Run Bases", command=self.toggle_run_bases)
        self._run_bases_btn.pack(side="left")
        ttk.Button(btn_row, text="Apply Settings", command=self.apply).pack(side="right")

        self.output = tk.Text(frame, height=10)
        self.output.pack(fill="both", expand=True, pady=(12, 0))

    def toggle_run_bases(self) -> None:
        if self._run_bases_running:
            self._run_bases_stop.set()
        else:
            if self.app.controller is None or not self.app.controller.connected:
                self.output.insert("end", "Controller not connected\n")
                self.output.see("end")
                return
            self._run_bases_stop.clear()
            self._run_bases_running = True
            self._run_bases_btn.configure(text="Stop Run")
            threading.Thread(target=self._run_bases_worker, daemon=True).start()

    def _run_bases_worker(self) -> None:
        hi = AXIS_LIMIT_HIGH_MM
        lo = AXIS_LIMIT_LOW_MM
        corners = [
            (hi, hi),
            (hi, lo),
            (lo, lo),
            (lo, hi),
        ]
        try:
            while not self._run_bases_stop.is_set():
                for a1, a2 in corners:
                    if self._run_bases_stop.is_set():
                        break
                    self.app.controller.safe_move("AB", a1, a2, wait=True)
        except Exception as exc:
            self.after(0, lambda: self.output.insert("end", f"Run Bases error: {exc}\n"))
            self.after(0, lambda: self.output.see("end"))
        finally:
            try:
                self.app.controller.stop_all()
            except Exception:
                pass
            self._run_bases_running = False
            self.after(0, lambda: self._run_bases_btn.configure(text="Run Bases"))

    def apply(self) -> None:
        motion = self.app.state.motion
        motion.acceleration = safe_float(self.vars["acceleration"].get(), motion.acceleration)
        motion.deceleration = safe_float(self.vars["deceleration"].get(), motion.deceleration)
        motion.speed = safe_float(self.vars["speed"].get(), motion.speed)
        self.app.state.model_path = self.vars["model_path"].get().strip() or self.app.state.model_path
        self.app.state.inverse_method = self.vars["inverse_method"].get().strip() or self.app.state.inverse_method
        save_state(self.app.state)
        self.output.insert("end", "Settings saved\n")
        self.output.see("end")
        try:
            self.app.controller.apply_motion_settings(self.app.state.motion)
            self.output.insert("end", "Applied motion settings to controller\n")
            self.output.see("end")
        except Exception as exc:
            self.output.insert("end", f"Controller apply skipped: {exc}\n")
            self.output.see("end")


class LaserTrackerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Laser Tracker")
        self.geometry("1400x850")
        self.minsize(1200, 760)

        self.state = load_state()
        if self.state.device.camera_index is None:
            self.state.device.camera_index = find_connected_camera() or 0

        self.controller = GalilController()
        self.camera_service = CameraService(self.state.device.camera_index)
        self.models = None
        self.stop_event = threading.Event()

        self._build_ui()
        self._show_splash()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(10, 10, 10, 4))
        header.grid(row=0, column=0, sticky="ew")
        self.nav_buttons = {}
        for i, name in enumerate(["Setup", "Calibrate", "Tune Detection", "Track", "Settings"]):
            btn = ttk.Button(header, text=name, command=lambda n=name: self.show_page(n))
            btn.grid(row=0, column=i, padx=(0, 6), sticky="ew")
            self.nav_buttons[name] = btn
        for col in range(5):
            header.columnconfigure(col, weight=1)

        self.container = ttk.Frame(self)
        self.container.grid(row=1, column=0, sticky="nsew")
        self.container.rowconfigure(0, weight=1)
        self.container.columnconfigure(0, weight=1)

        self.pages = {
            "Setup": SetupPage(self.container, self),
            "Calibrate": CalibratePage(self.container, self),
            "Tune Detection": TunePage(self.container, self),
            "Track": TrackPage(self.container, self),
            "Settings": SettingsPage(self.container, self),
        }
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

        self.status = ttk.Label(self, text="Setup required as first step", anchor="w", padding=(10, 4))
        self.status.grid(row=2, column=0, sticky="ew")
        self.step_state = {"setup": False, "calibrate": False, "tune": False}
        self.show_page("Setup")
        self._refresh_nav_state()

    def _show_splash(self) -> None:
        self.withdraw()
        splash = SplashScreen(self)
        self.after(1200, lambda: self._end_splash(splash))

    def _end_splash(self, splash: SplashScreen) -> None:
        try:
            splash.destroy()
        except Exception:
            pass
        self.deiconify()

    def _refresh_nav_state(self) -> None:
        self.nav_buttons["Setup"].configure(state="normal")
        self.nav_buttons["Settings"].configure(state="normal")
        self.nav_buttons["Calibrate"].configure(state="normal" if self.step_state["setup"] else "disabled")
        self.nav_buttons["Tune Detection"].configure(state="normal")
        self.nav_buttons["Track"].configure(state="normal" if self.step_state["setup"] else "disabled")

    def set_step_completed(self, step: str) -> None:
        self.step_state[step] = True
        self._refresh_nav_state()
        if step == "setup":
            self.status.configure(text="Setup complete")
        elif step == "calibrate":
            self.status.configure(text="Calibration complete")
        elif step == "tune":
            self.status.configure(text="Detection tuned")

    def show_page(self, name: str) -> None:
        for other_name, other_page in self.pages.items():
            if other_name != name and hasattr(other_page, "on_hide"):
                try:
                    other_page.on_hide()
                except Exception:
                    pass
        page = self.pages[name]
        page.show()
        self.status.configure(text=f"{name} page")

    def connect_controller(self) -> str:
        device = self.state.device
        self.camera_service.set_index(device.camera_index or 0)
        if device.board_connection.lower() == "ethernet":
            info = self.controller.open_ethernet(device.ethernet_ip, device.ethernet_port)
        else:
            info = self.controller.open_usb(self.state.device.usb_com_index)
        return info

    def startup_controller(self) -> None:
        self.controller.startup()

    def load_models(self) -> None:
        path = Path(self.state.model_path)
        if path.exists():
            self.models = load_models_npz(str(path))

    def on_close(self) -> None:
        self.stop_event.set()
        try:
            self.controller.close()
        except Exception:
            pass
        try:
            self.camera_service.release()
        except Exception:
            pass
        save_state(self.state)
        self.destroy()


def main() -> None:
    app = LaserTrackerApp()
    try:
        app.load_models()
    except Exception:
        pass
    app.mainloop()


if __name__ == "__main__":
    main()
