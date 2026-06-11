"""Shared utilities for the laser tracker application.

This module keeps the class-based controller wrapper used by the app while
adding the startup, calibration, and homing routines needed for setup.

Expected optional dependencies:
  - gclib
  - pyserial (serial.tools.list_ports)
  - opencv-python
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import gclib  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    gclib = None

try:
    from serial.tools import list_ports
except Exception:  # pragma: no cover - optional dependency
    list_ports = None


CONFIG_FILE = Path.home() / ".laser_tracker_settings.json"
DEFAULT_MODEL_FILE = Path.home() / ".laser_tracker_inverse_models.npz"

# Software travel limits in mm (converted to counts by * 1000 inside safe_move)
AXIS_LIMIT_LOW_MM: float = -90.0
AXIS_LIMIT_HIGH_MM: float = 5.0


class GalilError(Exception):
    """Raised when a Galil command times out or the controller rejects it."""


class MotionError(Exception):
    """Raised when a requested move exceeds software limits."""


@dataclass
class DeviceSelection:
    camera_index: Optional[int] = None
    board_connection: str = "USB"  # USB or Ethernet
    usb_com_index: Optional[str] = None
    usb_device: Optional[str] = None
    ethernet_ip: str = "192.168.0.2"
    ethernet_port: int = 23


@dataclass
class DetectionConfig:
    color: str = "red"  # red, green, blue
    method: str = "diff"  # diff or hsv
    blur_ksize: int = 9
    min_abs_brightness: int = 200
    thresh_percent: float = 90.0
    area_min: float = 5.0
    area_max: float = 2000.0
    display: str = "image"  # image or mask
    overlay: str = "on"  # on or off


@dataclass
class MotionSettings:
    min_displacement: float = 0.0
    max_displacement: float = 50.0
    acceleration: float = 2500 * 1000.0
    deceleration: float = 2500 * 1000.0
    speed: float = 10 * 1000 * 1000.0
    max_torque: float = 5.0
    fire_output_bit: int = 1
    lock_tolerance_px: float = 12.0
    red_channel: str = "red"
    blue_channel: str = "blue"


@dataclass
class AppState:
    device: DeviceSelection = field(default_factory=DeviceSelection)
    detection: DetectionConfig = field(default_factory=DetectionConfig)  # target laser
    calibration_detection: DetectionConfig = field(default_factory=lambda: DetectionConfig(color="green"))
    motion: MotionSettings = field(default_factory=MotionSettings)
    model_path: str = str(DEFAULT_MODEL_FILE)
    inverse_method: str = "poly"
    stage: str = "setup"  # setup, calibrated, tuned, tracking

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": asdict(self.device),
            "detection": asdict(self.detection),
            "calibration_detection": asdict(self.calibration_detection),
            "motion": asdict(self.motion),
            "model_path": self.model_path,
            "inverse_method": self.inverse_method,
            "stage": self.stage,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppState":
        state = cls()
        if not data:
            return state
        for key in ("device", "detection", "calibration_detection", "motion"):
            if key in data and isinstance(data[key], dict):
                target = getattr(state, key)
                for field_name, value in data[key].items():
                    if hasattr(target, field_name):
                        setattr(target, field_name, value)
        state.model_path = data.get("model_path", state.model_path)
        state.inverse_method = data.get("inverse_method", state.inverse_method)
        state.stage = data.get("stage", state.stage)
        return state


@dataclass
class SerialPortInfo:
    device: str
    name: str
    description: str
    manufacturer: str
    hwid: str


class GalilController:
    """Small wrapper around gclib with a mock fallback for development."""

    def __init__(self) -> None:
        self._g = None
        self._connected = False
        self._mock = gclib is None
        self._connection_label = "disconnected"
        self.command_log: List[str] = []
        self._motion_settings = MotionSettings()
        self._axes_running = False  # True after first BG; PA-only updates until stop

        if not self._mock:
            self._g = gclib.py()  # type: ignore[attr-defined]

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def connection_label(self) -> str:
        return self._connection_label

    @property
    def mock(self) -> bool:
        return self._mock

    def _require_controller(self) -> None:
        if not self._mock and self._g is None:
            raise RuntimeError("Controller is not initialized")

    def open_usb(self, device: str) -> str:
        if self._mock:
            self._connected = True
            self._connection_label = f"MOCK USB {device}"
            return self._connection_label
        self._require_controller()
        assert self._g is not None
        self._g.GOpen(device)
        self._connected = True
        self._connection_label = f"USB {device}"
        return self._g.GInfo()

    def open_ethernet(self, ip_address: str, port: int = 23) -> str:
        spec = f"{ip_address} --port {port}"
        if self._mock:
            self._connected = True
            self._connection_label = f"MOCK ETH {ip_address}:{port}"
            return self._connection_label
        self._require_controller()
        assert self._g is not None
        self._g.GOpen(spec)
        self._connected = True
        self._connection_label = f"ETH {ip_address}:{port}"
        return self._g.GInfo()

    def close(self) -> None:
        if self._g is not None and self._connected and not self._mock:
            try:
                self._g.GClose()
            except Exception:
                pass
        self._connected = False
        self._connection_label = "disconnected"
        self._axes_running = False

    def info(self) -> str:
        if self._mock:
            return f"MOCK controller ({self._connection_label})"
        if self._g is None:
            return "No controller object"
        try:
            return self._g.GInfo()
        except Exception as exc:  # pragma: no cover - hardware specific
            return f"Controller info unavailable: {exc}"

    def command(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        self.command_log.append(text)
        if self._mock:
            return ":"
        self._require_controller()
        assert self._g is not None
        try:
            return self._g.GCommand(text)
        except Exception as exc:
            raise GalilError(f"Command '{text}' failed: {exc}") from exc

    def query(self, text: str) -> str:
        return self.command(text)

    def stop_all(self) -> None:
        try:
            self.command("ST")
        except Exception:
            pass
        self._axes_running = False

    def pulse_output(self, bit: int, pulse_seconds: float = 0.05) -> None:
        self.command(f"SB {int(bit)}")
        time.sleep(max(0.0, float(pulse_seconds)))
        self.command(f"CB {int(bit)}")

    def apply_motion_settings(self, settings: MotionSettings) -> None:
        self._motion_settings = settings
        self.command(f"AC {settings.acceleration},{settings.acceleration}")
        self.command(f"DC {settings.deceleration},{settings.deceleration}")
        self.command(f"TK {settings.max_torque},{settings.max_torque}")
        self.command(f"SP {int(settings.speed)},{int(settings.speed)}")

    def safe_move_fast(self, value1_mm: float = 0.0, value2_mm: float = 0.0) -> None:
        value1 = int(round(value1_mm * 1000))
        value2 = int(round(value2_mm * 1000))
        high = int(round(AXIS_LIMIT_HIGH_MM * 1000))
        low = int(round(AXIS_LIMIT_LOW_MM * 1000))
        if not (low <= value1 <= high):
            raise MotionError(f"A move out of safe range: {value1_mm} mm")
        if not (low <= value2 <= high):
            raise MotionError(f"B move out of safe range: {value2_mm} mm")
        self.command(f"PAA={value1}")
        self.command(f"PAB={value2}")
        self.command("BGAB")
        if not self._axes_running:
            self.command("BGAB")
            self._axes_running = True

    def safe_move(self, axis: str, value1_mm: float = 0.0, value2_mm: float = 0.0, wait: bool = False) -> None:
        axis = axis.upper()
        value1 = int(round(value1_mm * 1000))
        value2 = int(round(value2_mm * 1000))

        high = int(round(AXIS_LIMIT_HIGH_MM * 1000))
        low = int(round(AXIS_LIMIT_LOW_MM * 1000))

        if axis in ("A", "AB") and not (low <= value1 <= high):
            raise MotionError(f"A move out of safe range: {value1_mm} mm")
        if axis in ("B", "AB") and not (low <= value2 <= high):
            raise MotionError(f"B move out of safe range: {value2_mm} mm")

        if axis == "A":
            self.command(f"PAA={value1}")
            if not self._axes_running:
                self.command("BGA")
                self._axes_running = True
        elif axis == "B":
            self.command(f"PAB={value2}")
            if not self._axes_running:
                self.command("BGB")
                self._axes_running = True
        elif axis == "AB":
            self.command(f"PAA={value1}")
            self.command(f"PAB={value2}")
            if not self._axes_running:
                self.command("BGAB")
                self._axes_running = True
        else:
            raise MotionError("Axis must be 'A', 'B', or 'AB'")

        if wait:
            check_a = axis in ("A", "AB")
            check_b = axis in ("B", "AB")
            deadline = time.time() + 30.0
            while time.time() < deadline:
                a_done = (not check_a) or int(float(self.query("MG _BGA"))) == 0
                b_done = (not check_b) or int(float(self.query("MG _BGB"))) == 0
                if a_done and b_done:
                    break
                time.sleep(0.01)
            self._axes_running = False

    # ------------------------------------------------------------------
    # Setup routines
    # ------------------------------------------------------------------
    def high_pid(self) -> None:
        self.command("MO")
        self.command("KD220,220")
        self.command("KP26,26")
        self.command("KI0.5,0.5")
        self.command("FV0,0")
        self.command("FA1.25,1.25")
        self.command(f"SP{int(self._motion_settings.speed)},{int(self._motion_settings.speed)}")

    def calibrate_axis(self, axis: str, timeout_s: float = 35.0) -> None:
        """Run commutation calibration for axis A or B."""
        axis = axis.upper()
        if axis not in ("A", "B"):
            raise ValueError("axis must be 'A' or 'B'")

        if self._mock:
            self.command(f"CALIBRATE {axis}")
            return

        if axis == "A":
            self.command("BAA")
            self.command("BMA=60000")
            self.command("BIA=-1")
            self.command("BCA")
            hall0 = int(float(self.query("QHA")))
            self.command("SHA")
            self.command("JGA=-1000")
            self.command("BGA")
        else:
            self.command("BAB")
            self.command("BMB=60000")
            self.command("BIB=-1")
            self.command("BCB")
            hall0 = int(float(self.query("QHB")))
            self.command("SHB")
            self.command("JGB=-1000")
            self.command("BGB")

        deadline = time.time() + float(timeout_s)
        while True:
            time.sleep(0.002)
            hall = int(float(self.query(f"QH{axis}")))
            if hall != hall0:
                break
            if time.time() > deadline:
                self.command(f"ST{axis}")
                raise GalilError(f"{axis} commutation timeout")

        self.command(f"ST{axis}")

    def calibrate_axes(self, timeout_s: float = 35.0) -> None:
        """Run commutation calibration on both axes in parallel."""
        if self._mock:
            self.command("CALIBRATE A")
            self.command("CALIBRATE B")
            return

        # Setup axis A
        self.command("BAA")
        self.command("BMA=60000")
        self.command("BIA=-1")
        self.command("BCA")
        hall0_a = int(float(self.query("QHA")))
        self.command("SHA")
        self.command("JGA=-1000")

        # Setup axis B
        self.command("BAB")
        self.command("BMB=60000")
        self.command("BIB=-1")
        self.command("BCB")
        hall0_b = int(float(self.query("QHB")))
        self.command("SHB")
        self.command("JGB=-1000")

        # Begin both axes simultaneously
        self.command("BGAB")

        # Poll both hall sensors in one loop until both change
        hall0 = {"A": hall0_a, "B": hall0_b}
        pending: set = {"A", "B"}
        deadline = time.time() + timeout_s
        while pending:
            time.sleep(0.002)
            if time.time() > deadline:
                for a in pending:
                    self.command(f"ST{a}")
                raise GalilError(f"Commutation timeout: axes {pending} still pending")
            for a in list(pending):
                if int(float(self.query(f"QH{a}"))) != hall0[a]:
                    self.command(f"ST{a}")
                    pending.discard(a)

    def calibration(self) -> None:
        """Configure PID and calibrate both axes in parallel."""
        self.high_pid()
        time.sleep(0.1)
        self.calibrate_axes()

    def home_axis(self, axis: str, timeout_s: float = 20.0) -> None:
        """Index-home a single axis and define zero (single-axis, for debug use)."""
        axis = axis.upper()
        if axis not in ("A", "B"):
            raise ValueError("axis must be 'A' or 'B'")

        if self._mock:
            self.command(f"HOME {axis}")
            return

        self.command(f"AL T{axis}")
        initial = float(self.query(f"RL {axis}"))
        self.command(f"JG{axis}=-2000")
        self.command(f"BG{axis}")

        deadline = time.time() + float(timeout_s)
        while True:
            current = float(self.query(f"RL {axis}"))
            time.sleep(0.01)
            if current != initial:
                break
            if time.time() > deadline:
                self.command(f"ST{axis}")
                raise GalilError(f"{axis} homing timeout waiting for latch transition")

        self.command(f"ST{axis}")
        latched = float(self.query(f"RL{axis}"))
        self.command(f"PA{axis}={int(latched)}")
        self.command(f"BG{axis}")
        time.sleep(3)
        self.command(f"KI{axis}=0.1")
        time.sleep(0.5)
        self.command(f"KI{axis}=0")
        time.sleep(1.0)
        tp = float(self.query(f"TP {axis}"))
        rp = float(self.query(f"RP {axis}"))
        self.command(f"DP{axis}={int(tp - rp)}")
        self.command(f"PA{axis}=0")
        self.command(f"BG{axis}")
        time.sleep(1.0)

    def home_axes(self, timeout_s: float = 20.0) -> None:
        """Index-home both axes in parallel.

        Both axes jog and latch simultaneously. The post-latch settle
        sleeps are shared across both axes, roughly halving homing time.
        """
        if self._mock:
            self.command("HOME A")
            self.command("HOME B")
            return

        # Arm latches on both axes
        self.command("AL TA")
        self.command("AL TB")
        initial = {a: float(self.query(f"RL {a}")) for a in ["A", "B"]}

        # Jog both toward the latch simultaneously
        self.command("JGA=-2000")
        self.command("JGB=-2000")
        self.command("BGAB")

        # Wait for both latches in one polling loop
        pending: set = {"A", "B"}
        latched: dict = {}
        deadline = time.time() + timeout_s
        while pending:
            time.sleep(0.01)
            if time.time() > deadline:
                self.command("STAB")
                raise GalilError(f"Homing timeout: axes {pending} waiting for latch")
            for a in list(pending):
                if float(self.query(f"RL {a}")) != initial[a]:
                    self.command(f"ST{a}")
                    latched[a] = float(self.query(f"RL{a}"))
                    pending.discard(a)

        # Move both to their latched positions simultaneously
        self.command(f"PAA={int(latched['A'])}")
        self.command(f"PAB={int(latched['B'])}")
        self.command("BGAB")
        time.sleep(3)  # covers both axes

        # Integrator pulse on both simultaneously
        self.command("KI 0.1,0.1")
        time.sleep(0.5)
        self.command("KI 0,0")
        time.sleep(1.0)

        # Define position offset and drive both to zero simultaneously
        for a in ["A", "B"]:
            tp = float(self.query(f"TP {a}"))
            rp = float(self.query(f"RP {a}"))
            self.command(f"DP{a}={int(tp - rp)}")
        self.command("SHAB")
        self.command("PAA=0")
        self.command("PAB=0")
        self.command("BGAB")
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if int(float(self.query("MG _BGA"))) == 0 and int(float(self.query("MG _BGB"))) == 0:
                break
            time.sleep(0.01)

    def homing(self) -> None:
        """Home both axes A and B in parallel."""
        self.home_axes()

    def move_until_stall(
        self,
        direction: int = 1,
        jog_speed: float = 1000.0,
        tl: float = 1.8,
        torque_frac_of_tl: float = 0.85,
        vel_eps: float = 50.0,
        err_thresh: float = 3000.0,
        pos_eps: float = 2.0,
        hold_s: float = 0.1,
        poll_s: float = 0.01,
        timeout_s: float = 30.0,
    ) -> None:
        """Jog both axes simultaneously until both stall against a hard stop.

        Stall is confirmed per axis when the following persist for hold_s:
          - |TV| <= vel_eps  (velocity near zero)
          - |TT| >= torque_thresh  OR  |TE| >= err_thresh  OR  TP not changing
        """
        if self._mock:
            self.command("STALL A")
            self.command("STALL B")
            return

        torque_thresh = torque_frac_of_tl * tl
        speed = direction * abs(jog_speed)

        # Enable and start both axes jogging simultaneously
        self.command("SHAB")
        self.command("JG 0,0")
        self.command("BGAB")
        time.sleep(0.5)
        self.command(f"JG {speed},{speed}")
        self.command("BGAB")

        t0 = time.time()
        pending: set = {"A", "B"}
        stall_start: dict = {"A": None, "B": None}
        tp_ref = {a: float(self.command(f"TP{a}")) for a in ["A", "B"]}
        tp_ref_t: dict = {"A": time.time(), "B": time.time()}

        while pending:
            now = time.time()
            if now - t0 > timeout_s:
                for a in pending:
                    self.command(f"ST{a}")
                raise GalilError(f"move_until_stall timeout: axes {pending} after {timeout_s}s")

            for a in list(pending):
                tv = float(self.command(f"TV{a}"))
                te = float(self.command(f"TE{a}"))
                tt = float(self.command(f"TT{a}"))
                tp = float(self.command(f"TP{a}"))

                dt = now - tp_ref_t[a]
                dtp = abs(tp - tp_ref[a])
                tp_frozen = (dt >= hold_s) and (dtp < pos_eps)
                vel_low = abs(tv) <= vel_eps
                effort_high = (abs(tt) >= torque_thresh) or (abs(te) >= err_thresh)
                stalled_now = vel_low and (effort_high or tp_frozen)

                if stalled_now:
                    if stall_start[a] is None:
                        stall_start[a] = now
                    elif (now - stall_start[a]) >= hold_s:
                        self.command(f"ST{a}")
                        pending.discard(a)
                else:
                    stall_start[a] = None
                    if dt >= hold_s:
                        tp_ref[a] = tp
                        tp_ref_t[a] = now

            time.sleep(poll_s)

    def startup(self) -> None:
        """Full bring-up: calibration, stall-find hard stops, then home."""
        self.calibration()
        self.move_until_stall(direction=1, jog_speed=3000, tl=1.8, torque_frac_of_tl=0.85)
        self.homing()


# -----------------------------------------------------------------------------
# Port and camera discovery
# -----------------------------------------------------------------------------

def get_usb_com_ports() -> Tuple[List[SerialPortInfo], Optional[str]]:
    ports: List[SerialPortInfo] = []
    if list_ports is None:
        return ports, None

    for port in list_ports.comports():
        hwid = getattr(port, "hwid", "") or ""
        if "USB" in hwid.upper():
            ports.append(
                SerialPortInfo(
                    device=getattr(port, "device", ""),
                    name=getattr(port, "name", ""),
                    description=getattr(port, "description", ""),
                    manufacturer=getattr(port, "manufacturer", ""),
                    hwid=hwid,
                )
            )

    active_port: Optional[str] = None
    if gclib is None:
        return ports, None

    for p in ports:
        g = gclib.py()  # type: ignore[attr-defined]
        try:
            g.GOpen(f"{p.device}")
            print(g.GInfo())
            active_port = p.device
            break
        except Exception:
            pass

    return ports, active_port


def default_video_backend() -> int:
    return cv2.CAP_DSHOW if platform.system().lower().startswith("win") else cv2.CAP_ANY


def find_connected_camera(max_index: int = 10, backend: Optional[int] = None) -> Optional[int]:
    backend = default_video_backend() if backend is None else backend
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened():
                return idx
        finally:
            cap.release()
    return None


def open_camera(camera_index: int, backend: Optional[int] = None) -> cv2.VideoCapture:
    backend = default_video_backend() if backend is None else backend
    cap = cv2.VideoCapture(int(camera_index), backend)
    return cap


# -----------------------------------------------------------------------------
# State persistence
# -----------------------------------------------------------------------------

def load_state(path: Path = CONFIG_FILE) -> AppState:
    if not path.exists():
        return AppState()
    try:
        data = json.loads(path.read_text())
        return AppState.from_dict(data)
    except Exception:
        return AppState()


def save_state(state: AppState, path: Path = CONFIG_FILE) -> None:
    path.write_text(json.dumps(state.to_dict(), indent=2, sort_keys=True))


def safe_float(text: str, default: float) -> float:
    try:
        return float(text)
    except Exception:
        return default


def safe_int(text: str, default: int) -> int:
    try:
        return int(float(text))
    except Exception:
        return default


# -----------------------------------------------------------------------------
# Compatibility wrappers
# -----------------------------------------------------------------------------

def calibration(controller: GalilController) -> None:
    controller.calibration()


def homing(controller: GalilController) -> None:
    controller.homing()


def startup(controller: GalilController) -> None:
    controller.startup()


def safe_move(controller: GalilController, axis: str, value1_mm: float = 0.0, value2_mm: float = 0.0, wait: bool = False) -> None:
    controller.safe_move(axis=axis, value1_mm=value1_mm, value2_mm=value2_mm, wait=wait)


def frame_to_photoimage(frame: np.ndarray, width: int, height: int) -> ImageTk.PhotoImage:
    """Convert a BGR OpenCV frame to a scaled ImageTk.PhotoImage for display in a Tkinter label."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return ImageTk.PhotoImage(Image.fromarray(resized))


__all__ = [
    "AppState",
    "AXIS_LIMIT_HIGH_MM",
    "AXIS_LIMIT_LOW_MM",
    "CONFIG_FILE",
    "DEFAULT_MODEL_FILE",
    "DetectionConfig",
    "DeviceSelection",
    "GalilController",
    "GalilError",
    "MotionError",
    "MotionSettings",
    "SerialPortInfo",
    "calibration",
    "default_video_backend",
    "find_connected_camera",
    "get_usb_com_ports",
    "homing",
    "load_state",
    "open_camera",
    "safe_float",
    "safe_int",
    "safe_move",
    "save_state",
    "startup",
    "frame_to_photoimage",
]
