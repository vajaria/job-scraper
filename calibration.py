from __future__ import annotations

import csv
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from laserTracker_UI import DetectionConfig, DetectionEngine
from utils import AXIS_LIMIT_HIGH_MM, AXIS_LIMIT_LOW_MM, GalilController


@dataclass
class CalibrationSample:
    arm1: float
    arm2: float
    x: float
    y: float
    score: float = 0.0


@dataclass
class CalibrationSettings:
    arm1_values: Sequence[float] = field(default_factory=lambda: np.linspace(AXIS_LIMIT_HIGH_MM, AXIS_LIMIT_LOW_MM, 10))
    arm2_values: Sequence[float] = field(default_factory=lambda: np.linspace(AXIS_LIMIT_HIGH_MM, AXIS_LIMIT_LOW_MM, 10))
    settle_seconds: float = 0.2
    capture_attempts: int = 10
    attempt_delay: float = 0.05
    out_csv: str = "calibration_data.csv"
    poly_degree: int = 3
    holdout_frac: float = 0.2


class NearestNeighborInverse:
    def __init__(self, xy: np.ndarray, arm12: np.ndarray):
        self.xy = xy.astype(np.float32)
        self.arm12 = arm12.astype(np.float32)

    def predict(self, x: float, y: float, k: int = 8, eps: float = 1e-9) -> Tuple[float, float]:
        q = np.array([x, y], dtype=np.float32)
        d2 = np.sum((self.xy - q[None, :]) ** 2, axis=1)
        idx = np.argsort(d2)[:k]
        d = np.sqrt(d2[idx]) + eps
        w = 1.0 / d
        w = w / np.sum(w)
        pred = np.sum(self.arm12[idx] * w[:, None], axis=0)
        return float(pred[0]), float(pred[1])


# -----------------------------------------------------------------------------
# Feature engineering and inverse mapping fit
# -----------------------------------------------------------------------------

def poly_features_xy(xy: np.ndarray, degree: int) -> np.ndarray:
    x = xy[:, 0]
    y = xy[:, 1]
    feats = [np.ones_like(x)]
    for d in range(1, degree + 1):
        for i in range(d + 1):
            feats.append((x ** (d - i)) * (y ** i))
    return np.vstack(feats).T


def fit_poly2d(xy: np.ndarray, target: np.ndarray, degree: int, ridge: float = 1e-6) -> np.ndarray:
    phi = poly_features_xy(xy, degree)
    a = phi.T @ phi + ridge * np.eye(phi.shape[1])
    b = phi.T @ target
    return np.linalg.solve(a, b)


def predict_poly2d(xy: np.ndarray, w: np.ndarray, degree: int) -> np.ndarray:
    phi = poly_features_xy(xy, degree)
    return phi @ w


@dataclass
class InverseModelBundle:
    poly_degree: int
    poly_arm1_w: np.ndarray
    poly_arm2_w: np.ndarray
    nn_xy: np.ndarray
    nn_arm12: np.ndarray

    def predict(self, x: float, y: float, method: str = "poly") -> Tuple[float, float]:
        return inverse_predict(self.as_dict(), x, y, method=method)

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "poly_degree": self.poly_degree,
            "poly_arm1_w": self.poly_arm1_w,
            "poly_arm2_w": self.poly_arm2_w,
            "nn_xy": self.nn_xy,
            "nn_arm12": self.nn_arm12,
        }


# -----------------------------------------------------------------------------
# Pre-scan: single L-shaped sweep to derive uniform-pixel arm values for both axes
# -----------------------------------------------------------------------------

def _invert_to_uniform(arms: np.ndarray, cxs: np.ndarray, n: int, label: str,
                        log: Optional[Callable[[str], None]]) -> np.ndarray:
    if len(arms) < 3:
        if log:
            log(f"Pre-scan {label}: too few detections — falling back to uniform arm spacing.")
        return np.linspace(AXIS_LIMIT_HIGH_MM, AXIS_LIMIT_LOW_MM, n)
    order = np.argsort(cxs)
    cxs_s, arms_s = cxs[order], arms[order]
    targets = np.linspace(cxs_s[0], cxs_s[-1], n)
    result = np.interp(targets, cxs_s, arms_s)
    if log:
        log(f"Pre-scan {label}: range [{result[0]:.1f}, {result[-1]:.1f}] mm")
    return result


def prescan_uniform_arm_values(
    controller: GalilController,
    frame_provider: Callable[[], Optional[np.ndarray]],
    n_steps: int,
    detection_config: Optional[DetectionConfig] = None,
    n_probe: int = 7,
    settle_seconds: float = 0.25,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single L-shaped pre-scan returning uniform-pixel arm values for both axes.

    Leg 1: arm1 sweeps HIGH→LOW, arm2 fixed at HIGH.
    Leg 2: arm2 sweeps HIGH→LOW, arm1 fixed at LOW (continuous from leg 1 end).
    Total moves: 2 * n_probe. Returns (arm1_values, arm2_values).
    """
    detector = DetectionEngine(detection_config or DetectionConfig(color="green"))
    probe = np.linspace(AXIS_LIMIT_HIGH_MM, AXIS_LIMIT_LOW_MM, n_probe)

    arms1: List[float] = []
    cxs1: List[float] = []
    arms2: List[float] = []
    cxs2: List[float] = []

    if log:
        log(f"Pre-scan leg 1: arm1 sweep ({n_probe} points)...")
    for pos in probe:
        controller.safe_move("AB", pos, AXIS_LIMIT_HIGH_MM, wait=True)
        time.sleep(settle_seconds)
        frame = frame_provider()
        if frame is None:
            continue
        result = detector.detect(frame)
        if result.found:
            arms1.append(pos)
            cxs1.append(result.cx)
        elif log:
            log(f"Pre-scan leg 1: no detection at arm1={pos:.1f}")

    if log:
        log(f"Pre-scan leg 2: arm2 sweep ({n_probe} points)...")
    for pos in probe:
        controller.safe_move("AB", AXIS_LIMIT_LOW_MM, pos, wait=True)
        time.sleep(settle_seconds)
        frame = frame_provider()
        if frame is None:
            continue
        result = detector.detect(frame)
        if result.found:
            arms2.append(pos)
            cxs2.append(result.cx)
        elif log:
            log(f"Pre-scan leg 2: no detection at arm2={pos:.1f}")

    arm1_values = _invert_to_uniform(np.array(arms1), np.array(cxs1), n_steps, "arm1", log)
    arm2_values = _invert_to_uniform(np.array(arms2), np.array(cxs2), n_steps, "arm2", log)
    return arm1_values, arm2_values


# -----------------------------------------------------------------------------
# Dataset acquisition
# -----------------------------------------------------------------------------

def collect_dataset(
    controller: GalilController,
    frame_provider: Callable[[], Optional[np.ndarray]],
    arm1_values: Sequence[float],
    arm2_values: Sequence[float],
    detection_config: Optional[DetectionConfig] = None,
    settle_seconds: float = 0.25,
    capture_attempts: int = 10,
    attempt_delay: float = 0.05,
    out_csv: str = "calibration_data.csv",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[int, int, float, float], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> np.ndarray:
    """Move the projector through a grid, capture the laser, and save samples."""

    def emit(message: str) -> None:
        if log is not None:
            log(message)

    detector = DetectionEngine(detection_config or DetectionConfig(color="green", method="diff"))

    rows: List[CalibrationSample] = []
    total = len(arm1_values) * len(arm2_values)
    count = 0

    for pass_idx, a1 in enumerate(arm1_values):
        arm2_pass = list(arm2_values) if pass_idx % 2 == 0 else list(reversed(arm2_values))
        for a2 in arm2_pass:
            if stop_event is not None and stop_event.is_set():
                emit("Calibration cancelled.")
                break

            count += 1
            emit(f"[{count}/{total}] Move ordered: arm1={a1:.3f}, arm2={a2:.3f}")
            controller.safe_move("AB", float(a1), float(a2), wait=True)
            emit("Move executed")
            time.sleep(settle_seconds)
            if float(a2) == float(next(iter(arm2_values))):
                time.sleep(settle_seconds * 2)

            best: Optional[CalibrationSample] = None
            for _ in range(int(capture_attempts)):
                if stop_event is not None and stop_event.is_set():
                    break
                frame = frame_provider()
                if frame is None:
                    time.sleep(attempt_delay)
                    continue

                result = detector.detect(frame)
                if result.found:
                    sample = CalibrationSample(float(a1), float(a2), float(result.cx), float(result.cy), float(result.score))
                    best = sample if best is None or sample.score > best.score else best
                    emit(f"Point detected at ({result.cx}, {result.cy})")
                    if progress is not None:
                        progress(count, total, float(result.cx), float(result.cy))
                    break
                time.sleep(attempt_delay)

            if best is not None:
                rows.append(best)
                emit(f"Acquiring {count}/{total}")
            else:
                emit("No dot detected at this position")

        if stop_event is not None and stop_event.is_set():
            break

    array = np.array([[r.arm1, r.arm2, r.x, r.y, r.score] for r in rows], dtype=np.float64)
    _save_dataset_csv(array, out_csv)
    emit(f"Saved {len(rows)} samples to {out_csv}")
    return array


def _save_dataset_csv(data: np.ndarray, out_csv: str) -> None:
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm1", "arm2", "x", "y", "score"])
        writer.writerows(data.tolist())


# -----------------------------------------------------------------------------
# Model fitting and persistence
# -----------------------------------------------------------------------------

def build_inverse_models(
    data: np.ndarray,
    poly_degree: int = 3,
    holdout_frac: float = 0.2,
    log: Optional[Callable[[str], None]] = None,
) -> InverseModelBundle:
    if data.shape[0] < 10:
        raise ValueError("Calibration dataset is too small")

    def emit(message: str) -> None:
        if log is not None:
            log(message)

    arm1 = data[:, 0]
    arm2 = data[:, 1]
    xy = data[:, 2:4]

    idx = np.arange(len(data))
    np.random.shuffle(idx)
    split = max(1, int(len(idx) * (1.0 - holdout_frac)))
    tr, te = idx[:split], idx[split:]

    xy_tr, xy_te = xy[tr], xy[te]
    a1_tr, a1_te = arm1[tr], arm1[te]
    a2_tr, a2_te = arm2[tr], arm2[te]

    w1 = fit_poly2d(xy_tr, a1_tr, degree=poly_degree, ridge=1e-4)
    w2 = fit_poly2d(xy_tr, a2_tr, degree=poly_degree, ridge=1e-4)

    a1_pred = predict_poly2d(xy_te, w1, degree=poly_degree)
    a2_pred = predict_poly2d(xy_te, w2, degree=poly_degree)
    a1_rmse = math.sqrt(np.mean((a1_pred - a1_te) ** 2))
    a2_rmse = math.sqrt(np.mean((a2_pred - a2_te) ** 2))
    emit(f"Polynomial inverse validation: degree={poly_degree}, arm1 RMSE={a1_rmse:.6f}, arm2 RMSE={a2_rmse:.6f}")

    nn = NearestNeighborInverse(xy_tr, np.column_stack([a1_tr, a2_tr]))
    nn_err1: List[float] = []
    nn_err2: List[float] = []
    for (x, y), t1, t2 in zip(xy_te, a1_te, a2_te):
        p1, p2 = nn.predict(float(x), float(y), k=8)
        nn_err1.append((p1 - t1) ** 2)
        nn_err2.append((p2 - t2) ** 2)
    emit(
        "Nearest-neighbor inverse validation: k=8, "
        f"arm1 RMSE={math.sqrt(np.mean(nn_err1)):.6f}, arm2 RMSE={math.sqrt(np.mean(nn_err2)):.6f}"
    )

    return InverseModelBundle(
        poly_degree=poly_degree,
        poly_arm1_w=w1,
        poly_arm2_w=w2,
        nn_xy=xy_tr,
        nn_arm12=np.column_stack([a1_tr, a2_tr]),
    )


def save_models_npz(models: InverseModelBundle | Dict[str, np.ndarray], path: str) -> None:
    if isinstance(models, InverseModelBundle):
        models = models.as_dict()
    np.savez(
        path,
        poly_degree=int(models["poly_degree"]),
        poly_arm1_w=models["poly_arm1_w"],
        poly_arm2_w=models["poly_arm2_w"],
        nn_xy=models["nn_xy"],
        nn_arm12=models["nn_arm12"],
    )


def load_models_npz(path: str) -> InverseModelBundle:
    d = np.load(path, allow_pickle=True)
    return InverseModelBundle(
        poly_degree=int(d["poly_degree"]),
        poly_arm1_w=d["poly_arm1_w"],
        poly_arm2_w=d["poly_arm2_w"],
        nn_xy=d["nn_xy"],
        nn_arm12=d["nn_arm12"],
    )


def inverse_predict(models: Dict[str, np.ndarray] | InverseModelBundle, x: float, y: float, method: str = "poly") -> Tuple[float, float]:
    if isinstance(models, InverseModelBundle):
        models = models.as_dict()
    if method == "poly":
        xy = np.array([[x, y]], dtype=np.float64)
        deg = int(models["poly_degree"])
        a1 = float(predict_poly2d(xy, models["poly_arm1_w"], deg)[0])
        a2 = float(predict_poly2d(xy, models["poly_arm2_w"], deg)[0])
        return a1, a2
    if method == "nn":
        nn = NearestNeighborInverse(models["nn_xy"], models["nn_arm12"])
        return nn.predict(x, y, k=8)
    raise ValueError("method must be 'poly' or 'nn'")


# -----------------------------------------------------------------------------
# Convenience orchestration
# -----------------------------------------------------------------------------

def collect_and_fit(
    controller: GalilController,
    frame_provider: Callable[[], Optional[np.ndarray]],
    settings: Optional[CalibrationSettings] = None,
    detection_config: Optional[DetectionConfig] = None,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[int, int, float, float], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[np.ndarray, InverseModelBundle]:
    settings = settings or CalibrationSettings()
    data = collect_dataset(
        controller=controller,
        frame_provider=frame_provider,
        arm1_values=settings.arm1_values,
        arm2_values=settings.arm2_values,
        detection_config=detection_config,
        settle_seconds=settings.settle_seconds,
        capture_attempts=settings.capture_attempts,
        attempt_delay=settings.attempt_delay,
        out_csv=settings.out_csv,
        log=log,
        progress=progress,
        stop_event=stop_event,
    )
    models = build_inverse_models(data, poly_degree=settings.poly_degree, holdout_frac=settings.holdout_frac, log=log)
    return data, models


__all__ = [
    "CalibrationSample",
    "CalibrationSettings",
    "InverseModelBundle",
    "NearestNeighborInverse",
    "build_inverse_models",
    "collect_and_fit",
    "collect_dataset",
    "fit_poly2d",
    "inverse_predict",
    "load_models_npz",
    "poly_features_xy",
    "predict_poly2d",
    "save_models_npz",
]
