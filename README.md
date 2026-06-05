# Laser Tracker App

## Layout

- `app.py`: main Tkinter application with Setup, Calibrate, Tune Detection, Track, and Settings pages.
- `utils.py`: camera discovery, serial-port discovery, Galil controller wrapper, settings persistence.
- `calibration.py`: calibration sweep, inverse mapping fit, model save/load.
- `laserTracker_UI.py`: detection engine and live tuning widget.

## Start

```bash
python -m laser_tracker_app.main
```

If `gclib` is not installed, the controller wrapper falls back to mock mode so the UI can still be opened.
