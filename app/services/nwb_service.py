
"""NWB inspection and extraction for optical physiology recordings.

Supports standard ophys Fluorescence/RoiResponseSeries and common fiber-
photometry TimeSeries layouts. Stimulation labels are read from explicit
NWB trials/interval metadata.
"""
from __future__ import annotations

from typing import Any
import numpy as np

_SIGNAL_HINTS = (
    "dff", "deltaf", "fluor", "photometry", "calcium",
    "gcamp", "465", "470", "green", "red", "demod"
)

_EXCLUDE_HINTS = (
    "opto", "stimulus", "stimulation", "laser",
    "ttl", "sync", "camera", "video"
)


def _to_array(data: Any) -> np.ndarray:
    arr = np.asarray(data[:], dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def _time_vector(series: Any, n: int) -> np.ndarray:
    timestamps = getattr(series, "timestamps", None)

    if timestamps is not None:
        t = np.asarray(timestamps[:], dtype=float)
    else:
        rate = getattr(series, "rate", None)
        if rate is None or float(rate) <= 0:
            raise ValueError(
                f"TimeSeries '{getattr(series, 'name', 'unknown')}' "
                "has neither timestamps nor a valid rate."
            )

        start = float(getattr(series, "starting_time", 0.0) or 0.0)
        t = start + np.arange(n, dtype=float) / float(rate)

    if (
        len(t) != n
        or len(t) < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError(
            f"TimeSeries '{getattr(series, 'name', 'unknown')}' "
            "has invalid timestamps."
        )

    return t


def _collect_signal_series(nwb) -> list[tuple[str, Any, str]]:
    found: list[tuple[str, Any, str]] = []
    seen: set[int] = set()

    def add(name: str, obj: Any, kind: str):
        if id(obj) in seen or not hasattr(obj, "data"):
            return

        cls = obj.__class__.__name__.lower()
        label = f"{name} {getattr(obj, 'name', '')}".lower()

        if any(x in label or x in cls for x in _EXCLUDE_HINTS):
            return

        if kind == "timeseries" and not any(x in label for x in _SIGNAL_HINTS):
            return

        shape = getattr(obj.data, "shape", None)
        if not shape or len(shape) not in (1, 2):
            return

        seen.add(id(obj))
        found.append((str(name), obj, kind))

    for module_name, module in nwb.processing.items():
        for interface_name, interface in module.data_interfaces.items():

            roi_series = getattr(interface, "roi_response_series", None)
            if roi_series:
                for name, series in roi_series.items():
                    add(
                        f"{module_name}/{interface_name}/{name}",
                        series,
                        "roi"
                    )

            time_series = getattr(interface, "time_series", None)
            if time_series:
                for name, series in time_series.items():
                    add(
                        f"{module_name}/{interface_name}/{name}",
                        series,
                        "timeseries"
                    )

            add(
                f"{module_name}/{interface_name}",
                interface,
                "timeseries"
            )

    for name, series in nwb.acquisition.items():
        add(f"acquisition/{name}", series, "timeseries")

    roi_series = [item for item in found if item[2] == "roi"]
    if roi_series:
        return roi_series

    time_series = [item for item in found if item[2] == "timeseries"]

    dff_series = [
        item for item in time_series
        if any(k in item[0].lower() for k in ("dff", "deltaf"))
    ]
    if dff_series:
        return dff_series

    calcium_series = [
        item for item in time_series
        if any(
            k in item[0].lower()
            for k in ("gcamp", "calcium", "green", "465", "470")
        )
    ]
    if calcium_series:
        return calcium_series

    non_reference = [
        item for item in time_series
        if not any(
            k in item[0].lower()
            for k in ("405", "isosbestic", "reference", "control")
        )
    ]

    return non_reference or time_series


def _number(row: Any, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        try:
            value = row.get(key)
            if value is not None and np.isfinite(float(value)):
                return float(value)
        except (TypeError, ValueError, AttributeError):
            continue

    return None


def _epochs_from_table(table: Any, table_name: str) -> list[dict[str, Any]]:
    epochs = []

    try:
        df = table.to_dataframe()
    except Exception:
        return epochs

    for _, row in df.iterrows():

        # Actual stimulation start and stop times
        start = _number(
            row,
            ("start_time", "start", "onset", "start_s")
        )

        stop = _number(
            row,
            ("stop_time", "stop", "offset", "stop_s")
        )

        duration = _number(
            row,
            ("duration_s", "duration", "stim_duration_s",
             "stimulus_duration")
        )

        if start is None:
            continue

        if stop is None and duration is not None:
            stop = start + duration

        if stop is None or stop <= start:
            continue

        # Actual NWB dataset column names are included below.
        wavelength = _number(
            row,
            (
                "wavelength_nm",
                "wavelength_in_nm",
                "wavelength",
                "laser_wavelength_nm",
                "laser_wavelength",
                "light_wavelength_nm"
            )
        )

        power = _number(
            row,
            (
                "power_mw",
                "power_in_mW",
                "power",
                "laser_power_mw",
                "laser_power",
                "stim_power_mw",
                "light_power_mw",
                "intensity_mw"
            )
        )

        frequency = _number(
            row,
            (
                "frequency_hz",
                "stimulus_frequency",
                "frequency",
                "stim_frequency_hz",
                "stim_frequency",
                "pulse_frequency_hz",
                "pulse_frequency"
            )
        )

        pulse_width = _number(
            row,
            (
                "pulse_width_ms",
                "pulse_length_in_ms",
                "pulse_width",
                "pulse_duration_ms",
                "pulse_duration",
                "width_ms"
            )
        )

        # Ignore rows without explicit stimulation parameters.
        if all(
            value is None
            for value in (wavelength, power, frequency, pulse_width)
        ):
            continue

        epochs.append({
            "start_s": start,
            "stop_s": stop,
            "duration_s": stop - start,
            "wavelength_nm": wavelength,
            "power_mw": power,
            "frequency_hz": frequency,
            "pulse_width_ms": pulse_width,
            "source_table": table_name,
        })

    return epochs


def _nwb_io(path: str):
    try:
        from pynwb import NWBHDF5IO
    except ImportError as exc:
        raise RuntimeError(
            "PyNWB is required to read NWB files. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    return NWBHDF5IO(path, "r", load_namespaces=True)


def inspect_nwb(path: str) -> dict[str, Any]:
    with _nwb_io(path) as io:
        nwb = io.read()

        signal_series = _collect_signal_series(nwb)

        rois: list[dict[str, str]] = []
        total_samples = 0
        sample_rates = []
        durations = []
        series_info = []
        global_roi = 0

        for name, series, kind in signal_series:
            shape = tuple(int(x) for x in series.data.shape)

            n_time = (
                len(series.timestamps)
                if getattr(series, "timestamps", None) is not None
                else shape[0]
            )

            if (
                len(shape) == 2
                and shape[0] != n_time
                and shape[1] == n_time
            ):
                n_channels = shape[0]
            else:
                n_channels = 1 if len(shape) == 1 else shape[1]

            try:
                times = _time_vector(series, n_time)
                rate = 1.0 / float(np.median(np.diff(times)))
                sample_rates.append(rate)
                durations.append(float(times[-1] - times[0]))
            except ValueError:
                rate = None

            channel_ids = []

            for channel in range(n_channels):
                rid = str(global_roi)
                global_roi += 1
                channel_ids.append(rid)

                rois.append({
                    "id": rid,
                    "label": f"{name} · channel {channel + 1}"
                })

            total_samples = max(total_samples, n_time)

            series_info.append({
                "name": name,
                "kind": kind,
                "shape": list(shape),
                "roi_ids": channel_ids,
                "sampling_rate_hz": rate
            })

        # Read stimulation events from actual NWB tables.
        epochs: list[dict[str, Any]] = []

        if getattr(nwb, "trials", None) is not None:
            epochs.extend(
                _epochs_from_table(nwb.trials, "trials")
            )

        if getattr(nwb, "intervals", None):
            for table_name, table in nwb.intervals.items():
                epochs.extend(
                    _epochs_from_table(table, str(table_name))
                )

        # Remove duplicate events.
        unique = {}

        for ep in epochs:
            key = (
                round(ep["start_s"], 6),
                round(ep["stop_s"], 6),
                ep.get("wavelength_nm"),
                ep.get("power_mw"),
                ep.get("frequency_hz"),
                ep.get("pulse_width_ms")
            )
            unique[key] = ep

        epochs = sorted(
            unique.values(),
            key=lambda x: x["start_s"]
        )

        return {
            "session_id": (
                str(nwb.session_id) if nwb.session_id else None
            ),
            "subject_id": (
                str(nwb.subject.subject_id)
                if nwb.subject and nwb.subject.subject_id
                else None
            ),
            "description": nwb.session_description,
            "n_rois": len(rois) or None,
            "n_trials": len(epochs) or None,
            "sampling_rate_hz": (
                float(np.median(sample_rates))
                if sample_rates else None
            ),
            "duration_s": max(durations) if durations else None,
            "rois": rois,
            "stimulation_epochs": epochs,
            "series": series_info,
        }


def extract_trace(
    path: str,
    roi_id: str
) -> tuple[list[float], list[float]]:

    try:
        target = int(roi_id)
    except (TypeError, ValueError):
        raise ValueError(
            "roi_id must be the numeric ROI/channel ID "
            "returned by dataset inspection."
        )

    if target < 0:
        raise ValueError("roi_id must be non-negative.")

    with _nwb_io(path) as io:
        nwb = io.read()
        offset = 0

        for _, series, _ in _collect_signal_series(nwb):
            shape = tuple(int(x) for x in series.data.shape)

            timestamps = getattr(series, "timestamps", None)

            n_time = (
                len(timestamps)
                if timestamps is not None
                else shape[0]
            )

            data = _to_array(series.data)

            if data.shape[0] != n_time and data.shape[1] == n_time:
                data = data.T

            n_channels = data.shape[1]

            if offset <= target < offset + n_channels:
                channel = target - offset
                times = _time_vector(series, data.shape[0])
                signal = data[:, channel]

                if not np.all(np.isfinite(signal)):
                    valid = np.isfinite(signal) & np.isfinite(times)

                    if valid.sum() < 5:
                        raise ValueError(
                            "Selected trace contains too few finite samples."
                        )

                    times, signal = times[valid], signal[valid]

                return (
                    times.astype(float).tolist(),
                    signal.astype(float).tolist()
                )

            offset += n_channels

    raise ValueError(
        f"No supported neuronal signal found for ROI/channel {roi_id}."
    )
