"""One event/clock contract. All seconds relative to the first stored raw frame."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import gamma

# Figure S1 (colour key) and Supplementary Table 1, IMAG.a.1157.
# Nominal block design, NOT the Presentation trigger log.
ORDER = {
    "05": "2",
    "06": "5",
    "07": "43",
    "09": "1",
    "10": "1",
    "12": "1122",
    "14": "12",
    "15": "121",
    "16": "121",
    "17": "121",
    "18": "121",
}
PAT = {
    "1": "324324324243",
    "2": "342423423423",
    "3": "432432432324",
    "4": "423234234234",
    "5": "432432432324",
}
FIVE = {"1": "2345521134", "2": "1212354453"}


def nominal(subject, run):
    sid = subject.removeprefix("sub-")
    if run < 1 or sid not in ORDER or run > len(ORDER[sid]):
        raise ValueError(f"No schedule for {subject} run {run}")
    key = ORDER[sid][run - 1]
    seq = (FIVE if sid == "12" else PAT)[key]
    start = 0 if key in ("4", "5") else 30
    return [(start + 60 * i, 30, "D" + c, 1.0) for i, c in enumerate(seq)]


def seconds(v):
    x = str(v).strip().replace(":", "")
    x = x.zfill(6 + len(x) - len(x.split(".")[0]))
    return 3600 * int(x[:2]) + 60 * int(x[2:4]) + float(x[4:])


def clock(meta, n, override=None):
    if override is not None:
        t = np.asarray(override, float)
    elif "VolumeTiming" in meta:
        t = np.asarray(meta["VolumeTiming"], float)
    elif "AcquisitionTime" in meta.get("time", {}).get("samples", {}):
        t = np.array([seconds(x) for x in meta["time"]["samples"]["AcquisitionTime"]])
        t = np.unwrap(t, period=86400)
    else:
        raise ValueError(
            "Missing volume times. Supply times_s or explicit raw_tr. Never infer pair TR from RepetitionTime."
        )
    if t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid acquisition clock or frame count")
    return t - t[0]


def read_events(spec):
    kind = spec["format"]
    if kind == "nominal":
        ev = nominal(spec["subject"], spec["run"])
    elif kind == "table":
        path = Path(spec["path"])
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
            lines = [line for line in f if line.strip()]
        if not lines:
            raise ValueError("Empty events")
        sep = spec.get("delimiter") or (
            "\t" if "\t" in lines[0] else "," if "," in lines[0] else None
        )
        if sep:
            rows = csv.DictReader(lines, delimiter=sep)
        else:
            rows = [dict(zip(lines[0].split(), x.split(), strict=True)) for x in lines[1:]]
        ev = [
            (
                float(x["onset"]),
                float(x["duration"]),
                x[spec.get("condition", "trial_type")],
                float(x.get("amplitude", 1)),
            )
            for x in rows
        ]
    elif kind == "spm":
        from scipy.io import loadmat

        mat = loadmat(spec["path"])
        if any(mat[key].dtype != object for key in ("names", "onsets", "durations")):
            raise ValueError("Expected SPM cell arrays in seconds")
        ev = []
        for label, on, dur in zip(
            *(mat[k].ravel() for k in ("names", "onsets", "durations")), strict=True
        ):
            on = np.asarray(on, float).ravel()
            dur = np.broadcast_to(np.asarray(dur, float).ravel(), on.shape)
            ev.extend((a, b, str(label.item()), 1.0) for a, b in zip(on, dur))
    elif kind == "fsl":
        ev = [
            (t, d, name, a)
            for name, f in spec["files"].items()
            for t, d, a in np.loadtxt(f, ndmin=2)
        ]
    elif kind == "blocks":
        ev = [
            (spec["start"] + i * spec["period"], spec["duration"], name, 1.0)
            for i, name in enumerate(spec["order"])
        ]
    elif kind == "sampled":
        # Piecewise constant stimulus channels; convert transitions to events.
        p = Path(spec["path"])
        info = json.loads(Path(spec["json"]).read_text())
        data = np.load(p, allow_pickle=False) if p.suffix == ".npy" else np.loadtxt(p, ndmin=2)
        if data.ndim == 1:
            data = data[:, None]
        hz = float(info["SamplingFrequency"])
        if hz <= 0 or data.shape[1] != len(info["Columns"]):
            raise ValueError("Invalid sampled input")
        ev = []
        for name, x in zip(info["Columns"], data.T):
            edges = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
            for i, j in zip(edges, edges[1:]):
                if x[i] != 0:
                    ev.append((info["StartTime"] + i / hz, (j - i) / hz, name, x[i]))
    else:
        raise ValueError(f"Unknown event adapter {kind}")
    scale = {"s": 1.0, "ms": 0.001}[spec.get("unit", "s")]
    if kind != "table" and scale != 1:
        raise ValueError("Only table uses unit conversion")
    out = sorted(
        (float(t * scale + spec.get("offset_s", 0)), float(d * scale), str(k).strip(), float(a))
        for t, d, k, a in ev
    )
    if not out or any(
        not k or k.lower() in ("n/a", "none", "nan") or d < 0 or not np.isfinite([t, d, a]).all()
        for t, d, k, a in out
    ):
        raise ValueError("Missing/invalid events")
    return out


def design(events, times):
    """Double gamma for localization only. Exports unfiltered stimulus separately."""
    names = sorted({x[2] for x in events})
    h = np.zeros((len(times), len(names)))
    raw = np.zeros_like(h)
    edges = np.r_[times, times[-1] + np.median(np.diff(times))]

    def cdf(x):
        return gamma.cdf(x, 6) - gamma.cdf(x, 16) / 6

    for t, d, k, a in events:
        j = names.index(k)
        dt = times - t
        if d == 0:
            h[:, j] += a * (gamma.pdf(dt, 6) - gamma.pdf(dt, 16) / 6)
            if times[0] <= t < edges[-1]:
                raw[np.searchsorted(edges, t, side="right") - 1, j] += a
        else:
            h[:, j] += a * (cdf(dt) - cdf(dt - d))
            raw[:, j] += (
                a
                * np.maximum(0, np.minimum(edges[1:], t + d) - np.maximum(edges[:-1], t))
                / np.diff(edges)
            )
    if np.any(np.ptp(h, axis=0) < 1e-6):
        raise ValueError("Timing does not cover recorded data")
    return names, h, raw


def write_events(path, events, zero=0):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["onset", "duration", "trial_type", "amplitude"])
        w.writerows((t - zero, d, k, a) for t, d, k, a in events)
