"""Alternative to the single-mask loader. One participant, explicit run split."""

import json
from pathlib import Path

import numpy as np


class LaminarWindows:
    def __init__(
        self,
        folder,
        runs,
        window_size,
        prediction_horizon,
        *,
        allow_localizer=False,
        order=None,
        all_conditions=True,
    ):
        folder = Path(folder)
        info = json.loads((folder / "result.json").read_text())
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        self.samples = []
        self.data = []
        self.conditions = None
        if min(window_size, prediction_horizon) < 1 or len(runs) != len(set(runs)):
            raise ValueError("Invalid windows or repeated run")
        for n in runs:
            rec = next(x for x in info["runs"] if x["run"] == n)
            if rec["role"] == "localizer" and not allow_localizer:
                raise ValueError("Localizer excluded")
            with np.load(folder / rec["npz"], allow_pickle=False) as z:
                if np.max(np.abs(np.diff(z["times_s"]) - rec["tr"])) > 0.01:
                    raise ValueError("Irregular samples require time-aware model")
                y = z["fmri"]
                if order is not None:
                    if sorted(order) != list(range(y.shape[1])):
                        raise ValueError("Need zero-based permutation")
                    y = y[:, order]
                prefix = "all_" if all_conditions else ""
                conditions = z[prefix + "conditions"].tolist()
                if self.conditions is not None and conditions != self.conditions:
                    raise ValueError("Different conditions")
                self.conditions = conditions
                length = window_size + prediction_horizon
                keep = z["keep"]
                self.samples.extend(
                    (len(self.data), i)
                    for i in range(len(y) - length + 1)
                    if keep[i : i + length].all()
                )
                self.data.append((y, z[prefix + "stimulus"]))
        if not self.samples:
            raise ValueError("No usable windows")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import torch

        run, t = self.samples[index]
        y, u = self.data[run]
        stop = t + self.window_size
        return tuple(
            torch.from_numpy(x).float()
            for x in (y[t:stop], u[t:stop], y[stop : stop + self.prediction_horizon])
        )
