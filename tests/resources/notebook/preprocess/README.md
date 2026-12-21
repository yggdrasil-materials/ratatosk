# Notebook reference data: preprocessing

Notebook results for Cell 4 (Q, V, I, t -> dQ/dV), produced by the notebook's own code
(`ratatosk-claude/src`, version `1.9.0.75`, the source `Ratatosk 1.9.0.75 inline.ipynb` is built from) for
`tests/resources/xls/JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx`.

The package must reproduce these exactly. They were cross-checked against a full headless run of the notebook: the
histogram-path curves equal every row of the notebook's `processed_dqdv.csv`.

| File                        | Contents                                                                         |
| --------------------------- | -------------------------------------------------------------------------------- |
| `summary.json`              | Profile, automatic parameters, voltage window and, per path and half-cycle, the  |
|                             | scalar fields of `HalfCycleSignal`, its reversals and its voltage reconstruction |
| `preprocess_histogram.npz`  | Per half-cycle `voltage`, `dqdv_raw`, `dqdv` and `occupancy`, histogram path     |
| `preprocess_derivative.npz` | The same, derivative path                                                        |

Array keys are `<method>|<cycle>|<step>|<field>`.

## Regenerating

The script below needs a checkout of `ratatosk-claude` and uses 278 mAh/g as the MNC111 cell's theoretical capacity.
It writes the notebook results for later stages too; the `summary.json` here is its `summary.json` without the
`integrity` key.

```python
"""Generate notebook results from the notebook's own source (ratatosk-claude/src, v1.9.0.75)."""

import json, sys, dataclasses
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/claude/yggdrasil-materials/ratatosk-claude/src")
import ratatosk
from ratatosk import io, signal, quality, analyse

assert ratatosk.__version__ == "1.9.0.75"
path = Path(sys.argv[1])
out = Path(sys.argv[2])
theo = float(sys.argv[3])
book, engine = io.open_workbook(str(path))
try:
    meta = (
        io.extract_neware_metadata(book)
        if hasattr(io, "extract_neware_metadata")
        else None
    )
except Exception:
    meta = None
from ratatosk import params as pm

book.close()
book, engine = io.open_workbook(str(path))
meta = pm.extract_neware_metadata(book)
ds = io.read_neware(
    str(path),
    name=path.stem,
    electrode_type="Positive",
    meta=meta,
    book=book,
    engine=engine,
    verbose=False,
)
book.close()
ds = io.apply_electrode_convention(ds, "Positive")
prof = signal.classify_dqdv_profile(ds.frame, verbose=False)
auto = signal.auto_preprocess_params(prof)
window = signal.voltage_window(ds)
summary = {"profile": prof, "auto_params": auto, "window": list(window), "paths": {}}
for method in ("histogram", "derivative"):
    params = {**auto, "dqdv_method": method}
    arrays, scalars, recon = {}, {}, []
    sigs = {}
    for k in ds.half_cycle_keys():
        s = signal.half_cycle_report(ds, *k, params, window=window)
        sigs[k] = s
        key = f"{k[0]}|{k[1]}"
        for f in ("voltage", "dqdv_raw", "dqdv", "occupancy"):
            arrays[f"{method}|{key}|{f}"] = np.asarray(getattr(s, f), float)
        scalars[key] = {
            f.name: getattr(s, f.name)
            for f in dataclasses.fields(s)
            if f.name
            not in (
                "voltage",
                "dqdv_raw",
                "dqdv",
                "occupancy",
                "rebin_at_phase",
                "reversals",
            )
        }
        scalars[key]["reversals"] = [dataclasses.asdict(r) for r in s.reversals]
        scalars[key]["has_rebin_at_phase"] = s.rebin_at_phase is not None
        if s.voltage.size:
            hc = ds.half_cycle(*k)
            qc = (
                "Charge_Capacity"
                if str(k[1]).lower().startswith("c")
                else "Discharge_Capacity"
            )
            import pandas as pd

            recon.append(
                {
                    "key": key,
                    **{
                        kk: (
                            float(v)
                            if isinstance(v, (int, float, np.floating, np.integer))
                            else v
                        )
                        for kk, v in quality.voltage_reconstruction(
                            s.voltage,
                            s.dqdv,
                            pd.to_numeric(hc[qc], errors="coerce").to_numpy(),
                            pd.to_numeric(hc["Voltage"], errors="coerce").to_numpy(),
                        ).items()
                    },
                }
            )
    np.savez_compressed(out / f"preprocess_{method}.npz", **arrays)
    summary["paths"][method] = {"signals": scalars, "reconstruction": recon}
    if method == "histogram":
        R, band = analyse.integrity_report(
            sigs, window=window, name=path.stem, verbose=False, theoretical_mAh_g=theo
        )
        R.to_csv(out / "integrity_report.csv", index=False)
        caps = {k: s.capacity for k, s in sigs.items()}
        last, why = analyse.last_useful_cycle(caps)
        T = analyse.termination_check(ds)
        T.to_csv(out / "termination_check.csv", index=False)
        ip, ipwhy = analyse.half_cycles_in_progress(ds, checked=T)
        et = analyse.early_terminations(ds, checked=T)
        et.to_csv(out / "early_terminations.csv", index=False)
        summary["integrity"] = {
            "band": band,
            "last_useful_cycle": last,
            "last_useful_reason": why,
            "in_progress": sorted([list(x) for x in ip]),
            "in_progress_reason": ipwhy,
            "theoretical_mAh_g": theo,
        }


def default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


(out / "summary.json").write_text(
    json.dumps(summary, default=default, indent=1, allow_nan=True)
)
print("ok", len(summary["paths"]["histogram"]["signals"]))
```

Run it as `python -I generate_notebook_results.py <xlsx> <output dir> 278.0`.
