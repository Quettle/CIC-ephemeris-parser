# CIC-ephemeris-parser

A Python library to read and write ephemeris files following the CIC data
exchange protocol (CNES Concurrent Engineering Center, v2.0): OEM (orbit),
AEM (attitude), MEM (mission ephemeris) and MPM (mission parameter) files,
represented as [`astropy`](https://www.astropy.org/) / `numpy` objects with
units.

## Usage

```python
import cic_data_parser as cic

# read (auto-detects OEM/AEM/MEM/MPM) and write
oem = cic.loadtxt("CIC_POSITION_VELOCITY.txt")
cic.savetxt("out.txt", oem)                      # day-seconds (MJD) epochs, default
cic.savetxt("out_iso.txt", oem, date_format="iso")

# build from raw simulation output
import numpy as np, astropy.time as time, astropy.units as u
t = time.Time("2025-01-01T00:00:00", scale="utc") + np.arange(5) * 60 * u.s
pos = np.tile([7000.0, 0.0, 0.0], (5, 1)) * u.km
oem = cic.OEMFile.from_arrays(t, pos, object_name="DemoSat", originator="MySim")
cic.savetxt("orbit.txt", oem)

# data access: astropy TimeSeries with Quantity columns
oem.data["position"]        # (N, 3) km
oem.data["velocity"]        # (N, 3) km/s, if present

# interpolation at arbitrary epochs
mid = oem.interpolate(time.Time("2025-01-01T00:00:30", scale="utc"))
```

AEM attitudes are stored as normalized scalar-first quaternions
(`numpy-quaternion`) with `aem.quaternions`, `aem.rotation_matrices` and
`aem.rotate_vectors(v)`; Euler-angle files are converted on demand.
MEM change-only data (modes, flags) interpolates with zero-order hold
(`method="previous"`, the default for INTEGER/STRING columns).

## Development

```bash
uv sync --dev
uv run pytest
```
