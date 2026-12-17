import re
from pathlib import Path
from typing import Any, Optional, Union

import astropy.timeseries
import astropy.units as u
import astropy.time as time
import numpy as np
import quaternion

CIC_TYPES = ("OEM", "AEM", "MEM", "MPM")
TIME_SCALES = ("utc", "tai", "tt", "tdb")


class Header:
    def __init__(
        self,
        cic_type: str,
        version: str,
        creation_date: Union[time.Time, str],
        originator: str,
        comment: Optional[str],
    ):
        cic_type = cic_type.upper()
        if cic_type not in CIC_TYPES:
            raise ValueError("Unsupported CIC type")
        self.cic_type = cic_type
        if re.match(r"\d+\.\d+", version) is None:
            raise ValueError("Invalid version number")
        self.version = version
        match creation_date:
            case time.Time():
                if creation_date.scale not in ["utc", "tai", "tt", "tdb"]:
                    raise ValueError("Unsupported time scale")
                if creation_date.ndim != 0:
                    try:
                        creation_date = creation_date.reshape(())
                    except ValueError as e:
                        raise ValueError("Creation date must be a scalar") from e
                self.creation_date: time.Time = creation_date
            case str():
                try:
                    self.creation_date = time.Time(
                        creation_date, format="isot", scale="utc"
                    )
                except ValueError as e:
                    raise ValueError("Invalid date format") from e
            case _:
                raise ValueError("Invalid date type")

        self.originator = originator
        self.comment = comment


def _parse_kvn_value(line: str) -> tuple[str, str]:
    keyword, _, value = line.partition("=")
    return keyword.strip(), value.strip()


def _read_header(f) -> tuple[str, Header]:
    line = f.readline()
    if not line:
        raise ValueError("Empty file")
    keyword, version = _parse_kvn_value(line)
    parts = keyword.split("_")
    if len(parts) < 3 or parts[0] != "CIC":
        raise ValueError("Invalid CIC type in header")
    cic_type = parts[1].upper()

    comments: list[str] = []
    line = f.readline()
    while line.startswith("COMMENT"):
        comments.append(line[len("COMMENT") :].strip())
        line = f.readline()
    comment = "\n".join(comments) if comments else None

    creation_date = _parse_kvn_value(line)[1]
    line = f.readline()
    originator = _parse_kvn_value(line)[1]
    try:
        header = Header(cic_type, version, creation_date, originator, comment)
    except ValueError as e:
        raise ValueError("Invalid header") from e
    return cic_type, header


def _read_meta(f) -> dict[str, str]:
    line = f.readline()
    while line and line.strip() != "META_START":
        line = f.readline()
    if not line:
        raise ValueError("META_START not found")
    meta: dict[str, str] = {}
    while True:
        line = f.readline()
        if not line:
            raise ValueError("META_STOP not found")
        stripped = line.strip()
        if stripped == "META_STOP":
            break
        if line.startswith("COMMENT") or not stripped:
            continue
        if "=" in line:
            k, v = _parse_kvn_value(line)
            meta[k] = v
    return meta


def _is_iso_epoch(token: str) -> bool:
    return "T" in token and "-" in token


def _parse_data_lines(f, scale: str, allowed_fields=(3, 6), cast=float):
    lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        raise ValueError("No data lines found")
    first_tokens = lines[0].split()
    iso = _is_iso_epoch(first_tokens[0])
    n_fields = len(first_tokens) - (1 if iso else 2)
    if n_fields not in allowed_fields:
        raise ValueError(
            f"Data lines must have one of {allowed_fields} value fields, "
            f"got {n_fields}"
        )
    rows = [ln.split() for ln in lines]
    for r in rows:
        if len(r) != len(first_tokens):
            raise ValueError("Inconsistent number of fields in data lines")
    if iso:
        epochs = time.Time([r[0] for r in rows], format="isot", scale=scale)
        values = np.array([[cast(x) for x in r[1:]] for r in rows])
    else:
        days = np.array([int(r[0]) for r in rows])
        secs = np.array([float(r[1]) for r in rows])
        epochs = time.Time(val=days, val2=secs / 86400.0, format="mjd", scale=scale)
        values = np.array([[cast(x) for x in r[2:]] for r in rows])
    if not np.all(np.diff(epochs.mjd) > 0):
        raise ValueError("Epochs must be strictly increasing and unique")
    return epochs, values


def _coerce_epochs(epochs, time_system: Optional[str]) -> time.Time:
    if isinstance(epochs, time.Time):
        t = epochs
    else:
        t = time.Time(list(epochs), format="isot", scale=(time_system or "utc").lower())
    scale = (time_system or t.scale).upper()
    if scale not in ["UTC", "TAI", "TT", "TDB"]:
        raise ValueError("TIME_SYSTEM must be TAI, UTC, TT or TDB")
    if not np.all(np.diff(t.mjd) > 0):
        raise ValueError("Epochs must be strictly increasing and unique")
    return t


def _coerce_quantity(values, unit) -> u.Quantity:
    q = values if isinstance(values, u.Quantity) else np.asarray(values) * unit
    return q.to(unit)


def _epoch_tokens(t: time.Time, date_format: str) -> list[str]:
    if date_format == "mjd":
        mjd = t.mjd
        days = np.floor(mjd).astype(int)
        secs = (mjd - days) * 86400.0
        return [f"{days[i]} {secs[i]:.6f}" for i in range(len(t))]
    return [t[i].isot for i in range(len(t))]


def _format_rows(epochs: list[str], columns: list[np.ndarray]) -> list[str]:
    lines = []
    for i, ep in enumerate(epochs):
        parts = [ep] + [" ".join(f"{v:.6f}" for v in col[i]) for col in columns]
        lines.append(" ".join(parts))
    return lines


class CICFile:
    def __init__(self, header: Header, meta: dict[str, Any], data):
        self.header = header
        self.meta = meta
        self.data = data

    @classmethod
    def read(cls, path):
        path = Path(path)
        with path.open("r") as f:
            cic_type, header = _read_header(f)
            match cic_type:
                case "OEM":
                    cls_inst = OEMFile
                case "AEM":
                    cls_inst = AEMFile
                case "MEM":
                    cls_inst = MEMFile
                case "MPM":
                    cls_inst = MPMFile
                case _:
                    raise ValueError("Invalid CIC type in header")
            if cls not in (CICFile, cls_inst):
                raise TypeError(
                    f"expected to create an instance of {cls} but read file was of type {cic_type}"
                )
            meta, data = cls_inst._read_body(f)
        return cls_inst(header, meta, data)

    @classmethod
    def _read_body(cls, f):
        meta = _read_meta(f)
        data = cls._read_data(f, meta)
        return meta, data

    def save_txt(self, path, date_format: str = "mjd"):
        if self.header.cic_type not in ("OEM", "AEM", "MEM"):
            raise NotImplementedError(
                f"save_txt not implemented for {self.header.cic_type} files"
            )
        if date_format not in ("mjd", "iso"):
            raise ValueError("date_format must be 'mjd' or 'iso'")
        lines = [
            f"CIC_{self.header.cic_type}_VERS = {self.header.version}",
        ]
        if self.header.comment:
            for c in self.header.comment.split("\n"):
                lines.append(f"COMMENT {c}")
        lines.append(f"CREATION_DATE = {self.header.creation_date.utc.isot}")
        lines.append(f"ORIGINATOR = {self.header.originator}")
        lines.append("")
        lines.append("META_START")
        lines.append("")
        for k, v in self.meta.items():
            lines.append(f"{k} = {v}")
        lines.append("")
        lines.append("META_STOP")
        lines.append("")
        lines.extend(self._serialize_data(date_format))
        Path(path).write_text("\n".join(lines) + "\n")

    def _serialize_data(self, date_format: str) -> list[str]:
        raise NotImplementedError


class OEMFile(CICFile):
    def __init__(
        self,
        header: Header,
        meta: dict[str, Any],
        data: astropy.timeseries.TimeSeries,
    ):
        if header.cic_type != "OEM":
            raise ValueError("Not an OEM file")
        try:
            self.object_name: str = meta["OBJECT_NAME"]
            self.object_id: str = meta["OBJECT_ID"]
            self.center_name: str = meta["CENTER_NAME"]
            if meta["REF_FRAME"] != "EME2000":
                raise ValueError("REF_FRAME must be EME2000")
            self.time_system: str = meta["TIME_SYSTEM"]
            if self.time_system not in ["TAI", "UTC", "TT", "TDB"]:
                raise ValueError("TIME_SYSTEM must be TAI, UTC, TT or TDB")
        except KeyError as e:
            raise ValueError("Missing required metadata") from e
        self.data: astropy.timeseries.TimeSeries = data
        super().__init__(header, meta, data)

    @classmethod
    def from_arrays(
        cls,
        epochs,
        position,
        velocity=None,
        *,
        object_name: str = "UNKNOWN",
        object_id: str = "UNKNOWN",
        center_name: str = "EARTH",
        ref_frame: str = "EME2000",
        time_system: Optional[str] = None,
        version: str = "1.0",
        creation_date=None,
        originator: str = "UNKNOWN",
        comment: Optional[str] = None,
    ) -> "OEMFile":
        """Build an OEMFile from raw arrays.

        epochs: astropy Time (or ISO strings). position: (N,3) in km (or any
        length Quantity). velocity: optional (N,3) in km/s.
        """
        t = _coerce_epochs(epochs, time_system)
        pos = _coerce_quantity(position, u.km)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError("position must have shape (N, 3)")
        ts = astropy.timeseries.TimeSeries(time=t)
        ts["position"] = pos
        if velocity is not None:
            vel = _coerce_quantity(velocity, u.km / u.s)
            if vel.shape != pos.shape:
                raise ValueError("velocity must have the same shape as position")
            ts["velocity"] = vel
        header = Header(
            "OEM", version, creation_date or time.Time.now(), originator, comment
        )
        meta = {
            "OBJECT_NAME": object_name,
            "OBJECT_ID": object_id,
            "CENTER_NAME": center_name,
            "REF_FRAME": ref_frame,
            "TIME_SYSTEM": (time_system or t.scale).upper(),
        }
        return cls(header, meta, ts)

    @staticmethod
    def _read_data(f, meta: dict[str, str]) -> astropy.timeseries.TimeSeries:
        scale = meta["TIME_SYSTEM"].lower()
        epochs, values = _parse_data_lines(f, scale)
        ts = astropy.timeseries.TimeSeries(time=epochs)
        ts["position"] = values[:, :3] * u.km
        if values.shape[1] == 6:
            ts["velocity"] = values[:, 3:6] * u.km / u.s
        return ts

    def _serialize_data(self, date_format: str) -> list[str]:
        t = self.data.time
        cols = [np.asarray(self.data["position"].to(u.km).value)]
        if "velocity" in self.data.colnames:
            cols.append(np.asarray(self.data["velocity"].to(u.km / u.s).value))
        return _format_rows(_epoch_tokens(t, date_format), cols)


VALID_EULER_SEQUENCES = {
    "131", "132", "121", "123", "212", "213",
    "232", "231", "323", "321", "313", "312",
}


class AEMFile(CICFile):
    def __init__(
        self,
        header: Header,
        meta: dict[str, Any],
        data: astropy.timeseries.TimeSeries,
    ):
        if header.cic_type != "AEM":
            raise ValueError("Not an AEM file")
        try:
            self.object_name: str = meta["OBJECT_NAME"]
            self.object_id: str = meta["OBJECT_ID"]
            if meta["REF_FRAME_A"] != "EME2000":
                raise ValueError("REF_FRAME_A must be EME2000")
            self.ref_frame_b: str = meta["REF_FRAME_B"]
            if meta["ATTITUDE_DIR"] != "A2B":
                raise ValueError("ATTITUDE_DIR must be A2B")
            self.time_system: str = meta["TIME_SYSTEM"]
            if self.time_system not in ["TAI", "UTC", "TT", "TDB"]:
                raise ValueError("TIME_SYSTEM must be TAI, UTC, TT or TDB")
            self.attitude_type: str = meta["ATTITUDE_TYPE"].upper()
            if self.attitude_type not in ("QUATERNION", "EULER_ANGLE"):
                raise ValueError("ATTITUDE_TYPE must be QUATERNION or EULER_ANGLE")
        except KeyError as e:
            raise ValueError("Missing required metadata") from e
        if self.attitude_type == "QUATERNION":
            if "EULER_ROT_SEQ" in meta:
                raise ValueError("EULER_ROT_SEQ is not allowed with QUATERNION")
            self.quaternion_type: str = meta.get("QUATERNION_TYPE", "FIRST").upper()
            if self.quaternion_type not in ("FIRST", "LAST"):
                raise ValueError("QUATERNION_TYPE must be FIRST or LAST")
        else:
            if "QUATERNION_TYPE" in meta:
                raise ValueError("QUATERNION_TYPE is not allowed with EULER_ANGLE")
            self.euler_rot_seq: str = meta.get("EULER_ROT_SEQ", "313")
            if self.euler_rot_seq not in VALID_EULER_SEQUENCES:
                raise ValueError(
                    f"Invalid EULER_ROT_SEQ, must be one of {sorted(VALID_EULER_SEQUENCES)}"
                )
        self.data: astropy.timeseries.TimeSeries = data
        super().__init__(header, meta, data)

    @classmethod
    def from_arrays(
        cls,
        epochs,
        attitude,
        *,
        attitude_type: str = "QUATERNION",
        object_name: str = "UNKNOWN",
        object_id: str = "UNKNOWN",
        ref_frame_a: str = "EME2000",
        ref_frame_b: str = "SC_BODY_1",
        attitude_dir: str = "A2B",
        time_system: Optional[str] = None,
        quaternion_type: str = "FIRST",
        euler_rot_seq: str = "313",
        center_name: Optional[str] = None,
        version: str = "1.0",
        creation_date=None,
        originator: str = "UNKNOWN",
        comment: Optional[str] = None,
    ) -> "AEMFile":
        """Build an AEMFile from raw arrays.

        attitude: (N,4) quaternion (scalar-first [w,x,y,z]) or quaternion array for
        QUATERNION, (N,3) angles in deg for EULER_ANGLE. Quaternions are normalized.
        """
        t = _coerce_epochs(epochs, time_system)
        attitude_type = attitude_type.upper()
        ts = astropy.timeseries.TimeSeries(time=t)
        meta = {
            "OBJECT_NAME": object_name,
            "OBJECT_ID": object_id,
            "REF_FRAME_A": ref_frame_a,
            "REF_FRAME_B": ref_frame_b,
            "ATTITUDE_DIR": attitude_dir,
            "TIME_SYSTEM": (time_system or t.scale).upper(),
            "ATTITUDE_TYPE": attitude_type,
        }
        if center_name is not None:
            meta["CENTER_NAME"] = center_name
        if attitude_type == "QUATERNION":
            if isinstance(attitude, np.ndarray) and attitude.dtype == np.dtype("quaternion"):
                qs = np.asarray(attitude)
                arr = quaternion.as_float_array(qs)
            else:
                arr = np.asarray(
                    attitude.to(u.dimensionless_unscaled).value
                    if isinstance(attitude, u.Quantity)
                    else attitude,
                    dtype=float,
                )
            if arr.ndim != 2 or arr.shape[1] != 4:
                raise ValueError("quaternion attitude must have shape (N, 4)")
            norms = np.linalg.norm(arr, axis=1)
            if np.any(norms == 0):
                raise ValueError("Zero-norm quaternion in attitude")
            ts["attitude"] = quaternion.from_float_array(arr / norms[:, None])
            meta["QUATERNION_TYPE"] = quaternion_type.upper()
        elif attitude_type == "EULER_ANGLE":
            ang = _coerce_quantity(attitude, u.deg)
            if ang.ndim != 2 or ang.shape[1] != 3:
                raise ValueError("euler attitude must have shape (N, 3)")
            ts["attitude"] = ang
            meta["EULER_ROT_SEQ"] = euler_rot_seq
        else:
            raise ValueError("ATTITUDE_TYPE must be QUATERNION or EULER_ANGLE")
        header = Header(
            "AEM", version, creation_date or time.Time.now(), originator, comment
        )
        return cls(header, meta, ts)

    @staticmethod
    def _read_data(f, meta: dict[str, str]) -> astropy.timeseries.TimeSeries:
        scale = meta["TIME_SYSTEM"].lower()
        attitude_type = meta["ATTITUDE_TYPE"].upper()
        if attitude_type == "QUATERNION":
            epochs, values = _parse_data_lines(f, scale, allowed_fields=(4,))
            quaternion_type = meta.get("QUATERNION_TYPE", "FIRST").upper()
            if quaternion_type == "LAST":
                values = values[:, [3, 0, 1, 2]]
            norms = np.linalg.norm(values, axis=1)
            if np.any(norms == 0):
                raise ValueError("Zero-norm quaternion in data")
            values = values / norms[:, None]
            ts = astropy.timeseries.TimeSeries(time=epochs)
            ts["attitude"] = quaternion.from_float_array(values)
        elif attitude_type == "EULER_ANGLE":
            epochs, values = _parse_data_lines(f, scale, allowed_fields=(3,))
            ts = astropy.timeseries.TimeSeries(time=epochs)
            ts["attitude"] = values * u.deg
        else:
            raise ValueError("ATTITUDE_TYPE must be QUATERNION or EULER_ANGLE")
        return ts

    @property
    def quaternions(self) -> np.ndarray:
        """Attitude as a quaternion array, scalar-first [w, x, y, z], unit norm.

        Euler-angle files are converted using their EULER_ROT_SEQ.
        """
        att = self.data["attitude"]
        if getattr(att, "dtype", None) is not None and att.dtype == np.dtype("quaternion"):
            return np.asarray(att)
        if self.attitude_type == "QUATERNION":
            arr = np.asarray(att.to(u.dimensionless_unscaled).value
                             if hasattr(att, "to") else att)
            return quaternion.from_float_array(arr)
        from scipy.spatial.transform import Rotation

        seq = "".join("XYZ"[int(c) - 1] for c in self.euler_rot_seq)
        angles = np.asarray(
            att.to(u.deg).value if hasattr(att, "to") else att
        )
        q_xyzw = Rotation.from_euler(seq, angles, degrees=True).as_quat()
        return quaternion.from_float_array(q_xyzw[:, [3, 0, 1, 2]])

    @property
    def rotation_matrices(self) -> np.ndarray:
        """Attitude as (N, 3, 3) rotation matrices."""
        return quaternion.as_rotation_matrix(self.quaternions)

    def rotate_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """Apply each attitude quaternion to a 3-vector (or matching (N, 3) set)."""
        qs = self.quaternions
        v = np.asarray(vectors, dtype=float)
        if v.ndim == 1:
            return quaternion.rotate_vectors(qs, v)
        mats = quaternion.as_rotation_matrix(qs)
        return np.einsum("nij,nj->ni", mats, v)

    def _serialize_data(self, date_format: str) -> list[str]:
        if self.attitude_type == "QUATERNION":
            arr = quaternion.as_float_array(np.asarray(self.data["attitude"]))
            if self.quaternion_type == "LAST":
                arr = arr[:, [1, 2, 3, 0]]
            cols = [arr]
        else:
            cols = [np.asarray(self.data["attitude"].to(u.deg).value)]
        return _format_rows(_epoch_tokens(self.data.time, date_format), cols)


def _sa_variants(base: str, type_: str, size: int, unit: str) -> dict:
    out = {}
    for i in range(1, 5):
        out[f"{base}_{i}"] = (type_, size, unit)
        out[f"{base}{i}"] = (type_, size, unit)  # spec examples sometimes omit the underscore
    return out


# CIC protocol quantities, spec chapter 5: name -> (USER_DEFINED_TYPE, size, unit string)
CIC_QUANTITIES: dict[str, tuple[str, int, str]] = {
    "SATELLITE_COORDINATE_SYSTEM": ("STRING", 3, "[n/a]"),
    "CENTER_OF_GRAVITY": ("REAL", 3, "[m]"),
    "SIMULATION_TIME": ("REAL", 1, "[s]"),
    "SATELLITE_MODES": ("STRING", 1, "[n/a]"),
    "GEOGRAPHICAL_COORDINATES": ("REAL", 2, "[deg]"),
    "SATELLITE_ALTITUDE": ("REAL", 1, "[km]"),
    "BETA_ANGLE": ("REAL", 1, "[deg]"),
    "SUN_DIRECTION-SATELLITE_FRAME": ("REAL", 3, "[n/a]"),
    "SUN_DIRECTION-ORBITAL_FRAME": ("REAL", 3, "[n/a]"),
    "MOON_DIRECTION-SATELLITE_FRAME": ("REAL", 3, "[n/a]"),
    "EARTH_DIRECTION-SATELLITE_FRAME": ("REAL", 3, "[n/a]"),
    "SATELLITE_ECLIPSE": ("REAL", 1, "[%]"),
    "SUN_VISIBILITY": ("REAL", 1, "[%]"),
    "SATELLITE_LOCAL_TIME": ("REAL", 1, "[h]"),
    "MEAN_ARGUMENT_OF_LATITUDE": ("REAL", 1, "[deg]"),
    "ORBIT_NUMBER": ("INTEGER", 1, "[n/a]"),
    "MESH_TYPE": ("INTEGER", 1, "[n/a]"),
    "HOT_SPOT": ("REAL", 2, "[deg]"),
    "SUN_GLINT": ("REAL", 2, "[deg]"),
    "SATELLITE_ATTITUDE_MODE": ("INTEGER", 1, "[n/a]"),
    "ATTITUDE_LAW": ("INTEGER", 1, "[n/a]"),
    **_sa_variants("CENTER_OF_ROTATION_SA", "REAL", 3, "[m]"),
    **_sa_variants("AXIS_OF_ROTATION_SA", "REAL", 3, "[n/a]"),
    **_sa_variants("REFERENCE_POSITION_SA", "REAL", 3, "[n/a]"),
    **_sa_variants("SUN_ANGLE_SA", "REAL", 1, "[deg]"),
    **_sa_variants("EARTH_ANGLE_SA", "REAL", 1, "[deg]"),
    **_sa_variants("ROTATION_ANGLE_SA", "REAL", 1, "[deg]"),
    **_sa_variants("GEOMETRICAL_VISIBILITY_GROUND_STATION", "INTEGER", 1, "[n/a]"),
}


def _parse_unit(s: str) -> u.Unit:
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        raise ValueError(f"Invalid unit notation: {s!r} (must be bracketed, e.g. [km/s])")
    inner = s[1:-1].strip()
    if inner in ("n/a", "1", ""):
        return u.dimensionless_unscaled
    if inner == "%":
        return u.percent
    try:
        return u.Unit(inner)
    except Exception as e:
        raise ValueError(f"Invalid unit: {s!r}") from e


def _mem_spec(meta: dict[str, str]):
    """Return (protocol, content, type, size, unit_str) for MEM/MPM metadata."""
    try:
        protocol = meta["USER_DEFINED_PROTOCOL"].upper()
        content = meta["USER_DEFINED_CONTENT"]
    except KeyError as e:
        raise ValueError("Missing required metadata") from e
    if protocol == "CIC":
        if content not in CIC_QUANTITIES:
            raise ValueError(f"Unknown CIC USER_DEFINED_CONTENT: {content!r}")
        type_, size, unit_str = CIC_QUANTITIES[content]
        for k in ("USER_DEFINED_SIZE", "USER_DEFINED_TYPE", "USER_DEFINED_UNIT"):
            if k in meta:
                raise ValueError(f"{k} must not be present with USER_DEFINED_PROTOCOL = CIC")
    elif protocol == "NONE":
        try:
            size = int(meta["USER_DEFINED_SIZE"])
            type_ = meta["USER_DEFINED_TYPE"].upper()
            unit_str = meta["USER_DEFINED_UNIT"]
        except KeyError as e:
            raise ValueError("Missing required metadata") from e
        if type_ not in ("INTEGER", "REAL", "STRING"):
            raise ValueError("USER_DEFINED_TYPE must be INTEGER, REAL or STRING")
    else:
        raise NotImplementedError(
            f"USER_DEFINED_PROTOCOL {protocol!r} not supported (only CIC and NONE)"
        )
    return protocol, content, type_, size, unit_str


def _cast_for(type_: str):
    return {"REAL": float, "INTEGER": int, "STRING": str}[type_]


def _format_value(type_: str, v) -> str:
    if type_ == "STRING":
        return str(v)
    if type_ == "INTEGER":
        return str(int(v))
    return f"{v:.6f}"


class MEMFile(CICFile):
    def __init__(self, header: Header, meta: dict[str, Any], data):
        if header.cic_type != "MEM":
            raise ValueError("Not a MEM file")
        try:
            self.object_name: str = meta["OBJECT_NAME"]
            self.object_id: str = meta["OBJECT_ID"]
            self.time_system: str = meta["TIME_SYSTEM"]
            if self.time_system not in ["TAI", "UTC", "TT", "TDB"]:
                raise ValueError("TIME_SYSTEM must be TAI, UTC, TT or TDB")
        except KeyError as e:
            raise ValueError("Missing required metadata") from e
        self.protocol, self.content, self.value_type, self.value_size, self.unit_str = (
            _mem_spec(meta)
        )
        self.unit = _parse_unit(self.unit_str)
        self.data = data
        super().__init__(header, meta, data)

    @classmethod
    def from_arrays(
        cls,
        epochs,
        values,
        *,
        content: str,
        protocol: str = "NONE",
        user_defined_size: Optional[int] = None,
        user_defined_type: str = "REAL",
        user_defined_unit: str = "[n/a]",
        object_name: str = "UNKNOWN",
        object_id: str = "UNKNOWN",
        time_system: Optional[str] = None,
        version: str = "1.0",
        creation_date=None,
        originator: str = "UNKNOWN",
        comment: Optional[str] = None,
    ) -> "MEMFile":
        t = _coerce_epochs(epochs, time_system)
        protocol = protocol.upper()
        if protocol == "CIC":
            if content not in CIC_QUANTITIES:
                raise ValueError(f"Unknown CIC USER_DEFINED_CONTENT: {content!r}")
            type_, size, unit_str = CIC_QUANTITIES[content]
        elif protocol == "NONE":
            type_ = user_defined_type.upper()
            if type_ not in ("INTEGER", "REAL", "STRING"):
                raise ValueError("user_defined_type must be INTEGER, REAL or STRING")
            size = user_defined_size
            if size is None:
                arr = np.asarray(values)
                size = 1 if arr.ndim == 1 else arr.shape[1]
            unit_str = user_defined_unit
        else:
            raise NotImplementedError(
                f"protocol {protocol!r} not supported (only CIC and NONE)"
            )
        unit = _parse_unit(unit_str)
        arr = np.asarray(values)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape != (len(t), size):
            raise ValueError(f"values must have shape ({len(t)}, {size}), got {arr.shape}")
        ts = astropy.timeseries.TimeSeries(time=t)
        if type_ == "STRING":
            ts[content] = arr if size > 1 else arr[:, 0]
        else:
            q = arr.astype(float if type_ == "REAL" else int) * unit
            ts[content] = q if size > 1 else q[:, 0]
        meta = {
            "OBJECT_NAME": object_name,
            "OBJECT_ID": object_id,
            "USER_DEFINED_PROTOCOL": protocol,
            "USER_DEFINED_CONTENT": content,
        }
        if protocol == "NONE":
            meta["USER_DEFINED_SIZE"] = str(size)
            meta["USER_DEFINED_TYPE"] = type_
            meta["USER_DEFINED_UNIT"] = unit_str
        meta["TIME_SYSTEM"] = (time_system or t.scale).upper()
        header = Header("MEM", version, creation_date or time.Time.now(), originator, comment)
        return cls(header, meta, ts)

    @staticmethod
    def _read_data(f, meta: dict[str, str]) -> astropy.timeseries.TimeSeries:
        scale = meta["TIME_SYSTEM"].lower()
        _, content, type_, size, unit_str = _mem_spec(meta)
        epochs, values = _parse_data_lines(
            f, scale, allowed_fields=(size,), cast=_cast_for(type_)
        )
        ts = astropy.timeseries.TimeSeries(time=epochs)
        if type_ == "STRING":
            ts[content] = values if size > 1 else values[:, 0]
        else:
            q = values * _parse_unit(unit_str)
            ts[content] = q if size > 1 else q[:, 0]
        return ts

    def _serialize_data(self, date_format: str) -> list[str]:
        col = self.data[self.content]
        arr = col.value if hasattr(col, "value") else np.asarray(col)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        epochs = _epoch_tokens(self.data.time, date_format)
        lines = []
        for i, ep in enumerate(epochs):
            lines.append(ep + " " + " ".join(_format_value(self.value_type, v) for v in arr[i]))
        return lines


class MPMFile(CICFile):
    def __init__(self, header: Header, meta: dict[str, Any], data):
        if header.cic_type != "MPM":
            raise ValueError("Not an MPM file")
        try:
            self.object_name: str = meta["OBJECT_NAME"]
            self.object_id: str = meta["OBJECT_ID"]
        except KeyError as e:
            raise ValueError("Missing required metadata") from e
        self.protocol, self.content, self.value_type, self.value_size, self.unit_str = (
            _mem_spec(meta)
        )
        self.unit = _parse_unit(self.unit_str)
        self.data = data
        super().__init__(header, meta, data)

    @classmethod
    def from_arrays(
        cls,
        values,
        *,
        content: str,
        protocol: str = "NONE",
        user_defined_size: Optional[int] = None,
        user_defined_type: str = "REAL",
        user_defined_unit: str = "[n/a]",
        object_name: str = "UNKNOWN",
        object_id: str = "UNKNOWN",
        version: str = "1.0",
        creation_date=None,
        originator: str = "UNKNOWN",
        comment: Optional[str] = None,
    ) -> "MPMFile":
        protocol = protocol.upper()
        if protocol == "CIC":
            if content not in CIC_QUANTITIES:
                raise ValueError(f"Unknown CIC USER_DEFINED_CONTENT: {content!r}")
            type_, size, unit_str = CIC_QUANTITIES[content]
        elif protocol == "NONE":
            type_ = user_defined_type.upper()
            if type_ not in ("INTEGER", "REAL", "STRING"):
                raise ValueError("user_defined_type must be INTEGER, REAL or STRING")
            arr0 = np.asarray(values, dtype=object)
            size = user_defined_size if user_defined_size is not None else arr0.size
            unit_str = user_defined_unit
        else:
            raise NotImplementedError(
                f"protocol {protocol!r} not supported (only CIC and NONE)"
            )
        data = cls._build_value(values, type_, size, _parse_unit(unit_str))
        meta = {
            "OBJECT_NAME": object_name,
            "OBJECT_ID": object_id,
            "USER_DEFINED_PROTOCOL": protocol,
            "USER_DEFINED_CONTENT": content,
        }
        if protocol == "NONE":
            meta["USER_DEFINED_SIZE"] = str(size)
            meta["USER_DEFINED_TYPE"] = type_
            meta["USER_DEFINED_UNIT"] = unit_str
        header = Header("MPM", version, creation_date or time.Time.now(), originator, comment)
        return cls(header, meta, data)

    @staticmethod
    def _build_value(tokens, type_: str, size: int, unit: u.Unit):
        arr = np.asarray(list(tokens))
        if arr.size != size:
            raise ValueError(f"DATA must have {size} value(s), got {arr.size}")
        if type_ == "STRING":
            return arr.astype(str)
        cast = _cast_for(type_)
        return np.array([cast(x) for x in arr]) * unit

    @classmethod
    def _read_body(cls, f):
        meta: dict[str, str] = {}
        data_tokens = None
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("COMMENT") or line in ("META_START", "META_STOP"):
                continue
            if line.startswith("DATA"):
                data_tokens = line.partition("=")[2].split()
            elif "=" in line:
                k, v = _parse_kvn_value(line)
                meta[k] = v
        if data_tokens is None:
            raise ValueError("DATA line not found")
        protocol, content, type_, size, unit_str = _mem_spec(meta)
        data = cls._build_value(data_tokens, type_, size, _parse_unit(unit_str))
        return meta, data

    def save_txt(self, path, date_format: str = "mjd"):
        lines = [f"CIC_{self.header.cic_type}_VERS = {self.header.version}"]
        if self.header.comment:
            for c in self.header.comment.split("\n"):
                lines.append(f"COMMENT {c}")
        lines.append(f"CREATION_DATE = {self.header.creation_date.utc.isot}")
        lines.append(f"ORIGINATOR = {self.header.originator}")
        lines.append("")
        for k, v in self.meta.items():
            lines.append(f"{k} = {v}")
        lines.append("")
        arr = self.data.value if hasattr(self.data, "value") else np.asarray(self.data)
        lines.append("DATA = " + " ".join(_format_value(self.value_type, v) for v in arr))
        Path(path).write_text("\n".join(lines) + "\n")


def loadtxt(path):
    """Read a CIC file, auto-detecting its type (OEM/AEM/MEM/MPM).

    Returns an OEMFile, AEMFile, MEMFile or MPMFile instance.
    """
    return CICFile.read(path)


def savetxt(path, cic_file: CICFile, date_format: str = "mjd"):
    """Write a CICFile to a text file. date_format: 'mjd' (default) or 'iso'."""
    cic_file.save_txt(path, date_format=date_format)
