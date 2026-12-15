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


def _parse_data_lines(f, scale: str, allowed_fields=(3, 6)):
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
        values = np.array([[float(x) for x in r[1:]] for r in rows])
    else:
        days = np.array([int(r[0]) for r in rows])
        secs = np.array([float(r[1]) for r in rows])
        epochs = time.Time(val=days, val2=secs / 86400.0, format="mjd", scale=scale)
        values = np.array([[float(x) for x in r[2:]] for r in rows])
    if not np.all(np.diff(epochs.mjd) > 0):
        raise ValueError("Epochs must be strictly increasing and unique")
    return epochs, values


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
                    raise NotImplementedError("MEM file parsing is not implemented yet")
                case "MPM":
                    raise NotImplementedError("MPM file parsing is not implemented yet")
                case _:
                    raise ValueError("Invalid CIC type in header")
            if cls not in (CICFile, cls_inst):
                raise TypeError(
                    f"expected to create an instance of {cls} but read file was of type {cic_type}"
                )
            meta = _read_meta(f)
            data = cls_inst._read_data(f, meta)
        return cls_inst(header, meta, data)

    def save_txt(self, path, date_format: str = "mjd"):
        if self.header.cic_type not in ("OEM", "AEM"):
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

    def write(self, path):
        self.save_txt(path)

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
