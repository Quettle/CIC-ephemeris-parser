import numpy as np
import pytest
import astropy.units as u
import astropy.time as time
from pathlib import Path

from cic_data_parser import CICFile, MEMFile, MPMFile
from cic_data_parser.cic_file import CIC_QUANTITIES, _parse_unit

RESSOURCES = Path(__file__).parent / "ressources"


def _write_mem(tmp_path, meta_lines, data_lines, header="CIC_MEM_VERS = 1.0"):
    content = (
        f"{header}\nCREATION_DATE = 2009-12-08T09:00:00\nORIGINATOR = CNES\n\n"
        "META_START\n\n" + "\n".join(meta_lines) + "\n\nMETA_STOP\n\n"
        + "\n".join(data_lines) + "\n"
    )
    p = tmp_path / "mem.txt"
    p.write_text(content)
    return p


# ---------- unit parsing ----------

@pytest.mark.parametrize(
    "s, expected",
    [
        ("[km]", u.km),
        ("[km/s]", u.km / u.s),
        ("[W/m**2]", u.W / u.m**2),
        ("[deg]", u.deg),
        ("[rad/s**2]", u.rad / u.s**2),
        ("[n/a]", u.dimensionless_unscaled),
        ("[1]", u.dimensionless_unscaled),
        ("[%]", u.percent),
        ("[kg*m**2]", u.kg * u.m**2),
    ],
)
def test_parse_unit(s, expected):
    assert _parse_unit(s).is_equivalent(expected)


def test_parse_unit_invalid():
    with pytest.raises(ValueError, match="Invalid unit"):
        _parse_unit("km")
    with pytest.raises(ValueError, match="Invalid unit"):
        _parse_unit("[furlongs]")


# ---------- MEM ----------

def test_MEM_cic_protocol():
    mem = MEMFile.read(RESSOURCES / "MEM_test_cic.txt")
    assert mem.header.cic_type == "MEM"
    assert mem.protocol == "CIC"
    assert mem.content == "ROTATION_ANGLE_SA_1"
    assert mem.value_type == "REAL"
    assert mem.value_size == 1
    assert mem.unit == u.deg
    assert mem.data.time.scale == "utc"
    assert len(mem.data) == 7
    col = mem.data["ROTATION_ANGLE_SA_1"]
    assert col.unit == u.deg
    assert np.allclose(col.value, [93.45, 95.27, 97.08, 98.89, 100.70, 102.52, 104.33])


def test_MEM_none_protocol():
    mem = MEMFile.read(RESSOURCES / "MEM_test_none.txt")
    assert mem.protocol == "NONE"
    assert mem.content == "HYDRAZINE"
    assert mem.unit.is_equivalent(u.dimensionless_unscaled)
    assert np.allclose(mem.data["HYDRAZINE"].value[0], 5.623)


def test_MEM_multi_field_iso_tai():
    mem = MEMFile.read(RESSOURCES / "MEM_test_multi_iso.txt")
    assert mem.value_size == 3
    assert mem.unit == u.rad / u.s
    assert mem.data.time.scale == "tai"
    col = mem.data["ANTENNA_RATES"]
    assert col.shape == (2, 3)
    assert col.unit == u.rad / u.s
    assert np.allclose(col[0].value, [-0.0012, 0.2451, 0.0000])
    assert mem.data.time[0].isot == "2009-12-08T09:00:00.000"


def test_MEM_read_via_base_class():
    assert isinstance(CICFile.read(RESSOURCES / "MEM_test_cic.txt"), MEMFile)


def test_MEM_roundtrip(tmp_path):
    for name in ("MEM_test_cic.txt", "MEM_test_none.txt", "MEM_test_multi_iso.txt"):
        src = MEMFile.read(RESSOURCES / name)
        out = tmp_path / name
        src.save_txt(out)
        back = MEMFile.read(out)
        assert back.meta == src.meta
        assert back.value_type == src.value_type
        assert np.allclose(back.data.time.mjd, src.data.time.mjd)
        col_b = back.data[src.content]
        col_s = src.data[src.content]
        a = col_b.value if hasattr(col_b, "value") else np.asarray(col_b)
        b = col_s.value if hasattr(col_s, "value") else np.asarray(col_s)
        assert np.allclose(a, b)


def test_MEM_from_arrays_cic(tmp_path):
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.arange(3) * 60 * u.s
    mem = MEMFile.from_arrays(t, [1.0, 2.0, 3.0], content="BETA_ANGLE", protocol="CIC")
    assert mem.value_type == "REAL"
    assert mem.value_size == 1
    assert mem.unit == u.deg
    assert "USER_DEFINED_SIZE" not in mem.meta
    out = tmp_path / "m.txt"
    mem.save_txt(out)
    back = MEMFile.read(out)
    assert back.content == "BETA_ANGLE"
    assert np.allclose(back.data["BETA_ANGLE"].value, [1.0, 2.0, 3.0])


def test_MEM_from_arrays_none_multi(tmp_path):
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.arange(2) * 60 * u.s
    vals = np.array([[1.0, 2.0], [3.0, 4.0]])
    mem = MEMFile.from_arrays(
        t, vals, content="MY_VEC", protocol="NONE",
        user_defined_size=2, user_defined_type="REAL", user_defined_unit="[m]",
    )
    assert mem.unit == u.m
    out = tmp_path / "m.txt"
    mem.save_txt(out, date_format="iso")
    back = MEMFile.read(out)
    assert back.data["MY_VEC"].shape == (2, 2)
    assert np.allclose(back.data["MY_VEC"].value, vals)


def test_MEM_unknown_cic_content(tmp_path):
    p = _write_mem(
        tmp_path,
        ["OBJECT_NAME = CubeSat", "OBJECT_ID = CubeSat",
         "USER_DEFINED_PROTOCOL = CIC", "USER_DEFINED_CONTENT = NOPE",
         "TIME_SYSTEM = UTC"],
        ["55276 60.0 1.0", "55276 120.0 2.0"],
    )
    with pytest.raises(ValueError, match="Unknown CIC"):
        MEMFile.read(p)


def test_MEM_cic_with_user_defined_size_rejected(tmp_path):
    p = _write_mem(
        tmp_path,
        ["OBJECT_NAME = CubeSat", "OBJECT_ID = CubeSat",
         "USER_DEFINED_PROTOCOL = CIC", "USER_DEFINED_CONTENT = BETA_ANGLE",
         "USER_DEFINED_SIZE = 1", "TIME_SYSTEM = UTC"],
        ["55276 60.0 1.0", "55276 120.0 2.0"],
    )
    with pytest.raises(ValueError, match="USER_DEFINED_SIZE"):
        MEMFile.read(p)


def test_MEM_unsupported_protocol(tmp_path):
    p = _write_mem(
        tmp_path,
        ["OBJECT_NAME = CubeSat", "OBJECT_ID = CubeSat",
         "USER_DEFINED_PROTOCOL = MYPROTO", "USER_DEFINED_CONTENT = X",
         "TIME_SYSTEM = UTC"],
        ["55276 60.0 1.0", "55276 120.0 2.0"],
    )
    with pytest.raises(NotImplementedError, match="MYPROTO"):
        MEMFile.read(p)


def test_MEM_wrong_field_count(tmp_path):
    p = _write_mem(
        tmp_path,
        ["OBJECT_NAME = CubeSat", "OBJECT_ID = CubeSat",
         "USER_DEFINED_PROTOCOL = NONE", "USER_DEFINED_CONTENT = V",
         "USER_DEFINED_SIZE = 2", "USER_DEFINED_TYPE = REAL", "USER_DEFINED_UNIT = [m]",
         "TIME_SYSTEM = UTC"],
        ["55276 60.0 1.0", "55276 120.0 2.0"],
    )
    with pytest.raises(ValueError, match="value fields"):
        MEMFile.read(p)


def test_MEM_string_type():
    mem = MEMFile.from_arrays(
        time.Time(["2025-01-01T00:00:00", "2025-01-01T00:01:00"], format="isot", scale="utc"),
        ["NOMINAL", "SAFE"],
        content="SATELLITE_MODES", protocol="CIC",
    )
    assert mem.value_type == "STRING"
    assert list(mem.data["SATELLITE_MODES"]) == ["NOMINAL", "SAFE"]


# ---------- MPM ----------

def test_MPM_from_file():
    mpm = MPMFile.read(RESSOURCES / "MPM_test.txt")
    assert mpm.header.cic_type == "MPM"
    assert mpm.protocol == "NONE"
    assert mpm.content == "DIR_GS"
    assert mpm.value_size == 3
    assert np.allclose(mpm.data.value, [0.0, 0.707, -0.707])
    assert mpm.data.unit.is_equivalent(u.dimensionless_unscaled)


def test_MPM_read_via_base_class():
    assert isinstance(CICFile.read(RESSOURCES / "MPM_test.txt"), MPMFile)


def test_MPM_roundtrip(tmp_path):
    src = MPMFile.read(RESSOURCES / "MPM_test.txt")
    out = tmp_path / "mpm.txt"
    src.save_txt(out)
    text = out.read_text()
    assert "META_START" not in text
    assert "DATA = 0.000000 0.707000 -0.707000" in text
    back = MPMFile.read(out)
    assert back.meta == src.meta
    assert np.allclose(back.data.value, src.data.value)


def test_MPM_from_arrays_cic():
    mpm = MPMFile.from_arrays([1.0, 2.0, 3.0], content="CENTER_OF_GRAVITY", protocol="CIC")
    assert mpm.value_type == "REAL"
    assert mpm.unit == u.m
    assert "USER_DEFINED_SIZE" not in mpm.meta
    assert np.allclose(mpm.data.value, [1.0, 2.0, 3.0])


def test_MPM_from_arrays_none_string(tmp_path):
    mpm = MPMFile.from_arrays(
        ["s", "w", "q"], content="SATELLITE_COORDINATE_SYSTEM", protocol="NONE",
        user_defined_type="STRING", user_defined_unit="[n/a]",
    )
    assert mpm.value_type == "STRING"
    assert list(mpm.data) == ["s", "w", "q"]
    out = tmp_path / "m.txt"
    mpm.save_txt(out)
    assert "DATA = s w q" in out.read_text()
    back = MPMFile.read(out)
    assert list(back.data) == ["s", "w", "q"]


def test_MPM_wrong_data_size(tmp_path):
    p = tmp_path / "mpm.txt"
    p.write_text(
        "CIC_MPM_VERS = 1.0\nCREATION_DATE = 2009-12-08T09:00:00\nORIGINATOR = CNES\n\n"
        "OBJECT_NAME = CubeSat\nOBJECT_ID = CubeSat\n"
        "USER_DEFINED_PROTOCOL = NONE\nUSER_DEFINED_CONTENT = V\n"
        "USER_DEFINED_SIZE = 3\nUSER_DEFINED_TYPE = REAL\nUSER_DEFINED_UNIT = [m]\n\n"
        "DATA = 1.0 2.0\n"
    )
    with pytest.raises(ValueError, match="DATA must have 3"):
        MPMFile.read(p)


def test_registry_covers_spec_examples():
    for name in ("ROTATION_ANGLE_SA_1", "ROTATION_ANGLE_SA1", "SATELLITE_COORDINATE_SYSTEM",
                 "CENTER_OF_GRAVITY", "SIMULATION_TIME", "BETA_ANGLE", "ORBIT_NUMBER"):
        assert name in CIC_QUANTITIES
