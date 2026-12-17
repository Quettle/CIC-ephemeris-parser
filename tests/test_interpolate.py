import numpy as np
import pytest
import astropy.time as time
import astropy.units as u
import quaternion

from cic_data_parser import AEMFile, MEMFile, OEMFile, loadtxt, savetxt

RESSOURCES = __import__("pathlib").Path(__file__).parent / "ressources"


def _oem_linear():
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.array([0, 60, 120]) * u.s
    sec = np.array([0.0, 60.0, 120.0])
    pos = np.column_stack([7000 + 10 * sec, np.zeros(3), np.zeros(3)])
    vel = np.tile([10.0, 0.0, 0.0], (3, 1))
    return OEMFile.from_arrays(t, pos, vel, originator="sim")


def test_OEM_interpolate_linear_midpoint():
    oem = _oem_linear()
    tq = time.Time("2025-01-01T00:00:30", scale="utc")
    out = oem.interpolate(tq)
    assert np.allclose(out["position"][0].value, [7300.0, 0.0, 0.0])
    assert np.allclose(out["velocity"][0].value, [10.0, 0.0, 0.0])
    assert out.time.scale == "utc"


def test_OEM_interpolate_exact_at_epochs_all_methods():
    oem = _oem_linear()
    tq = oem.data.time
    for m in ("linear", "cubic", "pchip"):
        out = oem.interpolate(tq, method=m)
        assert np.allclose(out["position"].value, oem.data["position"].value), m


def test_OEM_interpolate_scale_conversion():
    oem = _oem_linear()
    # query in TAI equal to the first epoch (UTC 00:00:00 = TAI 00:00:37 in 2025)
    tq_tai = time.Time("2025-01-01T00:00:37", scale="tai")
    out = oem.interpolate(tq_tai)
    assert np.allclose(out["position"][0].value, [7000.0, 0.0, 0.0])


def test_OEM_interpolate_out_of_range():
    oem = _oem_linear()
    with pytest.raises(ValueError, match="outside"):
        oem.interpolate(time.Time("2025-01-01T00:10:00", scale="utc"))
    out = oem.interpolate(time.Time("2025-01-01T00:10:00", scale="utc"), extrapolate=True)
    assert np.allclose(out["position"][0].value, [7000 + 10 * 600, 0, 0])


def test_OEM_interpolate_roundtrip(tmp_path):
    oem = _oem_linear()
    tq = time.Time("2025-01-01T00:00:30", scale="utc") + np.arange(3) * 10 * u.s
    out = oem.interpolate(tq)
    path = tmp_path / "interp.txt"
    savetxt(path, OEMFile.from_arrays(out.time, out["position"], out["velocity"]))
    back = loadtxt(path)
    assert np.allclose(back.data["position"].value, out["position"].value)


def _aem_quat():
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.array([0, 60]) * u.s
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    # 0 deg then 90 deg about z
    q = np.array([[1.0, 0.0, 0.0, 0.0], [c, 0.0, 0.0, s]])
    return AEMFile.from_arrays(t, q, attitude_type="QUATERNION")


def test_AEM_slerp_midpoint_is_45deg():
    aem = _aem_quat()
    tq = time.Time("2025-01-01T00:00:30", scale="utc")
    out = aem.interpolate(tq)  # default slerp
    q = quaternion.as_float_array(out.quaternions if hasattr(out, "quaternions") else out["attitude"])[0]
    # 45 deg about z: w=cos(22.5deg), z=sin(22.5deg)
    assert np.allclose(q, [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)], atol=1e-9)
    assert np.allclose(abs(out["attitude"]), 1.0)


def test_AEM_euler_linear_and_unwrap():
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.array([0, 60]) * u.s
    ang = np.array([[350.0, 0.0, 0.0], [10.0, 0.0, 0.0]])  # wraps through 360
    aem = AEMFile.from_arrays(t, ang, attitude_type="EULER_ANGLE")
    out = aem.interpolate(time.Time("2025-01-01T00:00:30", scale="utc"))
    # unwrapped midpoint of 350 -> 370 is 360 (== 0 mod 360, no wrap artifact)
    assert np.allclose(out["attitude"][0].to(u.deg).value, [360.0, 0.0, 0.0], atol=1e-9)


def _mem_step():
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.array([0, 60, 120]) * u.s
    # INTEGER visibility-like flag: changes only at lines
    return MEMFile.from_arrays(t, [0, 1, 1], content="VIS", protocol="NONE",
                               user_defined_type="INTEGER", user_defined_unit="[n/a]")


def test_MEM_previous_default_for_integer():
    mem = _mem_step()
    tq = time.Time("2025-01-01T00:00:30", scale="utc") + np.arange(4) * 60 * u.s
    out = mem.interpolate(tq)  # default 'previous' for INTEGER
    assert list(out["VIS"].value) == [0, 1, 1, 1]  # 30s->0, 60s->1, 120s->1, 180s(after last)->1


def test_MEM_previous_before_first_raises():
    mem = _mem_step()
    with pytest.raises(ValueError, match="before first"):
        mem.interpolate(time.Time("2024-12-31T23:59:00", scale="utc"))
    out = mem.interpolate(time.Time("2024-12-31T23:59:00", scale="utc"), extrapolate=True)
    assert out["VIS"].value[0] == 0


def test_MEM_string_modes_previous():
    t = time.Time(["2025-01-01T00:00:00", "2025-01-01T00:02:00"], format="isot", scale="utc")
    mem = MEMFile.from_arrays(t, ["NOMINAL", "SAFE"], content="SATELLITE_MODES", protocol="CIC")
    out = mem.interpolate(time.Time("2025-01-01T00:01:00", scale="utc"))
    assert list(out["SATELLITE_MODES"]) == ["NOMINAL"]
    with pytest.raises(ValueError, match="previous"):
        mem.interpolate(time.Time("2025-01-01T00:01:00", scale="utc"), method="linear")


def test_MEM_real_default_linear():
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.array([0, 60]) * u.s
    mem = MEMFile.from_arrays(t, [0.0, 10.0], content="TEMP", protocol="NONE",
                              user_defined_type="REAL", user_defined_unit="[K]")
    out = mem.interpolate(time.Time("2025-01-01T00:00:30", scale="utc"))
    assert np.allclose(out["TEMP"].value, [5.0])
    assert out["TEMP"].unit == u.K


def test_MEM_multi_field_previous():
    t = time.Time("2025-01-01T00:00:00", scale="utc") + np.array([0, 60]) * u.s
    vals = np.array([[1.0, 2.0], [3.0, 4.0]])
    mem = MEMFile.from_arrays(t, vals, content="V", protocol="NONE",
                              user_defined_size=2, user_defined_type="REAL",
                              user_defined_unit="[m, s]")
    out = mem.interpolate(time.Time("2025-01-01T00:00:30", scale="utc"), method="previous")
    assert np.allclose(out["V_1"].value, [1.0])
    assert np.allclose(out["V_2"].value, [2.0])
    assert out["V_1"].unit == u.m and out["V_2"].unit == u.s
