import numpy as np
import pytest
import astropy.time as time
import astropy.units as u
import quaternion

from cic_data_parser import AEMFile, OEMFile


def _epochs(n=5, step_s=60.0):
    return time.Time("2025-01-01T00:00:00", scale="utc") + np.arange(n) * step_s * u.s


def test_OEM_from_arrays_defaults(tmp_path):
    pos = np.tile([7000.0, 0.0, 0.0], (5, 1))
    oem = OEMFile.from_arrays(_epochs(), pos, originator="MySim")
    assert oem.header.cic_type == "OEM"
    assert oem.header.version == "1.0"
    assert oem.header.originator == "MySim"
    assert oem.meta["CENTER_NAME"] == "EARTH"
    assert oem.meta["REF_FRAME"] == "EME2000"
    assert oem.meta["TIME_SYSTEM"] == "UTC"  # inferred from time scale
    assert "velocity" not in oem.data.colnames
    assert oem.data["position"].unit == u.km

    out = tmp_path / "oem.txt"
    oem.save_txt(out)
    back = OEMFile.read(out)
    assert np.allclose(back.data["position"].value, pos)
    assert np.allclose(back.data.time.mjd, oem.data.time.mjd)


def test_OEM_from_arrays_kwargs_and_velocity(tmp_path):
    t = _epochs(3)
    pos = np.array([[7000., 0., 0.], [6900., 100., 0.], [6800., 200., 0.]])
    vel = np.tile([0.0, 7.5, 0.0], (3, 1)) * u.km / u.s
    oem = OEMFile.from_arrays(
        t, pos * u.km, vel,
        object_name="DemoSat", object_id="DEMO-1", center_name="EARTH",
        time_system="UTC", originator="Sim", comment="hello",
    )
    assert oem.object_name == "DemoSat"
    assert oem.header.comment == "hello"
    assert "velocity" in oem.data.colnames

    out = tmp_path / "oem.txt"
    oem.save_txt(out, date_format="iso")
    text = out.read_text()
    assert "OBJECT_NAME = DemoSat" in text
    assert "2025-01-01T00:00:00.000" in text
    back = OEMFile.read(out)
    assert np.allclose(back.data["velocity"].value, vel.value)


def test_OEM_from_arrays_unit_conversion():
    # positions given in meters should be stored/written in km
    pos_m = np.array([[7_000_000.0, 0.0, 0.0], [6_900_000.0, 0.0, 0.0]]) * u.m
    oem = OEMFile.from_arrays(_epochs(2), pos_m)
    assert oem.data["position"].unit == u.km
    assert np.allclose(oem.data["position"].value[0], [7000.0, 0.0, 0.0])


def test_OEM_from_arrays_rejects_non_increasing():
    t = time.Time(["2025-01-01T00:01:00", "2025-01-01T00:00:00"], format="isot", scale="utc")
    with pytest.raises(ValueError, match="strictly increasing"):
        OEMFile.from_arrays(t, np.zeros((2, 3)))


def test_OEM_from_arrays_bad_shapes():
    with pytest.raises(ValueError, match="position"):
        OEMFile.from_arrays(_epochs(2), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="velocity"):
        OEMFile.from_arrays(_epochs(2), np.zeros((2, 3)), np.zeros((2, 2)))


def test_AEM_from_arrays_quaternion_normalized(tmp_path):
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    # deliberately non-unit quaternion
    q = np.array([[2 * c, 0.0, 0.0, 2 * s], [1.0, 0.0, 0.0, 0.0]])
    aem = AEMFile.from_arrays(_epochs(2), q, attitude_type="QUATERNION", originator="Sim")
    assert aem.attitude_type == "QUATERNION"
    assert aem.quaternion_type == "FIRST"
    assert aem.meta["REF_FRAME_A"] == "EME2000"
    assert aem.meta["ATTITUDE_DIR"] == "A2B"
    assert np.allclose(abs(aem.quaternions), 1.0)
    assert np.allclose(
        quaternion.as_float_array(aem.quaternions)[0], [c, 0, 0, s], atol=1e-12
    )

    out = tmp_path / "aem.txt"
    aem.save_txt(out)
    back = AEMFile.read(out)
    assert np.allclose(
        quaternion.as_float_array(back.quaternions),
        quaternion.as_float_array(aem.quaternions),
        atol=1e-6,
    )


def test_AEM_from_arrays_euler(tmp_path):
    ang = np.array([[0., 0., 0.], [45., 0., 0.]])
    aem = AEMFile.from_arrays(
        _epochs(2), ang, attitude_type="EULER_ANGLE", euler_rot_seq="313"
    )
    assert aem.attitude_type == "EULER_ANGLE"
    assert aem.euler_rot_seq == "313"
    assert aem.data["attitude"].unit == u.deg
    out = tmp_path / "aem.txt"
    aem.save_txt(out)
    back = AEMFile.read(out)
    assert back.euler_rot_seq == "313"
    assert np.allclose(back.data["attitude"].value, ang)


def test_AEM_from_arrays_accepts_quaternion_dtype():
    qs = quaternion.from_float_array([[1.0, 0, 0, 0], [np.cos(0.1), 0, 0, np.sin(0.1)]])
    aem = AEMFile.from_arrays(_epochs(2), qs)
    assert aem.data["attitude"].dtype == np.dtype("quaternion")
    assert np.allclose(abs(aem.quaternions), 1.0)


def test_AEM_from_arrays_zero_norm_rejected():
    with pytest.raises(ValueError, match="Zero-norm"):
        AEMFile.from_arrays(_epochs(2), np.array([[0., 0., 0., 0.], [1., 0., 0., 0.]]))


def test_AEM_from_arrays_bad_type():
    with pytest.raises(ValueError, match="ATTITUDE_TYPE"):
        AEMFile.from_arrays(_epochs(2), np.zeros((2, 4)), attitude_type="FOO")
