from pathlib import Path

import astropy.table
import astropy.units as u
import numpy as np
import pytest

from cic_data_parser import MPMFile, loadtxt, savetxt

RESSOURCES = Path(__file__).parent / "ressources"


def test_MPM_multiline_antenna():
    mpm = loadtxt(RESSOURCES / "MPM_test_antenna.txt")
    assert isinstance(mpm, MPMFile)
    assert mpm.is_tabular
    # Z-suffixed creation date parsed
    assert mpm.header.creation_date.to_string() == "2020-03-01T13:44:14.000"
    assert mpm.value_size == 6
    assert mpm.content == "ANTENNA_GAIN"
    # mixed per-field units -> one QTable column per field
    assert isinstance(mpm.data, astropy.table.QTable)
    assert mpm.data.colnames == [f"ANTENNA_GAIN_{i}" for i in range(1, 7)]
    assert [mpm.data[c].unit for c in mpm.data.colnames] == [u.deg, u.deg, u.dB, u.deg, u.dB, u.deg]
    assert len(mpm.data) == 4
    assert np.allclose(mpm.data["ANTENNA_GAIN_1"].value, [-180.0, -179.0, -178.0, -177.0])
    assert np.allclose(mpm.data["ANTENNA_GAIN_3"].value[0], -58.91856859)


def test_MPM_multiline_roundtrip(tmp_path):
    src = loadtxt(RESSOURCES / "MPM_test_antenna.txt")
    out = tmp_path / "antenna.txt"
    savetxt(out, src)
    text = out.read_text()
    assert "META_START" in text and "META_STOP" in text
    assert "DATA =" not in text
    assert "USER_DEFINED_UNIT = [deg, deg, dB, deg, dB, deg]" in text
    back = loadtxt(out)
    assert back.is_tabular
    assert back.meta == src.meta
    for c in src.data.colnames:
        assert np.allclose(back.data[c].value, src.data[c].value)


def test_MPM_from_arrays_tabular(tmp_path):
    vals = np.array([[-180.0, 0.0, -58.9, 65.5, -10.2, 33.7],
                     [-179.0, 0.0, -57.9, 54.3, -10.2, 25.6]])
    mpm = MPMFile.from_arrays(
        vals, content="ANTENNA_GAIN", protocol="NONE",
        user_defined_size=6, user_defined_type="REAL",
        user_defined_unit="[deg, deg, dB, deg, dB, deg]",
    )
    assert mpm.is_tabular
    assert isinstance(mpm.data, astropy.table.QTable)
    assert mpm.data["ANTENNA_GAIN_3"].unit == u.dB
    out = tmp_path / "a.txt"
    savetxt(out, mpm)
    back = loadtxt(out)
    assert back.is_tabular
    assert np.allclose(back.data["ANTENNA_GAIN_1"].value, vals[:, 0])


def test_MPM_from_arrays_tabular_homogeneous_units():
    vals = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mpm = MPMFile.from_arrays(
        vals, content="CENTER_OF_GRAVITY", protocol="CIC",
    )
    assert mpm.is_tabular
    assert isinstance(mpm.data, u.Quantity)
    assert mpm.data.shape == (2, 3)
    assert mpm.data.unit == u.m


def test_MPM_multiline_wrong_field_count(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text(
        "CIC_MPM_VERS = 1.0\nCREATION_DATE = 2020-03-01T13:44:14Z\nORIGINATOR = CIC\n\n"
        "META_START\nUSER_DEFINED_PROTOCOL = NONE\nUSER_DEFINED_CONTENT = V\n"
        "USER_DEFINED_SIZE = 3\nUSER_DEFINED_TYPE = REAL\nUSER_DEFINED_UNIT = [m]\n"
        "META_STOP\n1.0 2.0\n"
    )
    with pytest.raises(ValueError, match="must have 3"):
        loadtxt(p)


def test_MPM_static_still_works():
    mpm = loadtxt(RESSOURCES / "MPM_test.txt")
    assert not mpm.is_tabular
    assert np.allclose(mpm.data.value, [0.0, 0.707, -0.707])
