from pathlib import Path

import numpy as np
import pytest

from cic_data_parser.cic_file import CICFile, OEMFile

RESSOURCES = Path(__file__).parent / "ressources"


def test_OEM_from_file():
    cic = OEMFile.read(RESSOURCES / "OEM_test.txt")
    assert cic.header.cic_type == "OEM"
    assert cic.header.version == "1.0"
    assert cic.header.creation_date.to_string() == "2009-12-08T09:00:00.000"
    assert cic.header.originator == "CNES"
    assert cic.header.comment == "Sample position file for CubeSat"
    assert cic.meta["OBJECT_NAME"] == "CubeSat"
    assert cic.meta["OBJECT_ID"] == "CubeSat"
    assert cic.meta["CENTER_NAME"] == "EARTH"
    assert cic.meta["REF_FRAME"] == "EME2000"
    assert cic.meta["TIME_SYSTEM"] == "UTC"

    assert cic.data.time.scale == "utc"
    assert len(cic.data) == 5
    # day-seconds (MJD) epochs: 55276 0.000 .. 55276 120.000
    assert np.allclose(cic.data.time.mjd, 55276.0 + np.array([0, 30, 60, 90, 120]) / 86400.0)
    # position only, no velocity column
    assert "position" in cic.data.colnames
    assert "velocity" not in cic.data.colnames
    assert cic.data["position"].unit.to_string() == "km"
    assert cic.data["position"].shape == (5, 3)
    assert np.allclose(cic.data["position"][0].value, [4264.085921, -832.254441, 5618.208465])
    assert np.allclose(cic.data["position"][-1].value, [4865.994574, -1165.024190, 5040.776067])


def test_OEM_iso_dates_with_velocity():
    cic = OEMFile.read(RESSOURCES / "OEM_test_iso_velocity.txt")
    assert cic.header.comment == "Sample position+velocity file for CubeSat, ISO dates"
    assert len(cic.data) == 3
    assert "velocity" in cic.data.colnames
    assert cic.data["velocity"].unit.to_string() == "km / s"
    assert cic.data["velocity"].shape == (3, 3)
    assert cic.data.time[0].isot == "2009-12-08T09:00:00.000"
    assert np.allclose(cic.data["position"][1].value, [4421.338968, -916.904119, 5481.941484])
    assert np.allclose(cic.data["velocity"][2].value, [0.712345, -1.034567, 0.691011])


def test_OEM_read_via_base_class():
    cic = CICFile.read(RESSOURCES / "OEM_test.txt")
    assert isinstance(cic, OEMFile)


def test_OEM_non_monotonic_epochs_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        OEMFile.read(RESSOURCES / "OEM_test_nonmonotonic.txt")


def test_OEM_roundtrip_mjd(tmp_path):
    src = OEMFile.read(RESSOURCES / "OEM_test.txt")
    out = tmp_path / "out_mjd.txt"
    src.save_txt(out, date_format="mjd")
    back = OEMFile.read(out)
    assert back.header.cic_type == src.header.cic_type
    assert back.header.version == src.header.version
    assert back.header.originator == src.header.originator
    assert back.header.comment == src.header.comment
    assert back.meta == src.meta
    assert np.allclose(back.data.time.mjd, src.data.time.mjd)
    assert np.allclose(back.data["position"].value, src.data["position"].value)
    # default date_format is mjd
    out_default = tmp_path / "out_default.txt"
    src.save_txt(out_default)
    assert out_default.read_text() == out.read_text()


def test_OEM_roundtrip_iso(tmp_path):
    src = OEMFile.read(RESSOURCES / "OEM_test_iso_velocity.txt")
    out = tmp_path / "out_iso.txt"
    src.save_txt(out, date_format="iso")
    text = out.read_text()
    assert "2009-12-08T09:00:00.000" in text
    back = OEMFile.read(out)
    assert np.allclose(back.data.time.mjd, src.data.time.mjd)
    assert np.allclose(back.data["position"].value, src.data["position"].value)
    assert np.allclose(back.data["velocity"].value, src.data["velocity"].value)


def test_OEM_roundtrip_cross_format(tmp_path):
    # read MJD file, write as ISO, read back: data must match
    src = OEMFile.read(RESSOURCES / "OEM_test.txt")
    out = tmp_path / "out_cross.txt"
    src.save_txt(out, date_format="iso")
    back = OEMFile.read(out)
    assert np.allclose(back.data.time.mjd, src.data.time.mjd)
    assert np.allclose(back.data["position"].value, src.data["position"].value)


def test_save_txt_invalid_date_format(tmp_path):
    src = OEMFile.read(RESSOURCES / "OEM_test.txt")
    with pytest.raises(ValueError, match="date_format"):
        src.save_txt(tmp_path / "x.txt", date_format="julian")
