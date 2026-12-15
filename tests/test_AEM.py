import astropy.units as u
import numpy as np
import pytest
from pathlib import Path

from cic_data_parser.cic_file import AEMFile, CICFile

RESSOURCES = Path(__file__).parent / "ressources"


def _write_aem(tmp_path, meta_overrides=None, data_lines=None, header_line="CIC_AEM_VERS = 1.0"):
    meta = {
        "OBJECT_NAME": "CubeSat",
        "OBJECT_ID": "CubeSat",
        "REF_FRAME_A": "EME2000",
        "REF_FRAME_B": "SC_BODY_1",
        "ATTITUDE_DIR": "A2B",
        "TIME_SYSTEM": "UTC",
        "ATTITUDE_TYPE": "QUATERNION",
    }
    if meta_overrides:
        for k, v in meta_overrides.items():
            if v is None:
                meta.pop(k, None)
            else:
                meta[k] = v
    meta_lines = "\n".join(f"{k} = {v}" for k, v in meta.items())
    if data_lines is None:
        data_lines = ["55276 30.0 0.0 0.0 0.0 1.0", "55276 60.0 0.0 0.0 0.0 1.0"]
    content = (
        f"{header_line}\n"
        "CREATION_DATE = 2009-12-08T09:00:00\n"
        "ORIGINATOR = CNES\n\n"
        "META_START\n\n"
        f"{meta_lines}\n\n"
        "META_STOP\n\n"
        + "\n".join(data_lines)
        + "\n"
    )
    p = tmp_path / "aem.txt"
    p.write_text(content)
    return p


def test_AEM_quaternion_from_file():
    aem = AEMFile.read(RESSOURCES / "AEM_test_quaternion.txt")
    assert aem.header.cic_type == "AEM"
    assert aem.header.comment == "Sample attitude file for CubeSat"
    assert aem.object_name == "CubeSat"
    assert aem.ref_frame_b == "SC_BODY_1"
    assert aem.attitude_type == "QUATERNION"
    assert aem.quaternion_type == "FIRST"  # default
    assert aem.data.time.scale == "utc"
    assert len(aem.data) == 4
    assert aem.data["attitude"].shape == (4, 4)
    assert aem.data["attitude"].unit.is_equivalent(u.dimensionless_unscaled)
    assert np.allclose(aem.data["attitude"][0].value, [0.003321, 0.924460, -0.202258, -0.323192])
    assert np.allclose(aem.data.time.mjd, 55276.0 + np.array([30, 60, 90, 120]) / 86400.0)


def test_AEM_euler_from_file():
    aem = AEMFile.read(RESSOURCES / "AEM_test_euler.txt")
    assert aem.attitude_type == "EULER_ANGLE"
    assert aem.euler_rot_seq == "313"
    assert aem.data["attitude"].shape == (7, 3)
    assert aem.data["attitude"].unit.to_string() == "deg"
    assert np.allclose(aem.data["attitude"][6].value, [45, 45, 45])


def test_AEM_quaternion_last_and_tai():
    aem = AEMFile.read(RESSOURCES / "AEM_test_quaternion_last.txt")
    assert aem.quaternion_type == "LAST"
    assert aem.time_system == "TAI"
    assert aem.data.time.scale == "tai"
    assert np.allclose(aem.data["attitude"][0].value, [0.924460, -0.202258, -0.323192, 0.003321])


def test_AEM_read_via_base_class():
    aem = CICFile.read(RESSOURCES / "AEM_test_quaternion.txt")
    assert isinstance(aem, AEMFile)


def test_AEM_roundtrip_mjd(tmp_path):
    src = AEMFile.read(RESSOURCES / "AEM_test_euler.txt")
    out = tmp_path / "out.txt"
    src.save_txt(out, date_format="mjd")
    back = AEMFile.read(out)
    assert back.header.cic_type == "AEM"
    assert back.meta == src.meta
    assert back.attitude_type == src.attitude_type
    assert back.euler_rot_seq == src.euler_rot_seq
    assert np.allclose(back.data.time.mjd, src.data.time.mjd)
    assert np.allclose(back.data["attitude"].value, src.data["attitude"].value)


def test_AEM_roundtrip_iso_quaternion(tmp_path):
    src = AEMFile.read(RESSOURCES / "AEM_test_quaternion.txt")
    out = tmp_path / "out.txt"
    src.save_txt(out, date_format="iso")
    text = out.read_text()
    assert text.splitlines()[0] == "CIC_AEM_VERS = 1.0"
    back = AEMFile.read(out)
    assert np.allclose(back.data.time.mjd, src.data.time.mjd)
    assert np.allclose(back.data["attitude"].value, src.data["attitude"].value)


def test_AEM_invalid_ref_frame_a(tmp_path):
    p = _write_aem(tmp_path, meta_overrides={"REF_FRAME_A": "ICRF"})
    with pytest.raises(ValueError, match="REF_FRAME_A must be EME2000"):
        AEMFile.read(p)


def test_AEM_invalid_attitude_dir(tmp_path):
    p = _write_aem(tmp_path, meta_overrides={"ATTITUDE_DIR": "B2A"})
    with pytest.raises(ValueError, match="ATTITUDE_DIR must be A2B"):
        AEMFile.read(p)


def test_AEM_invalid_attitude_type(tmp_path):
    p = _write_aem(tmp_path, meta_overrides={"ATTITUDE_TYPE": "RODRIGUES"})
    with pytest.raises(ValueError, match="ATTITUDE_TYPE"):
        AEMFile.read(p)


def test_AEM_euler_rot_seq_with_quaternion_rejected(tmp_path):
    p = _write_aem(tmp_path, meta_overrides={"EULER_ROT_SEQ": "313"})
    with pytest.raises(ValueError, match="EULER_ROT_SEQ"):
        AEMFile.read(p)


def test_AEM_quaternion_type_with_euler_rejected(tmp_path):
    p = _write_aem(
        tmp_path,
        meta_overrides={"ATTITUDE_TYPE": "EULER_ANGLE", "QUATERNION_TYPE": "FIRST"},
        data_lines=["55276 30.0 0 0 0", "55276 60.0 10 20 30"],
    )
    with pytest.raises(ValueError, match="QUATERNION_TYPE"):
        AEMFile.read(p)


def test_AEM_invalid_euler_rot_seq(tmp_path):
    p = _write_aem(
        tmp_path,
        meta_overrides={"ATTITUDE_TYPE": "EULER_ANGLE", "EULER_ROT_SEQ": "111"},
        data_lines=["55276 30.0 0 0 0", "55276 60.0 10 20 30"],
    )
    with pytest.raises(ValueError, match="EULER_ROT_SEQ"):
        AEMFile.read(p)


def test_AEM_wrong_field_count(tmp_path):
    # quaternion declared but only 3 value fields
    p = _write_aem(tmp_path, data_lines=["55276 30.0 0.0 0.0 0.0", "55276 60.0 0.0 0.0 0.0"])
    with pytest.raises(ValueError, match="value fields"):
        AEMFile.read(p)


def test_AEM_missing_required_meta(tmp_path):
    p = _write_aem(tmp_path, meta_overrides={"OBJECT_ID": None})
    with pytest.raises(ValueError, match="Missing required metadata"):
        AEMFile.read(p)
