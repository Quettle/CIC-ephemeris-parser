import astropy.units as u
import numpy as np
import pytest
import quaternion
from pathlib import Path

from cic_data_parser.cic_file import AEMFile, CICFile

RESSOURCES = Path(__file__).parent / "ressources"


def _att_float(aem):
    return quaternion.as_float_array(np.asarray(aem.data["attitude"]))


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
    assert aem.data["attitude"].shape == (4,)
    assert aem.data["attitude"].dtype == np.dtype("quaternion")
    # canonical scalar-first, normalized
    assert np.allclose(np.linalg.norm(_att_float(aem), axis=1), 1.0)
    assert np.allclose(
        _att_float(aem)[0],
        np.array([0.003321, 0.924460, -0.202258, -0.323192]) / 0.9999993440342848,
        atol=1e-6,
    )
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
    # stored canonical scalar-first even though file is scalar-last
    assert np.allclose(
        _att_float(aem)[0],
        [0.003321, 0.924460, -0.202258, -0.323192],
        atol=1e-6,
    )


def test_AEM_quaternions_property_and_conversions():
    aem = AEMFile.read(RESSOURCES / "AEM_test_quaternion.txt")
    qs = aem.quaternions
    assert qs.dtype == np.dtype("quaternion")
    assert qs.shape == (4,)
    mats = aem.rotation_matrices
    assert mats.shape == (4, 3, 3)
    # rotation matrices are orthonormal with det +1
    assert np.allclose(np.einsum("nij,nkj->nik", mats, mats), np.eye(3), atol=1e-6)
    assert np.allclose(np.linalg.det(mats), 1.0, atol=1e-6)


def test_AEM_euler_converted_to_quaternions():
    aem = AEMFile.read(RESSOURCES / "AEM_test_euler.txt")
    qs = aem.quaternions
    assert qs.shape == (7,)
    assert np.allclose(abs(qs), 1.0)
    # first rows are zero angles -> identity quaternion (w=1)
    assert np.allclose(quaternion.as_float_array(qs)[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_AEM_rotate_vectors(tmp_path):
    # 90 deg about z: q = (cos45, 0, 0, sin45); maps x-axis to y-axis
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    p = _write_aem(
        tmp_path,
        data_lines=["55276 30.0 " + f"{c} 0.0 0.0 {s}",
                    "55276 60.0 " + f"{c} 0.0 0.0 {s}"],
    )
    aem = AEMFile.read(p)
    out = aem.rotate_vectors(np.array([1.0, 0.0, 0.0]))
    assert out.shape == (2, 3)
    assert np.allclose(out, [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-6)


def test_AEM_zero_norm_quaternion_rejected(tmp_path):
    p = _write_aem(
        tmp_path,
        data_lines=["55276 30.0 0.0 0.0 0.0 0.0", "55276 60.0 0.0 0.0 0.0 1.0"],
    )
    with pytest.raises(ValueError, match="Zero-norm"):
        AEMFile.read(p)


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
    assert np.allclose(_att_float(back), _att_float(src), atol=1e-6)


def test_AEM_roundtrip_preserves_scalar_last(tmp_path):
    src = AEMFile.read(RESSOURCES / "AEM_test_quaternion_last.txt")
    out = tmp_path / "out.txt"
    src.save_txt(out)
    text = out.read_text()
    # scalar (first value ~0.003) must be the LAST field on data lines
    first_data = [ln for ln in text.splitlines() if ln.strip() and ln.split()[0].isdigit()][0]
    assert first_data.split()[-1].startswith("0.003")
    back = AEMFile.read(out)
    assert back.quaternion_type == "LAST"
    assert np.allclose(_att_float(back), _att_float(src), atol=1e-6)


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
