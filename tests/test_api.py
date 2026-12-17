import numpy as np
import pytest
from pathlib import Path

from cic_data_parser import AEMFile, MEMFile, MPMFile, OEMFile, loadtxt, savetxt

RESSOURCES = Path(__file__).parent / "ressources"


@pytest.mark.parametrize(
    "fname, cls",
    [
        ("OEM_test.txt", OEMFile),
        ("AEM_test_quaternion.txt", AEMFile),
        ("MEM_test_cic.txt", MEMFile),
        ("MPM_test.txt", MPMFile),
    ],
)
def test_loadtxt_autodetect(fname, cls):
    obj = loadtxt(RESSOURCES / fname)
    assert isinstance(obj, cls)


@pytest.mark.parametrize("fname", ["OEM_test.txt", "AEM_test_euler.txt", "MEM_test_none.txt"])
def test_savetxt_roundtrip(fname, tmp_path):
    src = loadtxt(RESSOURCES / fname)
    out = tmp_path / fname
    savetxt(out, src)
    back = loadtxt(out)
    assert type(back) is type(src)
    assert back.meta == src.meta
    assert np.allclose(back.data.time.mjd, src.data.time.mjd)


def test_savetxt_date_format_kwarg(tmp_path):
    src = loadtxt(RESSOURCES / "OEM_test.txt")
    out = tmp_path / "oem.txt"
    savetxt(out, src, date_format="iso")
    assert "2010-03-21T00:00:00.000" in out.read_text()


def test_savetxt_mpm(tmp_path):
    src = loadtxt(RESSOURCES / "MPM_test.txt")
    out = tmp_path / "mpm.txt"
    savetxt(out, src)
    back = loadtxt(out)
    assert isinstance(back, MPMFile)
    assert np.allclose(back.data.value, src.data.value)
