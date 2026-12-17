import pytest
from astropy.time import Time

from cic_data_parser import OEMFile, loadtxt, savetxt
from cic_data_parser.cic_file import Header


@pytest.mark.parametrize(
    "cic_type, version, creation_date, originator, comment",
    [
        ("OEM", "1.0", Time("2023-01-01T00:00:00"), "Test Originator", "Test Comment"),
        ("AEM", "1.0", "2023-01-01T00:00:00", "Test Originator", "Test Comment"),
    ],
)
def test_header_valid(cic_type, version, creation_date, originator, comment):
    header = Header(
        cic_type=cic_type,
        version=version,
        creation_date=creation_date,
        originator=originator,
        comment=comment,
    )
    assert header.version == version
    assert header.creation_date == Time("2023-01-01T00:00:00")
    assert header.originator == originator
    assert header.comment == comment


def test_header_valid_datetime_creation_date():
    header = Header(
        cic_type="OEM",
        version="1.0",
        creation_date=Time("2023-01-01T00:00:00"),
        originator="Test Originator",
        comment="Test Comment",
    )
    assert header.version == "1.0"
    assert header.creation_date == Time("2023-01-01T00:00:00")
    assert header.originator == "Test Originator"
    assert header.comment == "Test Comment"


def test_header_valid_string_creation_date():
    header = Header(
        cic_type="OEM",
        version="1.0",
        creation_date="2023-01-01T00:00:00",
        originator="Test Originator",
        comment="Test Comment",
    )
    assert header.version == "1.0"
    assert header.creation_date == Time("2023-01-01T00:00:00")
    assert header.originator == "Test Originator"
    assert header.comment == "Test Comment"


def test_header_invalid_version():
    with pytest.raises(ValueError, match="Invalid version number"):
        Header(
            cic_type="OEM",
            version="invalid",
            creation_date=Time("2023-01-01T00:00:00"),
            originator="Test Originator",
            comment="Test Comment",
        )


def test_header_invalid_string_creation_date():
    with pytest.raises(ValueError, match="Invalid date format"):
        Header(
            cic_type="OEM",
            version="1.0",
            creation_date="invalid-date",
            originator="Test Originator",
            comment="Test Comment",
        )


def test_header_invalid_creation_date_type():
    with pytest.raises(ValueError, match="Invalid date type"):
        Header(
            cic_type="OEM",
            version="1.0",
            creation_date=12345,
            originator="Test Originator",
            comment="Test Comment",
        )

def test_header_invalid_cic_type():
    with pytest.raises(ValueError, match="Unsupported CIC type"):
        Header(
            cic_type="INVALID",
            version="1.0",
            creation_date=Time("2023-01-01T00:00:00"),
            originator="Test Originator",
            comment="Test Comment",
        )


def test_header_comments_list():
    h = Header(
        cic_type="OEM", version="1.0", creation_date=Time("2023-01-01T00:00:00"),
        originator="X", comment=["first", "second"],
    )
    assert h.comments == ["first", "second"]
    assert h.comment == "first\nsecond"
    h2 = Header(
        cic_type="OEM", version="1.0", creation_date=Time("2023-01-01T00:00:00"),
        originator="X", comment="single",
    )
    assert h2.comments == ["single"]
    assert h2.comment == "single"
    h3 = Header(
        cic_type="OEM", version="1.0", creation_date=Time("2023-01-01T00:00:00"),
        originator="X",
    )
    assert h3.comments == []
    assert h3.comment is None


def test_multiline_header_comments_roundtrip(tmp_path):
    p = tmp_path / "oem.txt"
    p.write_text(
        "CIC_OEM_VERS = 1.0\n"
        "COMMENT first header line\n"
        "COMMENT second header line\n"
        "CREATION_DATE = 2009-12-08T09:00:00\n"
        "ORIGINATOR = CNES\n\n"
        "META_START\n\n"
        "OBJECT_NAME = CubeSat\nOBJECT_ID = CubeSat\nCENTER_NAME = EARTH\n"
        "REF_FRAME = EME2000\nTIME_SYSTEM = UTC\n\n"
        "META_STOP\n\n"
        "55276 0.000 1.0 2.0 3.0\n55276 30.000 4.0 5.0 6.0\n"
    )
    oem = loadtxt(p)
    assert isinstance(oem, OEMFile)
    assert oem.header.comments == ["first header line", "second header line"]
    assert oem.meta_comments == []
    out = tmp_path / "out.txt"
    savetxt(out, oem)
    text = out.read_text()
    assert "COMMENT first header line\nCOMMENT second header line" in text
    back = loadtxt(out)
    assert back.header.comments == oem.header.comments
