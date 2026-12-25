import pytest
from app.services.dandi_service import _validate_dandiset, _validate_asset_id, DandiError


def test_dandi_identifier_validation():
    assert _validate_dandiset("1528", "draft") == ("001528", "draft")
    with pytest.raises(DandiError):
        _validate_dandiset("../../etc", "draft")
    with pytest.raises(DandiError):
        _validate_dandiset("001528", "../draft")


def test_asset_uuid_validation():
    value = "5e9e92e1-f044-4aa0-ab47-1cfcb8899348"
    assert _validate_asset_id(value) == value
    with pytest.raises(DandiError):
        _validate_asset_id("../../file.nwb")
