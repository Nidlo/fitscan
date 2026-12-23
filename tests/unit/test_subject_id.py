"""The scan subject is the caller's opaque consent id; anything else is
refused before it could be forwarded to the AI vendor."""

import pytest
from fastapi import HTTPException

from fitscan.api.routes import _check_subject_id


@pytest.mark.parametrize(
    "subject_id",
    [None, "0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0", "consent12345"],
)
def test_accepts_missing_or_opaque_ids(subject_id):
    _check_subject_id(subject_id)


@pytest.mark.parametrize(
    "subject_id",
    ["ama@example.com", "short", "x" * 65, "id with spaces", "drop;table"],
)
def test_refuses_anything_else(subject_id):
    with pytest.raises(HTTPException) as err:
        _check_subject_id(subject_id)
    assert err.value.status_code == 400
