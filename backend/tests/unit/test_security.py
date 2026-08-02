import uuid

import pytest

from app.auth.security import (
    InvalidTokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


def test_password_hash_roundtrip():
    hashed = hash_password("correct-horse-battery-staple")
    assert verify_password("correct-horse-battery-staple", hashed)
    assert not verify_password("wrong-password", hashed)


def test_password_hash_is_salted():
    h1 = hash_password("same-password")
    h2 = hash_password("same-password")
    assert h1 != h2  # bcrypt salts each hash independently


def test_access_token_roundtrip():
    user_id = uuid.uuid4()
    token = create_access_token(user_id)
    payload = decode_token(token, expected_type="access")
    assert payload["sub"] == str(user_id)
    assert payload["type"] == "access"


def test_refresh_token_rejected_as_access_token():
    user_id = uuid.uuid4()
    refresh = create_refresh_token(user_id)
    with pytest.raises(InvalidTokenError):
        decode_token(refresh, expected_type="access")


def test_garbage_token_raises_invalid_token_error():
    with pytest.raises(InvalidTokenError):
        decode_token("this.is.not.a.valid.jwt", expected_type="access")
