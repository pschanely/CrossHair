import hashlib
import hmac
import sys

import pytest

from crosshair.core import deep_realize, proxy_for_type, standalone_statespace
from crosshair.libimpl import hashliblib
from crosshair.tracers import ResumedTracing


def test_sha384():
    with standalone_statespace:
        x = proxy_for_type(bytes, "x")
        hashlib.new("sha384", x)
        hashlib.sha384(x)


def test_blake_via_update():
    with standalone_statespace:
        x = proxy_for_type(bytes, "x")
        h = hashlib.blake2b()
        h.update(x)
        h.hexdigest()


def _hmac_via_update(key, message):
    authenticator = hmac.new(key, b"", "sha256")
    authenticator.update(message)
    return authenticator.digest()


@pytest.mark.parametrize("typ", (bytes, bytearray))
@pytest.mark.parametrize(
    "fn",
    (
        lambda key, message: hashlib.pbkdf2_hmac("sha256", key, message, 1),
        lambda key, message: hmac.new(key, message, "sha256").digest(),
        lambda key, message: hmac.new(key, message, hashlib.sha256).digest(),
        lambda key, message: hmac.digest(key, message, "sha256"),
        _hmac_via_update,
    ),
    ids=("pbkdf2_hmac", "hmac_new", "hmac_new_callable", "hmac_digest", "hmac_update"),
)
def test_keyed_hashes_match_concrete_results(space, fn, typ):
    key, message = proxy_for_type(typ, "key"), proxy_for_type(typ, "message")
    with ResumedTracing():
        space.add(key == typ(b"k"))
        space.add(message == typ(b"msg"))
        digest = fn(key, message)
    assert deep_realize(digest) == fn(b"k", b"msg")


@pytest.mark.parametrize(
    "fn",
    (
        lambda name: hashlib.pbkdf2_hmac(name, b"k", b"msg", 1),
        lambda name: hmac.new(b"k", b"msg", name).digest(),
        lambda name: hmac.digest(b"k", b"msg", name),
    ),
    ids=("pbkdf2_hmac", "hmac_new", "hmac_digest"),
)
def test_symbolic_hash_name(space, fn):
    name = proxy_for_type(str, "name")
    with ResumedTracing():
        space.add(name == "sha256")
        digest = fn(name)
    assert deep_realize(digest) == fn("sha256")


@pytest.mark.skipif(
    sys.version_info >= (3, 12), reason="Only older Pythons construct each algorithm"
)
def test_registration_skips_algorithms_that_cannot_load(monkeypatch):
    patched = []
    monkeypatch.setattr(
        hashliblib, "register_patch", lambda fn, patch: patched.append(fn)
    )
    monkeypatch.setattr(hashlib, "algorithms_available", {"not_loadable", "sha256"})
    hashliblib.make_registrations()
    assert type(hashlib.new("sha256")).update in patched
