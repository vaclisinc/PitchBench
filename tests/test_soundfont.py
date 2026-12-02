"""SoundFont resolution and on-demand download (no network access)."""

import hashlib

import pytest

from pitchbench import config

PAYLOAD = b"fake soundfont bytes" * 1000
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """Point every soundfont location at an empty temp directory."""
    data = tmp_path / "data"
    (data / "soundfonts").mkdir(parents=True)
    cache = tmp_path / "cache" / "pitchbench" / "FluidR3_GM.sf2"
    system = tmp_path / "usr" / "FluidR3_GM.sf2"
    monkeypatch.delenv("PITCHBENCH_SF2", raising=False)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "SF2_CACHE", cache)
    monkeypatch.setattr(config, "_SYSTEM_SF2", system)
    return data, cache, system


class _FakeResponse:
    def __init__(self, body: bytes):
        self.body = body
        self.headers = {"content-length": str(len(body))}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for i in range(0, len(self.body), chunk_size):
            yield self.body[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, body: bytes):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _FakeResponse(body)

    monkeypatch.setattr("requests.get", fake_get)
    return calls


def test_env_override_wins(layout, monkeypatch):
    monkeypatch.setenv("PITCHBENCH_SF2", "/somewhere/custom.sf2")
    assert config._resolve_sf2() == "/somewhere/custom.sf2"


def test_data_dir_before_cache(layout):
    data, cache, _ = layout
    local = data / "soundfonts" / "Mine.sf2"
    local.write_bytes(b"x")
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    assert config._resolve_sf2() == str(local)


def test_cache_before_system(layout):
    _, cache, system = layout
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    system.parent.mkdir(parents=True)
    system.write_bytes(b"x")
    assert config._resolve_sf2() == str(cache)


def test_system_path_used_when_present(layout):
    _, _, system = layout
    system.parent.mkdir(parents=True)
    system.write_bytes(b"x")
    assert config._resolve_sf2() == str(system)


def test_falls_back_to_cache_path_when_nothing_found(layout):
    _, cache, _ = layout
    assert config._resolve_sf2() == str(cache)


def test_ensure_downloads_and_verifies(layout, monkeypatch):
    _, cache, _ = layout
    monkeypatch.setattr(config, "SF2_PATH", str(cache))
    monkeypatch.setattr(config, "SF2_SHA256", PAYLOAD_SHA)
    calls = _serve(monkeypatch, PAYLOAD)

    assert config.ensure_sf2() == str(cache)
    assert cache.read_bytes() == PAYLOAD
    assert calls == [config.SF2_URL]

    # second call uses the cached file
    assert config.ensure_sf2() == str(cache)
    assert len(calls) == 1


def test_ensure_rejects_wrong_checksum(layout, monkeypatch):
    _, cache, _ = layout
    monkeypatch.setattr(config, "SF2_PATH", str(cache))
    monkeypatch.setattr(config, "SF2_SHA256", "0" * 64)
    _serve(monkeypatch, PAYLOAD)

    with pytest.raises(RuntimeError, match="SHA-256"):
        config.ensure_sf2()
    assert not cache.exists()
    assert list(cache.parent.iterdir()) == []


def test_ensure_does_not_download_over_explicit_path(layout, monkeypatch):
    monkeypatch.setattr(config, "SF2_PATH", "/missing/explicit.sf2")
    calls = _serve(monkeypatch, PAYLOAD)
    with pytest.raises(FileNotFoundError):
        config.ensure_sf2()
    assert calls == []
