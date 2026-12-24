"""在线更新的中途断开、缓存校验与分段响应。"""
import hashlib
import io
from http.client import RemoteDisconnected

import pytest
from app import update_checker as updates


DATA = b"MZinstaller"
NAME = "AnalysisProgram-1.0.0-setup.exe"
BROWSER = "https://github.com/Luomou1/Analyze1/releases/download/v1.0.0/" + NAME
API = "https://api.github.com/repos/Luomou1/Analyze1/releases/assets/1"


class Response(io.BytesIO):
    def __init__(self, data, start=0, end=len(DATA)-1, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(DATA)}",
                        "Content-Length": str(end-start+1)}
        self.url = BROWSER


@pytest.fixture(autouse=True)
def isolated_network(monkeypatch):
    monkeypatch.setattr(updates.urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr("time.sleep", lambda seconds: None)


@pytest.fixture
def info(tmp_path, monkeypatch):
    asset = dict(name=NAME, browser_download_url=BROWSER, size=len(DATA), url=API,
                 digest="sha256:" + hashlib.sha256(DATA).hexdigest())
    monkeypatch.setattr(updates, "_request_json", lambda url: dict(tag_name="v1.0.0", assets=[asset]))
    monkeypatch.setattr(updates, "update_cache_dir", lambda: tmp_path)
    return updates.check_latest_update("0.1.8")


def test_reconnect_resumes_from_last_written_byte(info, monkeypatch):
    calls = []
    progress = []

    def request(req, **kwargs):
        calls.append((req.full_url, req.get_header("Range")))
        if len(calls) == 1:
            return Response(DATA[:3])
        if len(calls) == 2:
            raise RemoteDisconnected()
        return Response(DATA[3:], 3)

    monkeypatch.setattr(updates.urllib.request, "urlopen", request)
    assert DATA == updates.download_update(info, progress.append).read_bytes()
    assert {API, BROWSER} == {url for url, _ in calls}
    assert all(value.startswith("bytes=3-") for _, value in calls[1:])
    assert [100] == [n for n in progress if n == 100]


def test_failed_transfer_preserves_checkpoint_across_restart(info, tmp_path, monkeypatch):
    def broken(req, **kwargs):
        if req.get_header("Range", "").startswith("bytes=0-"):
            return Response(DATA[:4])
        raise RemoteDisconnected()

    monkeypatch.setattr(updates.urllib.request, "urlopen", broken)
    with pytest.raises(RuntimeError, match="续传"):
        updates.download_update(info)
    assert not (tmp_path / NAME).exists()
    updates.cleanup_cached_installers([tmp_path])

    def resumed(req, **kwargs):
        assert req.get_header("Range").startswith("bytes=4-")
        return Response(DATA[4:], 4)

    monkeypatch.setattr(updates.urllib.request, "urlopen", resumed)
    assert DATA == updates.download_update(info).read_bytes()


def test_reject_wrong_digest_in_cache_and_download(info, tmp_path, monkeypatch):
    bad = b"x" * len(DATA)
    (tmp_path / NAME).write_bytes(bad)
    assert updates.check_latest_update("0.1.8").cached_path is None
    monkeypatch.setattr(updates.urllib.request, "urlopen", lambda *a, **kw: Response(bad))
    with pytest.raises(RuntimeError, match="校验"):
        updates.download_update(info)
    monkeypatch.setattr(updates.urllib.request, "urlopen", lambda *a, **kw: Response(DATA))
    assert DATA == updates.download_update(info).read_bytes()
    assert (tmp_path / NAME) == updates.check_latest_update("0.1.8").cached_path


def test_bad_content_range_cannot_publish(info, tmp_path, monkeypatch):
    monkeypatch.setattr(updates.urllib.request, "urlopen", lambda *a, **kw: Response(DATA, 1))
    with pytest.raises(RuntimeError):
        updates.download_update(info)
    assert not (tmp_path / NAME).exists()


def test_ignored_range_restarts_instead_of_appending(info, monkeypatch):
    responses = iter([Response(DATA[:2]), Response(DATA, status=200)])
    monkeypatch.setattr(updates.urllib.request, "urlopen", lambda *a, **kw: next(responses))
    assert DATA == updates.download_update(info).read_bytes()


def test_check_retries_disconnect(monkeypatch, tmp_path):
    attempts = []

    def request(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RemoteDisconnected()
        return io.BytesIO(b'{"tag_name":"v1.0.0","assets":[]}')

    monkeypatch.setattr(updates.urllib.request, "urlopen", request)
    assert updates.check_latest_update("0.1.8").update_available


def test_all_proxy_used_for_metadata_and_asset_without_changing_global_opener(monkeypatch, tmp_path):
    from types import SimpleNamespace

    network = updates.urllib.request
    proxy = "http://127.0.0.1:12345"
    calls = []
    config = {"all": proxy, "no": "localhost"}
    monkeypatch.setattr(network, "getproxies", lambda: config)
    monkeypatch.setattr(network, "urlopen", lambda *a, **kw: pytest.fail("unexpected direct request"))

    def request(req, **kwargs):
        calls.append(req.full_url)
        return Response(DATA) if req.full_url == BROWSER else io.BytesIO(b"{}")

    def opener(handler):
        assert {"https": proxy} == handler.proxies
        return SimpleNamespace(open=request)

    monkeypatch.setattr(network, "build_opener", opener)
    assert {} == updates._request_json(updates.RELEASE_API_URL)
    updates._fetch_range(BROWSER, tmp_path / "sample", 0, len(DATA), lambda value: None)
    assert [updates.RELEASE_API_URL, BROWSER] == calls
    assert "https" not in config


def test_explicit_https_proxy_keeps_priority(monkeypatch):
    network = updates.urllib.request
    monkeypatch.setattr(network, "getproxies", lambda: {"https": "http://a", "all": "http://b"})
    monkeypatch.setattr(network, "build_opener", lambda *args: pytest.fail("unexpected proxy override"))
    monkeypatch.setattr(network, "urlopen", lambda *a, **kw: io.BytesIO(b"{}"))
    assert {} == updates._request_json(updates.RELEASE_API_URL)
