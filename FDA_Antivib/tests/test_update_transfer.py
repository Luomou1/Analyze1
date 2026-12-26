"""在线更新的中途断开、缓存校验与分段响应。"""
import hashlib
import io
from http.client import RemoteDisconnected
from urllib.error import HTTPError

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


WEB = "https://github.com/Luomou1/Analyze1/releases/"
TAG_URL = WEB + "tag/v1.0.0"
DIGEST = "sha256:" + hashlib.sha256(DATA).hexdigest()
LINK = f'<a href="/Luomou1/Analyze1/releases/download/v1.0.0/{NAME}">setup.exe</a>'
CHECKSUM = f'<clipboard-copy value="{DIGEST}"></clipboard-copy>'


def _github_after_limit(monkeypatch, tmp_path, *, code=403, tag=TAG_URL, row=None):
    calls = []
    listing = row if row is not None else f'<li>{LINK}<span>147 MB</span>{CHECKSUM}</li>'

    def request(req, timeout):
        url = req.full_url
        calls.append(url)
        if url == updates.RELEASE_API_URL:
            raise HTTPError(url, code, "rate limited",
                            {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "150"}, None)
        if url == WEB + "latest":
            response = io.BytesIO()
            response.url = tag
            return response
        if url == WEB + "expanded_assets/v1.0.0":
            response = io.BytesIO(listing.encode())
            response.url = url
            return response
        if url == BROWSER:
            if req.get_header("Range") == "bytes=0-0":
                return Response(DATA[:1], 0, 0)
            return Response(DATA)
        pytest.fail("unexpected update source: " + url)

    monkeypatch.setattr(updates, "_api_resume_at", 0, raising=False)
    monkeypatch.setattr(updates.time, "time", lambda: 100)
    monkeypatch.setattr(updates, "_open_update", request)
    monkeypatch.setattr(updates, "update_cache_dir", lambda: tmp_path)
    return calls


@pytest.mark.parametrize("code", [403, 429])
def test_rate_limited_check_can_download_verified_official_installer(monkeypatch, tmp_path, code):
    calls = _github_after_limit(monkeypatch, tmp_path, code=code)
    result = updates.check_latest_update("0.1.11")
    assert result.update_available and result.latest_version == "v1.0.0"
    assert (NAME, len(DATA), DIGEST[7:], BROWSER) == (
        result.asset_name, result.asset_size, result.sha256, result.download_url)
    assert not result.asset_api_url
    assert DATA == updates.download_update(result).read_bytes()
    assert not updates.check_latest_update("1.0.0").update_available
    assert calls.count(updates.RELEASE_API_URL) == 1
    monkeypatch.setattr(updates.time, "time", lambda: 151)
    assert updates.check_latest_update("0.1.11").cached_path == tmp_path / NAME
    assert calls.count(updates.RELEASE_API_URL) == 2


@pytest.mark.parametrize("tag,row", [
    ("https://github.com/elsewhere/Analyze1/releases/tag/v1.0.0", None),
    (TAG_URL + "/unexpected", None),
    (TAG_URL, f"<li>{LINK}</li><li>{CHECKSUM}</li>"),
    (TAG_URL, f"<li>{LINK}{CHECKSUM}</li><li>{LINK}{CHECKSUM}</li>"),
    (TAG_URL, f"<li>{LINK}{CHECKSUM.replace(DIGEST, 'sha256:invalid')}</li>"),
])
def test_fallback_rejects_wrong_source_and_unbound_digest(monkeypatch, tmp_path, tag, row):
    calls = _github_after_limit(monkeypatch, tmp_path, tag=tag, row=row)
    with pytest.raises(RuntimeError, match="发布页"):
        updates.check_latest_update("0.1.11")
    assert BROWSER not in calls
    assert not list(tmp_path.iterdir())


def test_rate_limited_latest_needs_no_asset_query(monkeypatch, tmp_path):
    calls = _github_after_limit(monkeypatch, tmp_path)
    assert not updates.check_latest_update("1.0.0").update_available
    assert [updates.RELEASE_API_URL, WEB + "latest"] == calls


@pytest.mark.parametrize("case", ["wrong_url", "wrong_range", "wrong_length", "ignored_range"])
def test_web_metadata_verifies_exact_size_and_source(case, monkeypatch, tmp_path):
    _github_after_limit(monkeypatch, tmp_path)
    official = updates._open_update

    def probe(req, timeout):
        if req.full_url != BROWSER:
            return official(req, timeout)
        if case == "ignored_range":
            return Response(DATA, status=200)
        response = Response(DATA[:1], 0, 0)
        if case == "wrong_url":
            response.url = "https://example.test/" + NAME
        elif case == "wrong_range":
            response.headers["Content-Range"] = "bytes 1-1/20"
        else:
            response.headers["Content-Length"] = "99"
        return response

    monkeypatch.setattr(updates, "_open_update", probe)
    if case == "ignored_range":
        assert len(DATA) == updates.check_latest_update("0.1.11").asset_size
    else:
        with pytest.raises(RuntimeError, match="发布页"):
            updates.check_latest_update("0.1.11")
    assert not list(tmp_path.iterdir())


def test_retry_after_prevents_early_api_requests(monkeypatch, tmp_path):
    _github_after_limit(monkeypatch, tmp_path)
    official = updates._open_update
    attempted = []

    def request(req, timeout):
        if req.full_url == updates.RELEASE_API_URL:
            attempted.append(updates.time.time())
            raise HTTPError(req.full_url, 429, "too many requests", {"Retry-After": "30"}, None)
        return official(req, timeout)

    monkeypatch.setattr(updates, "_open_update", request)
    for tick in [100, 110, 129, 130]:
        monkeypatch.setattr(updates.time, "time", lambda: tick)
        assert not updates.check_latest_update("1.0.0").update_available
    assert [100, 130] == attempted
