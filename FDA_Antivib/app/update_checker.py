from __future__ import annotations

"""GitHub Releases 在线更新检查与下载。"""

import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

from app import APP_NAME

RELEASE_API_URL = "https://api.github.com/repos/Luomou1/Analyze1/releases/latest"
_WEB_RELEASES = "https://github.com/Luomou1/Analyze1/releases/"
_api_resume_at = 0
USER_AGENT = "Analyze1-updater"
_RETRY_LIMIT = 5
_RANGE_SIZE = 8 * 1024 * 1024
_READ_SIZE = 128 * 1024
INSTALLER_PATTERNS = (
    "AnalysisProgram-*-setup.exe",
    "AnalysisProgram-*-setup.exe.part",
    "分析程序-*-setup.exe",
    "分析程序-*-setup.exe.part",
    "DataAnalysis-*-setup.exe",
    "DataAnalysis-*-setup.exe.part",
    "FDA_AntiVib_enhance-*-setup.exe",
    "FDA_AntiVib_enhance-*-setup.exe.part",
    "数据分析-*-setup.exe",
    "数据分析-*-setup.exe.part",
)


@dataclass(frozen=True)
class UpdateInfo:
    """最新版本信息。"""

    current_version: str
    latest_version: str
    release_url: str
    release_name: str
    asset_name: str | None
    download_url: str | None
    asset_size: int | None
    update_available: bool
    cached_path: Path | None = None
    sha256: str = ""
    asset_api_url: str = ""


def _open_update(request: urllib.request.Request, timeout: float):
    # urllib 按 URL 协议选择代理。仅配置 ALL_PROXY 时，不会自动为 HTTPS 选用它。
    proxies = urllib.request.getproxies()
    proxy = proxies.get("all", "")
    if not proxies.get("https") and proxy.lower().startswith(("http://", "https://")):
        handler = urllib.request.ProxyHandler({"https": proxy})
        return urllib.request.build_opener(handler).open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _request_json(url: str, timeout: float = 12.0) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
        },
    )
    for attempt in range(3):
        try:
            with _open_update(request, timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2 or (isinstance(exc, urllib.error.HTTPError) and exc.code < 500):
                raise
            time.sleep(attempt + 1)


def _version_parts(version: str) -> tuple[int, ...]:
    """提取版本数字，支持 `v1.2.3`、`1.2.3-beta` 等常见 tag。"""
    numbers = re.findall(r"\d+", version)
    if not numbers:
        return (0,)
    return tuple(int(part) for part in numbers[:4])


def is_newer_version(latest: str, current: str) -> bool:
    latest_parts = _version_parts(latest)
    current_parts = _version_parts(current)
    length = max(len(latest_parts), len(current_parts))
    return latest_parts + (0,) * (length - len(latest_parts)) > current_parts + (0,) * (length - len(current_parts))


def _pick_release_asset(assets: list[dict]) -> dict | None:
    candidates = [
        asset
        for asset in assets
        if str(asset.get("name", "")).lower().endswith((".exe", ".msi", ".zip"))
        and asset.get("browser_download_url")
    ]
    if not candidates:
        return None

    def score(asset: dict) -> tuple[int, int]:
        name = str(asset.get("name", "")).lower()
        installer_score = 2 if any(token in name for token in ("setup", "installer", "install", "安装")) else 0
        exe_score = 1 if name.endswith(".exe") else 0
        return (installer_score, exe_score)

    return max(candidates, key=score)


def update_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    root = Path(local_app_data) if local_app_data else Path(tempfile.gettempdir())
    path = root / APP_NAME / "updates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_cached_installers(roots: list[Path] | None = None) -> list[Path]:
    """清理本应用安装包缓存，只处理本应用命名的安装包文件。"""
    cleanup_roots = roots if roots is not None else [Path(tempfile.gettempdir()), update_cache_dir()]
    removed: list[Path] = []
    seen: set[Path] = set()
    for root in cleanup_roots:
        if not root.exists() or not root.is_dir():
            continue
        for pattern in INSTALLER_PATTERNS:
            for path in root.glob(pattern):
                resolved = path.resolve()
                if resolved in seen or not path.is_file():
                    continue
                seen.add(resolved)
                try:
                    path.unlink()
                    removed.append(path)
                except OSError:
                    continue
    return removed


def _verified(path: Path, size: int, digest: str) -> bool:
    if not digest or not path.is_file() or path.stat().st_size != size:
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            checksum.update(block)
    return checksum.hexdigest() == digest


class _InstallerRow(HTMLParser):
    """只使用 GitHub 附件列表中与目标安装包同一行的摘要。"""

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self.matches = []
        self.links = None
        self.digests = []

    def handle_starttag(self, tag, attrs):
        if tag == "li":
            self.links, self.digests = [], []
        elif self.links is not None:
            fields = dict(attrs)
            if tag == "a" and fields.get("href"):
                self.links.append(fields["href"])
            elif tag == "clipboard-copy":
                self.digests.append(fields.get("value") or "")

    def handle_endtag(self, tag):
        if tag == "li" and self.links is not None:
            if self.path in self.links:
                self.matches.append(self.digests if self.links == [self.path] else [])
            self.links = None


def _web_release(current_version: str) -> dict:
    """匿名接口限流时从同一公开仓库读取正式版，绝不跳过完整性校验。"""
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html"}
    with _open_update(urllib.request.Request(_WEB_RELEASES + "latest", headers=headers), 12) as response:
        page = response.url
    match = re.fullmatch(re.escape(_WEB_RELEASES) + r"tag/(v[0-9]+\.[0-9]+\.[0-9]+)", page)
    if not match:
        raise ValueError("未识别到本仓库的正式版本")
    tag = match[1]
    release = dict(tag_name=tag, html_url=page, assets=[])
    if not is_newer_version(tag, current_version):
        return release

    name = f"AnalysisProgram-{tag[1:]}-setup.exe"
    url = f"{_WEB_RELEASES}download/{tag}/{name}"
    listing = _WEB_RELEASES + "expanded_assets/" + tag
    row = _InstallerRow(urllib.parse.urlsplit(url).path)
    with _open_update(urllib.request.Request(listing, headers=headers), 12) as response:
        if response.url != listing:
            raise ValueError("附件列表来源不符")
        row.feed(response.read(1024 * 1024).decode("utf-8"))
    row.close()
    if (len(row.matches) != 1 or len(row.matches[0]) != 1
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", row.matches[0][0])):
        raise ValueError("无法确认该安装包的唯一 SHA-256 摘要")

    # 网页仅显示四舍五入后的 MB。单字节请求可以得到精确长度，不预下载整包。
    probe = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": "application/octet-stream",
        "Range": "bytes=0-0", "Accept-Encoding": "identity",
    })
    with _open_update(probe, 15) as response:
        target = urllib.parse.urlsplit(response.url)
        if response.url != url and (target.scheme, target.netloc) != ("https", "release-assets.githubusercontent.com"):
            raise ValueError("安装包来源不符")
        if response.status == 206:
            span = re.fullmatch(r"bytes 0-0/([1-9][0-9]*)", response.headers.get("Content-Range", ""))
            size = int(span[1]) if span else 0
        else:
            size = int(response.headers.get("Content-Length", "0"))
        if size <= 0:
            raise ValueError("无法获取安装包的精确大小")
        _response_range(response, 0, 0, size)
    release["assets"].append(dict(name=name, browser_download_url=url, size=size, digest=row.matches[0][0]))
    return release


def _latest_release(current_version: str) -> dict:
    global _api_resume_at
    now = int(time.time())
    if now >= _api_resume_at:
        try:
            return _request_json(RELEASE_API_URL)
        except urllib.error.HTTPError as exc:
            if exc.code not in (403, 429):
                raise
            headers = exc.headers or {}
            reset = headers.get("X-RateLimit-Reset", "")
            retry = headers.get("Retry-After", "")
            # 仅在当前进程记住服务器的恢复时间，避免重复点击耗尽共享额度。
            if headers.get("X-RateLimit-Remaining") == "0" and reset.isdecimal():
                _api_resume_at = int(reset) + 1
            if retry.isdecimal():
                _api_resume_at = max(_api_resume_at, now + int(retry))
            exc.close()
    try:
        return _web_release(current_version)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise RuntimeError(f"GitHub 接口访问受限，备用发布页检查失败。{exc}") from exc


def check_latest_update(current_version: str) -> UpdateInfo:
    """查询 GitHub 最新 Release，并返回是否需要更新。"""
    try:
        release = _latest_release(current_version)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError("未找到公开 Release；若仓库是私有仓库，在线更新需要公开 Release 或配置公开更新源。") from exc
        raise RuntimeError(f"检查更新失败：HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"检查更新失败：{exc.reason}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError("连接 GitHub 中断，请重新检查更新。") from exc

    latest_version = str(release.get("tag_name") or release.get("name") or "").strip()
    if not latest_version:
        raise RuntimeError("最新 Release 缺少版本号。")

    asset = _pick_release_asset(list(release.get("assets") or []))
    asset_name = str(asset.get("name")) if asset else None
    if asset_name and (Path(asset_name).name != asset_name or ":" in asset_name):
        raise RuntimeError("安装包名称无效。")
    digest = str(asset.get("digest") or "").lower() if asset else ""
    sha256 = digest[7:] if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) else ""
    asset_size = int(asset["size"]) if asset and asset.get("size") is not None else None
    cached_path = None
    if asset_name and asset_size is not None:
        candidate = update_cache_dir() / asset_name
        if _verified(candidate, asset_size, sha256):
            cached_path = candidate

    return UpdateInfo(
        current_version=current_version,
        latest_version=latest_version,
        release_url=str(release.get("html_url") or ""),
        release_name=str(release.get("name") or latest_version),
        asset_name=asset_name,
        download_url=str(asset.get("browser_download_url")) if asset else None,
        asset_size=asset_size,
        update_available=is_newer_version(latest_version, current_version),
        cached_path=cached_path,
        sha256=sha256,
        asset_api_url=str(asset.get("url") or "") if asset else "",
    )


def _response_range(response, start: int, end: int, size: int) -> tuple[int, int]:
    """核对响应对应的字节区间。服务器忽略 Range 时只能整包重写。"""
    if response.status == 200:
        first, last = 0, size-1
    elif response.status == 206:
        value = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
        if not match:
            raise OSError("未收到有效的字节范围")
        first, last, total = map(int, match.groups())
        if first != start or not first <= last <= end or total != size:
            raise OSError("安装包分段位置不符")
    else:
        raise OSError(f"HTTP {response.status}")
    length = response.headers.get("Content-Length")
    if length is not None and str(last-first+1) != length:
        raise OSError("安装包分段长度不符")
    return first, last


def _fetch_range(url: str, part: Path, start: int, size: int, report: Callable[[int], None]) -> str:
    end = min(start + _RANGE_SIZE, size) - 1
    request = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": "application/octet-stream",
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
    })
    with _open_update(request, 20) as response:
        first, last = _response_range(response, start, end, size)
        with part.open("ab" if first else "wb") as output:
            offset = first
            while offset <= last:
                block = response.read(min(_READ_SIZE, last-offset+1))
                if not block:
                    raise OSError("安装包传输提前中断")
                output.write(block)
                offset += len(block)
                report(min(99, 100*offset//size))
        # 只在本次下载内复用 GitHub 返回的临时地址，过期时重新申请。
        return response.url


def download_update(info: UpdateInfo, progress_callback: Callable[[int], None] | None = None) -> Path:
    """在同一版本和 SHA-256 下续传，完整核验后才允许启动安装。"""
    if not info.download_url or not info.asset_name:
        raise RuntimeError("当前 Release 没有可下载的安装包。")
    size = info.asset_size
    if not size or size < 1 or not re.fullmatch(r"[0-9a-f]{64}", info.sha256):
        raise RuntimeError("GitHub 未提供有效的安装包大小或 SHA-256 校验信息，请重新检查更新。")
    urls = [u for u in (info.download_url, info.asset_api_url)
            if u.startswith(("https://github.com/Luomou1/Analyze1/releases/download/",
                             "https://api.github.com/repos/Luomou1/Analyze1/releases/assets/"))]
    if not urls or Path(info.asset_name).name != info.asset_name or ":" in info.asset_name:
        raise RuntimeError("安装包来源或名称无效。")
    target = update_cache_dir() / info.asset_name
    previous = -1

    def report(percent: int) -> None:
        nonlocal previous
        if progress_callback is not None and previous != percent:
            progress_callback(percent)
        previous = percent

    if _verified(target, size, info.sha256):
        report(100)
        return target

    # 旧版启动时会清理 *.exe.part。按摘要区分断点，防止同名安装包换版后拼接旧数据。
    part = target.with_name(f"{target.name}.{info.sha256}.part")
    if part.exists() and part.stat().st_size > size:
        part.write_bytes(b"")
    url = urls[0]
    failures = 0
    while True:
        start = part.stat().st_size if part.exists() else 0
        if start == size:
            break
        report(100*start//size)
        try:
            direct = _fetch_range(url, part, start, size, report)
            parsed = urllib.parse.urlsplit(direct)
            if parsed.scheme == "https" and parsed.hostname == "release-assets.githubusercontent.com":
                url = direct
            failures = 0
        except (OSError, http.client.HTTPException) as exc:
            if getattr(exc, "filename", None):
                raise RuntimeError("无法写入更新缓存，请检查磁盘空间和目录权限。") from exc
            failures += 1
            if failures >= _RETRY_LIMIT:
                raise RuntimeError("连接 GitHub 下载服务中断，已保留下载进度。再次点击“检查更新”可续传。") from exc
            url = urls[failures % len(urls)]
            time.sleep(min(failures, 3))

    if not _verified(part, size, info.sha256):
        part.write_bytes(b"")
        raise RuntimeError("安装包 SHA-256 校验失败，已阻止安装。请重新检查更新。")
    part.replace(target)
    report(100)
    return target
