"""Thread-safe loopback mock Hugging Face & GGUF download server.

100% Python stdlib (`http.server`, `threading`, `hashlib`, `json`, `urllib.parse`).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, unquote, urlparse


@dataclass(frozen=True)
class RecordedRequest:
    """Single HTTP request observed by `MockHfServer`."""

    method: str
    path: str
    query: str
    headers: dict[str, str]
    status: int
    timestamp: float


@dataclass(frozen=True)
class RegisteredModel:
    """In-memory synthetic model payload served by `MockHfServer`."""

    name: str
    data: bytes
    sha256: str
    size: int


@dataclass(frozen=True)
class HfRepoFile:
    """Single file entry returned by `/api/models/<owner>/<repo>`."""

    filename: str
    size: int
    lfs_sha256: str | None = None


def _parse_range_header(range_header: str, total_size: int) -> tuple[int, int] | None:
    """Parse a single-range HTTP `Range: bytes=...` header.

    Returns inclusive `(start, end)` on valid range or `None` if unsatisfiable (416).
    """
    value = range_header.strip()
    if not value.lower().startswith("bytes="):
        return None
    spec = value[6:].split(",", 1)[0].strip()
    if "-" not in spec or total_size <= 0:
        return None
    start_s, end_s = spec.split("-", 1)
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                return None
            start = max(0, total_size - suffix)
            end = total_size - 1
        else:
            start = int(start_s)
            end = total_size - 1 if end_s == "" else min(int(end_s), total_size - 1)
    except ValueError:
        return None

    if start < 0 or start >= total_size or end < start:
        return None
    return (start, end)


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        owner: "MockHfServer",
    ) -> None:
        self.owner = owner
        super().__init__(server_address, handler_cls)


class MockHfServer:
    """Local loopback HTTP server emulating HF downloads, ranges, errors, and SSRF traps."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        slow_chunk_bytes: int = 4096,
        slow_delay_s: float = 0.08,
    ) -> None:
        self._host = host
        self._requested_port = port
        self._slow_chunk_bytes = max(1, slow_chunk_bytes)
        self._slow_delay_s = max(0.0, slow_delay_s)

        self._lock = threading.Lock()
        self._models: dict[str, RegisteredModel] = {}
        self._hf_repos: dict[tuple[str, str], dict[str, Any]] = {}
        self._requests: list[RecordedRequest] = []
        self._ssrf_hits: int = 0
        self._ssrf_redirect_target: str | None = None

        self._stop_event = threading.Event()
        self._httpd: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int | None = None

    def start(self) -> "MockHfServer":
        if self._httpd is not None:
            return self
        self._stop_event.clear()
        handler_cls = self._make_handler_class()
        self._httpd = _ReusableThreadingHTTPServer(
            (self._host, self._requested_port), handler_cls, self
        )
        self._bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"MockHfServer-{self._bound_port}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            try:
                httpd.shutdown()
            finally:
                httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> "MockHfServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("MockHfServer has not been started")
        return self._bound_port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ssrf_hits(self) -> int:
        with self._lock:
            return self._ssrf_hits

    @property
    def requests(self) -> list[RecordedRequest]:
        with self._lock:
            return list(self._requests)

    # ------------------------------------------------------------------
    # Fixture registration
    # ------------------------------------------------------------------

    def register_model(self, name: str, data: bytes) -> RegisteredModel:
        clean_name = name.lstrip("/")
        digest = hashlib.sha256(data).hexdigest()
        reg = RegisteredModel(name=clean_name, data=data, sha256=digest, size=len(data))
        with self._lock:
            self._models[clean_name] = reg
        return reg

    def register_model_file(self, name: str, path: Path | str) -> RegisteredModel:
        return self.register_model(name, Path(path).read_bytes())

    def register_hf_repo(
        self,
        owner: str,
        repo: str,
        files: Sequence[HfRepoFile],
        *,
        gated: bool = False,
        license_name: str = "apache-2.0",
    ) -> None:
        siblings: list[dict[str, Any]] = []
        for f in files:
            entry: dict[str, Any] = {
                "rfilename": f.filename,
                "size": f.size,
                "lfs": (
                    {"sha256": f.lfs_sha256, "size": f.size, "pointerSize": 134}
                    if f.lfs_sha256 is not None
                    else None
                ),
            }
            siblings.append(entry)

        payload = {
            "id": f"{owner}/{repo}",
            "modelId": f"{owner}/{repo}",
            "gated": gated,
            "private": False,
            "cardData": {"license": license_name},
            "tags": [f"license:{license_name}"],
            "siblings": siblings,
        }
        with self._lock:
            self._hf_repos[(owner, repo)] = payload

    def set_ssrf_redirect_target(self, target_url: str) -> None:
        with self._lock:
            self._ssrf_redirect_target = target_url

    def reset_logs(self) -> None:
        with self._lock:
            self._requests.clear()
            self._ssrf_hits = 0

    # ------------------------------------------------------------------
    # URL helpers
    # ------------------------------------------------------------------

    def model_url(self, name: str) -> str:
        return f"{self.base_url}/models/{name.lstrip('/')}"

    def no_range_url(self, name: str) -> str:
        return f"{self.base_url}/no-range/{name.lstrip('/')}"

    def slow_url(self, name: str) -> str:
        return f"{self.base_url}/slow/{name.lstrip('/')}"

    def corrupt_url(self, name: str) -> str:
        return f"{self.base_url}/corrupt/{name.lstrip('/')}"

    def redirect_url(self, hops: int, target_path: str) -> str:
        clean_target = target_path.lstrip("/")
        return f"{self.base_url}/redirect/{hops}/{clean_target}"

    def redirect_ssrf_url(self, target: str | None = None) -> str:
        if target is None:
            return f"{self.base_url}/redirect-ssrf"
        from urllib.parse import quote

        return f"{self.base_url}/redirect-ssrf?to={quote(target, safe='')}"

    def ssrf_trap_url(self) -> str:
        return f"{self.base_url}/ssrf-trap"

    def status_url(self, code: int) -> str:
        return f"{self.base_url}/status/{int(code)}"

    def hf_api_url(self, owner: str, repo: str) -> str:
        return f"{self.base_url}/api/models/{owner}/{repo}"

    # ------------------------------------------------------------------
    # Log inspection helpers
    # ------------------------------------------------------------------

    def requests_for(self, path_prefix: str) -> list[RecordedRequest]:
        with self._lock:
            return [r for r in self._requests if r.path.startswith(path_prefix)]

    def range_headers_for(self, path_prefix: str) -> list[str]:
        out: list[str] = []
        for req in self.requests_for(path_prefix):
            rng = req.headers.get("range")
            if rng is not None:
                out.append(rng)
        return out

    # ------------------------------------------------------------------
    # Internal request dispatching
    # ------------------------------------------------------------------

    def _record(
        self,
        method: str,
        path: str,
        query: str,
        headers: dict[str, str],
        status: int,
    ) -> None:
        rec = RecordedRequest(
            method=method,
            path=path,
            query=query,
            headers=headers,
            status=status,
            timestamp=time.time(),
        )
        with self._lock:
            self._requests.append(rec)

    def _lookup_model(self, name: str) -> RegisteredModel | None:
        clean = unquote(name).lstrip("/")
        with self._lock:
            return self._models.get(clean)

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                self._dispatch("GET", send_body=True)

            def do_HEAD(self) -> None:
                self._dispatch("HEAD", send_body=False)

            def _lower_headers(self) -> dict[str, str]:
                return {k.lower(): v for k, v in self.headers.items()}

            def _send_simple(
                self,
                method: str,
                path: str,
                query: str,
                req_headers: dict[str, str],
                status: int,
                body: bytes,
                *,
                content_type: str = "application/octet-stream",
                extra_headers: dict[str, str] | None = None,
                send_body: bool = True,
            ) -> None:
                owner._record(method, path, query, req_headers, status)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self.end_headers()
                    if send_body and body:
                        self.wfile.write(body)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                    return

            def _serve_bytes_with_range(
                self,
                method: str,
                path: str,
                query: str,
                req_headers: dict[str, str],
                data: bytes,
                *,
                allow_range: bool,
                slow: bool,
                send_body: bool,
            ) -> None:
                total = len(data)
                rng_header = req_headers.get("range") if allow_range else None
                status = 200
                chunk = data
                extra: dict[str, str] = {
                    "Accept-Ranges": "bytes" if allow_range else "none"
                }

                if rng_header is not None:
                    parsed = _parse_range_header(rng_header, total)
                    if parsed is None:
                        self._send_simple(
                            method,
                            path,
                            query,
                            req_headers,
                            416,
                            b"Range Not Satisfiable",
                            content_type="text/plain",
                            extra_headers={"Content-Range": f"bytes */{total}"},
                            send_body=send_body,
                        )
                        return
                    start, end = parsed
                    status = 206
                    chunk = data[start : end + 1]
                    extra["Content-Range"] = f"bytes {start}-{end}/{total}"

                if not slow or not send_body:
                    self._send_simple(
                        method,
                        path,
                        query,
                        req_headers,
                        status,
                        chunk,
                        content_type="application/octet-stream",
                        extra_headers=extra,
                        send_body=send_body,
                    )
                    return

                owner._record(method, path, query, req_headers, status)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Connection", "close")
                    for k, v in extra.items():
                        self.send_header(k, v)
                    self.end_headers()

                    step = owner._slow_chunk_bytes
                    delay = owner._slow_delay_s
                    for offset in range(0, len(chunk), step):
                        if owner._stop_event.is_set():
                            return
                        self.wfile.write(chunk[offset : offset + step])
                        self.wfile.flush()
                        if delay > 0 and offset + step < len(chunk):
                            if owner._stop_event.wait(delay):
                                return
                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                    return

            def _dispatch(self, method: str, *, send_body: bool) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                query = parsed.query
                req_headers = self._lower_headers()

                if path == "/ssrf-trap":
                    with owner._lock:
                        owner._ssrf_hits += 1
                    self._send_simple(
                        method,
                        path,
                        query,
                        req_headers,
                        200,
                        b"SSRF_TRAP_HIT",
                        content_type="text/plain",
                        send_body=send_body,
                    )
                    return

                if path == "/redirect-ssrf":
                    qs = parse_qs(query)
                    if "to" in qs and qs["to"]:
                        target = qs["to"][0]
                    else:
                        with owner._lock:
                            target = owner._ssrf_redirect_target or f"{owner.base_url}/ssrf-trap"
                    self._send_simple(
                        method,
                        path,
                        query,
                        req_headers,
                        302,
                        b"",
                        content_type="text/plain",
                        extra_headers={"Location": target},
                        send_body=send_body,
                    )
                    return

                if path == "/redirect/loop":
                    self._send_simple(
                        method,
                        path,
                        query,
                        req_headers,
                        302,
                        b"",
                        content_type="text/plain",
                        extra_headers={"Location": "/redirect/loop"},
                        send_body=send_body,
                    )
                    return

                if path.startswith("/redirect/"):
                    rest = path[len("/redirect/") :]
                    parts = rest.split("/", 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        hops = int(parts[0])
                        target = parts[1].lstrip("/")
                        loc = (
                            f"/redirect/{hops - 1}/{target}"
                            if hops > 1
                            else f"/{target}"
                        )
                        self._send_simple(
                            method,
                            path,
                            query,
                            req_headers,
                            302,
                            b"",
                            content_type="text/plain",
                            extra_headers={"Location": loc},
                            send_body=send_body,
                        )
                        return

                if path.startswith("/status/"):
                    code_s = path[len("/status/") :].strip("/")
                    try:
                        code = int(code_s)
                    except ValueError:
                        code = 400
                    body = json.dumps({"error": f"mock status {code}"}).encode("utf-8")
                    self._send_simple(
                        method,
                        path,
                        query,
                        req_headers,
                        code,
                        body,
                        content_type="application/json",
                        send_body=send_body,
                    )
                    return

                if path.startswith("/api/models/"):
                    repo_part = path[len("/api/models/") :].strip("/")
                    parts = repo_part.split("/")
                    if len(parts) == 2:
                        key = (unquote(parts[0]), unquote(parts[1]))
                        with owner._lock:
                            repo_data = owner._hf_repos.get(key)
                        if repo_data is not None:
                            body = json.dumps(repo_data).encode("utf-8")
                            self._send_simple(
                                method,
                                path,
                                query,
                                req_headers,
                                200,
                                body,
                                content_type="application/json",
                                send_body=send_body,
                            )
                            return
                    self._send_simple(
                        method,
                        path,
                        query,
                        req_headers,
                        404,
                        json.dumps({"error": "Repository not found"}).encode("utf-8"),
                        content_type="application/json",
                        send_body=send_body,
                    )
                    return

                if path.startswith("/models/"):
                    name = path[len("/models/") :]
                    reg = owner._lookup_model(name)
                    if reg is None:
                        self._send_simple(
                            method, path, query, req_headers, 404, b"not found", send_body=send_body
                        )
                        return
                    self._serve_bytes_with_range(
                        method,
                        path,
                        query,
                        req_headers,
                        reg.data,
                        allow_range=True,
                        slow=False,
                        send_body=send_body,
                    )
                    return

                if path.startswith("/no-range/"):
                    name = path[len("/no-range/") :]
                    reg = owner._lookup_model(name)
                    if reg is None:
                        self._send_simple(
                            method, path, query, req_headers, 404, b"not found", send_body=send_body
                        )
                        return
                    self._serve_bytes_with_range(
                        method,
                        path,
                        query,
                        req_headers,
                        reg.data,
                        allow_range=False,
                        slow=False,
                        send_body=send_body,
                    )
                    return

                if path.startswith("/slow/"):
                    name = path[len("/slow/") :]
                    reg = owner._lookup_model(name)
                    if reg is None:
                        self._send_simple(
                            method, path, query, req_headers, 404, b"not found", send_body=send_body
                        )
                        return
                    self._serve_bytes_with_range(
                        method,
                        path,
                        query,
                        req_headers,
                        reg.data,
                        allow_range=True,
                        slow=True,
                        send_body=send_body,
                    )
                    return

                if path.startswith("/corrupt/"):
                    name = path[len("/corrupt/") :]
                    reg = owner._lookup_model(name)
                    if reg is None:
                        self._send_simple(
                            method, path, query, req_headers, 404, b"not found", send_body=send_body
                        )
                        return
                    corrupted = bytearray(reg.data)
                    if corrupted:
                        corrupted[0] ^= 0xFF
                        if len(corrupted) > 1:
                            corrupted[-1] ^= 0xFF
                    self._serve_bytes_with_range(
                        method,
                        path,
                        query,
                        req_headers,
                        bytes(corrupted),
                        allow_range=True,
                        slow=False,
                        send_body=send_body,
                    )
                    return

                # Alias for HF resolve downloads: /<owner>/<repo>/resolve/main/<filename>
                segs = [unquote(s) for s in path.strip("/").split("/")]
                if len(segs) >= 5 and segs[2] == "resolve":
                    fname = "/".join(segs[4:])
                    reg = owner._lookup_model(f"{segs[0]}/{segs[1]}/{fname}") or owner._lookup_model(fname)
                    if reg is not None:
                        self._serve_bytes_with_range(
                            method,
                            path,
                            query,
                            req_headers,
                            reg.data,
                            allow_range=True,
                            slow=False,
                            send_body=send_body,
                        )
                        return

                self._send_simple(
                    method, path, query, req_headers, 404, b"route not found", send_body=send_body
                )

        return _Handler
