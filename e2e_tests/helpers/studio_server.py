"""Lifecycle manager and stdlib HTTP/SSE client for `inferent gui` Studio server.

100% Python stdlib (`http.client`, `socket`, `subprocess`, `json`).
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from helpers.binary import find_inferent_bin

_TERMINAL_JOB_STATES = frozenset(
    {"completed", "succeeded", "ready", "done", "failed", "error", "cancelled", "canceled"}
)


@dataclass(frozen=True)
class HttpResponse:
    """HTTP response returned by `StudioServer` stdlib client."""

    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def header(self, name: str, default: str | None = None) -> str | None:
        return self.headers.get(name.lower(), default)

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"HTTP {self.status} response is not valid JSON: {exc}\nbody={self.text[:1000]!r}"
            ) from exc


@dataclass(frozen=True)
class SseEvent:
    """Single Server-Sent Event parsed from an `text/event-stream` response."""

    event: str = "message"
    data: str = ""
    id: str | None = None

    def json(self) -> Any:
        try:
            return json.loads(self.data)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"SSE event {self.event!r} payload is not valid JSON: {exc}\ndata={self.data[:500]!r}"
            ) from exc


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port on `host` and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def parse_sse_lines(
    line_iter: Iterable[bytes],
    *,
    max_events: int = 10000,
    on_event: Callable[[SseEvent], bool | None] | None = None,
) -> list[SseEvent]:
    """Parse WHATWG Server-Sent Event byte lines with optional early-stop callback.

    If `on_event` returns `False`, iteration stops immediately after recording that event.
    """
    events: list[SseEvent] = []
    cur_event: str | None = None
    cur_data: list[str] = []
    cur_id: str | None = None

    def _flush() -> bool:
        nonlocal cur_event, cur_data, cur_id
        if not cur_data and cur_event is None and cur_id is None:
            return True
        if not cur_data:
            cur_event = None
            cur_id = None
            return True
        ev = SseEvent(
            event=cur_event if cur_event is not None else "message",
            data="\n".join(cur_data),
            id=cur_id,
        )
        cur_event = None
        cur_data = []
        cur_id = None
        events.append(ev)
        if on_event is not None:
            keep_going = on_event(ev)
            if keep_going is False:
                return False
        return len(events) < max_events

    for raw_line in line_iter:
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if not _flush():
                break
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""

        if field == "event":
            cur_event = value
        elif field == "data":
            cur_data.append(value)
        elif field == "id":
            if "\x00" not in value:
                cur_id = value

    if len(events) < max_events:
        _flush()
    return events


class StudioServer:
    """Manages an isolated `inferent gui` child process and provides HTTP/SSE helpers."""

    def __init__(
        self,
        *,
        bin_path: Path | None = None,
        models_dir: Path,
        data_dir: Path,
        host: str = "127.0.0.1",
        port: int | None = None,
        allow_loopback_downloads: bool = False,
        hf_api_base: str | None = None,
        extra_env: Mapping[str, str] | None = None,
        startup_timeout: float = 15.0,
    ) -> None:
        self._bin_path = bin_path
        self._models_dir = Path(models_dir)
        self._data_dir = Path(data_dir)
        self._host = host
        self._port = port if port is not None else find_free_port(host)
        self._allow_loopback_downloads = allow_loopback_downloads
        self._hf_api_base = hf_api_base
        self._extra_env = dict(extra_env) if extra_env is not None else {}
        self._startup_timeout = startup_timeout

        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_path: Path | None = None
        self._stderr_path: Path | None = None
        self._stdout_fh: Any = None
        self._stderr_fh: Any = None

    def build_env(self) -> dict[str, str]:
        """Build child environment enforcing strict SSRF isolation by default."""
        env = os.environ.copy()
        if not self._allow_loopback_downloads:
            env.pop("INFERENT_ALLOW_LOOPBACK_DOWNLOADS", None)
            env.pop("INFERENT_HF_API_BASE", None)
        else:
            env["INFERENT_ALLOW_LOOPBACK_DOWNLOADS"] = "1"
            if self._hf_api_base is not None:
                env["INFERENT_HF_API_BASE"] = self._hf_api_base
            else:
                env.pop("INFERENT_HF_API_BASE", None)

        env.update(self._extra_env)
        return env

    def start(self) -> "StudioServer":
        if self._proc is not None and self._proc.poll() is None:
            return self

        exe = self._bin_path if self._bin_path is not None else find_inferent_bin()
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir.mkdir(parents=True, exist_ok=True)

        logs_dir = self._data_dir / "_server_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{self._port}_{int(time.time() * 1000)}"
        self._stdout_path = logs_dir / f"studio_{stamp}.stdout.log"
        self._stderr_path = logs_dir / f"studio_{stamp}.stderr.log"
        self._stdout_fh = self._stdout_path.open("wb")
        self._stderr_fh = self._stderr_path.open("wb")

        cmd = [
            str(exe),
            "gui",
            "--host",
            self._host,
            "--port",
            str(self._port),
            "--models-dir",
            str(self._models_dir),
            "--data-dir",
            str(self._data_dir),
            "--no-open",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._stdout_fh,
            stderr=self._stderr_fh,
            env=self.build_env(),
        )

        deadline = time.monotonic() + self._startup_timeout
        last_err: str | None = None
        while time.monotonic() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                stdout_log, stderr_log = self.read_logs()
                self._close_log_handles()
                raise RuntimeError(
                    f"`inferent gui` exited prematurely with rc={rc} while starting on "
                    f"{self.base_url}\ncmd: {cmd!r}\n"
                    f"--- stdout ---\n{stdout_log[-4000:]}\n"
                    f"--- stderr ---\n{stderr_log[-4000:]}"
                )
            try:
                resp = self.get("/api/health", timeout=1.0)
                if resp.status == 200:
                    return self
                last_err = f"HTTP {resp.status}: {resp.text[:200]}"
            except OSError as exc:
                last_err = str(exc)
            time.sleep(0.05)

        stdout_log, stderr_log = self.read_logs()
        self.stop()
        raise RuntimeError(
            f"`inferent gui` failed to become healthy on {self.base_url} within "
            f"{self._startup_timeout:.1f}s (last_err={last_err})\n"
            f"--- stdout ---\n{stdout_log[-4000:]}\n"
            f"--- stderr ---\n{stderr_log[-4000:]}"
        )

    def _close_log_handles(self) -> None:
        for fh_name in ("_stdout_fh", "_stderr_fh"):
            fh = getattr(self, fh_name, None)
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                setattr(self, fh_name, None)

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        self._close_log_handles()

    def __enter__(self) -> "StudioServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._port}"

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def read_logs(self) -> tuple[str, str]:
        stdout_text = ""
        stderr_text = ""
        if self._stdout_fh is not None:
            try:
                self._stdout_fh.flush()
            except OSError:
                pass
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.flush()
            except OSError:
                pass
        if self._stdout_path is not None and self._stdout_path.exists():
            stdout_text = self._stdout_path.read_text(encoding="utf-8", errors="replace")
        if self._stderr_path is not None and self._stderr_path.exists():
            stderr_text = self._stderr_path.read_text(encoding="utf-8", errors="replace")
        return (stdout_text, stderr_text)

    # ------------------------------------------------------------------
    # HTTP / JSON / Upload / SSE methods (100% stdlib http.client)
    # ------------------------------------------------------------------

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        raw_body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        req_headers: dict[str, str] = {"Connection": "close"}
        body_bytes: bytes | None = raw_body
        if json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)
        if body_bytes is not None and "Content-Length" not in req_headers:
            req_headers["Content-Length"] = str(len(body_bytes))

        conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        try:
            conn.request(method.upper(), path, body=body_bytes, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return HttpResponse(status=resp.status, headers=resp_headers, body=data)
        finally:
            conn.close()

    def get(
        self,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        return self.request("GET", path, headers=headers, timeout=timeout)

    def post(
        self,
        path: str,
        json_body: Any = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        return self.request("POST", path, json_body=json_body, headers=headers, timeout=timeout)

    def patch(
        self,
        path: str,
        json_body: Any = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        return self.request("PATCH", path, json_body=json_body, headers=headers, timeout=timeout)

    def delete(
        self,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        return self.request("DELETE", path, headers=headers, timeout=timeout)

    def options(
        self,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 15.0,
    ) -> HttpResponse:
        return self.request("OPTIONS", path, headers=headers, timeout=timeout)

    def upload_raw(
        self,
        path: str,
        data: bytes,
        *,
        filename: str,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> HttpResponse:
        upload_headers: dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "X-Filename": filename,
        }
        if headers:
            upload_headers.update(headers)
        return self.request("POST", path, raw_body=data, headers=upload_headers, timeout=timeout)

    def stream_sse(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
        max_events: int = 10000,
        on_event: Callable[[SseEvent], bool | None] | None = None,
    ) -> tuple[int, dict[str, str], list[SseEvent]]:
        req_headers: dict[str, str] = {
            "Accept": "text/event-stream",
            "Connection": "close",
        }
        body_bytes: bytes | None = None
        if json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
            req_headers["Content-Length"] = str(len(body_bytes))
        if headers:
            req_headers.update(headers)

        conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        try:
            conn.request(method.upper(), path, body=body_bytes, headers=req_headers)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                return (
                    resp.status,
                    resp_headers,
                    [SseEvent(event="error", data=err_body)] if err_body else [],
                )
            events = parse_sse_lines(
                iter(resp.readline, b""),
                max_events=max_events,
                on_event=on_event,
            )
            return (resp.status, resp_headers, events)
        finally:
            conn.close()

    def wait_for_job(
        self,
        job_id: str,
        *,
        timeout: float = 120.0,
    ) -> tuple[dict[str, Any], list[SseEvent]]:
        """Stream `/api/jobs/{job_id}/events` and poll `/api/jobs/{job_id}` until terminal."""
        deadline = time.monotonic() + timeout
        events: list[SseEvent] = []

        def _stop_on_terminal(ev: SseEvent) -> bool:
            ev_name = ev.event.lower()
            if ev_name in ("done", "complete", "completed", "error", "failed", "cancelled"):
                return False
            try:
                payload = ev.json()
            except ValueError:
                return True
            if isinstance(payload, dict):
                status = str(payload.get("status", payload.get("state", ""))).lower()
                if status in _TERMINAL_JOB_STATES:
                    return False
            return True

        try:
            remaining = max(1.0, deadline - time.monotonic())
            status_code, _hdrs, sse_events = self.stream_sse(
                "GET",
                f"/api/jobs/{job_id}/events",
                timeout=remaining,
                on_event=_stop_on_terminal,
            )
            if status_code == 200:
                events.extend(sse_events)
        except OSError:
            pass

        last_job: dict[str, Any] = {}
        while time.monotonic() < deadline:
            resp = self.get(f"/api/jobs/{job_id}", timeout=10.0)
            if resp.status == 200:
                last_job = resp.json()
                st = str(last_job.get("status", last_job.get("state", ""))).lower()
                if st in _TERMINAL_JOB_STATES:
                    return (last_job, events)
            time.sleep(0.1)

        raise TimeoutError(
            f"Job {job_id!r} did not reach terminal status within {timeout:.1f}s "
            f"(last={last_job!r}, events={len(events)})"
        )
