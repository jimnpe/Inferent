"""Isolated Chromebook Crostini sandbox environment for shell script & launcher E2E tests.

Provides sandboxed `HOME`, `XDG_*`, mock `PATH` shims (`garcon-url-handler`, `xdg-open`,
fake `rustc`, fake `cargo`), and optional stripping of system browser launchers.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path
from typing import Mapping, Sequence

from helpers.binary import CliResult

_SAFE_POSIX_TOOLS: tuple[str, ...] = (
    "sh",
    "bash",
    "env",
    "awk",
    "sed",
    "grep",
    "egrep",
    "cat",
    "mkdir",
    "cp",
    "rm",
    "mv",
    "chmod",
    "uname",
    "sha256sum",
    "tar",
    "gzip",
    "wc",
    "tr",
    "mktemp",
    "head",
    "tail",
    "dirname",
    "basename",
    "readlink",
    "realpath",
    "find",
    "sort",
    "cut",
    "tee",
    "sleep",
    "date",
    "nproc",
    "free",
    "df",
    "ls",
    "ln",
    "touch",
    "true",
    "false",
    "id",
    "pwd",
    "printf",
    "which",
    "install",
    "test",
    "expr",
    "stat",
    "cmp",
    "comm",
    "nm",
    "ldd",
    "readelf",
)


class ChromebookSandbox:
    """Isolated temp filesystem & PATH sandbox emulating a ChromeOS Crostini user."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root).resolve()
        self._home = self._root / "home"
        self._xdg_data_home = self._home / ".local" / "share"
        self._xdg_config_home = self._home / ".config"
        self._xdg_cache_home = self._home / ".cache"
        self._bin_dir = self._root / "shims_bin"
        self._logs_dir = self._root / "logs"
        self._safe_sys_bin = self._root / "_safe_sys_bin"

        for d in (
            self._home,
            self._home / ".local" / "bin",
            self._xdg_data_home,
            self._xdg_config_home,
            self._xdg_cache_home,
            self._bin_dir,
            self._logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def home(self) -> Path:
        return self._home

    @property
    def xdg_data_home(self) -> Path:
        return self._xdg_data_home

    @property
    def xdg_config_home(self) -> Path:
        return self._xdg_config_home

    @property
    def xdg_cache_home(self) -> Path:
        return self._xdg_cache_home

    @property
    def bin_dir(self) -> Path:
        return self._bin_dir

    @property
    def logs_dir(self) -> Path:
        return self._logs_dir

    def install_shim(self, name: str, script_body: str) -> Path:
        shim_path = self._bin_dir / name
        content = script_body if script_body.startswith("#!") else f"#!/usr/bin/env bash\n{script_body}"
        if not content.endswith("\n"):
            content += "\n"
        shim_path.write_text(content, encoding="utf-8")
        shim_path.chmod(shim_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return shim_path

    def install_browser_launcher_shims(
        self,
        *,
        include_garcon: bool = True,
        include_xdg_open: bool = True,
    ) -> Path:
        log_path = self._logs_dir / "browser_launch.log"
        if include_garcon:
            self.install_shim(
                "garcon-url-handler",
                f'echo "garcon-url-handler $*" >> "{log_path}"\nexit 0\n',
            )
        if include_xdg_open:
            self.install_shim(
                "xdg-open",
                f'echo "xdg-open $*" >> "{log_path}"\nexit 0\n',
            )
        return log_path

    def install_fake_rustc(self, version: str = "1.100.0") -> Path:
        return self.install_shim(
            "rustc",
            f'echo "rustc {version} (e2e-sandbox 2026-01-01)"\nexit 0\n',
        )

    def install_fake_cargo(self, *, exit_code: int = 0) -> Path:
        log_path = self._logs_dir / "cargo.log"
        body = (
            f'echo "ARGS: $*" >> "{log_path}"\n'
            f'env | grep -E "^(CARGO_|RUSTFLAGS=)" | sort >> "{log_path}" || true\n'
            f'echo "---" >> "{log_path}"\n'
            f"exit {int(exit_code)}\n"
        )
        return self.install_shim("cargo", body)

    def _populate_safe_sys_bin(self) -> Path:
        self._safe_sys_bin.mkdir(parents=True, exist_ok=True)
        for tool in _SAFE_POSIX_TOOLS:
            target_link = self._safe_sys_bin / tool
            if target_link.exists() or target_link.is_symlink():
                continue
            found = shutil.which(tool)
            if found:
                target_link.symlink_to(found)
        return self._safe_sys_bin

    def env(
        self,
        extra: Mapping[str, str] | None = None,
        *,
        strip_system_launchers: bool = False,
    ) -> dict[str, str]:
        out = os.environ.copy()
        out["HOME"] = str(self._home)
        out["XDG_DATA_HOME"] = str(self._xdg_data_home)
        out["XDG_CONFIG_HOME"] = str(self._xdg_config_home)
        out["XDG_CACHE_HOME"] = str(self._xdg_cache_home)
        if strip_system_launchers:
            safe_dir = self._populate_safe_sys_bin()
            out["PATH"] = f"{self._bin_dir}:{self._home / '.local' / 'bin'}:{safe_dir}"
        else:
            existing_path = out.get("PATH", "/usr/bin:/bin")
            out["PATH"] = f"{self._bin_dir}:{self._home / '.local' / 'bin'}:{existing_path}"
        if extra:
            out.update(extra)
        return out

    def read_log(self, filename: str) -> str:
        log_file = self._logs_dir / filename
        if not log_file.exists():
            return ""
        return log_file.read_text(encoding="utf-8", errors="replace")

    def run_script(
        self,
        script_path: Path | str,
        args: Sequence[str] = (),
        *,
        extra_env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        timeout: float = 60.0,
        strip_system_launchers: bool = False,
    ) -> CliResult:
        cmd = ["bash", str(script_path), *(str(a) for a in args)]
        start = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=self.env(extra_env, strip_system_launchers=strip_system_launchers),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CliResult(
            args=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_s=time.monotonic() - start,
        )
