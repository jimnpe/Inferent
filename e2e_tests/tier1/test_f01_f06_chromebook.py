"""Tier 1 isolated feature tests for F1-F6 (Chromebook build, cross, isolation, install, PWA, doctor)."""

from __future__ import annotations

import os
import re
import subprocess
import tarfile
import time
import tomllib
from pathlib import Path
from typing import Any

import pytest

from helpers.binary import (
    ALLOWED_CORE_RUNTIME_RE,
    parse_info_output,
    run_cli,
    sha256_file,
)
from helpers.chromebook_sandbox import ChromebookSandbox
from helpers.studio_server import StudioServer, find_free_port


def _walk_toml_strings(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_walk_toml_strings(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(_walk_toml_strings(v))
    return found


def _parse_ldd_basenames(binary_path: Path) -> tuple[bool, list[str], list[str]]:
    proc = subprocess.run(
        ["ldd", str(binary_path)],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    if "not a dynamic executable" in combined or "statically linked" in combined:
        return (True, [], [])
    assert proc.returncode == 0, f"ldd failed on {binary_path}: {combined}"
    libs: list[str] = []
    missing: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "not found" in line:
            missing.append(line)
            continue
        tok = line.split()[0]
        base = os.path.basename(tok)
        if base:
            libs.append(base)
    return (False, libs, missing)


# ===========================================================================
# F1: Native Crostini Build (x86_64 & aarch64)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f1
@pytest.mark.chromebook
class TestF01NativeCrostiniBuild:
    @pytest.mark.baseline
    def test_f01_cargo_config_forbids_target_cpu_native(self, repo_root: Path) -> None:
        cfg_path = repo_root / ".cargo" / "config.toml"
        assert cfg_path.is_file(), f"Missing {cfg_path}"
        parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        assert parsed.get("build", {}).get("incremental") is False
        active_strings = _walk_toml_strings(parsed)
        offenders = [s for s in active_strings if "target-cpu=native" in s]
        assert offenders == [], f"Active .cargo/config.toml must forbid target-cpu=native: {offenders}"

    @pytest.mark.baseline
    def test_f01_inferent_info_reports_simd_cache_page_and_packing(
        self, inferent_bin: Path
    ) -> None:
        res = run_cli(["info"], bin_path=inferent_bin).assert_ok("inferent info")
        info = parse_info_output(res.stdout)
        assert info["simd_backend"] in {"avx512", "avx2", "neon", "scalar"}
        assert info["cache_line_bytes"] == 64
        page_sz = info["page_size_bytes"]
        assert page_sz >= 4096 and (page_sz & (page_sz - 1)) == 0
        assert "1.58-bit ternary" in info["packing"]

    def test_f01_chromebook_build_script_exists_and_valid_bash_syntax(
        self, repo_root: Path
    ) -> None:
        script = repo_root / "scripts" / "chromebook_build.sh"
        assert script.is_file(), f"Missing {script}"
        assert os.access(script, os.X_OK), f"{script} must be executable (+x)"

        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=15)
        assert syn.returncode == 0, f"bash -n failed: {syn.stderr}"

        hlp = subprocess.run([str(script), "--help"], capture_output=True, text=True, timeout=15)
        assert hlp.returncode == 0, f"--help failed: {hlp.stderr}"
        combined = (hlp.stdout + "\n" + hlp.stderr).lower()
        assert any(k in combined for k in ("low-ram", "low-memory", "thin", "chromebook", "crostini"))

    def test_f01_chromebook_build_script_detects_arch_and_accepts_modern_rustc(
        self, repo_root: Path, chromebook_sandbox: ChromebookSandbox
    ) -> None:
        script = repo_root / "scripts" / "chromebook_build.sh"
        assert script.is_file(), f"Missing {script}"
        chromebook_sandbox.install_fake_rustc("1.100.0")
        chromebook_sandbox.install_fake_cargo(exit_code=0)

        res = chromebook_sandbox.run_script(script, cwd=repo_root)
        res.assert_ok("chromebook_build.sh with fake rustc 1.100.0 + cargo")
        cargo_log = chromebook_sandbox.read_log("cargo.log")
        assert "--release" in cargo_log
        assert "--locked" in cargo_log
        assert "target-cpu=native" not in cargo_log
        combined = res.stdout + "\n" + res.stderr
        assert re.search(r"x86_64|aarch64|arm64", combined, re.I)

    def test_f01_chromebook_build_script_low_memory_enables_thin_lto(
        self, repo_root: Path, chromebook_sandbox: ChromebookSandbox
    ) -> None:
        script = repo_root / "scripts" / "chromebook_build.sh"
        assert script.is_file(), f"Missing {script}"
        chromebook_sandbox.install_fake_rustc("1.100.0")
        chromebook_sandbox.install_fake_cargo(exit_code=0)

        res = chromebook_sandbox.run_script(
            script,
            args=["--low-memory"],
            cwd=repo_root,
        )
        res.assert_ok("chromebook_build.sh --low-memory")
        cargo_log = chromebook_sandbox.read_log("cargo.log")
        assert re.search(r"CARGO_PROFILE_RELEASE_LTO=thin|lto=thin|--profile\s+.*thin", cargo_log, re.I), (
            f"Expected thin-LTO auto-tuning in low-memory mode, got cargo.log:\n{cargo_log}"
        )


# ===========================================================================
# F2: Chromebook Cross-Compilation Matrix
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f2
@pytest.mark.chromebook
class TestF02CrossCompilationMatrix:
    @pytest.mark.baseline
    def test_f02_cross_toml_valid_with_deterministic_env_passthrough(
        self, repo_root: Path
    ) -> None:
        cross_path = repo_root / "Cross.toml"
        parsed = tomllib.loads(cross_path.read_text(encoding="utf-8"))
        assert parsed["build"]["default-target"] == "x86_64-unknown-linux-gnu"
        passthrough = set(parsed["build"]["env"]["passthrough"])
        required_env = {"SOURCE_DATE_EPOCH", "CARGO_INCREMENTAL", "RUSTFLAGS", "TZ", "LC_ALL"}
        assert required_env.issubset(passthrough)
        targets = set(parsed["target"].keys())
        baseline_targets = {
            "x86_64-unknown-linux-gnu",
            "x86_64-pc-windows-msvc",
            "x86_64-apple-darwin",
            "aarch64-apple-darwin",
        }
        assert baseline_targets.issubset(targets)

    @pytest.mark.baseline
    def test_f02_cross_build_script_dry_run_and_syntax_valid(self, repo_root: Path) -> None:
        script = repo_root / "scripts" / "cross_build.sh"
        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=15)
        assert syn.returncode == 0, syn.stderr

        dry = subprocess.run(
            ["bash", str(script), "--dry-run"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert dry.returncode == 0, dry.stderr
        for sentinel in ("SOURCE_DATE_EPOCH", "CARGO_INCREMENTAL", "TZ", "LC_ALL", "--remap-path-prefix"):
            assert sentinel in dry.stdout, f"Missing {sentinel!r} in cross_build.sh --dry-run output"

    def test_f02_cross_toml_includes_chromebook_aarch64_and_musl_targets(
        self, repo_root: Path
    ) -> None:
        parsed = tomllib.loads((repo_root / "Cross.toml").read_text(encoding="utf-8"))
        targets = set(parsed["target"].keys())
        required_chromebook = {
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
        }
        missing = required_chromebook - targets
        assert not missing, f"Cross.toml missing Chromebook targets: {sorted(missing)}"

    def test_f02_cross_build_chromebook_preset_uses_bin_only_for_musl(
        self, repo_root: Path
    ) -> None:
        script = repo_root / "scripts" / "cross_build.sh"
        dry = subprocess.run(
            ["bash", str(script), "--chromebook", "--dry-run"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert dry.returncode == 0, f"cross_build.sh --chromebook --dry-run failed:\n{dry.stderr}"
        out = dry.stdout
        assert "x86_64-unknown-linux-musl" in out
        assert "aarch64-unknown-linux-musl" in out
        musl_lines = [ln for ln in out.splitlines() if "musl" in ln and ("build" in ln or "cargo" in ln or "cross" in ln)]
        assert musl_lines, f"No musl build commands found in output:\n{out}"
        for ln in musl_lines:
            assert "-p inferent-cli" in ln and "--bin inferent" in ln, (
                f"musl build must pass `-p inferent-cli --bin inferent` to avoid cdylib+crt-static conflict: {ln!r}"
            )
            assert "--workspace" not in ln, f"musl build must NOT pass --workspace: {ln!r}"

    def test_f02_github_workflow_matrix_includes_chromebook_targets_and_lints(
        self, repo_root: Path
    ) -> None:
        wf = (repo_root / ".github" / "workflows" / "build-matrix.yml").read_text(encoding="utf-8")
        for req in (
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
            "chromebook_build.sh",
            "chromebook_install.sh",
            "bash -n",
        ):
            assert req in wf, f"build-matrix.yml missing Chromebook CI entry {req!r}"


# ===========================================================================
# F3: Zero-Dependency Portable Binary Isolation & Determinism
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f3
@pytest.mark.chromebook
class TestF03PortableBinaryIsolationAndDeterminism:
    @pytest.mark.baseline
    def test_f03_verify_artifacts_passes_all_four_gates(
        self, repo_root: Path, artifact_dir: Path, tmp_path: Path
    ) -> None:
        manifest = tmp_path / "SHA256SUMS"
        proc = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts" / "verify_artifacts.sh"),
                "--dir",
                str(artifact_dir),
                "--manifest-out",
                str(manifest),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"verify_artifacts.sh failed:\n{proc.stdout}\n{proc.stderr}"
        assert "PASS: All artifact verification gates succeeded." in proc.stdout
        assert manifest.is_file()

        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 3
        recorded: dict[str, str] = {}
        for ln in lines:
            parts = ln.split()
            assert len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0])
            recorded[os.path.basename(parts[1])] = parts[0]
        for fname in ("inferent", "libinferent.so", "libinferent.a"):
            assert fname in recorded
            assert recorded[fname] == sha256_file(artifact_dir / fname)

    @pytest.mark.baseline
    def test_f03_cargo_lock_zero_openssl_and_aws_lc(self, repo_root: Path) -> None:
        lock_text = (repo_root / "Cargo.lock").read_text(encoding="utf-8")
        forbidden = ("openssl-sys", "aws-lc-sys", "native-tls", "libz-sys", "webkit2gtk-sys")
        for crate in forbidden:
            assert f'name = "{crate}"' not in lock_text, (
                f"Forbidden native/TLS crate {crate!r} found in Cargo.lock"
            )

    @pytest.mark.baseline
    def test_f03_ldd_core_runtimes_only_on_bin_and_so(self, artifact_dir: Path) -> None:
        for fname in ("inferent", "libinferent.so"):
            target = artifact_dir / fname
            assert target.is_file(), f"Missing {target}"
            is_static, libs, missing = _parse_ldd_basenames(target)
            assert missing == [], f"Unresolved dynamic libs on {target}: {missing}"
            if not is_static:
                disallowed = [lib for lib in libs if not ALLOWED_CORE_RUNTIME_RE.match(lib)]
                assert disallowed == [], f"Disallowed dynamic dependencies on {target}: {disallowed}"

    @pytest.mark.baseline
    def test_f03_dockerfile_deterministic_copies_crates_and_locks(self, repo_root: Path) -> None:
        df = (repo_root / "docker" / "Dockerfile.deterministic").read_text(encoding="utf-8")
        for required in (
            "SOURCE_DATE_EPOCH=1700000000",
            "CARGO_INCREMENTAL=0",
            "TZ=UTC",
            "LC_ALL=C",
            "COPY crates ./crates",
            "cargo build --release --locked --workspace",
        ):
            assert required in df, f"Dockerfile.deterministic missing invariant {required!r}"

    def test_f03_verify_artifacts_supports_bin_only_and_cross_arch_readelf(
        self, repo_root: Path, artifact_dir: Path
    ) -> None:
        script = repo_root / "scripts" / "verify_artifacts.sh"
        script_text = script.read_text(encoding="utf-8")
        assert "readelf" in script_text and "NEEDED" in script_text

        res = subprocess.run(
            ["bash", str(script), "--bin-only", str(artifact_dir)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"verify_artifacts.sh --bin-only failed:\n{res.stdout}\n{res.stderr}"


# ===========================================================================
# F4: One-Command Chromebook Installer & Packaging
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f4
@pytest.mark.chromebook
class TestF04ChromebookInstallerAndPackaging:
    def test_f04_chromebook_install_sandboxed_home_installs_bin_desktop_icon(
        self, repo_root: Path, inferent_bin: Path, chromebook_sandbox: ChromebookSandbox
    ) -> None:
        script = repo_root / "scripts" / "chromebook_install.sh"
        assert script.is_file(), f"Missing {script}"
        res = chromebook_sandbox.run_script(
            script, args=["--bin", str(inferent_bin)], cwd=repo_root
        )
        res.assert_ok("chromebook_install.sh")

        installed_bin = chromebook_sandbox.home / ".local" / "bin" / "inferent"
        assert installed_bin.is_file() and os.access(installed_bin, os.X_OK)

        desktop_candidates = list(chromebook_sandbox.home.rglob("inferent.desktop"))
        assert desktop_candidates, "Expected inferent.desktop installed under sandbox HOME"

        icon_candidates = list(chromebook_sandbox.home.rglob("inferent.svg"))
        assert icon_candidates, "Expected inferent.svg icon installed under sandbox HOME"

        info_res = run_cli(["info"], bin_path=installed_bin).assert_ok("installed inferent info")
        assert parse_info_output(info_res.stdout)["cache_line_bytes"] == 64

    def test_f04_chromebook_install_uninstall_removes_installed_artifacts(
        self, repo_root: Path, inferent_bin: Path, chromebook_sandbox: ChromebookSandbox
    ) -> None:
        script = repo_root / "scripts" / "chromebook_install.sh"
        assert script.is_file(), f"Missing {script}"
        sentinel = chromebook_sandbox.home / "unrelated_user_file.txt"
        sentinel.write_text("keep-me", encoding="utf-8")

        chromebook_sandbox.run_script(
            script, args=["--bin", str(inferent_bin)], cwd=repo_root
        ).assert_ok("install")
        chromebook_sandbox.run_script(
            script, args=["--uninstall"], cwd=repo_root
        ).assert_ok("uninstall")

        assert not (chromebook_sandbox.home / ".local" / "bin" / "inferent").exists()
        assert list(chromebook_sandbox.home.rglob("inferent.desktop")) == []
        assert list(chromebook_sandbox.home.rglob("inferent.svg")) == []
        assert sentinel.read_text(encoding="utf-8") == "keep-me"

    def test_f04_package_chromebook_creates_tarball_and_valid_sha256sums(
        self, repo_root: Path, inferent_bin: Path, chromebook_sandbox: ChromebookSandbox, tmp_path: Path
    ) -> None:
        script = repo_root / "scripts" / "package_chromebook.sh"
        assert script.is_file(), f"Missing {script}"
        out_dir = tmp_path / "dist"
        res = chromebook_sandbox.run_script(
            script,
            args=["--bin", str(inferent_bin), "--out-dir", str(out_dir)],
            cwd=repo_root,
        )
        res.assert_ok("package_chromebook.sh")

        tarballs = list(out_dir.glob("*.tar.gz"))
        assert tarballs, f"No .tar.gz produced in {out_dir}"
        sums_file = out_dir / "SHA256SUMS"
        assert sums_file.is_file(), f"Missing {sums_file}"

        verify = subprocess.run(
            ["sha256sum", "-c", str(sums_file)],
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert verify.returncode == 0, f"sha256sum -c failed: {verify.stdout}\n{verify.stderr}"

        with tarfile.open(tarballs[0], "r:gz") as tf:
            names = tf.getnames()
        basenames = {os.path.basename(n) for n in names}
        assert {"inferent", "chromebook_install.sh", "README-CHROMEBOOK.md"}.issubset(basenames), (
            f"Tarball missing expected files; got {sorted(basenames)}"
        )

    def test_f04_readme_chromebook_documents_build_install_and_launch(
        self, repo_root: Path
    ) -> None:
        readme = repo_root / "README-CHROMEBOOK.md"
        assert readme.is_file(), f"Missing {readme}"
        text = readme.read_text(encoding="utf-8")
        assert len(text) >= 500
        for kw in (
            "Crostini",
            "x86_64",
            "aarch64",
            "chromebook_build.sh",
            "chromebook_install.sh",
            "inferent gui",
        ):
            assert kw.lower() in text.lower(), f"README-CHROMEBOOK.md missing {kw!r}"

    def test_f04_all_chromebook_scripts_pass_bash_syntax_check(self, repo_root: Path) -> None:
        scripts = (
            "chromebook_build.sh",
            "chromebook_install.sh",
            "package_chromebook.sh",
            "cross_build.sh",
            "verify_artifacts.sh",
            "verify_determinism.sh",
        )
        for name in scripts:
            p = repo_root / "scripts" / name
            assert p.is_file(), f"Missing script {p}"
            proc = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, timeout=15)
            assert proc.returncode == 0, f"bash -n failed for {name}: {proc.stderr}"


# ===========================================================================
# F5: ChromeOS App Launcher .desktop & Installable PWA
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f5
@pytest.mark.chromebook
class TestF05ChromeOsDesktopAndPwa:
    def test_f05_installed_desktop_entry_has_valid_freedesktop_keys(
        self, repo_root: Path, inferent_bin: Path, chromebook_sandbox: ChromebookSandbox
    ) -> None:
        script = repo_root / "scripts" / "chromebook_install.sh"
        assert script.is_file(), f"Missing {script}"
        chromebook_sandbox.run_script(
            script, args=["--bin", str(inferent_bin)], cwd=repo_root
        ).assert_ok()

        desktop_files = list(chromebook_sandbox.home.rglob("inferent.desktop"))
        assert desktop_files, "No inferent.desktop found"
        content = desktop_files[0].read_text(encoding="utf-8")
        assert content.lstrip().startswith("[Desktop Entry]")
        assert "Type=Application" in content
        assert re.search(r"^Name=.*Inferent", content, re.MULTILINE | re.I)
        exec_m = re.search(r"^Exec=(.+)$", content, re.MULTILINE)
        assert exec_m and "inferent" in exec_m.group(1) and re.search(r"\b(gui|serve)\b", exec_m.group(1))
        assert re.search(r"^Icon=inferent", content, re.MULTILINE)
        assert "Terminal=false" in content
        assert re.search(r"^Categories=.+", content, re.MULTILINE)

    def test_f05_manifest_webmanifest_serves_valid_standalone_pwa_json(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/manifest.webmanifest")
        assert resp.status == 200
        ctype = (resp.header("content-type") or "").lower()
        assert "manifest" in ctype or "json" in ctype
        data = resp.json()
        assert data.get("name") and data.get("short_name")
        assert data.get("start_url") == "/"
        assert data.get("display") == "standalone"
        icons = data.get("icons", [])
        assert isinstance(icons, list) and len(icons) >= 1
        assert any("/icon.svg" in str(ic.get("src", "")) for ic in icons)

    def test_f05_service_worker_and_svg_icon_served_cleanly(
        self, studio_server: StudioServer
    ) -> None:
        sw = studio_server.get("/sw.js")
        assert sw.status == 200
        assert "javascript" in (sw.header("content-type") or "").lower()
        assert "install" in sw.text and "fetch" in sw.text

        icon = studio_server.get("/icon.svg")
        assert icon.status == 200
        assert "svg" in (icon.header("content-type") or "").lower()
        assert icon.text.lstrip().startswith("<svg")

    def test_f05_index_html_links_pwa_manifest_and_registers_sw(
        self, studio_server: StudioServer
    ) -> None:
        idx = studio_server.get("/")
        assert idx.status == 200
        assert "text/html" in (idx.header("content-type") or "").lower()
        assert 'rel="manifest"' in idx.text or "rel='manifest'" in idx.text
        assert "/manifest.webmanifest" in idx.text
        app_js = studio_server.get("/app.js")
        combined = idx.text + "\n" + app_js.text
        assert "serviceWorker" in combined and "/sw.js" in combined

    def test_f05_gui_auto_browser_launch_prefers_garcon_url_handler(
        self, inferent_bin: Path, chromebook_sandbox: ChromebookSandbox, tmp_path: Path
    ) -> None:
        chromebook_sandbox.install_browser_launcher_shims(
            include_garcon=True, include_xdg_open=True
        )
        port = find_free_port("127.0.0.1")
        models_d = tmp_path / "m"
        data_d = tmp_path / "d"
        models_d.mkdir()
        data_d.mkdir()
        proc = subprocess.Popen(
            [
                str(inferent_bin),
                "gui",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--models-dir",
                str(models_d),
                "--data-dir",
                str(data_d),
            ],
            env=chromebook_sandbox.env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 10.0
            log_text = ""
            while time.monotonic() < deadline:
                log_text = chromebook_sandbox.read_log("browser_launch.log")
                if f"127.0.0.1:{port}" in log_text:
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
            assert "garcon-url-handler" in log_text, (
                f"Expected garcon-url-handler to be invoked with http://127.0.0.1:{port}, got log={log_text!r}"
            )
            assert f"http://127.0.0.1:{port}" in log_text
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


# ===========================================================================
# F6: Chromebook Hardware Diagnostics
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f6
@pytest.mark.chromebook
class TestF06HardwareDiagnostics:
    def test_f06_cli_doctor_human_output_reports_hardware_and_simd(
        self, inferent_bin: Path, models_dir: Path
    ) -> None:
        res = run_cli(
            ["doctor", "--models-dir", models_dir], bin_path=inferent_bin
        ).assert_ok("inferent doctor")
        low = res.stdout.lower()
        assert re.search(r"x86_64|aarch64|arm64", low)
        assert re.search(r"avx512|avx2|neon|scalar", low)
        assert "64" in low
        assert re.search(r"ram|memory", low)
        assert re.search(r"disk|storage|free", low)

    def test_f06_cli_doctor_json_matches_contract_schema(
        self, inferent_bin: Path, models_dir: Path
    ) -> None:
        res = run_cli(
            ["doctor", "--json", "--models-dir", models_dir], bin_path=inferent_bin
        ).assert_ok("inferent doctor --json")
        data = res.json()
        assert data.get("arch") in {"x86_64", "aarch64", "arm64"}
        assert isinstance(data.get("crostini"), bool)
        assert int(data["cores"]) >= 1
        simd = str(data.get("simd") or data.get("simd_backend") or "")
        assert simd in {"avx512", "avx2", "neon", "scalar"}
        assert int(data["cache_line"]) == 64
        assert int(data["page_size"]) >= 4096
        assert int(data["total_ram_bytes"]) > 0
        assert int(data["avail_ram_bytes"]) > 0
        assert int(data["free_disk_bytes"]) > 0
        fit = data.get("model_fit_map")
        assert isinstance(fit, dict) and len(fit) >= 1

    def test_f06_api_system_info_returns_identical_hardware_metrics(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/api/system/info")
        assert resp.status == 200
        data = resp.json()
        assert data.get("arch") in {"x86_64", "aarch64", "arm64"}
        assert isinstance(data.get("crostini"), bool)
        assert int(data["cores"]) >= 1
        simd = str(data.get("simd") or data.get("simd_backend") or "")
        assert simd in {"avx512", "avx2", "neon", "scalar"}
        assert int(data["cache_line"]) == 64
        assert int(data["page_size"]) >= 4096
        assert int(data["total_ram_bytes"]) > 0
        assert int(data["avail_ram_bytes"]) > 0
        assert int(data["free_disk_bytes"]) > 0
        assert isinstance(data.get("model_fit_map"), dict)

    def test_f06_api_system_info_model_fit_badges_valid_tiers(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/api/system/info")
        assert resp.status == 200
        fit_map = resp.json()["model_fit_map"]
        assert isinstance(fit_map, dict) and len(fit_map) >= 1
        valid_tiers = {"recommended", "fits", "tight", "exceeds_ram"}
        for model_id, badge in fit_map.items():
            tier = str(badge.get("tier") if isinstance(badge, dict) else badge).lower()
            assert tier in valid_tiers, f"Invalid RAM fit tier {tier!r} for {model_id!r}"
        assert any("smollm2-135m" in k.lower() for k in fit_map)

    def test_f06_api_health_reports_ok_version_simd_and_loaded_state(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/api/health")
        assert resp.status == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert isinstance(data["version"], str) and data["version"]
        assert isinstance(data["abi_version"], str) and data["abi_version"]
        assert data["simd_backend"] in {"avx512", "avx2", "neon", "scalar"}
        assert data["loaded"] is False
        assert data["active_model_id"] is None
