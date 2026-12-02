"""Binary discovery, CLI runner, baseline output parsers, and INF1 v1 inspector.

100% Python stdlib — zero third-party dependencies and zero Rust crate coupling.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

CACHE_LINE_SIZE: int = 64
MIN_PAGE_SIZE: int = 4096
INFB_MAGIC: bytes = b"INF1"
INFB_VERSION: int = 1
INFB_HEADER_SIZE: int = 64
INFB_TENSOR_ENTRY_SIZE: int = 128
INFB_TENSOR_NAME_MAX_BYTES: int = 64
INFB_FLAG_CACHE_ALIGNED_ROWS: int = 1 << 0
INFB_FLAG_PAGE_ALIGNED_DATA: int = 1 << 1
INFB_KNOWN_FLAGS_MASK: int = INFB_FLAG_CACHE_ALIGNED_ROWS | INFB_FLAG_PAGE_ALIGNED_DATA

_HEADER_STRUCT = struct.Struct("<4sIIIQQIIff16s")
_ENTRY_STRUCT = struct.Struct("<64sII4QQQIf")

assert _HEADER_STRUCT.size == INFB_HEADER_SIZE
assert _ENTRY_STRUCT.size == INFB_TENSOR_ENTRY_SIZE

EXPECTED_C_ABI_SYMBOLS: tuple[str, ...] = (
    "inferent_version",
    "inferent_active_simd_backend",
    "inferent_cache_line_size",
    "inferent_page_size",
    "inferent_last_error",
    "inferent_engine_open",
    "inferent_engine_close",
    "inferent_engine_layer_count",
    "inferent_engine_input_dim",
    "inferent_engine_output_dim",
    "inferent_engine_is_cache_aligned",
    "inferent_engine_reset",
    "inferent_engine_step",
    "inferent_engine_step_spikes",
)

ALLOWED_CORE_RUNTIME_RE: re.Pattern[str] = re.compile(
    r"^(linux-vdso\.so(\.[0-9]+)*"
    r"|libc\.so(\.[0-9]+)*"
    r"|libm\.so(\.[0-9]+)*"
    r"|libdl\.so(\.[0-9]+)*"
    r"|libpthread\.so(\.[0-9]+)*"
    r"|libgcc_s\.so(\.[0-9]+)*"
    r"|ld-linux(-[A-Za-z0-9_]+)*\.so(\.[0-9]+)*)$"
)


class DType(IntEnum):
    """Frozen INF1 v1 tensor storage dtypes."""

    Bit1_58 = 0
    F32 = 1
    F16 = 2
    I8 = 3
    U8 = 4

    def row_byte_len(self, cols: int) -> int:
        if cols <= 0:
            raise ValueError(f"cols must be positive, got {cols}")
        if self is DType.Bit1_58:
            return (cols + 3) // 4
        if self is DType.F32:
            return cols * 4
        if self is DType.F16:
            return cols * 2
        if self in (DType.I8, DType.U8):
            return cols
        raise ValueError(f"unsupported DType: {self!r}")


@dataclass(frozen=True)
class CliResult:
    """Result of executing a subprocess CLI command."""

    args: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float

    def json(self) -> Any:
        text = self.stdout.strip()
        if not text:
            raise ValueError(
                f"Expected JSON stdout from {self.args!r}, got empty stdout "
                f"(rc={self.returncode}, stderr={self.stderr!r})"
            )
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON stdout from {self.args!r}: {exc}\n"
                f"stdout={self.stdout[:1000]!r}\nstderr={self.stderr[:1000]!r}"
            ) from exc

    def assert_ok(self, context: str = "") -> "CliResult":
        if self.returncode != 0:
            prefix = f"{context}: " if context else ""
            raise AssertionError(
                f"{prefix}CLI command failed with rc={self.returncode}\n"
                f"cmd: {self.args!r}\n"
                f"stdout:\n{self.stdout}\n"
                f"stderr:\n{self.stderr}"
            )
        return self


@dataclass(frozen=True)
class InfbHeader:
    """Parsed 64-byte INF1 v1 file header."""

    magic: bytes
    version: int
    tensor_count: int
    flags: int
    data_section_offset: int
    total_file_size: int
    hidden_dim: int
    layer_count: int
    lif_beta: float
    lif_threshold: float
    reserved: bytes

    @property
    def has_cache_aligned_rows(self) -> bool:
        return bool(self.flags & INFB_FLAG_CACHE_ALIGNED_ROWS)

    @property
    def has_page_aligned_data(self) -> bool:
        return bool(self.flags & INFB_FLAG_PAGE_ALIGNED_DATA)


@dataclass(frozen=True)
class InfbTensorEntry:
    """Parsed 128-byte INF1 v1 tensor directory entry."""

    name: str
    dtype: DType
    rank: int
    dims: tuple[int, ...]
    data_offset: int
    byte_len: int
    row_stride_bytes: int
    scale: float

    @property
    def rows(self) -> int:
        if self.rank == 1:
            return 1
        return self.dims[0]

    @property
    def cols(self) -> int:
        if self.rank == 1:
            return self.dims[0]
        if self.rank == 2:
            return self.dims[1]
        prod = 1
        for d in self.dims[1 : self.rank]:
            prod *= d
        return prod


@dataclass(frozen=True)
class InfbFile:
    """Parsed INF1 v1 binary archive with raw payload inspection helpers."""

    path: Path
    header: InfbHeader
    tensors: dict[str, InfbTensorEntry]
    tensor_list: list[InfbTensorEntry]
    actual_file_size: int

    def read_tensor_bytes(self, name: str) -> bytes:
        entry = self.tensors[name]
        with self.path.open("rb") as fh:
            fh.seek(entry.data_offset)
            data = fh.read(entry.byte_len)
        if len(data) != entry.byte_len:
            raise ValueError(
                f"Truncated read for tensor {name!r}: expected {entry.byte_len}, got {len(data)}"
            )
        return data

    def read_metadata_json(self, name: str) -> dict[str, Any]:
        """Read a 1D DType.U8 metadata JSON tensor, stripping trailing 64B row padding."""
        if name not in self.tensors:
            raise KeyError(f"Metadata tensor {name!r} not found in {self.path}")
        entry = self.tensors[name]
        if entry.dtype is not DType.U8:
            raise ValueError(
                f"Metadata tensor {name!r} must have DType.U8, got {entry.dtype!r}"
            )
        if entry.rank != 1:
            raise ValueError(
                f"Metadata tensor {name!r} must have rank 1, got rank={entry.rank}"
            )
        logical_len = entry.dims[0]
        if logical_len > entry.byte_len:
            raise ValueError(
                f"Metadata tensor {name!r} logical_len={logical_len} > byte_len={entry.byte_len}"
            )
        with self.path.open("rb") as fh:
            fh.seek(entry.data_offset)
            raw_json = fh.read(logical_len)
        if len(raw_json) != logical_len:
            raise ValueError(
                f"Truncated metadata tensor {name!r}: expected {logical_len}, got {len(raw_json)}"
            )
        parsed = json.loads(raw_json.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Metadata tensor {name!r} JSON root must be object, got {type(parsed).__name__}"
            )
        return parsed

    def assert_strict_invariants(self) -> None:
        _validate_infb_strict(self.header, self.tensor_list, self.actual_file_size)


def find_inferent_bin() -> Path:
    """Resolve the compiled `inferent` binary path without invoking cargo."""
    env_bin = os.environ.get("INFERENT_BIN")
    candidates: list[Path] = []
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(REPO_ROOT / "target" / "release" / "inferent")
    candidates.append(REPO_ROOT / "target" / "debug" / "inferent")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate executable `inferent` binary. Tried: {tried}. "
        "Set INFERENT_BIN or build target/release/inferent."
    )


def find_artifact_dir() -> Path:
    """Resolve the release artifact directory containing inferent + libinferent.{so,a}."""
    env_dir = os.environ.get("INFERENT_ARTIFACT_DIR")
    if env_dir:
        d = Path(env_dir)
        if d.is_dir():
            return d.resolve()
        raise FileNotFoundError(f"INFERENT_ARTIFACT_DIR does not exist: {d}")
    return find_inferent_bin().parent


def sha256_file(path: Path | str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_cli(
    args: Sequence[str | os.PathLike[str]],
    *,
    bin_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    inherit_env: bool = True,
    cwd: Path | None = None,
    timeout: float = 120.0,
    stdin_text: str | None = None,
    check: bool = False,
) -> CliResult:
    """Execute the `inferent` binary with arguments and capture stdout/stderr."""
    exe = bin_path if bin_path is not None else find_inferent_bin()
    cmd = [str(exe), *(os.fspath(a) for a in args)]
    if env is None:
        proc_env = None
    elif inherit_env:
        proc_env = os.environ.copy()
        proc_env.update(env)
    else:
        proc_env = dict(env)

    start = time.monotonic()
    completed = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=proc_env,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = time.monotonic() - start
    result = CliResult(
        args=cmd,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        duration_s=elapsed,
    )
    if check:
        result.assert_ok()
    return result


def _validate_infb_strict(
    header: InfbHeader,
    tensor_list: Sequence[InfbTensorEntry],
    actual_file_size: int,
) -> None:
    if header.magic != INFB_MAGIC:
        raise ValueError(f"Invalid INF1 magic: expected {INFB_MAGIC!r}, got {header.magic!r}")
    if header.version != INFB_VERSION:
        raise ValueError(f"Unsupported INF1 version: expected {INFB_VERSION}, got {header.version}")
    if (header.flags & ~INFB_KNOWN_FLAGS_MASK) != 0:
        raise ValueError(f"Unknown INF1 header flags set: {header.flags:#x}")
    if header.reserved != b"\x00" * 16:
        raise ValueError(f"Non-zero INF1 reserved header bytes [48..64]: {header.reserved!r}")
    if not math.isfinite(header.lif_beta):
        raise ValueError(f"Non-finite lif_beta: {header.lif_beta!r}")
    if not math.isfinite(header.lif_threshold):
        raise ValueError(f"Non-finite lif_threshold: {header.lif_threshold!r}")
    if header.total_file_size != actual_file_size:
        raise ValueError(
            f"total_file_size mismatch: header={header.total_file_size}, actual={actual_file_size}"
        )

    dir_end = INFB_HEADER_SIZE + header.tensor_count * INFB_TENSOR_ENTRY_SIZE
    if header.data_section_offset < dir_end:
        raise ValueError(
            f"data_section_offset ({header.data_section_offset}) precedes end of tensor "
            f"directory ({dir_end})"
        )
    if header.data_section_offset > actual_file_size:
        raise ValueError(
            f"data_section_offset ({header.data_section_offset}) exceeds file size ({actual_file_size})"
        )

    req_data_align = MIN_PAGE_SIZE if header.has_page_aligned_data else CACHE_LINE_SIZE
    if header.data_section_offset % req_data_align != 0:
        raise ValueError(
            f"data_section_offset ({header.data_section_offset}) not aligned to {req_data_align} bytes"
        )

    seen_names: set[str] = set()
    spans: list[tuple[int, int, str]] = []
    for entry in tensor_list:
        if not entry.name:
            raise ValueError("Empty tensor name in INF1 directory")
        name_bytes = entry.name.encode("utf-8")
        if len(name_bytes) > INFB_TENSOR_NAME_MAX_BYTES:
            raise ValueError(f"Tensor name exceeds {INFB_TENSOR_NAME_MAX_BYTES} bytes: {entry.name!r}")
        if entry.name in seen_names:
            raise ValueError(f"Duplicate tensor name in INF1 directory: {entry.name!r}")
        seen_names.add(entry.name)

        if not (1 <= entry.rank <= 4):
            raise ValueError(f"Invalid tensor rank {entry.rank} for {entry.name!r}")
        if len(entry.dims) != entry.rank or any(d <= 0 for d in entry.dims):
            raise ValueError(f"Invalid positive dims {entry.dims!r} for {entry.name!r}")
        if not math.isfinite(entry.scale):
            raise ValueError(f"Non-finite scale {entry.scale!r} for {entry.name!r}")
        if entry.data_offset < header.data_section_offset:
            raise ValueError(
                f"Tensor {entry.name!r} data_offset ({entry.data_offset}) < "
                f"data_section_offset ({header.data_section_offset})"
            )
        if entry.data_offset % CACHE_LINE_SIZE != 0:
            raise ValueError(
                f"Tensor {entry.name!r} data_offset ({entry.data_offset}) not 64B aligned"
            )

        min_row = entry.dtype.row_byte_len(entry.cols)
        if entry.row_stride_bytes < min_row:
            raise ValueError(
                f"Tensor {entry.name!r} row_stride_bytes ({entry.row_stride_bytes}) < min_row ({min_row})"
            )
        if header.has_cache_aligned_rows and (entry.row_stride_bytes % CACHE_LINE_SIZE != 0):
            raise ValueError(
                f"Tensor {entry.name!r} row_stride_bytes ({entry.row_stride_bytes}) not 64B aligned"
            )

        min_total = entry.rows * entry.row_stride_bytes
        if entry.byte_len < min_total:
            raise ValueError(
                f"Tensor {entry.name!r} byte_len ({entry.byte_len}) < rows*stride ({min_total})"
            )
        end = entry.data_offset + entry.byte_len
        if end > actual_file_size:
            raise ValueError(
                f"Tensor {entry.name!r} span [{entry.data_offset}, {end}) exceeds file size {actual_file_size}"
            )
        spans.append((entry.data_offset, end, entry.name))

    spans.sort(key=lambda item: item[0])
    for idx in range(1, len(spans)):
        prev_start, prev_end, prev_name = spans[idx - 1]
        cur_start, cur_end, cur_name = spans[idx]
        if cur_start < prev_end:
            raise ValueError(
                f"Overlapping tensor spans: {prev_name!r} [{prev_start}, {prev_end}) "
                f"overlaps {cur_name!r} [{cur_start}, {cur_end})"
            )


def parse_infb_header(path: Path | str, *, validate_strict: bool = True) -> InfbFile:
    """Parse and optionally strictly validate a frozen INF1 v1 (.infb) file."""
    file_path = Path(path)
    raw_size = file_path.stat().st_size
    if raw_size < INFB_HEADER_SIZE:
        raise ValueError(
            f"File too small for INF1 header: {raw_size} < {INFB_HEADER_SIZE} ({file_path})"
        )

    with file_path.open("rb") as fh:
        hdr_bytes = fh.read(INFB_HEADER_SIZE)
        (
            magic,
            version,
            tensor_count,
            flags,
            data_section_offset,
            total_file_size,
            hidden_dim,
            layer_count,
            lif_beta,
            lif_threshold,
            reserved,
        ) = _HEADER_STRUCT.unpack(hdr_bytes)

        header = InfbHeader(
            magic=magic,
            version=version,
            tensor_count=tensor_count,
            flags=flags,
            data_section_offset=data_section_offset,
            total_file_size=total_file_size,
            hidden_dim=hidden_dim,
            layer_count=layer_count,
            lif_beta=lif_beta,
            lif_threshold=lif_threshold,
            reserved=reserved,
        )

        if validate_strict:
            if magic != INFB_MAGIC:
                raise ValueError(f"Invalid INF1 magic: {magic!r}")
            if version != INFB_VERSION:
                raise ValueError(f"Unsupported INF1 version: {version}")

        dir_bytes_len = tensor_count * INFB_TENSOR_ENTRY_SIZE
        if INFB_HEADER_SIZE + dir_bytes_len > raw_size:
            raise ValueError(
                f"INF1 tensor directory ({dir_bytes_len}B for {tensor_count} tensors) "
                f"exceeds file size {raw_size}"
            )
        dir_bytes = fh.read(dir_bytes_len)

    tensor_list: list[InfbTensorEntry] = []
    tensors: dict[str, InfbTensorEntry] = {}
    for i in range(tensor_count):
        off = i * INFB_TENSOR_ENTRY_SIZE
        (
            name_raw,
            dtype_raw,
            rank,
            d0,
            d1,
            d2,
            d3,
            data_offset,
            byte_len,
            row_stride_bytes,
            scale,
        ) = _ENTRY_STRUCT.unpack_from(dir_bytes, off)

        try:
            name = name_raw.split(b"\x00", 1)[0].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 tensor name at directory index {i}: {exc}") from exc

        try:
            dtype = DType(dtype_raw)
        except ValueError as exc:
            raise ValueError(
                f"Unknown INF1 DType tag {dtype_raw} for tensor {name!r} at index {i}"
            ) from exc

        dims_all = (d0, d1, d2, d3)
        if validate_strict and not (1 <= rank <= 4):
            raise ValueError(f"Invalid rank {rank} for tensor {name!r} at index {i}")
        dims = dims_all[: min(rank, 4)]

        entry = InfbTensorEntry(
            name=name,
            dtype=dtype,
            rank=rank,
            dims=dims,
            data_offset=data_offset,
            byte_len=byte_len,
            row_stride_bytes=row_stride_bytes,
            scale=scale,
        )
        tensor_list.append(entry)
        if name not in tensors:
            tensors[name] = entry

    infb = InfbFile(
        path=file_path,
        header=header,
        tensors=tensors,
        tensor_list=tensor_list,
        actual_file_size=raw_size,
    )
    if validate_strict:
        infb.assert_strict_invariants()
    return infb


def read_infb_metadata_json(path: Path | str, tensor_name: str) -> dict[str, Any]:
    """Parse an INF1 v1 file and decode a reserved `__inferent.*.json` metadata tensor."""
    return parse_infb_header(path, validate_strict=True).read_metadata_json(tensor_name)


# ---------------------------------------------------------------------------
# Baseline CLI stdout parsers (matching crates/inferent-cli/src/main.rs)
# ---------------------------------------------------------------------------


def parse_info_output(stdout: str) -> dict[str, Any]:
    """Parse `inferent info` stdout into structured fields."""
    ver_m = re.search(r"Inferent Engine v([^\s]+)\s+\(FFI ABI v([^\)]+)\)", stdout)
    simd_m = re.search(r"Active SIMD backend\s*:\s*([a-z0-9_]+)", stdout)
    cache_m = re.search(r"Cache line alignment\s*:\s*(\d+)\s*bytes", stdout)
    page_m = re.search(r"OS page size\s*:\s*(\d+)\s*bytes", stdout)
    packing_m = re.search(r"BitLinear packing\s*:\s*(.+)", stdout)

    if not all((ver_m, simd_m, cache_m, page_m)):
        raise ValueError(f"Failed to parse `inferent info` output:\n{stdout}")
    assert ver_m and simd_m and cache_m and page_m
    return {
        "version": ver_m.group(1),
        "ffi_abi_version": ver_m.group(2),
        "simd_backend": simd_m.group(1),
        "cache_line_bytes": int(cache_m.group(1)),
        "page_size_bytes": int(page_m.group(1)),
        "packing": packing_m.group(1).strip() if packing_m else "",
    }


def parse_inspect_output(stdout: str) -> dict[str, Any]:
    """Parse `inferent inspect [--strict]` stdout into structured fields."""
    archive_m = re.search(r"^Archive\s*:\s*(.+)$", stdout, re.MULTILINE)
    fmt_m = re.search(r"^Format\s*:\s*(INF1|GGUF)\s+v(\d+)$", stdout, re.MULTILINE)
    size_m = re.search(r"^File Size\s*:\s*(\d+)\s+bytes", stdout, re.MULTILINE)
    model_m = re.search(
        r"^Model\s*:\s*hidden_dim=(\d+),\s*layers=(\d+),\s*lif_beta=([0-9.\-eE+]+),\s*lif_v_th=([0-9.\-eE+]+)",
        stdout,
        re.MULTILINE,
    )
    align_m = re.search(
        r"^Alignment\s*:\s*base_64B=(true|false),\s*base_page=(true|false),\s*"
        r"all_tensors_64B=(true|false),\s*all_rows_64B=(true|false),\s*page_size=(\d+)",
        stdout,
        re.MULTILINE,
    )
    if not all((archive_m, fmt_m, size_m, model_m, align_m)):
        raise ValueError(f"Failed to parse `inferent inspect` output:\n{stdout}")
    assert archive_m and fmt_m and size_m and model_m and align_m

    tensor_re = re.compile(
        r"^\s*-\s+(\S+)\s+dtype=(\S+)\s+shape=\[([^\]]+)\]\s+offset=0x([0-9a-fA-F]+)\s+"
        r"stride=(\d+)B\s+scale=([0-9.\-eE+]+)\s+aligned64=(true|false)",
        re.MULTILINE,
    )
    tensors: list[dict[str, Any]] = []
    for m in tensor_re.finditer(stdout):
        dims = [int(x.strip()) for x in m.group(3).split(",") if x.strip()]
        tensors.append(
            {
                "name": m.group(1),
                "dtype": m.group(2),
                "shape": dims,
                "offset": int(m.group(4), 16),
                "stride": int(m.group(5)),
                "scale": float(m.group(6)),
                "aligned64": m.group(7) == "true",
            }
        )

    return {
        "archive": archive_m.group(1).strip(),
        "format": fmt_m.group(1),
        "version": int(fmt_m.group(2)),
        "file_size_bytes": int(size_m.group(1)),
        "hidden_dim": int(model_m.group(1)),
        "layers": int(model_m.group(2)),
        "lif_beta": float(model_m.group(3)),
        "lif_v_th": float(model_m.group(4)),
        "alignment": {
            "base_64B": align_m.group(1) == "true",
            "base_page": align_m.group(2) == "true",
            "all_tensors_64B": align_m.group(3) == "true",
            "all_rows_64B": align_m.group(4) == "true",
            "page_size": int(align_m.group(5)),
        },
        "tensors": tensors,
    }


def parse_run_output(stdout: str) -> dict[str, Any]:
    """Parse `inferent run` stdout into structured fields."""
    hdr_m = re.search(
        r"^Running Inferent Engine:\s*layers=(\d+),\s*in=(\d+),\s*out=(\d+),\s*"
        r"simd=([a-z0-9_]+),\s*cache_aligned=(true|false)",
        stdout,
        re.MULTILINE,
    )
    sum_m = re.search(
        r"^Summary:\s*(\d+)\s+steps\s*\|\s*total_synapses=(\d+)\s*\|\s*"
        r"skipped_zero_ops=(\d+)\s*\(([0-9.\-]+)%\s*sparsity\)\s*\|\s*temporal_ring_bytes=(\d+)",
        stdout,
        re.MULTILINE,
    )
    if not hdr_m or not sum_m:
        raise ValueError(f"Failed to parse `inferent run` output:\n{stdout}")

    step_re = re.compile(
        r"^\s*step\s+(\d+):\s*spikes_out=(\d+)\s+active_total=(\d+)\s+skipped=(\d+)\s+"
        r"sparsity=\s*([0-9.\-]+)%\s+out_l2=([0-9.\-eE+]+)",
        re.MULTILINE,
    )
    steps = [
        {
            "step": int(m.group(1)),
            "spikes_out": int(m.group(2)),
            "active_total": int(m.group(3)),
            "skipped": int(m.group(4)),
            "sparsity_pct": float(m.group(5)),
            "out_l2": float(m.group(6)),
        }
        for m in step_re.finditer(stdout)
    ]

    return {
        "layers": int(hdr_m.group(1)),
        "in_dim": int(hdr_m.group(2)),
        "out_dim": int(hdr_m.group(3)),
        "simd": hdr_m.group(4),
        "cache_aligned": hdr_m.group(5) == "true",
        "steps": steps,
        "summary": {
            "steps": int(sum_m.group(1)),
            "total_synapses": int(sum_m.group(2)),
            "skipped_zero_ops": int(sum_m.group(3)),
            "sparsity_pct": float(sum_m.group(4)),
            "temporal_ring_bytes": int(sum_m.group(5)),
        },
    }


def parse_bench_output(stdout: str) -> dict[str, Any]:
    """Parse `inferent bench` stdout into structured fields."""
    hdr_m = re.search(
        r"^Benchmark\s*\((\d+)\s+steps,\s*(\d+)\s+warmup\)\s*\|\s*simd=([a-z0-9_]+)\s*\|\s*"
        r"layers=(\d+)\s*\|\s*dim=(\d+)",
        stdout,
        re.MULTILINE,
    )
    elapsed_m = re.search(r"Elapsed\s*:\s*([0-9.\-]+)\s*ms", stdout)
    tput_m = re.search(r"Throughput\s*:\s*([0-9.\-]+)\s*steps/sec", stdout)
    syn_m = re.search(
        r"Effective Synapses\s*:\s*([0-9.\-]+)\s*M ops/sec\s*\(skip ratio\s*([0-9.\-]+)%\)",
        stdout,
    )
    ops_m = re.search(r"Ternary Add/Subs\s*:\s*(\d+)", stdout)
    if not all((hdr_m, elapsed_m, tput_m, syn_m, ops_m)):
        raise ValueError(f"Failed to parse `inferent bench` output:\n{stdout}")
    assert hdr_m and elapsed_m and tput_m and syn_m and ops_m
    return {
        "steps": int(hdr_m.group(1)),
        "warmup": int(hdr_m.group(2)),
        "simd": hdr_m.group(3),
        "layers": int(hdr_m.group(4)),
        "dim": int(hdr_m.group(5)),
        "elapsed_ms": float(elapsed_m.group(1)),
        "throughput_steps_s": float(tput_m.group(1)),
        "mops_s": float(syn_m.group(1)),
        "skip_ratio_pct": float(syn_m.group(2)),
        "ternary_add_subs": int(ops_m.group(1)),
    }
