"""Zero-waste HTTP range-request loader for native MTP weights from HuggingFace safetensors."""

from __future__ import annotations

import json
import os
import struct
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


def _cache_dir(repo_id: str) -> Path:
    base = Path(os.environ.get("MLX_SPEC_CACHE", Path.home() / ".cache" / "mlx-spec")).expanduser()
    safe = "mtp--" + repo_id.replace("/", "--")
    d = base / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _hf_resolve_url(repo_id: str, filename: str, revision: str = "main") -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{endpoint}/{repo_id}/resolve/{revision}/{filename}"


def _hf_headers(byte_range: tuple[int, int] | None = None) -> dict[str, str]:
    headers = {"User-Agent": "mlx-spec/0.1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"
    return headers


def _http_read_range(url: str, start: int, end_inclusive: int, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers=_hf_headers((start, end_inclusive)))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _safetensors_dtype_to_mx(dtype_str: str):
    import mlx.core as mx  # type: ignore

    mapping = {
        "BF16": mx.bfloat16,
        "F16": mx.float16,
        "F32": mx.float32,
        "I32": mx.int32,
        "U32": mx.uint32,
        "I8": mx.int8,
        "U8": mx.uint8,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
    return mapping[dtype_str]


def _bytes_to_mx_array(raw: bytes, dtype_str: str, shape: list[int]):
    import mlx.core as mx  # type: ignore

    if dtype_str == "BF16":
        # View raw uint16 bytes and reinterpret as MLX bfloat16
        arr_u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return mx.array(arr_u16).view(mx.bfloat16)
    np_map = {
        "F16": "<f2",
        "F32": "<f4",
        "I32": "<i4",
        "U32": "<u4",
        "I8": "i1",
        "U8": "u1",
    }
    arr = np.frombuffer(raw, dtype=np_map[dtype_str]).reshape(shape)
    return mx.array(arr)


def fetch_mtp_weights(
    repo_id: str,
    *,
    prefix: str = "mtp.",
    revision: str = "main",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Download ONLY the `mtp.*` tensors from a HuggingFace repo via HTTP byte-range requests.

    Avoids downloading multi-gigabyte BF16 base model shards when pairing native MTP weights
    with an already-quantized 4-bit MLX checkpoint (e.g. `mlx-community/Qwen3.5-4B-MLX-4bit`).
    Results are cached as a single local `mtp.safetensors` file under `~/.cache/mlx-spec/`.
    """
    import mlx.core as mx  # type: ignore
    from huggingface_hub import hf_hub_download  # type: ignore

    # Support local directory or direct .safetensors path
    local_path = Path(repo_id).expanduser()
    if local_path.is_file() and local_path.suffix == ".safetensors":
        raw = mx.load(str(local_path))
        return {k: v for k, v in raw.items() if k.startswith(prefix)}
    if local_path.is_dir():
        found: dict[str, Any] = {}
        for sf in sorted(local_path.glob("*.safetensors")):
            part = mx.load(str(sf))
            for k, v in part.items():
                if k.startswith(prefix):
                    found[k] = v
        if found:
            return found

    cache_file = _cache_dir(repo_id) / "mtp.safetensors"
    if cache_file.is_file() and not force_refresh:
        return dict(mx.load(str(cache_file)))

    # 1. Read safetensors index to locate which shards hold `mtp.*` tensors
    index_path = hf_hub_download(repo_id, "model.safetensors.index.json", revision=revision)
    weight_map: dict[str, str] = json.loads(Path(index_path).read_text(encoding="utf-8"))["weight_map"]

    shard_to_keys: dict[str, list[str]] = {}
    for k, shard_name in weight_map.items():
        if k.startswith(prefix):
            shard_to_keys.setdefault(shard_name, []).append(k)

    if not shard_to_keys:
        raise ValueError(f"Repository {repo_id!r} contains no weights starting with {prefix!r}")

    # 2. For each relevant shard, read ONLY the safetensors JSON header + exact byte ranges of mtp.* tensors
    extracted: dict[str, Any] = {}
    total_bytes = 0
    for shard_name, keys in shard_to_keys.items():
        url = _hf_resolve_url(repo_id, shard_name, revision=revision)
        hdr_len_bytes = _http_read_range(url, 0, 7)
        header_len = struct.unpack("<Q", hdr_len_bytes)[0]
        header_json = _http_read_range(url, 8, 8 + header_len - 1)
        meta = json.loads(header_json.decode("utf-8"))
        data_base = 8 + header_len

        for key in sorted(keys):
            info = meta[key]
            off_start, off_end = info["data_offsets"]
            nbytes = off_end - off_start
            raw = _http_read_range(url, data_base + off_start, data_base + off_end - 1)
            extracted[key] = _bytes_to_mx_array(raw, info["dtype"], info["shape"])
            total_bytes += nbytes

    mx.eval(list(extracted.values()))
    mx.save_safetensors(str(cache_file), extracted)
    print(f"[mlx-spec] Cached {len(extracted)} MTP tensors ({total_bytes / (1024**2):.1f} MB) -> {cache_file}")
    return extracted
