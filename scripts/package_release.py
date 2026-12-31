#!/usr/bin/env python3
"""Validate a compiled RIMELM03 `lm.bin` binary and package release artifacts into `dist/`:
  - dist/lm.bin
  - dist/lm.bin.sha256
  - dist/lm-manifest.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import struct
import zlib
from pathlib import Path

HEADER_V3_FMT = "<8sIIII12I10I4f13Q24s"
assert struct.calcsize(HEADER_V3_FMT) == 256


def inspect_and_verify_lm_bin(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    file_size = path.stat().st_size
    if file_size < 256:
        raise ValueError(f"Invalid lm.bin (too small: {file_size} bytes)")

    sha256 = hashlib.sha256()
    crc = 0
    with path.open("rb") as f:
        hdr_bytes = f.read(256)
        sha256.update(hdr_bytes)
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)
            crc = zlib.crc32(chunk, crc)
    crc &= 0xFFFFFFFF

    unpacked = struct.unpack(HEADER_V3_FMT, hdr_bytes)
    magic = unpacked[0]
    version = unpacked[1]
    endian = unpacked[2]
    flags = unpacked[3]
    header_crc32 = unpacked[4]

    if magic != b"RIMELM03":
        raise ValueError(f"Unexpected magic {magic!r}; expected b'RIMELM03'")
    if version != 3:
        raise ValueError(f"Unexpected version {version}; expected 3")
    if endian != 0x01020304:
        raise ValueError(f"Unexpected endian marker 0x{endian:08x}")
    if header_crc32 != crc:
        raise ValueError(
            f"CRC32 mismatch: header=0x{header_crc32:08x} vs computed=0x{crc:08x}"
        )

    arch_vals = unpacked[5:17]
    (
        vocab_size,
        embed_dim,
        ple_dim,
        d_model,
        num_layers,
        tier1_layers,
        n_heads,
        n_kv_heads,
        d_ff_shared,
        num_experts,
        d_ff_expert,
        d_span,
    ) = arch_vals
    span_layers = unpacked[26]
    offsets = unpacked[31:44]
    hot_prefix_bytes = offsets[4]
    total_file_bytes = offsets[12]

    if total_file_bytes != file_size:
        raise ValueError(
            f"File size mismatch: header.total_file_bytes={total_file_bytes} vs stat={file_size}"
        )

    return {
        "format": "RIMELM03",
        "version": version,
        "flags": f"0x{flags:08x}",
        "file_name": "lm.bin",
        "size_bytes": file_size,
        "size_mb": round(file_size / (1024 * 1024), 2),
        "hot_prefix_bytes": hot_prefix_bytes,
        "hot_prefix_mb": round(hot_prefix_bytes / (1024 * 1024), 2),
        "crc32": f"0x{crc:08x}",
        "sha256": sha256.hexdigest(),
        "architecture": {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "ple_dim": ple_dim,
            "d_model": d_model,
            "num_layers": num_layers,
            "tier1_layers": tier1_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "d_ff_shared": d_ff_shared,
            "num_experts": num_experts,
            "d_ff_expert": d_ff_expert,
            "d_span": d_span,
            "span_layers": span_layers,
            "pure_neural": True,
        },
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Validate and package RIMELM03 lm.bin for release")
    parser.add_argument(
        "--model",
        type=Path,
        default=repo_root / "work_large/lm.bin",
        help="Path to source lm.bin",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=repo_root / "dist",
        help="Output release directory",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="v3.0.0",
        help="Release tag for manifest download URLs",
    )
    args = parser.parse_args()

    meta = inspect_and_verify_lm_bin(args.model)
    args.dist_dir.mkdir(parents=True, exist_ok=True)

    dst_bin = args.dist_dir / "lm.bin"
    if args.model.resolve() != dst_bin.resolve():
        shutil.copy2(args.model, dst_bin)

    sha_file = args.dist_dir / "lm.bin.sha256"
    sha_file.write_text(f"{meta['sha256']}  lm.bin\n", encoding="utf-8")

    tag = args.tag
    meta["release_tag"] = tag
    meta["packaged_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta["downloads"] = {
        "cnb_latest": "https://cnb.cool/ihsiao/rime-lm-data/-/releases/latest/download/lm.bin",
        "cnb_versioned": f"https://cnb.cool/ihsiao/rime-lm-data/-/releases/download/{tag}/lm.bin",
        "github_latest": "https://github.com/imfuxiao/rime-lm-data/releases/latest/download/lm.bin",
        "github_versioned": f"https://github.com/imfuxiao/rime-lm-data/releases/download/{tag}/lm.bin",
    }

    manifest_file = args.dist_dir / "lm-manifest.json"
    manifest_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[package_release] Verified RIMELM03 lm.bin: "
        f"{meta['size_mb']} MB (hot_prefix={meta['hot_prefix_mb']} MB), "
        f"crc32={meta['crc32']}, sha256={meta['sha256']}"
    )
    print(f"[package_release] Artifacts ready in {args.dist_dir}: lm.bin, lm.bin.sha256, lm-manifest.json")


if __name__ == "__main__":
    main()
