#!/usr/bin/env python3
"""Publish `dist/lm.bin`, `dist/lm.bin.sha256`, and `dist/lm-manifest.json`
to BOTH GitHub Releases (`imfuxiao/rime-lm-data`) and CNB Releases (`ihsiao/rime-lm-data`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional


def get_cnb_token() -> str:
    env_tok = os.environ.get("CNB_TOKEN", "").strip()
    if env_tok:
        return env_tok
    proc = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=cnb.cool\n\n",
        text=True,
        capture_output=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("password="):
            tok = line.split("=", 1)[1].strip()
            if tok:
                return tok
    raise RuntimeError("CNB token not found in CNB_TOKEN env var or git credential helper for cnb.cool")


def cnb_api_json(
    method: str,
    url: str,
    token: str,
    payload: Optional[dict] = None,
) -> TupleResponse:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, {"_error": raw}


TupleResponse = tuple[int, dict]


def publish_github_release(
    gh_repo: str,
    tag: str,
    title: str,
    notes_file: Path,
    assets: List[Path],
) -> None:
    print(f"[github] Publishing {tag} to {gh_repo}...", flush=True)
    view = subprocess.run(
        ["gh", "release", "view", tag, "--repo", gh_repo],
        capture_output=True,
        text=True,
    )
    asset_strs = [str(p) for p in assets]
    if view.returncode == 0:
        subprocess.run(
            ["gh", "release", "upload", tag, *asset_strs, "--clobber", "--repo", gh_repo],
            check=True,
        )
        subprocess.run(
            [
                "gh",
                "release",
                "edit",
                tag,
                "--repo",
                gh_repo,
                "--title",
                title,
                "--notes-file",
                str(notes_file),
                "--latest",
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                *asset_strs,
                "--repo",
                gh_repo,
                "--title",
                title,
                "--notes-file",
                str(notes_file),
                "--latest",
            ],
            check=True,
        )
    print(f"[github] Release {tag} published: https://github.com/{gh_repo}/releases/tag/{tag}", flush=True)


def publish_cnb_release(
    cnb_repo: str,
    tag: str,
    title: str,
    notes: str,
    assets: List[Path],
) -> None:
    token = get_cnb_token()
    api_base = f"https://api.cnb.cool/{cnb_repo}/-/releases"
    print(f"[cnb] Publishing {tag} to https://cnb.cool/{cnb_repo}...", flush=True)

    status, rel = cnb_api_json("GET", f"{api_base}/tags/{tag}", token)
    if status == 200 and "id" in rel:
        rel_id = rel["id"]
        st_patch, _ = cnb_api_json(
            "PATCH",
            f"{api_base}/{rel_id}",
            token,
            {
                "name": title,
                "body": notes,
                "draft": False,
                "prerelease": False,
                "make_latest": "true",
            },
        )
        if st_patch not in (200, 201):
            raise RuntimeError(f"[cnb] Failed to update release {rel_id}: status={st_patch}")
    else:
        st_create, rel = cnb_api_json(
            "POST",
            api_base,
            token,
            {
                "tag_name": tag,
                "name": title,
                "body": notes,
                "draft": False,
                "prerelease": False,
                "make_latest": "true",
            },
        )
        if st_create == 403 and "repo-release:rw" in str(rel):
            print(
                f"[cnb] Local git token lacks 'repo-release:rw'; triggering CNB cloud tag_push pipeline (.cnb.yml) for {tag}...",
                flush=True,
            )
            subprocess.run(["git", "push", "cnb", f":refs/tags/{tag}"], check=False)
            subprocess.run(["git", "push", "cnb", tag], check=True)
            print(
                f"[cnb] Triggered CNB tag_push release sync -> https://cnb.cool/{cnb_repo}/-/releases",
                flush=True,
            )
            return
        if st_create not in (200, 201) or "id" not in rel:
            raise RuntimeError(f"[cnb] Failed to create release {tag}: status={st_create} resp={rel}")
        rel_id = rel["id"]

    for asset in assets:
        fsize = asset.stat().st_size
        print(f"[cnb] Requesting upload URL for {asset.name} ({fsize:,} bytes)...", flush=True)
        st_url, meta = cnb_api_json(
            "POST",
            f"{api_base}/{rel_id}/asset-upload-url",
            token,
            {
                "asset_name": asset.name,
                "size": fsize,
                "overwrite": True,
                "ttl": 0,
            },
        )
        if st_url not in (200, 201) or "upload_url" not in meta:
            raise RuntimeError(f"[cnb] Failed to get upload URL for {asset.name}: status={st_url} resp={meta}")

        upload_url = meta["upload_url"]
        verify_url = meta["verify_url"]

        print(f"[cnb] Uploading {asset.name} via streaming HTTP PUT...", flush=True)
        subprocess.run(
            [
                "curl",
                "--fail",
                "-sS",
                "-X",
                "PUT",
                "-H",
                "Content-Type: application/octet-stream",
                "-T",
                str(asset),
                upload_url,
            ],
            check=True,
        )

        st_ver, ver_resp = cnb_api_json("POST", verify_url, token)
        if st_ver not in (200, 201):
            raise RuntimeError(
                f"[cnb] Asset verification failed for {asset.name}: status={st_ver} resp={ver_resp}"
            )
        print(
            f"[cnb] Verified {asset.name} -> https://cnb.cool/{cnb_repo}/-/releases/download/{tag}/{asset.name}",
            flush=True,
        )


def build_release_notes(manifest: Dict, tag: str) -> str:
    sha = manifest["sha256"]
    crc = manifest["crc32"]
    sz = manifest["size_mb"]
    return f"""## Rime 语言模型数据 (`lm.bin` {tag})

适用于 [`rime-lm`](https://github.com/imfuxiao/rime-lm) 插件及元书输入法（Hamster3）等支持该模型的 Rime 前端。

### 直接下载地址
- **CNB 国内高速下载（始终最新）**：`https://cnb.cool/ihsiao/rime-lm-data/-/releases/latest/download/lm.bin`
- **CNB 国内高速下载（固定版本）**：`https://cnb.cool/ihsiao/rime-lm-data/-/releases/download/{tag}/lm.bin`
- **GitHub 下载（始终最新）**：`https://github.com/imfuxiao/rime-lm-data/releases/latest/download/lm.bin`
- **GitHub 下载（固定版本）**：`https://github.com/imfuxiao/rime-lm-data/releases/download/{tag}/lm.bin`

### 文件校验信息
| 文件 | 大小 | CRC32 | SHA-256 |
| :--- | :--- | :--- | :--- |
| `lm.bin` | `{sz} MB` | `{crc}` | `{sha}` |

### 使用方式
将下载的 `lm.bin` 放入 Rime 共享数据目录 `RimeSharedSupport/lm.bin`（或用户数据目录），重新部署并开启语言模型开关即可生效。
"""

def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Publish lm.bin release to GitHub and CNB")
    parser.add_argument("--tag", type=str, required=True, help="Git tag name, e.g. v3.0.0")
    parser.add_argument("--dist-dir", type=Path, default=repo_root / "dist")
    parser.add_argument("--gh-repo", type=str, default="imfuxiao/rime-lm-data")
    parser.add_argument("--cnb-repo", type=str, default="ihsiao/rime-lm-data")
    parser.add_argument("--skip-github", action="store_true")
    parser.add_argument("--skip-cnb", action="store_true")
    args = parser.parse_args()

    manifest_path = args.dist_dir / "lm-manifest.json"
    bin_path = args.dist_dir / "lm.bin"
    sha_path = args.dist_dir / "lm.bin.sha256"
    for req_file in (bin_path, sha_path, manifest_path):
        if not req_file.is_file():
            raise FileNotFoundError(
                f"Missing {req_file}; run `python3 scripts/package_release.py --tag {args.tag}` first"
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    title = f"Rime Language Model Data {args.tag} ({manifest['size_mb']} MB)"
    notes = build_release_notes(manifest, args.tag)
    notes_file = args.dist_dir / "RELEASE_NOTES.md"
    notes_file.write_text(notes, encoding="utf-8")

    assets = [bin_path, sha_path, manifest_path]
    if not args.skip_github:
        publish_github_release(args.gh_repo, args.tag, title, notes_file, assets)
    if not args.skip_cnb:
        publish_cnb_release(args.cnb_repo, args.tag, title, notes, assets)

    print(f"[publish_release] Successfully published {args.tag} to GitHub & CNB!")


if __name__ == "__main__":
    main()
