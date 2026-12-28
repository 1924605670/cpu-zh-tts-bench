#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯 CPU 开源中文离线 TTS 模型国内高速下载器（hf-mirror + ModelScope 多线程分片）
支持：
  python download_models.py kokoro   # Kokoro v1.1-zh INT8 (103 音色, 24kHz, Apache-2.0)
  python download_models.py matcha   # Matcha-TTS 中英双语 + Vocos 16kHz (Apache-2.0)
  python download_models.py melotts  # MeloTTS 中英混读 INT8 (44.1kHz, MIT)
  python download_models.py all      # 一次下载全部三款
"""
import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")

# 每个模型只下载部署必需文件，跳过冗余大文件
SPEC = {
    "kokoro": {
        "repo": "csukuangfj/kokoro-int8-multi-lang-v1_1",
        "files": [
            "model.int8.onnx",
            "voices.bin",
            "tokens.txt",
            "lexicon-us-en.txt",
            "lexicon-zh.txt",
            "phone-zh.fst",
            "date-zh.fst",
            "number-zh.fst",
            "LICENSE",
        ],
    },
    "matcha": {
        "repo": "csukuangfj/matcha-icefall-zh-en",
        "files": [
            "model-steps-3.onnx",
            "lexicon.txt",
            "tokens.txt",
            "phone-zh.fst",
            "date-zh.fst",
            "number-zh.fst",
        ],
        "extra_urls": [
            (
                "vocos-16khz-univ.onnx",
                "https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010/resolve/master/vocos-16khz-univ.onnx",
            ),
        ],
    },
    "melotts": {
        "repo": "csukuangfj/vits-melo-tts-zh_en",
        "files": [
            "model.onnx",
            "lexicon.txt",
            "tokens.txt",
            "date.fst",
            "number.fst",
            "phone.fst",
            "new_heteronym.fst",
            "LICENSE",
        ],
    },
}


def resolve_url(url: str):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.geturl(), int(r.headers.get("Content-Length", "0")), r.headers.get("Accept-Ranges", "")
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2 * (attempt + 1))


def download_file(url: str, dst: str, workers: int = 16):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    final_url, total, ar = resolve_url(url)
    if os.path.exists(dst) and total > 0 and os.path.getsize(dst) == total:
        print(f"  [跳过] {os.path.basename(dst)} ({total/1024/1024:.1f} MB)", flush=True)
        return
    t0 = time.time()
    if total < 4 * 1024 * 1024 or "bytes" not in ar.lower():
        for attempt in range(8):
            try:
                req = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
                    f.write(r.read())
                break
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(2)
        print(f"  [完成] {os.path.basename(dst)} ({os.path.getsize(dst)/1024:.1f} KB, {time.time()-t0:.1f}s)", flush=True)
        return

    chunk = 4 * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.truncate(total)

    def fetch(rng):
        s, e = rng
        for attempt in range(10):
            try:
                req = urllib.request.Request(
                    final_url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"}
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != (e - s + 1):
                    raise IOError("short read")
                return s, data
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(8, 1.5 * (attempt + 1)))

    done = 0
    with open(tmp, "r+b") as f, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for s, data in ex.map(fetch, ranges):
            f.seek(s)
            f.write(data)
            done += len(data)
            if done == total or done // (32 * 1024 * 1024) != (done - len(data)) // (32 * 1024 * 1024):
                spd = done / 1024 / 1024 / max(0.1, time.time() - t0)
                print(f"    {os.path.basename(dst)}: {done/1024/1024:.1f}/{total/1024/1024:.1f} MB ({spd:.1f} MB/s)", flush=True)
    os.replace(tmp, dst)
    print(f"  [完成] {os.path.basename(dst)} ({total/1024/1024:.1f} MB, {time.time()-t0:.1f}s)", flush=True)


def pull_model(name: str, mirror: str, workers: int):
    spec = SPEC[name]
    dst_dir = os.path.join(MODELS_DIR, name)
    os.makedirs(dst_dir, exist_ok=True)
    print(f"=== 下载 {name} ({spec['repo']}) ===", flush=True)

    if spec.get("needs_git_espeak"):
        env = os.environ.copy()
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        if not os.path.isdir(os.path.join(dst_dir, ".git")):
            subprocess.run(
                ["git", "clone", "--depth", "1", f"{mirror}/{spec['repo']}.git", dst_dir],
                env=env, check=True,
            )
        for root, _, fns in os.walk(dst_dir):
            if ".git" in root.split(os.sep):
                continue
            for fn in fns:
                fp = os.path.join(root, fn)
                if os.path.getsize(fp) < 512 and open(fp, "rb").read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    rel = os.path.relpath(fp, dst_dir).replace("\\", "/")
                    download_file(f"{mirror}/{spec['repo']}/resolve/main/{rel}", fp, workers=workers)
    else:
        for rel in spec["files"]:
            url = f"{mirror}/{spec['repo']}/resolve/main/{rel}"
            download_file(url, os.path.join(dst_dir, rel), workers=workers)

    for rel, url in spec.get("extra_urls", []):
        download_file(url, os.path.join(dst_dir, rel), workers=workers)


def main():
    ap = argparse.ArgumentParser(description="纯 CPU 开源中文离线 TTS 模型下载工具")
    ap.add_argument("target", choices=["kokoro", "matcha", "melotts", "all"])
    ap.add_argument("--mirror", default="https://hf-mirror.com", help="HuggingFace 镜像基址")
    ap.add_argument("--workers", type=int, default=16, help="大文件并发线程数")
    args = ap.parse_args()

    targets = ["kokoro", "matcha", "melotts"] if args.target == "all" else [args.target]
    for t in targets:
        pull_model(t, args.mirror.rstrip("/"), args.workers)
    print("\n全部模型已就绪，位置:", MODELS_DIR)


if __name__ == "__main__":
    main()
