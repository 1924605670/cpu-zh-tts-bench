#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯 CPU 离线中文配音统一命令行工具（支持 Kokoro v1.1 / Matcha 中英 / MeloTTS INT8）
示例：
  python tts_cli.py --model kokoro --sid 3 --text "你好，这是纯离线生成的中文配音。" -o out.wav
  python tts_cli.py --model kokoro --sid 58 --text "男声科普解说测试。" -o male.wav
  python tts_cli.py --model matcha --text "下周一我们把 API 迁到 Cloudflare。" -o matcha.wav
  python tts_cli.py --model melotts --text "央行行长说这件事行不通。" -o melo.wav
  python tts_cli.py --list-kokoro-voices
"""
import argparse
import os
import re
import sys
import time
import soundfile as sf
import sherpa_onnx

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")


def find_fsts(mdir: str) -> str:
    order = [
        "phone-zh.fst", "date-zh.fst", "number-zh.fst",
        "phone.fst", "date.fst", "number.fst", "new_heteronym.fst",
    ]
    return ",".join(os.path.join(mdir, f) for f in order if os.path.exists(os.path.join(mdir, f)))


def list_kokoro_voices(models_dir: str):
    mpath = os.path.join(models_dir, "kokoro", "model.int8.onnx")
    if not os.path.exists(mpath):
        sys.exit(f"未找到 Kokoro 模型，请先运行: python download_models.py kokoro")
    data = open(mpath, "rb").read()[-200000:]
    m = re.search(rb"speaker_names.{2,4}(af_maple[^r\x00]+)", data)
    if not m:
        sys.exit("无法解析 speaker_names")
    names = m.group(1).decode("ascii", "ignore").split(",")
    print(f"Kokoro v1.1-zh 共 {len(names)} 个内置音色：")
    print("  0 - 2   : 英文女声 (af_maple / af_sol / bf_vale)")
    print("  3 - 57  : 中文女声 (zf_001 ~ zf_099，推荐 sid=3 或 sid=20)")
    print("  58 - 102: 中文男声 (zm_009 ~ zm_100，推荐 sid=58 或 sid=65)\n")
    for idx, nm in enumerate(names):
        print(f"  sid={idx:3d}  {nm}")


def build_tts(model: str, models_dir: str, threads: int):
    mdir = os.path.join(models_dir, model)
    if not os.path.isdir(mdir):
        sys.exit(f"未找到模型目录 {mdir}，请先运行: python download_models.py {model}")
    fsts = find_fsts(mdir)

    if model == "kokoro":
        lex_list = [
            os.path.join(mdir, f)
            for f in ["lexicon-us-en.txt", "lexicon-zh.txt"]
            if os.path.exists(os.path.join(mdir, f))
        ]
        tech_lex = os.path.join(BASE, "lexicon-tech-en.txt")
        if os.path.exists(tech_lex):
            lex_list.append(tech_lex)
        lex = ",".join(lex_list)
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=os.path.join(mdir, "model.int8.onnx"),
                    voices=os.path.join(mdir, "voices.bin"),
                    tokens=os.path.join(mdir, "tokens.txt"),
                    lexicon=lex,
                ),
                provider="cpu",
                num_threads=threads,
            ),
            rule_fsts=fsts,
            max_num_sentences=1,
        )
    elif model == "matcha":
        ac = os.path.join(mdir, "model-steps-3.onnx")
        voc = os.path.join(mdir, "vocos-16khz-univ.onnx")
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                    acoustic_model=ac,
                    vocoder=voc,
                    lexicon=os.path.join(mdir, "lexicon.txt"),
                    tokens=os.path.join(mdir, "tokens.txt"),
                ),
                provider="cpu",
                num_threads=threads,
            ),
            rule_fsts=fsts,
            max_num_sentences=1,
        )
    elif model == "melotts":
        # 实测表明在 Apple Silicon / 纯 CPU 上 FP32 (model.onnx) 比 INT8 快 3.45 倍
        mfile = os.path.join(mdir, "model.onnx")
        if not os.path.exists(mfile):
            mfile = os.path.join(mdir, "model.int8.onnx")
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=mfile,
                    lexicon=os.path.join(mdir, "lexicon.txt"),
                    tokens=os.path.join(mdir, "tokens.txt"),
                ),
                provider="cpu",
                num_threads=threads,
            ),
            rule_fsts=fsts,
            max_num_sentences=1,
        )
    else:
        sys.exit(f"不支持的模型: {model}")

    if not cfg.validate():
        sys.exit("模型配置校验失败，请检查模型文件是否下载完整。")
    return sherpa_onnx.OfflineTts(cfg)


def main():
    ap = argparse.ArgumentParser(description="纯 CPU 离线中文配音工具")
    ap.add_argument("--model", choices=["kokoro", "matcha", "melotts"], default="kokoro")
    ap.add_argument("--models-dir", default=MODELS_DIR, help="模型目录，默认 ./models")
    ap.add_argument("--text", help="待合成文本")
    ap.add_argument("--file", help="从 UTF-8 文本文件读取待合成内容")
    ap.add_argument("--sid", type=int, default=None, help="音色编号（Kokoro 3~57 中文女声，58~102 中文男声）")
    ap.add_argument("--speed", type=float, default=1.0, help="语速倍率（如 1.0、1.1）")
    ap.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    ap.add_argument("-o", "--out", default="output.wav", help="输出 WAV 路径")
    ap.add_argument("--list-kokoro-voices", action="store_true", help="列出 Kokoro v1.1 全部 103 音色编号")
    args = ap.parse_args()

    if args.list_kokoro_voices:
        list_kokoro_voices(args.models_dir)
        return

    if args.file:
        text = open(args.file, encoding="utf-8").read().strip()
    elif args.text:
        text = args.text.strip()
    else:
        sys.exit("请提供 --text 或 --file 参数")

    sid = args.sid if args.sid is not None else (3 if args.model == "kokoro" else 0)
    t0 = time.perf_counter()
    tts = build_tts(args.model, args.models_dir, args.threads)
    load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    audio = tts.generate(text, sid=sid, speed=args.speed)
    gen_s = time.perf_counter() - t1

    dur = len(audio.samples) / float(audio.sample_rate)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sf.write(args.out, audio.samples, audio.sample_rate, subtype="PCM_16")
    print(
        f"[OK] model={args.model} sid={sid} sr={audio.sample_rate}Hz "
        f"audio={dur:.2f}s load={load_s:.2f}s gen={gen_s:.2f}s ({dur/gen_s:.2f}x RT) -> {args.out}"
    )


if __name__ == "__main__":
    main()
