#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_backend.py —— 板子上"到底用的哪个后端、单帧多少毫秒"的体检脚本

用法：
    python bench_backend.py                 # 默认查 best_top 与 dial_v5
    python bench_backend.py --imgsz 320     # 换尺寸再测
    python bench_backend.py --models best_top.pt

它会依次报告：
    ① 环境：有没有 acl（NPU 的必要条件）、CANN 变量、onnxruntime 版本
    ② 每个模型：选了哪个后端（om=NPU / onnx=CPU）与单帧耗时
    ③ 一句话结论：该修 NPU，还是该降尺寸
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def env_report():
    print("=" * 62)
    print("环境")
    print("-" * 62)

    try:
        import acl  # noqa: F401
        print("  acl            : 可用（NPU 前提满足）")
    except Exception as e:
        print("  acl            : 不可用 → %s" % e)
        print("                   NPU 用不了，只能退回 onnx/cvdnn")

    for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "LD_LIBRARY_PATH"):
        v = os.environ.get(k, "")
        if v:
            short = v if len(v) < 60 else v[:57] + "..."
            print("  %-14s: %s" % (k, short))

    try:
        import onnxruntime as ort
        print("  onnxruntime    : %s" % ort.__version__)
    except Exception as e:
        print("  onnxruntime    : 不可用 → %s" % e)

    try:
        import cv2
        print("  opencv         : %s" % cv2.__version__)
    except Exception as e:
        print("  opencv         : 不可用 → %s" % e)

    try:
        import PIL
        print("  Pillow         : %s" % PIL.__version__)
    except Exception:
        print("  Pillow         : 未安装（HUD 中文会退英文）")

    try:
        import yolo_backend  # noqa: F401
        print("  yolo_backend   : 在（可用 om/onnx/cvdnn）")
    except Exception:
        print("  yolo_backend   : 不在（只剩 onnx 一条路）")

    # 摄像头
    try:
        import glob
        cams = sorted(glob.glob("/dev/video*"))
        if cams:
            print("  摄像头节点     : %s" % " ".join(cams))
    except Exception:
        pass


def bench_one(name, imgsz, warmup=3, rounds=20):
    from yolo_shim import load_model

    print("-" * 62)
    try:
        m = load_model(name)
    except Exception as e:
        print("  %s 加载失败：%s" % (name, e))
        return None

    backend = getattr(m, "backend", "-")
    print("  %-14s → %s   backend=%s" % (name, type(m).__name__, backend))

    img = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    try:
        for _ in range(warmup):
            m.predict(img, imgsz=imgsz, conf=0.5, verbose=False)
        t = time.time()
        for _ in range(rounds):
            m.predict(img, imgsz=imgsz, conf=0.5, verbose=False)
        ms = (time.time() - t) / rounds * 1000.0
    except Exception as e:
        print("     推理失败：%s" % e)
        return None

    print("     单帧 %.1f ms   （约 %.1f fps 上限）" % (ms, 1000.0 / ms))
    return backend, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["best_top.pt", "dial_v5.pt"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--rounds", type=int, default=20)
    a = ap.parse_args()

    print("=" * 62)
    print(" 推理后端体检   imgsz=%d" % a.imgsz)
    print("=" * 62)
    env_report()

    results = []
    for name in a.models:
        p = HERE / name
        r = bench_one(str(p) if p.exists() else name, a.imgsz, rounds=a.rounds)
        if r:
            results.append((name, r[0], r[1]))

    print("=" * 62)
    print("结论")
    print("-" * 62)
    if not results:
        print("  没有可用模型，先确认目录里有 .pt/.onnx/.om")
        return

    total = sum(ms for _, _, ms in results)
    for name, backend, ms in results:
        tag = "NPU" if backend == "om" else ("CPU" if backend in ("onnx", "cvdnn") else backend)
        print("  %-14s %-6s %7.1f ms" % (name, tag, ms))
    print("  两路合计             %7.1f ms  →  约 %.1f fps 上限" % (total, 1000.0 / total))

    npu = [b for _, b, _ in results if b == "om"]
    if len(npu) == len(results):
        print("  全部走 NPU。若实际帧率仍低，瓶颈在预处理/画字/显示，不在模型。")
    elif npu:
        print("  一部分走 NPU、一部分走 CPU——后者是短板，先查它的 .om 是否在。")
    else:
        print("  全走 CPU。要上 20 帧，须让 acl 可用（CANN 环境），否则只能降 --imgsz。")


if __name__ == "__main__":
    main()
