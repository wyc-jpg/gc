# -*- coding: utf-8 -*-
"""
calibrate.py —— 现场采六色原型，落成 proto.json

两种用法：

一、现场（接相机，物料逐只放进画面中央的方框里，按键记下）
    python calibrate.py --cam 0
        1~6  把当前方框里的颜色记作：红 黄 蓝 绿 黑 浅蓝
        u    撤销最近一次记录
        s    存成 proto.json
        q    退出

二、离线（已有一堆按颜色分好文件夹的照片）
    python calibrate.py --from_dir D:\\colors
        目录里应是：红\\*.jpg  黄\\*.jpg ……（子目录名即颜色名，也认 1~6 的数字）

为什么要现场标：色差、补光、白平衡都会改变数值。书斋里算的阈值，
到赛场往往差之毫厘谬以千里。标定这一步，是把"理论"换成"这一台、这一盏灯"。

标定要点（本座的血泪）：
    · 先把光定死、AWB 关掉，再开始标；标完不许再动灯
    · 每色至少采 3 次：正放、侧一点、换一个位置
    · 采样框要落在料身上，别框进白转盘——白盘一进来，中位色就被拉白
    · 存完把 proto.json 与 data.yaml 放一处，别搞丢
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

from sixcolor import COLORS, Prototypes, chroma, roi_lab, to_lab  # noqa: E402

NAME2ID = {v: k for k, v in COLORS.items()}
NAME2ID.update({"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
                "red": 1, "yellow": 2, "blue": 3, "green": 4, "black": 5, "cyan": 6})


def resolve_id(name):
    n = name.strip()
    if n in NAME2ID:
        return NAME2ID[n]
    for k, v in NAME2ID.items():
        if isinstance(k, str) and k.lower() == n.lower():
            return v
    return None


def from_dir(path, out, kL):
    root = Path(path)
    if not root.is_dir():
        raise SystemExit(f"没有这个目录：{root}")
    protos = Prototypes(kL=kL)
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        cid = resolve_id(sub.name)
        if cid is None:
            print(f"[跳过] 目录名认不出颜色：{sub.name}")
            continue
        files = [p for p in sub.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        for f in files:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[跳过] 读不到：{f.name}")
                continue
            h, w = img.shape[:2]
            d = int(min(h, w) * 0.6)
            box = (w // 2 - d // 2, h // 2 - d // 2, d, d)
            v = roi_lab(img, box, inset=0.12)
            protos.add(cid, v)
            print(f"  {COLORS[cid]:<3} {f.name:<28} Lab=({v[0]:6.1f},{v[1]:6.1f},{v[2]:6.1f}) C={chroma(v):5.1f}")
        print(f"  —— {COLORS[cid]} 共采 {len(protos.samples.get(cid, {'lab': []})['lab'])} 个")
    protos.save(out)
    print(f"\n已存 {out}，含 {len(protos.samples)} 色")
    summarize(protos)


def summarize(protos):
    """报两两 ΔE，谁跟谁近，一眼看出危险处。"""
    ids = protos.ids()
    if len(ids) < 2:
        return
    print("\n两两 ΔE（越小越危险，<20 的要提防）：")
    rows = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a = np.median(np.array(protos.samples[ids[i]]["lab"]), axis=0)
            b = np.median(np.array(protos.samples[ids[j]]["lab"]), axis=0)
            from sixcolor import delta_e
            rows.append((delta_e(a, b, protos.kL), COLORS.get(ids[i], ids[i]), COLORS.get(ids[j], ids[j])))
    for d, a, b in sorted(rows):
        flag = "  <-- 危险" if d < 20 else ""
        print(f"  {a} vs {b}: {d:6.1f}{flag}")


def from_camera(index, out, kL, w, h):
    # 与三个任务共用同一套开相机逻辑：多后端试探、自动扫号、缓冲 1
    try:
        from camopen import open_camera, scan_cameras
    except Exception:
        open_camera = scan_cameras = None

    if open_camera is not None:
        cap, wh = open_camera(index, f"{w}x{h}")
        if cap is None:
            print(f"第 {index} 号相机打不开，扫描其它号…")
            hit, wh = scan_cameras()
            if hit is None:
                raise SystemExit("没有可用相机。")
            index = hit
            cap, wh = open_camera(index, f"{w}x{h}")
            if cap is None:
                raise SystemExit(f"第 {index} 号相机打不开。")
        print(f"相机号 {index}  实际 {wh[0]}x{wh[1]}")
    else:
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise SystemExit(f"第 {index} 号相机打不开。")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)          # 判色的第一要务：锁白平衡

    protos = Prototypes(kL=kL)
    side = int(min(w, h) * 0.35)
    last = None

    print("  把物料放进屏幕中央的方框，按键记色：1 红  2 黄  3 蓝  4 绿  5 黑  6 浅蓝")
    print("  u 撤销  s 存盘  q 退出\n")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("读不到帧，退出。")
            break
        fh, fw = frame.shape[:2]
        box = ((fw - side) // 2, (fh - side) // 2, side, side)
        x, y, bw, bh = box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        vec = roi_lab(frame, box, inset=0.15)
        cv2.putText(frame, f"L {vec[0]:.0f}  a {vec[1]:.0f}  b {vec[2]:.0f}  C {chroma(vec):.0f}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        counts = "  ".join(f"{COLORS[c]}:{len(protos.samples[c]['lab'])}" for c in protos.ids())
        cv2.putText(frame, counts or "no sample yet", (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, "1-6 capture  u undo  s save  q quit", (12, fh - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imshow("calibrate", frame)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif ord("1") <= k <= ord("6"):
            cid = k - ord("0")
            protos.add(cid, vec)
            last = cid
            print(f"  记下 {COLORS[cid]}  Lab=({vec[0]:.1f},{vec[1]:.1f},{vec[2]:.1f}) C={chroma(vec):.0f}")
        elif k == ord("u") and last and protos.samples.get(last, {}).get("lab"):
            protos.samples[last]["lab"].pop()
            print(f"  撤销一次 {COLORS[last]}")
        elif k == ord("s"):
            protos.save(out)
            print(f"  已存 {out}")
            summarize(protos)

    cap.release()
    cv2.destroyAllWindows()
    if protos.ids():
        protos.save(out)
        print(f"\n已存 {out}")
        summarize(protos)
    else:
        print("\n一样也没采到，不存。")


def main():
    ap = argparse.ArgumentParser(description="六色原型标定")
    ap.add_argument("--cam", type=int, help="相机编号，如 0")
    ap.add_argument("--from_dir", help="离线模式：按颜色分好的图片目录")
    ap.add_argument("--out", default="proto.json")
    ap.add_argument("--kl", type=float, default=1.5, help="明度权重（浅蓝/蓝之辨要它）")
    ap.add_argument("--res", default="1280x720")
    args = ap.parse_args()

    if cv2 is None:
        raise SystemExit("需要 opencv")

    if args.from_dir:
        from_dir(args.from_dir, args.out, args.kl)
    elif args.cam is not None:
        w, h = [int(v) for v in args.res.lower().split("x")]
        from_camera(args.cam, args.out, args.kl, w, h)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
