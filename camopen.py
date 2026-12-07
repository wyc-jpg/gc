# -*- coding: utf-8 -*-
"""
camopen.py —— 开相机：多后端 + 多分辨率试探

为何要单独一层：
    ① CAP_DSHOW 是 Windows 专有；Linux 上要用 V4L2，否则打不开。
    ② 不少 USB 相机在"不支持的分辨率"下不报错，而是干脆不出帧；
       640x640 这种方形尺寸多数相机不支持。故必须"设了之后真读几帧"才算数。

用法：
    from camopen import open_camera
    cap = open_camera(0, "640x640")
    if cap is None:
        raise SystemExit("相机打不开")
"""

import os

import cv2


def _try_res(cap, w, h, tries=12, fourcc="MJPG", fps=30):
    # 先协商 MJPG：同样分辨率下比 YUY2 省 USB 带宽，板子上出帧更稳（实测 640×480 可到 30fps）
    if fourcc:
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        except Exception:
            pass
    if fps:
        try:
            cap.set(cv2.CAP_PROP_FPS, fps)
        except Exception:
            pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    ok_any = False
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None:
            ok_any = True
    return ok_any


def open_camera(cam, res, quiet=False, fourcc="MJPG", fps=30, bufsize=None):
    """打开相机并定下可用分辨率。返回 (cap, (W, H)) 或 (None, None)。"""
    try:
        want = tuple(int(v) for v in str(res).lower().split("x"))
    except Exception:
        want = (640, 480)

    cands = [want]
    for c in ((640, 480), (1280, 720), (800, 600), (320, 240)):
        if c not in cands:
            cands.append(c)

    backends = []
    if hasattr(cv2, "CAP_V4L2"):
        backends.append(("V4L2", cv2.CAP_V4L2))
    backends.append(("默认", None))
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(("DSHOW", cv2.CAP_DSHOW))

    for bname, backend in backends:
        cap = cv2.VideoCapture(cam, backend) if backend is not None else cv2.VideoCapture(cam)
        if not cap.isOpened():
            cap.release()
            continue
        for (w, h) in cands:
            if _try_res(cap, w, h, fourcc=fourcc, fps=fps):
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or w
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or h
                # 缓冲数直接决定"读到的是几帧前的画面"：4 个缓冲就是百余毫秒滞后。
                # 默认取 1 —— 最低延时，画面所见即当下。
                # 若偶发花屏/坏帧（MJPG 变长帧的毛病），用 BUFSIZE=2 或 4 换稳定性。
                try:
                    bn = int(os.environ.get("BUFSIZE", "1")) if bufsize is None else int(bufsize)
                    prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
                    if prop is not None:
                        cap.set(prop, bn)
                except Exception:
                    pass
                if not quiet:
                    note = "" if (aw, ah) == want else f"（请求 {want[0]}x{want[1]}，相机不支持，已改用此尺寸）"
                    try:
                        afps = cap.get(cv2.CAP_PROP_FPS)
                    except Exception:
                        afps = 0
                    print(f"相机：后端 {bname}，实际出帧 {aw}x{ah} @{afps:.0f}fps{note}")
                return cap, (aw, ah)
            if not quiet:
                print(f"相机：后端 {bname} 下 {w}x{h} 读不到帧")
        cap.release()
    return None, None


def scan_cameras(tries=6, quiet=True):
    """扫一遍 0..tries-1，返回第一个真能出帧的相机号。返回 None 表示都没有。

    板子上 /dev/videoN 的编号会随重启或插拔变化（板载 ISP 也占号），
    写死 --cam 2 迟早失效，故启动时扫一遍最稳。
    """
    for idx in range(tries):
        cap, wh = open_camera(idx, "640x480", quiet=quiet)
        if cap is not None:
            cap.release()
            return idx, wh
    return None, None


def default_cam(fallback=0):
    """从同目录 camera_settings.json 读默认相机号。

    板上 USB 相机是 /dev/video2（0 号是板载 ISP：能打开但永远读不到帧），
    故 --cam 不传时去配置里取，省得每次敲。
    """
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent / "camera_settings.json"
    try:
        return int(json.loads(p.read_text(encoding="utf-8")).get("cam", fallback))
    except Exception:
        return fallback
