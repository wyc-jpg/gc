# -*- coding: utf-8 -*-
"""
rwthree.py —— 任务三：辅助停车（整条边拟合，求边与角）

与第一、二版只差一处：**边不再由两个顶点定，而由整条边上的点拟合**。

    ① 蓝区掩膜 → 最大轮廓 → 外接盒
    ② 剔除"贴画面边框"的轮廓点（被裁的角处沿的是画面边，不是蓝区的边）
    ③ 底边：外接盒下部一带、且避开左下角的点，拟合直线
    ④ 左边：外接盒左侧一带、且避开左下角的点，拟合直线
    ⑤ 方向"定向"：底边一律取从左到右，左边一律取从下到上，免得拟合方向翻号
    ⑥ 左下角 = 两条直线的交点

报文：
    <<P,dx,dy,A,ang_bottom,B,ang_left>>
    认不出：<<P,9999,9999,9999,9999>>
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2

import hud
import numpy as np

HERE = Path(__file__).resolve().parent


def blue_mask(img, ignore_bottom=0.0):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (95, 70, 40), (135, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    if ignore_bottom > 0:
        m[int(m.shape[0] * (1.0 - ignore_bottom)):, :] = 0
    return m


def fit_line(sel):
    """拟合直线，返回 (点, 单位方向) 或 None。方向正负此时无意义，后面再定向。"""
    if len(sel) < 40:
        return None
    vx, vy, px, py = cv2.fitLine(sel, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    n = float(np.hypot(vx, vy)) or 1.0
    return (float(px), float(py)), (float(vx) / n, float(vy) / n)


def horiz_angle(p, v, x_lo, x_hi):
    """底边定向：取它在 x_lo、x_hi 两处的 y，方向从左到右。"""
    (px, py), (vx, vy) = p, v
    if abs(vx) < 1e-6:
        return 0.0, ((x_lo, py), (x_hi, py))
    k = vy / vx
    a = (x_lo, py + (x_lo - px) * k)
    b = (x_hi, py + (x_hi - px) * k)
    return float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))), (a, b)


def vert_angle(p, v, y_lo, y_hi):
    """左边定向：取它在 y_hi（下）、y_lo（上）两处的 x，方向从下到上。"""
    (px, py), (vx, vy) = p, v
    if abs(vy) < 1e-6:
        return -90.0, ((px, y_hi), (px, y_lo))
    k = vx / vy
    bot = (px + (y_hi - py) * k, y_hi)
    top = (px + (y_lo - py) * k, y_lo)
    return float(np.degrees(np.arctan2(top[1] - bot[1], top[0] - bot[0]))), (bot, top)


def intersect(p1, v1, p2, v2):
    """p1 + t·v1 = p2 + s·v2，解 t 后取交点。

    t = ((p2−p1) × v2) / (v1 × v2)，其中 a × b = a0·b1 − a1·b0。
    早先此处符号写反，交点被甩到画面外（曾算出 y≈832）。
    """
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    if abs(cross) < 1e-6:
        return None
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    t = (dx * v2[1] - dy * v2[0]) / cross
    return (p1[0] + t * v1[0], p1[1] + t * v1[1])


def analyse(img, ignore_bottom=0.0):
    m = blue_mask(img, ignore_bottom)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {"ok": False, "why": "没找到蓝色连通域", "mask": m}
    c = max(cnts, key=cv2.contourArea)
    H, W = img.shape[:2]
    if cv2.contourArea(c) < 0.01 * H * W:
        return {"ok": False, "why": "蓝区太小", "mask": m}

    x0, y0, w, h = cv2.boundingRect(c)
    W_ = m.shape[1]
    H_ = m.shape[0]

    # 直接取"边界点"，不再围着轮廓打转：
    #   左边 = 每一行里最左的蓝像素
    #   底边 = 每一列里最下的蓝像素
    # 轮廓法会把角部绕圈（左边那条带里混进底边的点），拟合便被拉歪——实测差 8° 以上。
    lower_x_lim = int(x0 + 0.20 * w)      # 底边从距左 20% 处开始，避开角
    y_lo = int(y0 + 0.05 * h)
    y_hi = int(y0 + 0.80 * h)             # 左边只取到 80% 高，避开角

    # 只在"停车区那块轮廓"内扫描：整幅掩膜里还混着机身的蓝，
    # 逐列找"最下"会把机身当成底边（曾把交点甩到 y≈830）。
    m_plate = np.zeros_like(m)
    cv2.drawContours(m_plate, [c], -1, 255, -1)

    left_sel, bot_sel = [], []
    for y in range(max(0, y_lo), min(H_, y_hi)):
        row = np.nonzero(m_plate[y] > 0)[0]
        if len(row):
            left_sel.append((float(row.min()), float(y)))
    for x in range(max(0, lower_x_lim), min(W_, int(x0 + 0.90 * w))):
        col = np.nonzero(m_plate[:, x] > 0)[0]
        if len(col):
            bot_sel.append((float(x), float(col.max())))
    left_sel = np.array(left_sel, np.float32) if left_sel else np.zeros((0, 2), np.float32)
    bot_sel = np.array(bot_sel, np.float32) if bot_sel else np.zeros((0, 2), np.float32)

    fb = fit_line(bot_sel)
    fl = fit_line(left_sel)
    if fb is None or fl is None:
        return {"ok": False, "why": "某条边取点不足（蓝区被挡或太小）", "mask": m}

    ang_b, bot_line = horiz_angle(fb[0], fb[1], x0, x0 + w)
    ang_l, left_line = vert_angle(fl[0], fl[1], y0, y0 + h)
    corner = intersect(fb[0], fb[1], fl[0], fl[1])
    if corner is None:
        return {"ok": False, "why": "两条边近乎平行，算不出角", "mask": m}

    left_clipped = x0 <= 2
    bottom_clipped = (y0 + h) >= H - 2
    other_clipped = (y0 <= 2) or ((x0 + w) >= W - 2)

    icx, icy = W / 2.0, H / 2.0
    return {
        "ok": True,
        "mask": m,
        "contour": c,
        "bl": (float(corner[0]), float(corner[1])),
        "dx": float(corner[0] - icx),
        "dy": float(corner[1] - icy),
        "ang_bottom": ang_b,
        "ang_left": ang_l,
        "bot_line": bot_line,
        "left_line": left_line,
        "bot_sel": bot_sel,
        "left_sel": left_sel,
        "clip": left_clipped or bottom_clipped,
        "clip_other": other_clipped,
        "why": f"底边 {len(bot_sel)} 点、左边 {len(left_sel)} 点",
    }


class Stabiliser:
    def __init__(self, n=5, ignore_bottom=0.0):
        self.buf = deque(maxlen=max(1, n))
        self.ignore_bottom = ignore_bottom

    def update(self, img):
        res = analyse(img, self.ignore_bottom)
        if not res["ok"]:
            return res, None
        self.buf.append((res["dx"], res["dy"], res["ang_bottom"], res["ang_left"]))
        arr = np.array(self.buf, np.float64)
        med = np.median(arr, axis=0)
        return res, {"dx": med[0], "dy": med[1], "ang_bottom": med[2],
                     "ang_left": med[3], "frames": len(self.buf)}


def draw(img, res, sm=None, show_mask=False):
    vis = img.copy()
    H, W = vis.shape[:2]
    cv2.drawMarker(vis, (W // 2, H // 2), (0, 255, 0), cv2.MARKER_CROSS, 28, 2)
    if show_mask and res.get("mask") is not None:
        tint = np.zeros_like(vis)
        tint[:, :, 0] = res["mask"]
        vis = cv2.addWeighted(vis, 1.0, tint, 0.35, 0)
    if not res["ok"]:
        hud.put(vis, f"未认出停车区：{res['why']}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return vis

    for sel in (res["bot_sel"], res["left_sel"]):
        for p in sel[::4]:
            cv2.circle(vis, (int(p[0]), int(p[1])), 1, (0, 220, 0), -1)
    # 两条线都从交点画起（而不是从取点范围的末端画起），免得 BL 下面拖尾巴
    bx_, by_ = res["bl"]
    b_from, b_to = res["bot_line"]
    cv2.line(vis, (int(bx_), int(by_)), (int(b_to[0]), int(b_to[1])), (0, 255, 255), 2)
    l_from, l_to = res["left_line"]
    cv2.line(vis, (int(bx_), int(by_)), (int(l_to[0]), int(l_to[1])), (0, 255, 255), 2)

    bx, by = res["bl"]
    cv2.circle(vis, (int(bx), int(by)), 7, (0, 0, 255), -1)
    hud.put(vis, "BL", (int(bx) + 8, int(by) + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    s = sm or res
    lines = [
        f"左下角 dx {s['dx']:+.0f}  dy {s['dy']:+.0f} px"
        + (f"   (中位 {s.get('frames', 1)} 帧)" if sm else "   (单帧)"),
        f"底边 {s['ang_bottom']:+.1f}°   左边 {s['ang_left']:+.1f}°"
        f"（偏离竖直 {abs(abs(s['ang_left']) - 90):.1f}°）",
        res["why"] + ("   ⚠ 左边或底边出画" if res.get("clip")
                      else ("   （上/右出画，不影响）" if res.get("clip_other") else "")),
    ]
    for i, t in enumerate(lines):
        hud.put(vis, t, (10, 30 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description="任务三（第三版）：整条边拟合")
    ap.add_argument("--cam", type=int, default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--brightness", type=float, default=None)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--ignore-bottom", type=float, default=0.0)
    ap.add_argument("--link", default="print", choices=["print", "udp", "serial"])
    ap.add_argument("--com", default="COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=9000)
    ap.add_argument("--interval", type=float, default=0.05)
    ap.add_argument("--out", default=str(HERE / "_park3.jpg"))
    args = ap.parse_args()

    link = None
    if args.link != "print":
        from link import Link
        link = Link(args.link, com=args.com, baud=args.baud,
                    host=args.udp_host, port=args.udp_port)
        print(f"信号通道：{link.describe()}")

    if args.image:
        img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit("读不到图")
        st = Stabiliser(args.smooth, args.ignore_bottom)
        res, sm = st.update(img)
        cv2.imencode(".jpg", draw(img, res, sm, show_mask=True))[1].tofile(args.out)
        if res["ok"]:
            s = sm or res
            print(f"左下角 ({res['bl'][0]:.1f},{res['bl'][1]:.1f})  dx {s['dx']:+.0f} dy {s['dy']:+.0f}")
            print(f"底边 {s['ang_bottom']:+.1f}°   左边 {s['ang_left']:+.1f}°   （{res['why']}）")
            if res.get("clip"):
                print("⚠ 左边或底边出画")
            elif res.get("clip_other"):
                print("（上边/右边出画，不影响左边与底边）")
        else:
            print("未认出停车区：", res["why"])
        print("预览：", args.out)
        return

    if args.cam is None:
        ap.print_help()
        return

    from camopen import default_cam, open_camera
    _cam = default_cam() if args.cam is None else args.cam
    cap, wh = open_camera(_cam, args.res)
    if cap is None:
        from camopen import scan_cameras
        print(f"相机 {_cam} 打不开，扫描可用设备…")
        hit, wh = scan_cameras()
        if hit is None:
            raise SystemExit("没有可用相机")
        _cam = hit
        cap, wh = open_camera(_cam, args.res)
        if cap is None:
            raise SystemExit("相机打不开：后端与分辨率都试过，仍读不到帧")
    w, h = int(wh[0]), int(wh[1])        # 用相机实际出的尺寸；再按 args.res 强设会覆盖掉协商结果
    for prop, val in ((cv2.CAP_PROP_EXPOSURE, args.exposure),
                      (cv2.CAP_PROP_BRIGHTNESS, args.brightness),
                      (cv2.CAP_PROP_GAIN, args.gain)):
        if val is not None:
            cap.set(prop, float(val))

    st = Stabiliser(args.smooth, args.ignore_bottom)
    show_mask = False
    last_send = 0.0
    print("q 退出  s 存帧  h 显示蓝色掩膜")
    print("报文 <<P,dx,dy,A,底边角,B,左边角>>")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        res, sm = st.update(frame)
        from disp import note_no_display, show
        note_no_display()
        show("rwthree  (q quit)", draw(frame, res, sm, show_mask))
        now = time.time()
        if now - last_send > (args.interval if sm else 0.1):
            msg = (f"<<P,{int(round(sm['dx']))},{int(round(sm['dy']))},"
                   f"A,{sm['ang_bottom']:.1f},B,{sm['ang_left']:.1f}>>"
                   if sm else "<<P,9999,9999,9999,9999>>")
            if link is not None:
                link.send(msg)
            last_send = now
        k = cv2.waitKey(1) & 0xFF if __import__("disp").can_display() else 255
        if k in (ord("q"), 27):
            break
        elif k == ord("s"):
            cv2.imwrite(args.out, draw(frame, res, sm, show_mask))
            print("  已存", args.out)
        elif k == ord("h"):
            show_mask = not show_mask

    cap.release()
    if link is not None:
        link.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
