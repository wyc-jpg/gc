#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
workflow.py —— 上位机工作流：按小车下发的串口指令，切换识别目标并回传偏差

================================================================ 协议
小车 → 摄像头
    <<color 1>> ~ <<color 6>>   找指定颜色的物料（1红 2黄 3蓝 4绿 5黑 6浅蓝）
    <<color 0>>                 停止识别（仍每帧发 9999）
    <<ring 1>>  ~ <<ring 3>>    找第 N 号靶子
    <<ring 0>>                  停止（同上，发 9999）

摄像头 → 小车
    <<X,dx,Y,dy>>               dx/dy = 目标中心相对画面中心的像素差（右正、下正）
    <<X,9999,Y,9999>>           没找到目标
    （X、Y 是字面字母，不是数值）

================================================================ 用法
    python workflow.py --com /dev/ttyUSB0
    python workflow.py --com COM5 --baud 115200
    python workflow.py                      # 不给串口：只打印，不外发（联调用）
    python workflow.py --com /dev/ttyUSB0 --serve 8080   # 另开网页看画面

要点：
    ① 一条指令改变一直有效，直到下一条指令；
    ② 每帧都发（下位机按"连续几次一致"判断），发送间隔由 --interval 控制；
    ③ 找目标时**优先取离画面中心最近的那个**，免得左右两只同色料来回跳。
"""

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np

import hud
from camopen import default_cam, open_camera
from refine_center import dial_center
from sixcolor import COLORS, label_of_lab, nearest_of_lab, roi_lab
from rwthree import analyse as park_analyse
from yolo_shim import load_model

# ======================================================================
#  现场微调：瞄准点相对画面中心的偏移（单位：像素，右正、下正）
#  相机与爪子的相对位置决定这两个数，料与靶往往不一样，各给一套。
#  改这里即可，不必动后面的代码；命令行也能覆盖（见 --aim-* 参数）。
# ======================================================================
AIM_COLOR = (0.0, -50.0)     # 抓料（<<color N>>）：黄十字往哪偏
AIM_RING = (0.0, -100.0)      # 找靶（<<ring N>>）：黄十字往哪偏
AIM_ON_RING = (0.0, -100.0)   # 认靶上的料（<<color N>> 第 7~9 次）：黄十字往哪偏

_PROTOS = None                # 现场标定的六色原型（--proto 给了才有）
# ======================================================================

HERE = Path(__file__).resolve().parent

CMD_RE = re.compile(r"<<\s*(color|ring)\s*([0-6])\s*>>", re.IGNORECASE)


# ------------------------------------------------------------------ 串口
class CarLink:
    """双向串口：收指令、发偏差。没装 pyserial 或没给串口时退为"只打印"。"""

    def __init__(self, port=None, baud=115200):
        self.ser = None
        self.buf = b""
        self.port = port
        if not port:
            print("串口：未指定（--com），只打印不外发")
            return
        try:
            import serial
            self.ser = serial.Serial(port, int(baud), timeout=0.01)
            print(f"串口：{port} @ {baud}")
        except Exception as e:
            print(f"串口打不开：{e}\n      退为只打印")

    def poll(self):
        """读走已到的字节，返回解析出的 (kind, value) 列表。"""
        if self.ser is None:
            return []
        try:
            n = self.ser.in_waiting
            if n:
                self.buf += self.ser.read(n)
        except Exception:
            return []
        out = []
        while True:
            m = CMD_RE.search(self.buf.decode("ascii", "ignore"))
            if not m:
                # 缓冲太长就截断，防止垃圾字节越积越多
                if len(self.buf) > 4096:
                    self.buf = self.buf[-512:]
                break
            text = self.buf.decode("ascii", "ignore")
            m = CMD_RE.search(text)
            out.append((m.group(1).lower(), int(m.group(2))))
            # 从缓冲里删掉这条指令之前的全部内容
            cut = len(text[:m.end()].encode("ascii", "ignore"))
            self.buf = self.buf[cut:]
        return out

    def send(self, text):
        if self.ser is None:
            # 只打印模式：把报文也印出来，联调时能核对格式
            self.printed = getattr(self, "printed", 0) + 1
            if self.printed <= 5 or self.printed % 20 == 0:
                print(f"  发 → {text}   （第 {self.printed} 条）")
            return False
        try:
            self.ser.write(text.encode("ascii", "ignore"))
            return True
        except Exception:
            return False

    def close(self):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass


# ------------------------------------------------------------------ 目标选择
def color_phase(n):
    """第 n 次 <<color N>> 该用哪套偏移。

    小车一轮会连发九次：前六次抓料，后三次认"靶子上已放好的料"，
    两者爪子位置不同，故偏移分开。满九次后重新计。
    返回 (phase, 偏移键)：phase 是 1~6 或 7~9，键是 'grab' / 'onring'。
    """
    n = (int(n) - 1) % 9 + 1
    return (n, 'grab') if n <= 6 else (n, 'onring')


def send_park(link, res):
    """把停车几何发出去：<<zx,dx,zy,dy,dx,斜率底,dy,斜率左>>。

    协议里 dx/dy 两处含义不同，务必分清：
        zx / zy —— 角点相对**摄像头中心**的像素差
        dx / dy —— 底边、左边的**斜率**（tan 值，不是角度）
    """
    if not res or not res.get("ok"):
        link.send("<<zx,9999,zy,9999,dx,9999,dy,9999>>")
        return
    import math
    sb = math.tan(math.radians(res["ang_bottom"]))
    sl = math.tan(math.radians(res["ang_left"]))
    link.send(f"<<zx,{int(round(res['dx']))},zy,{int(round(res['dy']))},"
              f"dx,{sb:.3f},dy,{sl:.3f}>>")


def pick_nearest(cands):
    """候选项是 (dx, dy, ...)，取离画面中心（即 dx,dy 最小）的那个。"""
    if not cands:
        return None
    return min(cands, key=lambda c: c[0] * c[0] + c[1] * c[1])


def find_color_target(model, img, want_cid, conf, aim=(0.0, 0.0), top_from="box"):
    """找指定颜色的物料，返回 (dx, dy, info) 或 None。

    dx/dy 是目标中心相对**瞄准点**的差值；瞄准点 = 画面中心 + (aim_dx, aim_dy)。
    爪子比相机低 100 像素时，aim_dy=100，即料要停在中心下方 100 像素处。
    """
    H, W = img.shape[:2]
    cx_img, cy_img = W / 2.0 + aim[0], H / 2.0 + aim[1]
    r = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
    cands = []
    for b in r.boxes:
        if int(b.cls[0]) != 0:          # 0=料的顶面；1=盘上印的圈，丢掉
            continue
        x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
        vec = roi_lab(img, (x0, y0, x1 - x0, y1 - y0), inset=0.30)
        if _PROTOS is not None:
            # 现场标定过：按原型判（ΔE 最近 + 两道门限），比固定阈值贴现场
            from sixcolor import classify as _cls
            _r = _cls(vec, _PROTOS)
            cid = _r["id"] if _r.get("ok") else None
        else:
            cid = label_of_lab(vec)
        if cid is None:
            cid, _ = nearest_of_lab(vec)
        if cid != want_cid:
            continue
        tx, ty = (x0 + x1) / 2.0, (y0 + y1) / 2.0     # 顶面框的框心即顶心
        cands.append((tx - cx_img, ty - cy_img, (x0, y0, x1, y1), float(b.conf[0])))
    if not cands:
        return None
    best = pick_nearest(cands)
    return best[0], best[1], best[2]


def find_ring_target(model, img, want_num, conf, center_mode="blob", aim=(0.0, 0.0)):
    """找第 want_num 号靶子，返回 (dx, dy, info) 或 None（dx/dy 同上，相对瞄准点）。"""
    H, W = img.shape[:2]
    cx_img, cy_img = W / 2.0 + aim[0], H / 2.0 + aim[1]
    r = model.predict(img, imgsz=640, conf=conf, agnostic_nms=True, verbose=False)[0]
    cands = []
    for b in r.boxes:
        num = int(b.cls[0]) + 1          # 模型类别是 0/1/2，对应 1/2/3 号盘
        if num != want_num:
            continue
        x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
        rc = dial_center(img, (x0, y0, x1, y1), center_mode)
        if rc is None:
            continue
        # 盘露出画面一半时，算出的圆心可能落在画面外——那种偏差不能发，
        # 小车会照着乱走。整只盘至少要有八成在画面内才好用。
        if not (0 <= rc[0] < W and 0 <= rc[1] < H):
            continue
        inside = (min(x1, W) - max(x0, 0)) * (min(y1, H) - max(y0, 0))
        whole = max(1, (x1 - x0) * (y1 - y0))
        if inside / whole < 0.8:
            continue
        cands.append((rc[0] - cx_img, rc[1] - cy_img, (x0, y0, x1, y1), float(b.conf[0])))
    if not cands:
        return None
    best = pick_nearest(cands)
    return best[0], best[1], best[2]


# ------------------------------------------------------------------ 主循环
def main():
    ap = argparse.ArgumentParser(description="工作流：按串口指令切换识别目标")
    ap.add_argument("--cam", type=int, default=None, help="相机号（不给则读配置）")
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--com", default=None,
                    help="指令串口，如 COM5 或 /dev/ttyUSB0。不给则用上次存的，仍没有就自动扫描")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--proto", default=None,
                    help="六色原型文件；默认自动用同目录的 proto.json，给了别的路径就用那个")
    ap.add_argument("--no-proto", action="store_true",
                    help="强制按固定阈值判色（不看 proto.json），标定失效时的退路")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--center-mode", default="blob", choices=["blob", "blend", "ring", "box"])
    ap.add_argument("--bps-ignore-bottom", type=float, default=0.0,
                    help="任务三忽略画面底部这条带（0~0.3），机器人自身入镜时用 0.15")
    ap.add_argument("--interval", type=float, default=0.05, help="发送间隔（秒）")
    ap.add_argument("--image", default=None, help="用静态图试，不接相机")
    ap.add_argument("--serve", type=int, default=0, help="另开网页看画面，如 --serve 8080")
    ap.add_argument("--aim-color-dx", type=float, default=None,
                    help="抓料时的横向偏移；不给则用文件开头的 AIM_COLOR")
    ap.add_argument("--aim-color-dy", type=float, default=None,
                    help="抓料时的纵向偏移；不给则用文件开头的 AIM_COLOR")
    ap.add_argument("--aim-onring-dx", type=float, default=None,
                    help="认靶上料时的横向偏移；不给则用 AIM_ON_RING")
    ap.add_argument("--aim-onring-dy", type=float, default=None,
                    help="认靶上料时的纵向偏移；不给则用 AIM_ON_RING")
    ap.add_argument("--aim-ring-dx", type=float, default=None,
                    help="找靶时的横向偏移；不给则用文件开头的 AIM_RING")
    ap.add_argument("--aim-ring-dy", type=float, default=None,
                    help="找靶时的纵向偏移；不给则用文件开头的 AIM_RING")
    ap.add_argument("--no-cfg", action="store_true",
                    help="忽略 camera_settings.json（不套用 setting 存下的曝光等）")
    ap.add_argument("--cmd", default=None,
                    help="起始指令，联调用；如 --cmd 'color 1' 或 --cmd 'ring 2'")
    args = ap.parse_args()

    print("=" * 60)
    print(" 工作流：color 1~6 找物料 / ring 1~3 找靶子 / 0 停止")
    print("=" * 60)

    mat_model = load_model(HERE / "best_top.pt")
    dial_model = load_model(HERE / "dial_v5.pt")
    # 判色依据：默认用同目录 proto.json（现场标定结果）；--no-proto 可强制回阈值
    global _PROTOS
    _proto_path = None
    if args.no_proto:
        print("六色判色：按固定阈值（--no-proto）")
    elif args.proto:
        _proto_path = Path(args.proto)
    elif (HERE / "proto.json").exists():
        _proto_path = HERE / "proto.json"

    if _proto_path is None:
        print("六色判色：按固定阈值（同目录没有 proto.json）")
    elif not _proto_path.exists():
        print(f"六色判色：找不到 {_proto_path}，退回固定阈值")
    else:
        from sixcolor import Prototypes
        try:
            _PROTOS = Prototypes.load(str(_proto_path))
            print(f"六色判色：按原型 {_proto_path.name}（{len(_PROTOS.samples)} 色）")
        except Exception as e:
            print(f"六色判色：原型读不了（{e}），退回固定阈值")
    print(f"物料模型：{getattr(mat_model, 'backend', type(mat_model).__name__)}  {mat_model.names}")
    print(f"号码盘模型：{getattr(dial_model, 'backend', type(dial_model).__name__)}  {dial_model.names}")

    # 读 camera_settings.json：相机号、分辨率、曝光/亮度/增益，以及上次记住的串口
    import json as _json
    _cfg = {}
    _cfg_path = HERE / "camera_settings.json"
    if not args.no_cfg and _cfg_path.exists():
        try:
            _cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
            print(f"配置：{_cfg_path.name}  {_cfg}")
        except Exception as e:
            print(f"配置读不了：{e}")

    # 串口：命令行 > 配置里记住的 > 自动扫描
    _com = args.com or _cfg.get("com")
    if not _com:
        from car_cmd import scan_ports
        _found = scan_ports(args.baud)
        if _found:
            _com = _found
            print(f"自动找到串口：{_com}")
        else:
            print("没找到可用串口（小车指令将收不到）")
    link = CarLink(_com, args.baud)

    # 配置里记的那个口打不开（重启后设备号变了、或没插）→ 再扫一遍兜底
    if link.ser is None and _com:
        from car_cmd import scan_ports
        _alt = scan_ports(args.baud)
        if _alt and _alt != _com:
            print(f"  {_com} 打不开，改用扫描到的 {_alt}")
            link = CarLink(_alt, args.baud)
            if link.ser is not None:
                _com = _alt

    # 把这次用的串口记住，下次不必再给
    if _com and _cfg.get("com") != _com:
        try:
            import json as _json2
            _c = dict(_cfg); _c["com"] = _com
            (HERE / "camera_settings.json").write_text(
                _json2.dumps(_c, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  已记住串口：{_com}（下次可省略 --com）")
        except Exception:
            pass

    static = None
    if args.image:
        static = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        if static is None:
            raise SystemExit("读不到图")
        cap = None
        print(f"静态图 {static.shape[1]}×{static.shape[0]}")
    else:
        _req_res = _cfg.get("res") or args.res
        cam = int(_cfg.get("cam", default_cam())) if args.cam is None else args.cam
        cap, wh = open_camera(cam, _req_res)
        if cap is None:
            # 板子上 /dev/videoN 会随重启/插拔变化（板载 ISP 也占号），
            # 写死的相机号迟早失效，故扫一遍再定
            from camopen import scan_cameras
            print(f"相机 {cam} 打不开，扫描可用设备…")
            hit, wh = scan_cameras()
            if hit is None:
                raise SystemExit("没有可用相机")
            cam = hit
            cap, wh = open_camera(cam, _req_res)
            if cap is None:
                raise SystemExit("相机打不开")
        w, h = wh
        print(f"相机号 {cam}  实际 {w}x{h}")

        # 套用 setting 存下的曝光/亮度/增益/白平衡（键名与 camera_settings.json 一致）
        for _key, _prop in (("exposure", cv2.CAP_PROP_EXPOSURE),
                            ("brightness", cv2.CAP_PROP_BRIGHTNESS),
                            ("gain", cv2.CAP_PROP_GAIN),
                            ("auto_wb", cv2.CAP_PROP_AUTO_WB)):
            if _cfg.get(_key) is None:
                continue
            try:
                cap.set(_prop, float(_cfg[_key]))
            except Exception:
                pass
        try:
            print(f"  曝光 {cap.get(cv2.CAP_PROP_EXPOSURE):.0f}  亮度 "
                  f"{cap.get(cv2.CAP_PROP_BRIGHTNESS):.0f}  增益 {cap.get(cv2.CAP_PROP_GAIN):.0f}")
        except Exception:
            pass
        if args.serve:
            from mjpeg import start
            start(args.serve)

    # 料的偏移：命令行给了用命令行的，否则用文件开头的常量
    # 先看 camera_settings.json 里有没有 aim 段（setting 里调好存的），有就以它为准
    _aj = (_cfg.get("aim") or {}) if isinstance(_cfg, dict) else {}
    def _pick(key, const, dx, dy):
        v = _aj.get(key)
        x = v[0] if isinstance(v, (list, tuple)) and len(v) == 2 else const[0]
        y = v[1] if isinstance(v, (list, tuple)) and len(v) == 2 else const[1]
        return (float(dx) if dx is not None else float(x),
                float(dy) if dy is not None else float(y))

    _cax = AIM_COLOR[0] if args.aim_color_dx is None else float(args.aim_color_dx)
    _cax, _cay = _pick("color", AIM_COLOR, args.aim_color_dx, args.aim_color_dy)
    _rax, _ray = _pick("ring", AIM_RING, args.aim_ring_dx, args.aim_ring_dy)

    _oax, _oay = _pick("onring", AIM_ON_RING, args.aim_onring_dx, args.aim_onring_dy)

    print(f"瞄准偏移：抓料 ({_cax:+.0f}, {_cay:+.0f})  靶 ({_rax:+.0f}, {_ray:+.0f})  "
          f"靶上料 ({_oax:+.0f}, {_oay:+.0f}) px")
    _color_n = 0              # 收到第几次 <<color N>>（1~6 抓料，7~9 认靶上料）
    _aim_now = (_cax, _cay)   # color 模式当前实际使用的偏移
    mode, value = None, 0        # None=未收到指令；'color'/'ring'
    if args.cmd:
        if args.cmd.strip().lower() in ('bps', '<<bps>>'):
            mode, value = 'park', 0
            print('  起始指令：BPS（停车点位识别）')
        m = CMD_RE.search('<<%s>>' % args.cmd) if not mode == 'park' else None
        if m:
            mode, value = m.group(1).lower(), int(m.group(2))
            if mode == "bps" and value == 0 and args.cmd.strip().lower() == "bps":
                mode, value = "park", 0
            if mode == "color" and value:
                _color_n = 1
                _aim_now = (_cax, _cay)
            print('  起始指令：%s %d' % (mode, value))
        elif mode != 'park':
            print('  --cmd 认不出：%s（应形如 color 1 / ring 2 / bps）' % args.cmd)
    last_send = 0.0
    frames = 0
    t_fps = time.time()
    fps = 0.0

    try:
        while True:
            if static is not None:
                frame = static.copy()
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("读不到帧，退出")
                    break

            # ---- 收指令
            for kind, val in link.poll():
                if kind == "color":
                    mode, value = ("color", val) if val else (None, 0)
                    if not val:
                        _color_n = 0
                        _aim_now = (_cax, _cay)
                        print("  ← <<color 0>>  停止")
                    else:
                        _color_n, _kind = color_phase(_color_n + 1)
                        if _kind == "grab":
                            _aim_now = (_cax, _cay)
                            phase = f"抓料 {_color_n}/6"
                        else:
                            _aim_now = (_oax, _oay)
                            phase = f"靶上料 {_color_n - 6}/3"
                        print(f"  ← <<color {val}>>  第 {_color_n} 次（{phase}）"
                              f"  偏移 ({_aim_now[0]:+.0f}, {_aim_now[1]:+.0f})")
                elif kind == "bps":
                    if mode == "park":
                        mode = None
                        print("  ← <<BPS>>  已在停车模式，本次视为停止")
                    else:
                        mode, value = "park", 0
                        print("  ← <<BPS>>  停车点位识别")
                elif kind == "ring":
                    mode, value = ("ring", val) if val else (None, 0)
                    _color_n = 0
                    print(f"  ← <<ring {val}>>  " +
                          ("停止" if not val else f"找第 {val} 号靶"))

            # ---- 找目标
            target = None
            if mode == "color":
                target = find_color_target(mat_model, frame, value, args.conf, aim=_aim_now)
            elif mode == "park":
                _pk = park_analyse(frame, ignore_bottom=args.bps_ignore_bottom)
            elif mode == "ring":
                target = find_ring_target(dial_model, frame, value, args.conf,
                                          args.center_mode, aim=(_rax, _ray))

            # ---- 发结果
            now = time.time()
            if now - last_send >= args.interval:
                last_send = now
                if mode == "park":
                    send_park(link, _pk)
                elif target is None:
                    link.send("<<X,9999,Y,9999>>")
                else:
                    dx, dy = int(round(target[0])), int(round(target[1]))
                    link.send(f"<<X,{dx},Y,{dy}>>")

            # ---- 画面
            vis = frame.copy()
            H, W = vis.shape[:2]
            if mode == "park":
                if _pk and _pk.get("ok"):
                    bx, by = _pk["bl"]
                    cv2.drawMarker(vis, (int(bx), int(by)), (0, 0, 255),
                                   cv2.MARKER_TILTED_CROSS, 26, 3)
                    for ln in (_pk.get("bot_line"), _pk.get("left_line")):
                        if ln:
                            (a, b) = ln
                            cv2.line(vis, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                                     (0, 255, 255), 2)
                    hud.put(vis, f"park z({_pk['dx']:+.0f},{_pk['dy']:+.0f})  "
                                 f"slope b{np.tan(np.radians(_pk['ang_bottom'])):.2f} "
                                 f"l{np.tan(np.radians(_pk['ang_left'])):.2f}",
                            (8, 48), scale=0.6, color=(0, 255, 255))
                else:
                    hud.put(vis, f"park 未认出：{( _pk or {}).get('why', '-')}",
                            (8, 48), scale=0.6, color=(0, 0, 255))

            _ax, _ay = (( _aim_now) if mode == "color"
                        else (_rax, _ray) if mode == "ring" else (0.0, 0.0))
            _aim_px = (int(W / 2 + _ax), int(H / 2 + _ay))
            cv2.drawMarker(vis, (W // 2, H // 2), (120, 120, 120), cv2.MARKER_CROSS, 14, 1)
            cv2.drawMarker(vis, _aim_px, (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
            if target is not None:
                x0, y0, x1, y1 = target[2]
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.drawMarker(vis, (int(_aim_px[0] + target[0]), int(_aim_px[1] + target[1])),
                               (0, 0, 255), cv2.MARKER_CROSS, 18, 2)

            frames += 1
            if now - t_fps >= 0.5:
                fps = frames / (now - t_fps)
                frames, t_fps = 0, now

            name = "STOP" if mode is None else (
                f"color {value} {COLORS.get(value, '')}" if mode == "color" else f"ring {value}")
            hud.put(vis, f"{name}   fps {fps:.1f}   conf {args.conf:.2f}", (8, 26),
                    scale=0.6, color=(0, 255, 255))

            if static is None:
                if args.serve:
                    from mjpeg import push
                    push(vis)
                from disp import can_display
                if can_display():
                    cv2.imshow("workflow (q quit)", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
            else:
                cv2.imencode(".jpg", vis)[1].tofile(str(HERE / "_workflow.jpg"))
                print("预览：_workflow.jpg")
                break
    finally:
        link.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
