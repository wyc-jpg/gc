# -*- coding: utf-8 -*-
"""
site_tune.py —— 赛前现场调光台

一屏之内同时看两件事：
    · 任务一：物料检测 + **顶面圆心**（红十）
    · 任务二：号码盘检测 + 号码 + **环心**（蓝十）

调的是光：曝光、亮度、增益、白平衡。调好后按 s 落盘，两个任务启动时会读同一份
配置（工创\\camera_settings.json），下次再开本程序也从这份配置起步，接着调。

用法：
    python site_tune.py --cam 0
    python site_tune.py --cam 0 --image 现场.jpg     # 用静态图验画面对不对

按键：
    e / E      曝光 −1 / +1          （过曝最先动它；本机实测 −6 过曝、−7 正常）
    b / B      亮度 −5 / +5
    g / G      增益 −10 / +10
    w          自动白平衡 开/关
    1 / 2      分别开关"物料"与"号码盘"两路检测（省算力）
    空格       冻结/解冻画面（冻结后可凑近看十字准不准）
    s          保存配置
    q / Esc    退出（退出前自动保存）

判读：
    mean 落在 110–180、sat 低于 5% 为好；sat > 15% 就是真过曝，软件救不了，去挪灯。
"""

import argparse
import json
import time
from pathlib import Path

import cv2

import hud
import numpy as np

HERE = Path(__file__).resolve().parent
_PROTOS = None          # 六色原型（proto.json），有就按它判色
CFG_PATH = HERE / "camera_settings.json"      # 与两个任务同处一目录

GOOD_MEAN = (110, 180)
SAT_LIMIT = 15.0


def pick_weights(base):
    """选权重：同目录下若有 .onnx 且本机装了 onnxruntime，就用 onnx，否则用 .pt。

    为何要判：ONNX 只在装了 onnxruntime 的机器上能跑。部署机（Orange Pi）
    装了它、且 onnx 实测与 pt 输出一致，故优先；开发机没装，自动回退 pt。
    """
    base = Path(base)
    onnx = base.with_suffix(".onnx")
    pt = base.with_suffix(".pt")
    if onnx.exists():
        try:
            import onnxruntime  # noqa: F401
            return onnx
        except Exception:
            pass
    return pt if pt.exists() else onnx


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return dict(default)


def _exp_step(value, frac=0.06, floor=0.5):
    """曝光步长：按当前量级自适应。

    为何要这样：Windows 上曝光是 −13～0 的小整数，一次动 0.5 已够；
    而 Linux V4L2 是"100 微秒"单位（实测 5000 上下），动 0.5 等于没动。
    故取当前值的 6%，不足 0.5 就按 0.5。
    """
    return max(floor, abs(float(value)) * frac)


def _force_manual_exposure(cap):
    """关掉自动曝光，手动值才生效。

    两套后端的取值不同：
        V4L2 (Linux)   : 1 = 手动，3 = 自动
        DSHOW(Windows) : 0.25 = 手动，0.75 = 自动
    先前 Windows 直接 return，自动曝光一直开着，于是设多少都被驱动改回去
    （实测"设 -8、回读 -6"）。
    """
    import os
    val = 0.25 if os.name == "nt" else 1
    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, val)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    except Exception:
        pass


def apply_camera(cap, cfg):
    _force_manual_exposure(cap)
    """把配置写进相机，返回读回的实际值。"""
    for prop, key in ((cv2.CAP_PROP_EXPOSURE, "exposure"),
                      (cv2.CAP_PROP_BRIGHTNESS, "brightness"),
                      (cv2.CAP_PROP_GAIN, "gain")):
        if cfg.get(key) is not None:
            cap.set(prop, float(cfg[key]))
    if cfg.get("auto_wb") is not None:
        cap.set(cv2.CAP_PROP_AUTO_WB, float(cfg["auto_wb"]))
    return (cap.get(cv2.CAP_PROP_EXPOSURE),
            cap.get(cv2.CAP_PROP_BRIGHTNESS),
            cap.get(cv2.CAP_PROP_GAIN),
            cap.get(cv2.CAP_PROP_AUTO_WB))


def _try_open(cam, backend_name, backend):
    """按指定后端打开相机。"""
    if backend is None:
        cap = cv2.VideoCapture(cam)
    else:
        cap = cv2.VideoCapture(cam, backend)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def _try_res(cap, w, h, tries=12):
    """设分辨率后试着读出帧；读得到才算这个分辨率可用。"""
    # 与 camopen 保持一致：MJPG + 30fps + 缓冲 1（最低延时）
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass
    try:
        import os
        prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
        if prop is not None:
            cap.set(prop, int(os.environ.get("BUFSIZE", "1")))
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


def open_camera(cam, res):
    """开相机：后端逐个试（V4L2 / 默认），分辨率逐个试（配置→常见几种）。

    为何要这样：Linux 上没有 CAP_DSHOW（那是 Windows 专用）；且不少 USB 相机
    在"不支持的分辨率"下不是报错，而是干脆不出帧。故必须"设了再读"来验。
    """
    want = [int(v) for v in res.lower().split("x")]
    cands = [tuple(want)]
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
        cap = _try_open(cam, bname, backend)
        if cap is None:
            continue
        for (w, h) in cands:
            if _try_res(cap, w, h):
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"相机：后端 {bname}，请求 {w}x{h}，实际 {aw}x{ah}")
                return cap
            print(f"相机：后端 {bname} 下 {w}x{h} 读不到帧")
        cap.release()
    return None


def main():
    ap = argparse.ArgumentParser(description="现场调光台：两路检测同屏，调好存配置")
    ap.add_argument("--cam", type=int, default=None)
    ap.add_argument("--image", default=None, help="用静态图验画面，不接相机")
    ap.add_argument("--res", default=None, help="如 1280x720；不给则用配置里的")
    ap.add_argument("--mat-weights", default=str(pick_weights(HERE / "best_top.pt")),
                    help="顶面模型；旧的整体料模型用 --mat-weights best.pt")
    ap.add_argument("--dial-weights", default=str(pick_weights(HERE / "dial_v5.pt")))
    ap.add_argument("--center-mode", default="blob",
                    choices=["blob", "blend", "ring", "box"],
                    help="盘心取法：blob=色块质心（默认）；blend=外环与色块取中点；ring=外环拟合；box=框心")
    ap.add_argument("--proto", default=None,
                    help="六色原型；默认自动用同目录 proto.json")
    ap.add_argument("--no-proto", action="store_true",
                    help="强制按固定阈值判色（不看 proto.json）")
    ap.add_argument("--conf", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(HERE / "_tune.jpg"))
    ap.add_argument("--serve", type=int, default=0,
                    help="起网页看实时画面，如 --serve 8080；浏览器开 http://板子IP:8080/")
    ap.add_argument("--once", action="store_true", help="只处理一帧、存图即退（不弹窗，便于验画面）")
    args = ap.parse_args()

    AIM_DEFAULTS = {"color": [0.0, -100.0], "ring": [0.0, -100.0], "onring": [0.0, -100.0]}
    AIM_NAMES = {"color": "抓料", "ring": "找靶", "onring": "靶上料"}
    cfg = load_json(CFG_PATH, {"cam": 2, "res": "640x480", "exposure": -7.0,
                               "brightness": 0.0, "gain": 0.0, "auto_wb": 0})
    if args.res:
        cfg["res"] = args.res
    cfg.setdefault("res", "640x480")
    cfg.setdefault("exposure", -7.0)
    cfg.setdefault("brightness", 0.0)
    cfg.setdefault("gain", 0.0)
    cfg.setdefault("auto_wb", 0.0)
    _aim = cfg.get("aim") or {}
    for _k, _v in AIM_DEFAULTS.items():
        if not (isinstance(_aim.get(_k), (list, tuple)) and len(_aim.get(_k, [])) == 2):
            _aim[_k] = list(_v)
    cfg["aim"] = _aim
    _aim_sel = "color"        # 当前在调哪一路
    _aim_step = 5.0           # 方向键每次挪几像素

    # ---- 两路模型（缺文件就只跑另一路）
    from yolo_shim import load_model
    mat_model = dial_model = None
    # 可切换的物料模型：命令行指定的排第一，其后是同目录里常见的几个
    mat_cands = []
    for p in [Path(args.mat_weights), HERE / "best_top.pt", HERE / "best_no0.pt", HERE / "best.pt"]:
        if p.exists() and p not in mat_cands:
            mat_cands.append(p)
    mat_idx = 0
    if Path(args.mat_weights).exists():
        mat_model = load_model(args.mat_weights)
        print(f"物料模型：{Path(args.mat_weights).name}  类别={list(mat_model.names.values())}")
        print("可按 m 键在多个物料模型间切换：" + "、".join(p.name for p in mat_cands))
    else:
        print(f"[提示] 没有物料模型 {args.mat_weights}，这一路不跑")
    if Path(args.dial_weights).exists():
        dial_model = load_model(args.dial_weights)
        print(f"号码盘模型：{Path(args.dial_weights).name}  类别={list(dial_model.names.values())}")
    else:
        print(f"[提示] 没有号码盘模型 {args.dial_weights}，这一路不跑")

    from rwone import top_of                 # 顶心：与任务一同一套
    from refine_center import dial_center           # 盘心：与任务二同一套
    from sixcolor import COLORS, label_of_lab, roi_lab, to_lab

    use_mat = mat_model is not None
    use_dial = dial_model is not None
    static = None
    cap = None
    frozen = False
    last_frame = None
    if args.image:
        static = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        if static is None:
            raise SystemExit("读不到图")
        print(f"静态图 {static.shape[1]}×{static.shape[0]}")
    else:
        from camopen import default_cam
        cam_id = args.cam if args.cam is not None else int(cfg.get("cam", 0))
        cap = open_camera(cam_id, cfg["res"])
        if cap is None:
            raise SystemExit("相机打不开")
        exp, bri, gai, awb = apply_camera(cap, cfg)
        cfg.update(exposure=exp, brightness=bri, gain=gai, auto_wb=awb)
        print(f"相机已按配置设好：exposure {exp:.0f}  亮度 {bri:.0f}  增益 {gai:.0f}  自动白平衡 {awb:.0f}")

    def save_cfg():
        cfg["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        CFG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  已存 {CFG_PATH.name}")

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

    print("e/E 曝光  b/B 亮度  g/G 增益  w 自动白平衡  1/2 开关两路  空格 冻结  s 存  q 退出")
    fps, prev = 0.0, time.time()
    n_mat = n_dial = 0
    W = H = None

    if args.serve:
        from mjpeg import push, start
        start(args.serve)

    _t_prev = time.time()
    _t_infer = 0.0
    _t_post = 0.0
    _t_cam = 0.0
    _t_show = 0.0
    while True:
        if static is not None:
            frame = static.copy()
        elif frozen and last_frame is not None:
            frame = last_frame.copy()
        else:
            _tc0 = time.time()
            ok, frame = cap.read()
            _t_cam = (time.time() - _tc0) * 1000.0
            if not ok or frame is None:
                print("读不到帧，退出。")
                break
            last_frame = frame.copy()

        # 软件曝光微调：硬件曝光是整档跳的（−6→242、−7→155），档间无法细调，
        # 这里按系数缩放像素，给出一档之内的连续调节。
        if abs(cfg.get("soft_gain", 1.0) - 1.0) > 1e-3:
            frame = np.clip(frame.astype(np.float32) * float(cfg["soft_gain"]), 0, 255).astype(np.uint8)

        now = time.time()
        dt = now - prev
        prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

        vis = frame.copy()
        H, W = vis.shape[:2]
        cx0, cy0 = W / 2.0, H / 2.0

        # ---------- 任务一：物料 + 顶面圆心
        n_mat = 0
        _t0 = time.time()
        if use_mat:
            r = mat_model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            for b in r.boxes:
                x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
                cf = float(b.conf[0])
                if int(b.cls[0]) == 1:
                    # 盘上印的圈：认得出来，但不是料。画淡蓝细框加标注，便于现场分辨
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 200, 0), 1)
                    hud.put(vis, f"圈 {cf:.2f}", (x0 + 3, max(14, y0 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
                    continue
                tc = top_of(frame, (x0, y0, x1, y1), "box")
                n_mat += 1
                # setting 是定标准用的：判不出就照实显示 "?"，不许替它猜
                _vec = roi_lab(frame, (x0, y0, x1 - x0, y1 - y0), inset=0.30)
                _d1 = None
                if _PROTOS is not None:
                    # 现场标定过：按 ΔE 最近的原型判；门限不过就照实报 "?"
                    from sixcolor import classify as _cls
                    _r = _cls(_vec, _PROTOS)
                    cid = _r["id"] if _r.get("ok") else None
                    _d1 = _r.get("d1")
                else:
                    cid = label_of_lab(_vec)
                _L, _a, _b = float(_vec[0]), float(_vec[1]), float(_vec[2])
                _C = float((_a ** 2 + _b ** 2) ** 0.5)
                # 过曝保护只在阈值判色时启用：
                # 浅蓝本来就亮而低彩（L≈81~86、C≈10），这条会把它误判成过曝。
                # 走原型时不看它——classify 自带 max_de/min_margin 两道门限。
                if _PROTOS is None and _L > 85 and _C < 20:
                    # 亮到发白、彩度尽失：此时任何"判色"都是硬猜，照实报过曝
                    cid = None
                    hud.put(vis, "过曝?", (x0 + 3, max(14, y0 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 2)
                    continue
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.drawMarker(vis, (int(tc[0]), int(tc[1])), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                _label = f"{COLORS.get(cid, '?')} {cf:.2f}"
                if _d1 is not None and cid is not None:
                    _label += f" d{_d1:.0f}"     # 离原型的距离：越小越可信
                hud.put(vis, _label, (x0 + 3, max(14, y0 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        _t_infer = (time.time() - _t0) * 1000.0
        _t1 = time.time()

        # ---------- 任务二：号码盘 + 环心
        n_dial = 0
        if use_dial:
            r = dial_model.predict(frame, imgsz=args.imgsz, conf=args.conf, agnostic_nms=True,
                                   verbose=False)[0]
            for b in r.boxes:
                x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
                cf = float(b.conf[0])
                num = str(dial_model.names[int(b.cls[0])])
                rc = dial_center(frame, (x0, y0, x1, y1), args.center_mode)
                if rc is None or not (0 <= rc[0] < W and 0 <= rc[1] < H):
                    continue
                n_dial += 1
                cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 0), 2)
                cv2.drawMarker(vis, (int(rc[0]), int(rc[1])), (255, 0, 0), cv2.MARKER_CROSS, 18, 2)
                hud.put(vis, f"{num} {cf:.2f}", (x0 + 3, max(14, y0 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # ---------- 瞄准点（现场微调用）
        _ax, _ay = cfg["aim"][_aim_sel]
        _ap = (int(W / 2 + _ax), int(H / 2 + _ay))
        cv2.drawMarker(vis, (int(W / 2), int(H / 2)), (120, 120, 120), cv2.MARKER_CROSS, 16, 1)
        cv2.drawMarker(vis, _ap, (0, 255, 255), cv2.MARKER_CROSS, 34, 2)
        cv2.circle(vis, _ap, 10, (0, 255, 255), 2)
        hud.put(vis, f"aim[{AIM_NAMES[_aim_sel]}] ({_ax:+.0f},{_ay:+.0f})  step {_aim_step:.0f}"
                     f"   3/4/5 切   方向键 挪   s 存",
                (8, H - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # ---------- 画面中心、亮度、状态
        cv2.drawMarker(vis, (int(cx0), int(cy0)), (0, 255, 0), cv2.MARKER_CROSS, 26, 2)
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(g.mean())
        sat = float((g >= 250).mean() * 100.0)
        if mean < 80:
            verdict, vcol = "太暗：补光或提曝光", (0, 0, 255)
        elif sat > SAT_LIMIT:
            verdict, vcol = "过曝：降到 -7/-8 或挪灯", (0, 0, 255)
        elif GOOD_MEAN[0] <= mean <= GOOD_MEAN[1]:
            verdict, vcol = "光照合适", (0, 255, 0)
        else:
            verdict, vcol = "偏亮/偏暗，可再微调", (0, 255, 255)

        _t_post = (time.time() - _t1) * 1000.0
        hud.put(vis, f"mean {mean:.0f}  sat {sat:.0f}%  exp {cfg['exposure']:.0f} "
                         f"bri {cfg['brightness']:.0f} gain {cfg['gain']:.0f} "
                         f"awb {cfg['auto_wb']:.0f}  fps {fps:.1f}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        hud.put(vis, f"{verdict}   物料 {n_mat}  盘 {n_dial}   "
                         f"{'冻结' if frozen else '实时'}   {'静态图' if static is not None else ''}",
                    (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, vcol, 2)
        if mat_model is not None:
            hud.put(vis, f"model: {mat_cands[mat_idx].name}", (8, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        hud.put(vis, f"推理 {_t_infer:.0f}ms 后处理 {_t_post:.0f}ms "
                     f"读帧 {_t_cam:.0f}ms 显示 {_t_show:.0f}ms", (8, 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        hud.put(vis, "e/E 曝光  b/B 亮度  g/G 增益  [ ] 软件曝光微调  w 白平衡  1/2 开关  m 换模型  空格 冻结  s 存  q 退",
                    (8, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if args.once:
            cv2.imwrite(args.out, vis)
            print(f"已存 {args.out}  物料 {n_mat}  盘 {n_dial}  mean {mean:.0f}  sat {sat:.0f}%")
            break
        if args.serve:
            from mjpeg import push
            push(vis)
        from disp import note_no_display, show
        note_no_display()
        if __import__("disp").can_display():
            _ts0 = time.time()
            cv2.imshow("site_tune  (s=save, q=quit)", vis)
            _t_show = (time.time() - _ts0) * 1000.0
            k = cv2.waitKey(1) & 0xFF        # 一帧只能有一次 waitKey，否则会吞按键
        else:
            _t_show = 0.0
            k = 255
        if k in (ord("q"), 27):
            break
        elif k == ord("]"):
            cfg["soft_gain"] = round(min(2.5, float(cfg.get("soft_gain", 1.0)) + 0.05), 3)
            print(f"  软件曝光 ×{cfg['soft_gain']:.2f}")
        elif k == ord("3"):
            _aim_sel = "color"
            print("  调：抓料偏移")
        elif k == ord("4"):
            _aim_sel = "ring"
            print("  调：找靶偏移")
        elif k == ord("5"):
            _aim_sel = "onring"
            print("  调：靶上料偏移")
        elif k in (ord(","), ord(".")):
            _aim_step = 1.0 if k == ord(",") else (_aim_step * 2 if _aim_step < 20 else 20.0) \
                if k == ord(".") else _aim_step
            if k == ord("."):
                _aim_step = min(20.0, max(1.0, _aim_step))
            else:
                _aim_step = max(1.0, _aim_step / 2)
            print(f"  瞄准步长 {_aim_step:.0f}px")
        elif k in (81, 2424832, 82, 2490368, 83, 2555904, 84, 2621440):
            _dx, _dy = cfg["aim"][_aim_sel]
            if k in (81, 2424832):
                _dx -= _aim_step
            elif k in (83, 2555904):
                _dx += _aim_step
            elif k in (82, 2490368):
                _dy -= _aim_step
            else:
                _dy += _aim_step
            cfg["aim"][_aim_sel] = [round(_dx, 1), round(_dy, 1)]
            print(f"  {AIM_NAMES[_aim_sel]} 偏移 ({_dx:+.0f}, {_dy:+.0f})")
        elif k == ord("["):
            cfg["soft_gain"] = round(max(0.4, float(cfg.get("soft_gain", 1.0)) - 0.05), 3)
            print(f"  软件曝光 ×{cfg['soft_gain']:.2f}")
        elif k == ord("\\"):
            cfg["soft_gain"] = 1.0
            print("  软件曝光复位 ×1.00")
        elif k == ord("s"):
            save_cfg()
            cv2.imwrite(args.out, vis)
        elif k == 32:
            frozen = not frozen
        elif k == ord("m") and len(mat_cands) > 1:
            mat_idx = (mat_idx + 1) % len(mat_cands)
            try:
                mat_model = load_model(str(mat_cands[mat_idx]))
                use_mat = True
                print(f"  物料模型 → {mat_cands[mat_idx].name}（类别 {list(mat_model.names.values())}）")
            except Exception as e:
                print("  切换失败：", e)
        elif k == ord("1") and mat_model is not None:
            use_mat = not use_mat
            print("  物料检测", "开" if use_mat else "关")
        elif k == ord("2") and dial_model is not None:
            use_dial = not use_dial
            print("  号码盘检测", "开" if use_dial else "关")
        elif cap is not None:
            # e / - 变暗；E / = 变亮。加 -/= 是因为个别键盘下 Shift 不被
            # OpenCV 收到，e 与 E 会报成同一个键码（101），两个键都变暗。
            if k in (ord("e"), ord("E"), ord("-"), ord("_"), ord("="), ord("+")):
                _force_manual_exposure(cap)
                step = _exp_step(cfg["exposure"])
                darker = k in (ord("e"), ord("-"), ord("_"))
                # 两套坐标系要分开夹：
                #   Windows(DSHOW)：曝光是 −13~0 的负整数，越负越暗
                #   Linux(V4L2)   ：曝光是 0~上万的正整数（100µs 单位），越小越暗
                # 先前一律 max(0.0, ...)，把 Windows 的 −7.5 夹成 0，于是按 e 反而
                # 跳到最亮，再也降不下来。
                cur = float(cfg["exposure"])
                if darker:
                    floor = -13.0 if cur < 0 else 0.0
                    cfg["exposure"] = max(floor, cur - step)
                else:
                    ceil = 0.0 if cur <= 0 else 1e9
                    cfg["exposure"] = min(ceil, cur + step)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(cfg["exposure"]))
                got = cap.get(cv2.CAP_PROP_EXPOSURE)
                arrow = "暗" if darker else "亮"
                print(f"  曝光{arrow} 设 {cfg['exposure']:.0f} → 回读 {got:.0f} "
                      f"步长 {step:.1f}（键码 {k}）")
            elif k == ord("b"):
                cfg["brightness"] = max(0.0, cfg["brightness"] - 5.0)
                cap.set(cv2.CAP_PROP_BRIGHTNESS, cfg["brightness"])
            elif k == ord("B"):
                cfg["brightness"] = min(255.0, cfg["brightness"] + 5.0)
                cap.set(cv2.CAP_PROP_BRIGHTNESS, cfg["brightness"])
            elif k == ord("g"):
                cfg["gain"] = max(0.0, cfg["gain"] - 10.0)
                cap.set(cv2.CAP_PROP_GAIN, cfg["gain"])
            elif k == ord("G"):
                cfg["gain"] = min(255.0, cfg["gain"] + 10.0)
                cap.set(cv2.CAP_PROP_GAIN, cfg["gain"])
            elif k == ord("w"):
                cfg["auto_wb"] = 0.0 if cfg["auto_wb"] else 1.0
                cap.set(cv2.CAP_PROP_AUTO_WB, cfg["auto_wb"])
                print(f"  自动白平衡 {'开' if cfg['auto_wb'] else '关'}")

    if cap is not None:
        # 这里**故意不用** cap.get() 覆盖 exposure/brightness/gain。
        # 驱动对不支持的档位会回一个旧值（实测设 -8 回读 -6），一旦覆盖，
        # 用户调好的值就被冲掉——这正是"保存不了"的来源。
        cfg["cam"] = cam_id
        if W and H:
            cfg["res"] = f"{W}x{H}"
        cap.release()
    save_cfg()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
