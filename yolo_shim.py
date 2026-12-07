# -*- coding: utf-8 -*-
"""
yolo_shim.py —— 轻量推理后端：有 ultralytics 就用它，没有就用 onnxruntime

为什么需要这个：
    Orange Pi 这类板子上装 ultralytics 会连带拉 torch（几百 MB，ARM 上很慢），
    而部署只需要"跑推理"这一件事。ONNX Runtime 只依赖 numpy，几十 MB 即够。

用法（对现有代码透明）：
    from yolo_shim import load_model
    model = load_model("best_top.pt")        # 同目录有 .onnx 且装了 ort → 自动走 onnx
    r = model.predict(img, imgsz=640, conf=0.5, verbose=False)[0]
    for b in r.boxes:
        x0, y0, x1, y1 = b.xyxy[0].tolist()
        conf = float(b.conf[0]); cls = int(b.cls[0])
    model.names        # {0: 'topface', 1: 'mark'}

行为与原 ultralytics 的差别：
    ① 只实现 predict 的检测分支（够本工程用）；
    ② agnostic_nms 等多余参数会被忽略；
    ③ .onnx 走自写的前后处理，letterbox + NMS 与 ultralytics 同源算法。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ------------------------------------------------------------------ 结果容器
class _Box:
    __slots__ = ("xyxy", "conf", "cls")

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray([xyxy], dtype=np.float32)   # 保持 [ [x0,y0,x1,y1] ]
        self.conf = np.asarray([conf], dtype=np.float32)
        self.cls = np.asarray([cls], dtype=np.float32)


class _Result:
    __slots__ = ("boxes", "names")

    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


# ------------------------------------------------------------------ ONNX 后端
class OnnxYOLO:
    """只依赖 onnxruntime 的最小 YOLO 检测器。"""

    def __init__(self, onnx_path, names=None):
        import onnxruntime as ort

        self.path = str(onnx_path)
        # 线程数取 CPU 核数（上限 4）；并开全部图优化。ARM 上这两项常有成倍差别。
        so = ort.SessionOptions()
        try:
            import os
            so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        except Exception:
            pass
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(self.path, sess_options=so,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.names = names or {}

    # ---- letterbox：等比缩放到 imgsz，四周补灰，与 ultralytics 一致
    @staticmethod
    def _letterbox(img, imgsz=640):
        h, w = img.shape[:2]
        r = min(imgsz / w, imgsz / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        dx, dy = (imgsz - nw) // 2, (imgsz - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, r, dx, dy

    @staticmethod
    def _nms(boxes, scores, thr=0.45):
        if len(boxes) == 0:
            return []
        idx = scores.argsort()[::-1]
        keep = []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        while idx.size:
            i = idx[0]
            keep.append(int(i))
            if idx.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[idx[1:]])
            yy1 = np.maximum(y1[i], y1[idx[1:]])
            xx2 = np.minimum(x2[i], x2[idx[1:]])
            yy2 = np.minimum(y2[i], y2[idx[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[idx[1:]] - inter + 1e-9)
            idx = idx[1:][iou <= thr]
        return keep

    def predict(self, img, imgsz=640, conf=0.25, verbose=False, **_ignored):
        imgsz = int(imgsz)
        canvas, scale, dx, dy = self._letterbox(img, imgsz)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: blob})[0]

        # YOLO11 输出形状 (1, 4+nc, N)：前四行是 cx,cy,w,h（输入像素坐标），其余是各类分数
        pred = np.squeeze(out, 0).T          # (N, 4+nc)
        if pred.shape[1] <= 4:
            return [_Result([], self.names)]

        cls_scores = pred[:, 4:]
        cls_ids = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(pred)), cls_ids]
        m = scores >= conf
        if not m.any():
            return [_Result([], self.names)]

        pred, scores, cls_ids = pred[m], scores[m], cls_ids[m]
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

        keep = self._nms(boxes, scores, 0.45)
        H, W = img.shape[:2]
        res = []
        for i in keep:
            b = boxes[i].copy()
            b[[0, 2]] = (b[[0, 2]] - dx) / scale
            b[[1, 3]] = (b[[1, 3]] - dy) / scale
            b[[0, 2]] = np.clip(b[[0, 2]], 0, W - 1)
            b[[1, 3]] = np.clip(b[[1, 3]], 0, H - 1)
            res.append(_Box(b, float(scores[i]), int(cls_ids[i])))
        return [_Result(res, self.names)]


# ---------------------------------------------------------------- 板子后端
class NativeYOLO:
    """包一层板子自带的 yolo_backend.Detector，让它长得像 ultralytics 的 YOLO。

    为何要这层：板子上 yolo_backend 已支持 NPU（.om + pyACL），实测 20 多帧；
    而本工程上层代码是按 ultralytics 的接口写的（.predict()[0].boxes）。
    这里把 [(x0,y0,x1,y1,conf,cls)] 转成 _Box 列表，上层一字不改即可用上 NPU。
    """

    def __init__(self, model_path, names=None, backend=None, imgsz=640, conf=0.5):
        import yolo_backend  # 板子上自带的

        self.path = str(model_path)
        self.imgsz_default = int(imgsz)
        self.conf = float(conf)
        self.names = names or {}

        base = Path(model_path).with_suffix("")
        cand = []
        if backend:
            cand.append(backend)
        self.om_path = None
        for p in (base.with_suffix(".om"), Path(model_path).parent.parent / (base.name + ".om")):
            if p.exists():
                self.om_path = p
                break
        if self.om_path is not None:
            cand.append("om")
        cand += ["onnx", "cvdnn"]

        # 各后端要喂对应格式的文件：om→.om，onnx/cvdnn→.onnx。
        # 先前一律传 .pt，害得 onnx 后端拿 .pt 当 protobuf 解析而失败，
        # 号码盘模型因此退回 CPU（实测 184 ms）。
        onnx_path = base.with_suffix(".onnx")
        if not onnx_path.exists():
            onnx_path = Path(model_path).parent.parent / (base.name + ".onnx")

        self.det = None
        last = None
        for b in cand:
            if b == "om":
                if self.om_path is None:
                    continue
                model = str(self.om_path)
            else:
                if not onnx_path.exists():
                    continue
                model = str(onnx_path)
            try:
                self.det = yolo_backend.Detector(backend=b, model=model,
                                                 imgsz=self.imgsz_default,
                                                 conf=self.conf)
                self.backend = b
                break
            except BaseException as e:      # om 后端可能直接 SystemExit
                last = e
                self.det = None
                print(f"[shim] 后端 {b} 起不来：{e}")
        if self.det is None:
            raise RuntimeError(f"板子后端都起不来：{last}")

    def predict(self, img, imgsz=640, conf=None, verbose=False, **_ignored):
        if conf is not None:
            self.det.conf = float(conf)
        if int(imgsz) != self.det.imgsz:
            self.det.imgsz = int(imgsz)
        try:
            dets = self.det.predict_cls(img)
        except Exception:
            dets = []
        boxes = []
        for d in dets:
            if len(d) == 6:
                x0, y0, x1, y1, cf, cid = d
            else:
                x0, y0, x1, y1, cf = d
                cid = 0
            boxes.append(_Box([x0, y0, x1, y1], float(cf), int(cid)))
        return [_Result(boxes, self.names)]

    def close(self):
        try:
            self.det.close()
        except Exception:
            pass


# ------------------------------------------------------------------ 统一入口
def _onnx_names(onnx_path):
    """从同目录的 .pt 或旁挂的 names 文件读类别名；读不到就留空。"""
    onnx_path = Path(onnx_path)
    txt = onnx_path.with_suffix(".names")
    if txt.exists():
        lines = [l.strip() for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {i: n for i, n in enumerate(lines)}
    return {}


def _has_ultralytics():
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def _has_onnxruntime():
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def load_model(weights, names=None):
    """按可用性挑后端：优先 ultralytics（.pt），其次 onnxruntime（.onnx）。

    参数 weights 可以给 .pt 或 .onnx；若给 .pt 且本机有 ort 与同名 .onnx，
    则自动改用 .onnx（更快）。
    """
    w = Path(weights)
    onnx = w.with_suffix(".onnx")

    if _has_ultralytics():
        from ultralytics import YOLO
        # 有 ultralytics：优先 onnx（若本机装了 ort），否则用它自己的 pt
        if onnx.exists() and _has_onnxruntime():
            return YOLO(str(onnx))
        return YOLO(str(w if w.suffix == ".pt" else onnx))

    # 板子路线：有 yolo_backend（且能起 om/onnx）就走它，能上 NPU
    try:
        import yolo_backend  # noqa: F401
        nm = names
        if nm is None:
            nm = _onnx_names(w.with_suffix(".onnx")) if w.with_suffix(".onnx").exists() else {}
        return NativeYOLO(w, names=nm)
    except Exception as _e:
        pass

    if _has_onnxruntime():
        target = onnx if onnx.exists() else w
        if target.suffix != ".onnx":
            raise RuntimeError(
                f"本机没有 ultralytics，只能用 .onnx；但没找到 {onnx.name}"
            )
        # 类别名：优先用外面传进来的
        nm = names
        if nm is None:
            nm = _onnx_names(target)
            if not nm and w.with_suffix(".pt").exists():
                try:
                    from ultralytics import YOLO  # 不会走到这里，纯粹保险
                    nm = YOLO(str(w.with_suffix(".pt"))).names
                except Exception:
                    nm = {}
        return OnnxYOLO(target, names=nm)

    raise RuntimeError(
        "既没有 ultralytics，也没有 onnxruntime，无法加载模型"
    )
