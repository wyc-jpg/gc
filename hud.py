# -*- coding: utf-8 -*-
"""
hud.py —— 屏上写字：有中文字体就写中文，没有就退英文缩写

为什么不能直接用 cv2.putText：
    它用的是 Hershey 矢量字体，**根本不含汉字**，在板子上满屏 "?"（实测）。
    要出中文，只能把字用 TTF 字体渲染成图片再贴上去——即 Pillow 的 ImageDraw。

三级回退：
    ① Pillow + 中文字体（Windows 的 msyh，Ubuntu 的 Noto/文泉驿）→ 真中文
    ② 找不到字体 → 中文换英文缩写（上一版的做法）→ 至少能读
    ③ 连 Pillow 都没有 → 同上，且不去尝试

用法与 cv2.putText 同形：
    import hud
    hud.put(img, "浅蓝 0.93", (10, 30), scale=0.6, color=(0,255,255), thickness=2)
    hud.has_cjk()      # 当前是否真能写中文
"""

from __future__ import annotations

import glob
import os
import re

import cv2
import numpy as np

# ---------------------------------------------------------------- 词表（回退用）
_WORDS = [
    ("未认出停车区", "NO-ZONE"),
    ("物料检测", "MAT"),
    ("号码盘检测", "DIAL"),
    ("号码盘", "DIAL"),
    ("软件曝光微调", "soft-exp"),
    ("软件曝光", "soft-exp"),
    ("自动白平衡", "AWB"),
    ("白平衡", "AWB"),
    ("物料", "obj"),
    ("号码", "num"),
    ("推理", "infer"),
    ("曝光", "exp"),
    ("亮度", "bri"),
    ("增益", "gain"),
    ("换模型", "model"),
    ("冻结", "freeze"),
    ("开关", "on/off"),
    ("空格", "space"),
    ("过曝?", "OVEREXP?"),
    ("过曝", "OVEREXP"),
    ("占用·", "occupied-"),
    ("浅蓝", "lblu"),
    ("红", "red"),
    ("黄", "yel"),
    ("蓝", "blue"),
    ("绿", "grn"),
    ("黑", "blk"),
    ("圈", "mark"),
    ("盘", "dial"),
    ("号", "#"),
    ("光照合适", "light OK"),
    ("偏亮/偏暗，可再微调", "too bright/dark"),
    ("实时", "live"),
    ("静态图", "still"),
    ("已对准", "ALIGNED"),
    ("未对准", "NOT ALIGNED"),
    ("锁定", "LOCK"),
    ("太暗", "dark"),
    ("太亮", "bright"),
    ("存", "save"),
    ("退", "quit"),
    ("：", ":"),
    ("，", ", "),
    ("。", "."),
    ("（", "("),
    ("）", ")"),
    ("≈", "~"),
    ("·", "-"),
]

_CJK = re.compile(r"[\u4e00-\u9fff]+")

# ---------------------------------------------------------------- 字体查找
_FONT_CANDIDATES = [
    # Linux（车机/板子常见）
    "/usr/share/fonts/**/NotoSansCJK*Regular*.ttc",
    "/usr/share/fonts/**/NotoSansCJK*.ttc",
    "/usr/share/fonts/**/NotoSansMonoCJK*.ttc",
    "/usr/share/fonts/**/wqy-zenhei*.ttc",
    "/usr/share/fonts/**/wqy-microhei*.ttc",
    "/usr/share/fonts/**/DroidSansFallback*.ttf",
    "/usr/share/fonts/**/*SimHei*.ttf",
    "/usr/share/fonts/**/*simhei*.ttf",
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
]

_PATCH_CACHE = {}
_CACHE_MAX = 400

_font_path = None
_font_cache = {}
_tried = False


def _find_font():
    global _font_path, _tried
    if _tried:
        return _font_path
    _tried = True
    for pat in _FONT_CANDIDATES:
        if any(ch in pat for ch in "*?"):
            hits = sorted(glob.glob(pat, recursive=True))
        else:
            hits = [pat] if os.path.exists(pat) else []
        for h in hits:
            if os.path.getsize(h) > 100_000:      # 太小的多半不是完整字体
                _font_path = h
                return _font_path
    return None


def _load_font(size):
    key = int(size)
    if key in _font_cache:
        return _font_cache[key]
    try:
        from PIL import ImageFont
    except Exception:
        _font_cache[key] = None
        return None
    p = _find_font()
    if p is None:
        _font_cache[key] = None
        return None
    try:
        f = ImageFont.truetype(p, key)
    except Exception:
        f = None
    _font_cache[key] = f
    return f


def has_cjk():
    """当前环境能否真写出汉字。"""
    return _load_font(20) is not None


def font_name():
    p = _find_font()
    return os.path.basename(p) if p else "(无中文字体)"


# ---------------------------------------------------------------- 两套实现
def to_ascii(text):
    """中文换英文缩写；残余汉字逐个退成 ?。"""
    s = str(text)
    for zh, en in _WORDS:
        s = s.replace(zh, en)
    return _CJK.sub(lambda m: "?" * len(m.group(0)), s)


def _render_patch(s, f, size, color, thickness):
    """把一段文字渲染成 (BGRA 数组, alpha, pad, w, h)。"""
    from PIL import Image, ImageDraw

    try:
        l, tp, r, b = f.getbbox(s)
    except Exception:
        l, tp, r, b = 0, 0, size * max(1, len(s)), size
    tw, th = max(1, r - l), max(1, b - tp)

    pad = max(2, int(thickness) + 1)
    pw, ph = tw + pad * 2, th + pad * 2

    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    rgb = (int(color[2]), int(color[1]), int(color[0]), 255)     # BGR → RGB
    draw.text((pad - l, pad - tp), s, font=f, fill=rgb,
              stroke_width=max(0, thickness - 1),
              stroke_fill=(rgb[0], rgb[1], rgb[2], 255))

    pa = np.array(patch)
    pbgr = pa[:, :, [2, 1, 0]].astype(np.float32)
    alpha = (pa[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    return pbgr, alpha, pad, pw, ph


def _put_cjk(img, text, org, scale, color, thickness):
    """用 Pillow 渲染真中文，贴回 OpenCV 图。

    两处要紧：
      ① 只处理文字周围的小块，不整幅图来回转（整图转换在 ARM 上每行几十毫秒）；
      ② 先把文字渲染成一张透明小图，再按 alpha 混到原图上——这样不必推算
         "基线/上升高度"的对位，坐标不会错。
    """
    from PIL import Image, ImageDraw

    size = max(10, int(round(28 * scale / 0.6)))
    f = _load_font(size)
    if f is None:
        return
    s = str(text)

    # 同样的字、同样大小与颜色，只渲染一次；之后直接取缓存
    key = (s, size, int(color[0]), int(color[1]), int(color[2]), int(thickness))
    cached = _PATCH_CACHE.get(key)
    if cached is None:
        cached = _render_patch(s, f, size, color, thickness)
        if cached is None:
            return
        if len(_PATCH_CACHE) > _CACHE_MAX:
            _PATCH_CACHE.clear()
        _PATCH_CACHE[key] = cached
    pbgr, alpha, pad, pw, ph = cached
    # 贴的位置：x 从 org[0] 起，y 让文字底边落在 org[1]（与 cv2.putText 的基线相近）
    x0 = int(org[0]) - pad
    y0 = int(org[1]) - size - pad
    H, W = img.shape[:2]

    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + pw), min(H, y0 + ph)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    w_, h_ = dx1 - dx0, dy1 - dy0

    pbgr = pbgr[sy0:sy0 + h_, sx0:sx0 + w_]
    alpha = alpha[sy0:sy0 + h_, sx0:sx0 + w_]
    roi = img[dy0:dy1, dx0:dx1].astype(np.float32)
    img[dy0:dy1, dx0:dx1] = np.clip(roi * (1.0 - alpha) + pbgr * alpha, 0, 255).astype(np.uint8)


def put(img, text, org, font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.6,
        color=(0, 255, 255), thickness=2, line_type=cv2.LINE_AA):
    """与 cv2.putText 同形的入口：能写中文就写中文，否则转 ASCII。"""
    if has_cjk():
        try:
            _put_cjk(img, text, org, scale, color, thickness)
            return
        except Exception:
            pass
    cv2.putText(img, to_ascii(text), org, font, scale, color, thickness, line_type)
