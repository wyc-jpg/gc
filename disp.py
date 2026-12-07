# -*- coding: utf-8 -*-
"""
disp.py —— 有屏幕就弹窗，没屏幕就存图

板子多半是通过 ssh 连的，没有 X 服务器，cv2.imshow 会直接 abort
（Qt 报 "could not connect to display"），整个程序跟着崩。故统一走这一层。

用法：
    from disp import can_display, show, note_no_display
    if can_display():
        show("win", img)
    else:
        # 已由 show() 自动存到 _headless.jpg
"""

import os

import cv2

_HEADLESS_PATH = "_headless.jpg"
_warned = False


def can_display():
    """判断能否弹窗：Linux 下要看 DISPLAY 是否设置。"""
    if os.name == "nt":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def note_no_display():
    global _warned
    if not _warned and not can_display():
        print("没有图形界面（未设置 DISPLAY），改为把画面存成 _headless.jpg；"
              "按 Ctrl+C 或 q 退出")
        _warned = True


def show(win, img, path=_HEADLESS_PATH):
    """弹窗；不能弹就存图。返回 True 表示弹出了窗口。"""
    if can_display():
        try:
            cv2.imshow(win, img)
            return True
        except Exception:
            pass
    try:
        cv2.imwrite(path, img)
    except Exception:
        pass
    return False
