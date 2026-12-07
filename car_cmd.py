# -*- coding: utf-8 -*-
"""
car_cmd.py —— 读小车下发的串口指令（也支持控制台手敲，便于本机测试）

协议：
    <<color 1>> ~ <<color 6>>   指定物料颜色（1红 2黄 3蓝 4绿 5黑 6浅蓝）
    <<color 0>>                 停止
    <<ring 1>>  ~ <<ring 3>>    指定第 N 号靶
    <<ring 0>>                  停止

用法：
    from car_cmd import CmdReader
    cmds = CmdReader(com="COM5")        # 串口
    cmds = CmdReader(stdin=True)        # 控制台手敲（无串口时最方便）
    for kind, val in cmds.poll():
        ...

两种来源都没有时（com=None 且 stdin=False），poll() 永远返回空，不影响原逻辑。
"""

import re
import sys
import threading

CMD_RE = re.compile(r"<<\s*(color|ring)\s*([0-6])\s*>>", re.IGNORECASE)
BPS_RE = re.compile(r"<<\s*BPS\s*>>", re.IGNORECASE)
LINE_RE = re.compile(r"(?:<<\s*)?(color|ring)\s+([0-6])(?:\s*>>)?", re.IGNORECASE)


class CmdReader:
    def __init__(self, com=None, baud=115200, stdin=False):
        self.ser = None
        self.buf = b""
        self.queue = []
        self.lock = threading.Lock()

        if com:
            try:
                import serial
                self.ser = serial.Serial(com, int(baud), timeout=0.01)
                print(f"指令串口：{com} @ {baud}")
            except Exception as e:
                print(f"指令串口打不开：{e}（改用控制台输入）")
                stdin = True

        if stdin and self.ser is None:
            print("指令输入：在此窗口敲 color 1 / ring 2 / color 0 回车，即可切换目标")
            threading.Thread(target=self._stdin_loop, daemon=True).start()

    # ---------------- 控制台
    def _stdin_loop(self):
        for line in sys.stdin:
            m = LINE_RE.search(line.strip())
            if m:
                with self.lock:
                    self.queue.append((m.group(1).lower(), int(m.group(2))))
            elif line.strip():
                print("  认不出，应形如：color 1 / ring 2 / color 0")

    # ---------------- 串口
    def _read_serial(self):
        try:
            n = self.ser.in_waiting
            if n:
                self.buf += self.ser.read(n)
        except Exception:
            return
        text = self.buf.decode("ascii", "ignore")
        while True:
            mb = BPS_RE.search(text)
            mc = CMD_RE.search(text)
            if mb is not None and (mc is None or mb.start() < mc.start()):
                with self.lock:
                    self.queue.append(("bps", 0))
                cut = len(text[:mb.end()].encode("ascii", "ignore"))
                self.buf = self.buf[cut:]
                text = self.buf.decode("ascii", "ignore")
                continue
            m = mc
            if not m:
                if len(self.buf) > 4096:
                    self.buf = self.buf[-512:]
                break
            with self.lock:
                self.queue.append((m.group(1).lower(), int(m.group(2))))
            cut = len(text[:m.end()].encode("ascii", "ignore"))
            self.buf = self.buf[cut:]
            text = self.buf.decode("ascii", "ignore")

    def poll(self):
        """返回自上次以来收到的新指令列表 [(kind, value), ...]。"""
        if self.ser is not None:
            self._read_serial()
        with self.lock:
            out, self.queue = self.queue, []
        return out

    def close(self):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass


def candidate_ports():
    """列出可能存在的串口：Linux 的 ttyUSB*/ttyACM*，Windows 的 COM1~COM12。"""
    import glob
    out = []
    out += sorted(glob.glob("/dev/ttyUSB*"))
    out += sorted(glob.glob("/dev/ttyACM*"))
    if not out:
        out += [f"COM{i}" for i in range(1, 13)]
    return out


def scan_ports(baud=115200):
    """逐个试着打开，返回第一个能开的串口名；都开不了返回 None。

    注意：只验证能打开，不会去读数据——所以若机器上另接了别的串口设备，
    可能选错。故优先用配置里记住的那个，扫到的是兜底。
    """
    try:
        import serial
    except Exception:
        return None
    for p in candidate_ports():
        try:
            s = serial.Serial(p, int(baud), timeout=0.05)
            s.close()
            return p
        except Exception:
            continue
    return None
