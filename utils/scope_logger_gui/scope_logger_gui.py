#!/usr/bin/env python3
"""
Scope Logger GUI  -  live logger for the GW Instek GDS-2302A + Aurora lever
===========================================================================

One file, standard-library Python only (tkinter). Nothing to pip install.

    python scope_logger_gui.py          # normal use
    python scope_logger_gui.py --sim    # fake scope, to try it with nothing plugged in

How it reads the scope (same as utils/scope_logger.py and scope_logger_web.html):
sends :ACQuire<n>:MEMory?, decodes the int16 big-endian waveform block and logs
the host-computed mean (Vertical Scale / 25 codes per division). This bypasses
the 2-decimal rounding of :MEASure:MEAN?.

Ways to reach the scope, tried in this order by "Auto-detect":
  * COM port (Windows: needs the GW Instek USB driver once; the scope then shows
    up as "COMx"). Uses pyserial if it happens to be installed, otherwise talks to
    the port directly through the Windows API (ctypes) - no install needed.
  * /dev/tty.usbmodem* / /dev/ttyACM* (Mac / Linux serial).
  * Raw USB via pyusb, only if pyusb is installed (what the Mac script used).
On the scope: Utility -> I/O -> USB Device Port must be set to "Computer".

CSV columns (first four identical to scope_logger.py, so old notebooks still read it):
  elapsed_s, timestamp, ch1_MEAN_V, ch2_MEAN_V, force_mN | displacement_um,
  [stress_kPa | strain_pct], event
Calibration defaults are the ORIGINAL ones: force 56.7 mN/V, length 413 um/V
(0.4130 mm/V). Calibrated value = (V - zero) * gain; "Zero" sets the zero to the
current reading.
"""

import array
import bisect
import csv
import ctypes
import glob
import json
import math
import os
import queue
import random
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_TITLE = 'Scope Logger'
VERSION = '1.0'

# ----------------------------------------------------------------------------------
# Calibration (ORIGINAL weights)
# ----------------------------------------------------------------------------------
ORIGINAL_FORCE_MN_PER_V = 56.7       # Aurora Force Out, 1x gain
ORIGINAL_LENGTH_UM_PER_V = 413.0     # Aurora Length Out, 0.4130 mm/V (dial calibration; signal up = longer)

CODES_PER_DIV = 25                   # GDS-2000A: 25 ADC codes per vertical division
GW_VID, GW_PID = 0x2184, 0x0013
BAUD = 115200

SETTINGS_PATH = os.path.join(os.path.expanduser('~'), '.scope_logger_gui.json')
LIVE_BUFFER_MAX = 200_000            # samples kept for the live (not recording) view
MAX_CONSECUTIVE_ERRORS = 10          # then the scope is treated as disconnected

MODE_FORCE, MODE_LENGTH = 'force', 'length'
EV_ON, EV_OFF = 'stim_on', 'stim_off'


# ----------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ----------------------------------------------------------------------------------
class BlockError(ValueError):
    pass


def parse_block(buf):
    """Parse a :ACQuire<n>:MEMory? reply.

    Returns None while the reply is still incomplete, else (mean_volts, vscale, n).
    Raises BlockError on a malformed reply.
    Format: ASCII header "Key,Value;Key,Value;..." then IEEE-488.2 block
    '#' N <N digits = byte count> <int16 big-endian samples>.
    """
    # The block marker is the first '#' that follows a real header (one that has
    # "Vertical Scale"); a '#' in stale bytes left over from an earlier reply is skipped.
    pos = 0
    while True:
        hash_idx = buf.find(b'#', pos)
        if hash_idx < 0 or hash_idx + 1 >= len(buf):
            return None
        if b'Vertical Scale' in buf[:hash_idx]:
            break
        pos = hash_idx + 1
    nd = buf[hash_idx + 1] - 48
    if not 1 <= nd <= 9:
        raise BlockError('bad block header after "#"')
    if hash_idx + 2 + nd > len(buf):
        return None
    digits = bytes(buf[hash_idx + 2:hash_idx + 2 + nd])
    if not digits.isdigit():
        raise BlockError('bad block byte count %r' % digits)
    byte_count = int(digits)
    start = hash_idx + 2 + nd
    if len(buf) < start + byte_count:
        return None
    header = bytes(buf[:hash_idx]).decode('ascii', errors='replace')
    vscale = None
    for entry in header.split(';'):
        if ',' not in entry:
            continue
        k, v = entry.split(',', 1)
        if k.strip() == 'Vertical Scale':
            try:
                vscale = float(v)
            except ValueError:
                raise BlockError('unreadable Vertical Scale %r' % v)
            break
    if vscale is None or not math.isfinite(vscale):
        raise BlockError('Vertical Scale not found in header')
    n = byte_count // 2
    if n == 0:
        raise BlockError('empty data block')
    a = array.array('h')
    a.frombytes(bytes(buf[start:start + 2 * n]))
    if sys.byteorder == 'little':
        a.byteswap()
    return (sum(a) / n) * (vscale / CODES_PER_DIV), vscale, n


def nice_ticks(lo, hi, target=6):
    """Round-number ticks covering [lo, hi]. Returns (ticks, step)."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [], 1.0
    if hi < lo:
        lo, hi = hi, lo
    span = hi - lo
    min_span = max(abs(lo), abs(hi)) * 1e-9      # below this, floats can't resolve ticks
    if 0 < span < min_span:
        mid = (lo + hi) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
        span = hi - lo
    if span <= 0:
        span = abs(lo) * 0.1 or 1.0
        lo, hi = lo - span / 2, hi + span / 2
    raw = span / max(1, target)
    mag = 10 ** math.floor(math.log10(raw))
    r = raw / mag
    step = (1 if r < 1.5 else 2 if r < 3.5 else 5 if r < 7.5 else 10) * mag
    first = math.ceil(lo / step - 1e-9)
    ticks = []
    for k in range(int(first), int(first) + 200):
        t = k * step
        if t > hi + step * 1e-9:
            break
        ticks.append(0.0 if abs(t) < step * 1e-9 else t)
    if len(ticks) < 2 and target < 40:
        return nice_ticks(lo, hi, target * 2)
    return ticks, step


def fmt_tick(v, step):
    d = max(0, -int(math.floor(math.log10(step) + 1e-9)))
    return '%.*f' % (d, v)


def decimate(ts, vs, i0, i1, nbins):
    """Min/max-per-bin decimation of ts[i0:i1]/vs[i0:i1] keeping spikes visible."""
    n = i1 - i0
    if n <= 2 * nbins or nbins < 1:
        return ts[i0:i1], vs[i0:i1]
    out_t, out_v = [], []
    per = n / nbins
    for b in range(nbins):
        a = i0 + int(b * per)
        z = i0 + int((b + 1) * per) if b < nbins - 1 else i1
        if z <= a:
            continue
        seg = vs[a:z]
        lo = min(range(len(seg)), key=seg.__getitem__)
        hi = max(range(len(seg)), key=seg.__getitem__)
        for j in sorted({lo, hi}):
            out_t.append(ts[a + j])
            out_v.append(seg[j])
    return out_t, out_v


_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {'COM%d' % i for i in range(1, 10)} | {'LPT%d' % i for i in range(1, 10)}


def clean_filename(name):
    """User text -> safe file name ending in .csv (or '' if nothing usable)."""
    name = (name or '').strip()
    if name.lower().endswith('.csv'):
        name = name[:-4]
    name = _BAD_CHARS.sub('_', name).strip(' .')
    if not name:
        return ''
    if name.split('.')[0].strip().upper() in _RESERVED:
        name = '_' + name
    return name + '.csv'


def default_name():
    return 'scope_log_%s' % datetime.now().strftime('%Y%m%d_%H%M%S')


# ----------------------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------------------
class Recording:
    def __init__(self, channel=2, source='recording'):
        self.t = []          # elapsed seconds
        self.ts = []         # ISO timestamps (strings)
        self.v = []          # volts
        self.channel = channel
        self.events = []     # [row_index, elapsed_s, kind]
        self.source = source
        self.saved = False
        self.autosave_path = None

    def __len__(self):
        return len(self.t)


def calibrated(v, zero, gain):
    return (v - zero) * gain


def second_quantity(mode, q, dims):
    """Stress (kPa = mN/mm^2) from force mN, or strain (%) from displacement um."""
    if not dims:
        return None
    L0, W, T = dims
    if mode == MODE_FORCE:
        return q / (W * T) if W > 0 and T > 0 else None
    return q / (L0 * 1000.0) * 100.0 if L0 > 0 else None


def write_csv(path, rec, mode, zero, gain, dims):
    """Write a recording; first four columns match scope_logger.py."""
    qname = 'force_mN' if mode == MODE_FORCE else 'displacement_um'
    q2name = 'stress_kPa' if mode == MODE_FORCE else 'strain_pct'
    has2 = second_quantity(mode, 1.0, dims) is not None
    ev_by_row = {}
    n = len(rec)
    for _idx, t, kind in rec.events:
        if n:
            # the first sample taken at or after the button press
            r = min(bisect.bisect_left(rec.t, t), n - 1)
            ev_by_row[r] = (ev_by_row[r] + '+' + kind) if r in ev_by_row else kind
    tmp = path + '.tmp'
    try:
        _write_rows(tmp, rec, mode, zero, gain, dims, qname, q2name, has2, ev_by_row, n)
        os.replace(tmp, path)   # atomic: a crash mid-write never leaves half a file
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _write_rows(tmp, rec, mode, zero, gain, dims, qname, q2name, has2, ev_by_row, n):
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        head = ['elapsed_s', 'timestamp', 'ch1_MEAN_V', 'ch2_MEAN_V', qname]
        if has2:
            head.append(q2name)
        head += ['event', 'cal_gain', 'cal_zero_V']
        w.writerow(head)
        cal = ['%.10g' % gain, '%.10g' % zero]
        for i in range(n):
            v = rec.v[i]
            ch1, ch2 = (v, 0.0) if rec.channel == 1 else (0.0, v)
            q = calibrated(v, zero, gain)
            row = ['%.4f' % rec.t[i], rec.ts[i] if i < len(rec.ts) else '',
                   '%.6f' % ch1, '%.6f' % ch2, '%.4f' % q]
            if has2:
                row.append('%.6g' % second_quantity(mode, q, dims))
            row.append(ev_by_row.get(i, ''))
            w.writerow(row + cal)


class LoadError(ValueError):
    pass


def _f(x):
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except (TypeError, ValueError):
        return None


def read_csv(path):
    """Read a CSV written by this app, scope_logger.py or scope_logger_web.html.

    Returns (Recording, info) where info has 'mode', 'zero', 'gain' when the file
    carried a calibrated column (else None)."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    if not rows:
        raise LoadError('the file is empty')
    head = [h.strip() for h in rows[0]]
    low = [h.lower() for h in head]

    def col(*names):
        for nm in names:
            for i, h in enumerate(low):
                if h == nm or h.startswith(nm):
                    return i
        return None

    it = col('elapsed_s', 'elapsed', 'time_s', 'time')
    i1, i2 = col('ch1'), col('ch2')
    if it is None or (i1 is None and i2 is None):
        raise LoadError('needs an "elapsed_s" column and a ch1/ch2 voltage column\n'
                        '(found: %s)' % ', '.join(head))
    its, iev = col('timestamp'), col('event')
    iforce, idisp = col('force_mn'), col('displacement_um')
    igain, izero = col('cal_gain'), col('cal_zero_v')

    data = []
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue
        g = lambda i: r[i] if i is not None and i < len(r) else ''
        t = _f(g(it))
        if t is None:
            continue
        data.append((t, g(its), _f(g(i1)), _f(g(i2)), g(iev).strip(),
                     _f(g(iforce)), _f(g(idisp)), _f(g(igain)), _f(g(izero))))
    if not data:
        raise LoadError('no readable data rows')

    def nonzero(k):
        return sum(1 for d in data if d[k] not in (None, 0.0))
    ch = 2 if (i2 is not None and nonzero(3) >= nonzero(2)) or i1 is None else 1
    k = 3 if ch == 2 else 2
    rec = Recording(channel=ch, source='loaded')
    info = None
    for d in data:
        v = d[k]
        if v is None:
            continue
        idx = len(rec)
        rec.t.append(d[0])
        rec.ts.append(d[1])
        rec.v.append(v)
        for kind in filter(None, d[4].split('+')):
            rec.events.append([idx, d[0], kind])
    if not rec.t:
        raise LoadError('no readable voltages on CH%d' % ch)
    # Data may come unsorted if someone edited it; keep plotting/bisect valid.
    if any(b < a for a, b in zip(rec.t, rec.t[1:])):
        order = sorted(range(len(rec)), key=rec.t.__getitem__)
        remap = {old: new for new, old in enumerate(order)}
        rec.t = [rec.t[i] for i in order]
        rec.ts = [rec.ts[i] for i in order]
        rec.v = [rec.v[i] for i in order]
        rec.events = [[remap[e[0]], e[1], e[2]] for e in rec.events]
    # Calibration: stored explicitly by this app (cal_gain / cal_zero_V); for files
    # without those columns, fit q = (v - zero) * gain over all rows.
    for mode, qi, orig in ((MODE_FORCE, 5, ORIGINAL_FORCE_MN_PER_V), (MODE_LENGTH, 6, ORIGINAL_LENGTH_UM_PER_V)):
        pairs = [(d[k], d[qi]) for d in data if d[k] is not None and d[qi] is not None]
        if not pairs:
            continue
        info = {'mode': mode, 'gain': orig, 'exact': False}
        stored = [(d[7], d[8]) for d in data if d[7] is not None and d[8] is not None and d[7] != 0]
        if stored:
            info['gain'], info['zero'] = stored[0]
            info['exact'] = True
            break
        m = len(pairs)
        mv = sum(p[0] for p in pairs) / m
        mq = sum(p[1] for p in pairs) / m
        sxx = sum((p[0] - mv) ** 2 for p in pairs)
        if sxx > 1e-6 * m:      # enough voltage spread to fit the gain
            gfit = sum((p[0] - mv) * (p[1] - mq) for p in pairs) / sxx
            if abs(gfit) > 1e-9:
                info['gain'] = orig if abs(gfit - orig) <= abs(orig) * 0.005 else gfit
        info['zero'] = mv - mq / info['gain']
        break
    rec.saved = True
    return rec, info


# ----------------------------------------------------------------------------------
# Transports: write(bytes), read(maxbytes, timeout_s) -> bytes, flush_input(), close()
# ----------------------------------------------------------------------------------
class TransportError(IOError):
    pass


class PySerialTransport:
    def __init__(self, port):
        import serial  # optional
        self.name = port
        self.s = serial.Serial(port, BAUD, timeout=0.2, write_timeout=2)
        try:
            self.s.dtr = True
            self.s.rts = True
        except Exception:
            pass

    def write(self, b):
        self.s.write(b)

    def read(self, n, timeout):
        self.s.timeout = max(0.001, timeout)
        first = self.s.read(1)
        if not first:
            return b''
        extra = self.s.in_waiting
        return first + (self.s.read(min(extra, n)) if extra else b'')

    def flush_input(self):
        self.s.reset_input_buffer()

    def close(self):
        try:
            self.s.close()
        except Exception:
            pass


if sys.platform == 'win32':
    from ctypes import wintypes

_c = ctypes


class _DCB(ctypes.Structure):
    _fields_ = [('DCBlength', _c.c_uint32), ('BaudRate', _c.c_uint32), ('flags', _c.c_uint32),
                ('wReserved', _c.c_uint16), ('XonLim', _c.c_uint16), ('XoffLim', _c.c_uint16),
                ('ByteSize', _c.c_ubyte), ('Parity', _c.c_ubyte), ('StopBits', _c.c_ubyte),
                ('XonChar', _c.c_char), ('XoffChar', _c.c_char), ('ErrorChar', _c.c_char),
                ('EofChar', _c.c_char), ('EvtChar', _c.c_char), ('wReserved1', _c.c_uint16)]


class _COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [(nm, _c.c_uint32) for nm in ('ReadIntervalTimeout', 'ReadTotalTimeoutMultiplier',
                                             'ReadTotalTimeoutConstant', 'WriteTotalTimeoutMultiplier',
                                             'WriteTotalTimeoutConstant')]


class Win32SerialTransport:
    """COM port through the Windows API directly (no pyserial needed)."""
    MAXDWORD = 0xFFFFFFFF

    def __init__(self, port):
        self.name = port
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        self.k = k
        H, D, B = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, D, D, ctypes.c_void_p, D, D, H]
        k.CreateFileW.restype = H
        k.ReadFile.argtypes = [H, ctypes.c_void_p, D, ctypes.POINTER(D), ctypes.c_void_p]
        k.ReadFile.restype = B
        k.WriteFile.argtypes = [H, ctypes.c_void_p, D, ctypes.POINTER(D), ctypes.c_void_p]
        k.WriteFile.restype = B
        k.GetCommState.argtypes = [H, ctypes.POINTER(_DCB)]
        k.GetCommState.restype = B
        k.SetCommState.argtypes = [H, ctypes.POINTER(_DCB)]
        k.SetCommState.restype = B
        k.SetCommTimeouts.argtypes = [H, ctypes.POINTER(_COMMTIMEOUTS)]
        k.SetCommTimeouts.restype = B
        k.SetupComm.argtypes = [H, D, D]
        k.SetupComm.restype = B
        k.PurgeComm.argtypes = [H, D]
        k.PurgeComm.restype = B
        k.CloseHandle.argtypes = [H]
        k.CloseHandle.restype = B
        path = port if port.startswith('\\\\.\\') else '\\\\.\\' + port
        GENERIC_RW, OPEN_EXISTING = 0x80000000 | 0x40000000, 3
        h = k.CreateFileW(path, GENERIC_RW, 0, None, OPEN_EXISTING, 0, None)
        if h is None or h == wintypes.HANDLE(-1).value:
            err = ctypes.get_last_error()
            hint = ' (port busy - is another program, e.g. the browser logger, using it?)' if err == 5 else ''
            raise TransportError('cannot open %s: Windows error %d%s' % (port, err, hint))
        self.h = h
        try:
            k.SetupComm(h, 1 << 20, 1 << 12)
            dcb = _DCB()
            dcb.DCBlength = ctypes.sizeof(_DCB)
            if not k.GetCommState(h, ctypes.byref(dcb)):
                raise TransportError('GetCommState failed on %s (error %d)' % (port, ctypes.get_last_error()))
            dcb.BaudRate = BAUD
            dcb.ByteSize, dcb.Parity, dcb.StopBits = 8, 0, 0
            dcb.flags = 1 | (1 << 4) | (1 << 12)   # fBinary, DTR_CONTROL_ENABLE, RTS_CONTROL_ENABLE
            if not k.SetCommState(h, ctypes.byref(dcb)):
                raise TransportError('SetCommState failed on %s (error %d)' % (port, ctypes.get_last_error()))
            self._timeout_ms = None
            self._set_read_timeout(200)
            self.flush_input()
        except BaseException:
            self.close()      # never leave the COM port locked
            raise

    def _set_read_timeout(self, ms):
        ms = max(1, min(int(ms), 60000))
        if ms == self._timeout_ms:
            return
        to = _COMMTIMEOUTS(self.MAXDWORD, self.MAXDWORD, ms, 0, 2000)
        if not self.k.SetCommTimeouts(self.h, ctypes.byref(to)):
            raise TransportError('SetCommTimeouts failed (error %d)' % ctypes.get_last_error())
        self._timeout_ms = ms

    def write(self, b):
        n = wintypes.DWORD(0)
        buf = ctypes.create_string_buffer(b, len(b))
        if not self.k.WriteFile(self.h, buf, len(b), ctypes.byref(n), None) or n.value != len(b):
            raise TransportError('write to %s failed (error %d) - scope unplugged?' % (self.name, ctypes.get_last_error()))

    def read(self, nmax, timeout):
        self._set_read_timeout(timeout * 1000)
        buf = ctypes.create_string_buffer(nmax)
        n = wintypes.DWORD(0)
        if not self.k.ReadFile(self.h, buf, nmax, ctypes.byref(n), None):
            raise TransportError('read from %s failed (error %d) - scope unplugged?' % (self.name, ctypes.get_last_error()))
        return buf.raw[:n.value]

    def flush_input(self):
        self.k.PurgeComm(self.h, 0x0008 | 0x0004)   # PURGE_RXCLEAR | PURGE_TXCLEAR

    def close(self):
        h, self.h = getattr(self, 'h', None), None
        if h:
            self.k.CloseHandle(h)


class PosixSerialTransport:
    def __init__(self, path):
        import termios
        import tty
        self.name = path
        self.termios = termios
        try:
            self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as e:
            raise TransportError('cannot open %s: %s' % (path, e.strerror))
        try:
            tty.setraw(self.fd)
            a = termios.tcgetattr(self.fd)
            a[2] |= termios.CLOCAL | termios.CREAD
            a[4] = a[5] = getattr(termios, 'B%d' % BAUD, termios.B38400)
            termios.tcsetattr(self.fd, termios.TCSANOW, a)
        except termios.error:
            pass   # ptys / some CDC devices ignore line settings; harmless

    def write(self, b):
        import select
        mv = memoryview(b)
        deadline = time.monotonic() + 2
        while mv:
            try:
                k = os.write(self.fd, mv)
                mv = mv[k:]
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise TransportError('write timeout on %s' % self.name)
                select.select([], [self.fd], [], 0.05)
            except OSError as e:
                raise TransportError('write to %s failed: %s' % (self.name, e.strerror))

    def read(self, n, timeout):
        import select
        r, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        if not r:
            return b''
        try:
            data = os.read(self.fd, n)
        except BlockingIOError:
            return b''
        except OSError as e:
            raise TransportError('read from %s failed: %s' % (self.name, e.strerror))
        if not data:
            raise TransportError('%s closed - scope unplugged?' % self.name)
        return data

    def flush_input(self):
        try:
            self.termios.tcflush(self.fd, self.termios.TCIFLUSH)
        except Exception:
            pass
        while self.read(65536, 0):
            pass

    def close(self):
        fd, self.fd = getattr(self, 'fd', None), None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


class PyUSBTransport:
    def __init__(self):
        import usb.core
        import usb.util
        self.usb = usb
        self.name = 'raw USB'
        dev = usb.core.find(idVendor=GW_VID, idProduct=GW_PID)
        if dev is None:
            raise TransportError('scope not found on USB')
        try:
            dev.set_auto_detach_kernel_driver(True)
        except Exception:
            pass
        dev.set_configuration(2)
        intf = dev.get_active_configuration()[(1, 0)]
        d = usb.util.endpoint_direction
        self.ep_out = usb.util.find_descriptor(intf, custom_match=lambda e: d(e.bEndpointAddress) == usb.util.ENDPOINT_OUT)
        self.ep_in = usb.util.find_descriptor(intf, custom_match=lambda e: d(e.bEndpointAddress) == usb.util.ENDPOINT_IN)
        self.dev = dev

    def _timeout(self, e):
        T = getattr(self.usb.core, 'USBTimeoutError', None)
        return (T is not None and isinstance(e, T)) or 'timed out' in str(e).lower() or 'timeout' in str(e).lower()

    def write(self, b):
        try:
            self.ep_out.write(b, timeout=2000)
        except self.usb.core.USBError as e:
            raise TransportError('USB write failed: %s' % e)

    def read(self, n, timeout):
        try:
            return bytes(self.ep_in.read(16384, timeout=max(1, int(timeout * 1000))))
        except self.usb.core.USBError as e:
            if self._timeout(e):
                return b''
            raise TransportError('USB read failed: %s' % e)

    def flush_input(self):
        for _ in range(50):
            if not self.read(16384, 0.02):
                break

    def close(self):
        try:
            self.usb.util.dispose_resources(self.dev)
        except Exception:
            pass


# ----------------------------------------------------------------------------------
# Scope protocol
# ----------------------------------------------------------------------------------
class Scope:
    def __init__(self, transport):
        self.tr = transport
        self.name = transport.name

    def idn(self, timeout=2.0):
        self.tr.flush_input()
        self.tr.write(b'*IDN?\n')
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while b'\n' not in buf:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            buf += self.tr.read(256, min(left, 0.25))
        return bytes(buf).decode(errors='replace').strip().rstrip('\x00').rstrip('<').strip()

    def read_mean(self, channel, timeout=8.0):
        self.tr.flush_input()
        self.tr.write((':ACQuire%d:MEMory?\n' % channel).encode())
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while True:
            r = parse_block(buf)
            if r is not None:
                return r[0]
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError('no waveform from CH%d (%d bytes received). Is CH%d switched on?'
                                   % (channel, len(buf), channel))
            buf += self.tr.read(65536, min(left, 0.5))

    def close(self):
        self.tr.close()


class SimScope:
    """Fake scope: slow first-order response to a 60 s square wave, plus noise."""
    name = 'simulated scope'

    def __init__(self, delay=0.03):
        self.delay = delay
        self.t0 = time.monotonic()
        self.y = 1.25
        self.last = self.t0

    def idn(self, timeout=2.0):
        return 'GW,GDS-2302A,SIMULATED,V1.30'

    def read_mean(self, channel, timeout=8.0):
        time.sleep(self.delay)
        now = time.monotonic()
        target = 1.25 + (0.12 if int((now - self.t0) / 30) % 2 else 0.0) + (0.02 if channel == 1 else 0)
        self.y += (target - self.y) * (1 - math.exp(-(now - self.last) / 6.0))
        self.last = now
        return self.y + random.gauss(0, 0.0015)

    def close(self):
        pass


def list_ports():
    """[(label, kind, address)] candidates, likeliest first."""
    out = []
    try:
        if not _have_pyserial():
            raise ImportError
        from serial.tools import list_ports as lp
        ports = sorted(lp.comports(), key=lambda p: (getattr(p, 'vid', None) != GW_VID, p.device))
        for p in ports:
            tag = 'GW Instek  ' if getattr(p, 'vid', None) == GW_VID else ''
            if 'bluetooth' in (p.description or '').lower() or 'bth' in (getattr(p, 'hwid', '') or '').lower():
                tag = 'Bluetooth  '
            out.append(('%s  (%s%s)' % (p.device, tag, p.description or 'serial'), 'serial', p.device))
    except Exception:
        if sys.platform == 'win32':
            try:
                import winreg
                key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DEVICEMAP\SERIALCOMM')
                i = 0
                names = []
                while True:
                    try:
                        devname, val, _t = winreg.EnumValue(key, i)
                    except OSError:
                        break
                    names.append((val, 'Bluetooth' if 'bth' in str(devname).lower() else 'serial port'))
                    i += 1
                for val, what in sorted(names, key=lambda s: (len(s[0]), s[0])):
                    out.append(('%s  (%s)' % (val, what), 'serial', val))
            except OSError:
                pass
        else:
            pats = (['/dev/cu.usbmodem*', '/dev/cu.usbserial*'] if sys.platform == 'darwin'
                    else ['/dev/ttyACM*', '/dev/ttyUSB*'])
            for pat in pats:
                for p in sorted(glob.glob(pat)):
                    out.append(('%s  (serial port)' % p, 'serial', p))
    try:
        import usb.core
        if usb.core.find(idVendor=GW_VID, idProduct=GW_PID) is not None:
            out.append(('Raw USB (pyusb) - GW Instek scope', 'pyusb', ''))
    except Exception:
        pass
    return out


def _have_pyserial():
    try:
        import serial
        return hasattr(serial, 'Serial')   # not some other package called "serial"
    except Exception:
        return False


def open_scope(kind, address):
    if kind == 'sim':
        return SimScope()
    if kind == 'pyusb':
        return Scope(PyUSBTransport())
    if _have_pyserial():
        return Scope(PySerialTransport(address))
    if sys.platform == 'win32':
        return Scope(Win32SerialTransport(address))
    return Scope(PosixSerialTransport(address))


def looks_like_scope(idn):
    u = idn.upper()
    return 'GW' in u or 'GDS' in u or 'INSTEK' in u


# ----------------------------------------------------------------------------------
# Acquisition thread
# ----------------------------------------------------------------------------------
class Acquirer(threading.Thread):
    def __init__(self, scope, app_state, outq):
        super().__init__(daemon=True)
        self.scope, self.state, self.q = scope, app_state, outq
        self.stop_event = threading.Event()

    def run(self):
        errors = 0
        try:
            while not self.stop_event.is_set():
                t_loop = time.monotonic()
                ch = self.state['channel']
                try:
                    v = self.scope.read_mean(ch)
                    if not math.isfinite(v):
                        raise ValueError('non-finite reading')
                    self.q.put(('sample', self, time.monotonic(), datetime.now().isoformat(timespec='microseconds'), ch, v))
                    errors = 0
                except Exception as e:
                    errors += 1
                    self.q.put(('error', self, '%s: %s' % (type(e).__name__, e)))
                    if isinstance(e, TransportError) or errors >= MAX_CONSECUTIVE_ERRORS:
                        self.q.put(('lost', self, str(e)))
                        return
                    self.stop_event.wait(0.5)
                    continue
                wait = self.state['interval'] - (time.monotonic() - t_loop)
                if wait > 0:
                    self.stop_event.wait(wait)
        finally:
            try:
                self.scope.close()
            except Exception:
                pass


# ----------------------------------------------------------------------------------
# Plot widget (tk Canvas)
# ----------------------------------------------------------------------------------
class Plot:
    ML, MT, MB, MR_AXIS = 72, 26, 46, 78
    COL_V = '#222222'
    COL = {MODE_FORCE: '#c0501f', MODE_LENGTH: '#2a6fbb'}
    COL2 = '#7b3fa0'
    COL_TRACE = '#1f6f8b'
    COL_EVENT = '#d62728'

    def __init__(self, parent, app):
        self.app = app
        s = getattr(app, 'scale', 1.0)
        self.ML, self.MT, self.MB, self.MR_AXIS = int(72 * s), int(26 * s), int(46 * s), int(78 * s)
        self.c = tk.Canvas(parent, bg='white', highlightthickness=0, cursor='crosshair')
        self.manual = None       # (x0, x1, y0, y1) when zoomed, else autoscale
        self.drag = None
        self.geom = None
        self.c.bind('<ButtonPress-1>', self._press)
        self.c.bind('<B1-Motion>', self._motion_drag)
        self.c.bind('<ButtonRelease-1>', self._release)
        self.c.bind('<Double-Button-1>', lambda e: self.reset_zoom())
        self.c.bind('<Button-3>', lambda e: self.reset_zoom())
        self.c.bind('<Button-2>', lambda e: self.reset_zoom())
        self.c.bind('<Motion>', self._hover)
        self.c.bind('<Leave>', lambda e: self.c.delete('hover'))
        self.c.bind('<Configure>', lambda e: self.app.request_redraw())

    def reset_zoom(self):
        self.manual = None
        self.app.request_redraw()

    # -- coordinate transforms --
    def _px(self, t):
        x0, x1, ya, yb, L, R, T, B = self.geom
        return L + (t - x0) / (x1 - x0) * (R - L)

    def _py(self, v):
        x0, x1, ya, yb, L, R, T, B = self.geom
        return B - (v - ya) / (yb - ya) * (B - T)

    def _inv(self, px, py):
        x0, x1, ya, yb, L, R, T, B = self.geom
        return x0 + (px - L) / (R - L) * (x1 - x0), ya + (B - py) / (B - T) * (yb - ya)

    def draw(self):
        c, app = self.c, self.app
        c.delete('all')
        W, H = c.winfo_width(), c.winfo_height()
        if W < 200 or H < 120:
            self.geom = None
            return
        ts, vs, events = app.view_data()
        n_right = 1 + (1 if app.second_axis_label() else 0)
        L, R, T, B = self.ML, W - self.MR_AXIS * n_right - 8, self.MT, H - self.MB

        if self.manual:
            x0, x1, ya, yb = self.manual
        else:
            if ts:
                x0, x1 = ts[0], ts[-1]     # default: the whole run; drag a box to zoom in
            else:
                x0, x1 = 0.0, 10.0
            if x1 - x0 < 1.0:
                x1 = x0 + 1.0
            i0 = bisect.bisect_left(ts, x0)
            i1 = bisect.bisect_right(ts, x1)
            seg = vs[i0:i1]
            if seg:
                lo, hi = min(seg), max(seg)
                pad = max((hi - lo) * 0.08, 0.002)
                ya, yb = lo - pad, hi + pad
            else:
                ya, yb = 0.0, 1.0
        self.geom = (x0, x1, ya, yb, L, R, T, B)

        # frame + x grid
        c.create_rectangle(L, T, R, B, outline='#999999')
        xt, xs = nice_ticks(x0, x1, max(3, int((R - L) / 90)))
        for t in xt:
            px = self._px(t)
            if L - 0.5 <= px <= R + 0.5:
                c.create_line(px, T, px, B, fill='#eeeeee')
                c.create_line(px, B, px, B + 4, fill='#666666')
                c.create_text(px, B + 6, text=fmt_tick(t, xs), anchor='n', fill='#444444', font=app.f_small)
        c.create_text((L + R) / 2, H - 6, text='Time (s)', anchor='s', fill='#333333', font=app.f_label)

        # left axis: raw volts
        yt, ys = nice_ticks(ya, yb, max(3, int((B - T) / 50)))
        for v in yt:
            py = self._py(v)
            if T - 0.5 <= py <= B + 0.5:
                c.create_line(L, py, R, py, fill='#eeeeee')
                c.create_line(L - 4, py, L, py, fill=self.COL_V)
                c.create_text(L - 6, py, text=fmt_tick(v, ys), anchor='e', fill=self.COL_V, font=app.f_small)
        c.create_text(14, (T + B) / 2, text='Scope CH%d (V)' % app.view_channel(), angle=90,
                      fill=self.COL_V, font=app.f_label)

        # right axes: affine relabels of the same volts
        qlabel = app.quantity_label()
        self._right_axis(R, ya, yb, app.to_q, qlabel, self.COL[app.mode], T, B)
        lab2 = app.second_axis_label()
        if lab2:
            self._right_axis(R + self.MR_AXIS, ya, yb, app.to_q2, lab2, self.COL2, T, B)

        # trace
        i0 = max(0, bisect.bisect_left(ts, x0) - 1)
        i1 = min(len(ts), bisect.bisect_right(ts, x1) + 1)
        dt, dv = decimate(ts, vs, i0, i1, int(R - L))
        if len(dt) >= 2:
            pts = []
            for t, v in zip(dt, dv):
                pts.append(self._px(t))
                pts.append(min(max(self._py(v), -1e5), 1e5))
            c.create_line(*pts, fill=self.COL_TRACE, width=1.4)
        elif len(dt) == 1:
            px, py = self._px(dt[0]), self._py(dv[0])
            c.create_oval(px - 2, py - 2, px + 2, py + 2, fill=self.COL_TRACE, outline='')

        # stimulus markers
        for idx, t, kind in events:
            if not (x0 <= t <= x1):
                continue
            px = self._px(t)
            c.create_line(px, T, px, B, fill='#f2b8b8', dash=(4, 3))
            j = min(max(bisect.bisect_left(ts, t), 0), len(ts) - 1) if ts else None
            py = self._py(vs[j]) if j is not None else (T + B) / 2
            py = min(max(py, T + 22), B - 4)
            s = 7
            if kind == EV_ON:
                c.create_polygon(px, py - 3 - 2 * s, px - s, py - 3, px + s, py - 3, fill=self.COL_EVENT, outline='')
                c.create_text(px, py - 6 - 2 * s, text='ON', anchor='s', fill=self.COL_EVENT, font=app.f_small_b)
            else:
                c.create_polygon(px - s, py - 3 - 2 * s, px + s, py - 3 - 2 * s, px, py - 3, fill=self.COL_EVENT, outline='')
                c.create_text(px, py - 6 - 2 * s, text='OFF', anchor='s', fill=self.COL_EVENT, font=app.f_small_b)

        # banner
        if self.manual:
            c.create_text(R - 6, T + 4, text='ZOOMED - press "Full view" (or double-click) to see the whole run', anchor='ne',
                          fill='#888888', font=app.f_small)
        if not ts:
            c.create_text((L + R) / 2, (T + B) / 2, text=app.empty_message(), fill='#999999', font=app.f_label)

    def _right_axis(self, x, ya, yb, f, label, color, T, B):
        c = self.c
        qa, qb = f(ya), f(yb)
        if qa is None or qb is None or qa == qb or not (math.isfinite(qa) and math.isfinite(qb)):
            return
        c.create_line(x, T, x, B, fill=color)
        ticks, step = nice_ticks(min(qa, qb), max(qa, qb), max(3, int((B - T) / 50)))
        for q in ticks:
            v = ya + (q - qa) / (qb - qa) * (yb - ya)
            py = self._py(v)
            if T - 0.5 <= py <= B + 0.5:
                c.create_line(x, py, x + 4, py, fill=color)
                c.create_text(x + 6, py, text=fmt_tick(q, step), anchor='w', fill=color, font=self.app.f_small)
        c.create_text(x + self.MR_AXIS - 12, (T + B) / 2, text=label, angle=270, fill=color, font=self.app.f_label)

    # -- mouse --
    def _inside(self, e):
        if not self.geom:
            return False
        _, _, _, _, L, R, T, B = self.geom
        return L <= e.x <= R and T <= e.y <= B

    def _press(self, e):
        self.drag = (e.x, e.y) if self._inside(e) else None

    def _motion_drag(self, e):
        if not self.drag:
            return
        self.c.delete('zoombox')
        self.c.create_rectangle(self.drag[0], self.drag[1], e.x, e.y, outline='#1f6f8b',
                                dash=(3, 2), width=1.5, tags='zoombox')

    def _release(self, e):
        self.c.delete('zoombox')
        if not self.drag or not self.geom:
            self.drag = None
            return
        (ax, ay), self.drag = self.drag, None
        _, _, _, _, L, R, T, B = self.geom
        bx, by = min(max(e.x, L), R), min(max(e.y, T), B)
        if abs(bx - ax) < 6 or abs(by - ay) < 6:
            return
        t0, v0 = self._inv(min(ax, bx), max(ay, by))
        t1, v1 = self._inv(max(ax, bx), min(ay, by))
        if t1 - t0 > max(1e-6, abs(t1) * 1e-9) and v1 - v0 > max(1e-9, abs(v1) * 1e-9):
            self.manual = (t0, t1, v0, v1)
            self.app.request_redraw()

    def _hover(self, e):
        c = self.c
        c.delete('hover')
        if not self._inside(e) or self.drag:
            return
        ts, vs, _ = self.app.view_data()
        if not ts:
            return
        t, _ = self._inv(e.x, e.y)
        j = bisect.bisect_left(ts, t)
        if j >= len(ts) or (j > 0 and t - ts[j - 1] < ts[j] - t):
            j -= 1
        j = max(0, j)
        px, py = self._px(ts[j]), self._py(vs[j])
        _, _, _, _, L, R, T, B = self.geom
        c.create_line(px, T, px, B, fill='#bbbbbb', tags='hover')
        if T <= py <= B:
            c.create_oval(px - 3, py - 3, px + 3, py + 3, outline=self.COL_TRACE, width=2, tags='hover')
        txt = 't = %.2f s   %.5f V   %s' % (ts[j], vs[j], self.app.readout_text(vs[j]))
        c.create_text(L + 6, T + 4, text=txt, anchor='nw', fill='#333333', font=self.app.f_small, tags='hover')


# ----------------------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------------------
class App:
    def __init__(self, root, sim=False):
        self.root = root
        self.sim = sim
        root.title('%s %s%s' % (APP_TITLE, VERSION, '  [SIMULATED SCOPE]' if sim else ''))
        try:
            self.scale = min(max(root.winfo_fpixels('1i') / 96.0, 1.0), 3.0)   # Windows display scaling
        except tk.TclError:
            self.scale = 1.0
        root.minsize(int(760 * self.scale), int(520 * self.scale))
        self.f_small = ('TkDefaultFont', 9)
        self.f_small_b = ('TkDefaultFont', 9, 'bold')
        self.f_label = ('TkDefaultFont', 10)
        self.f_big = ('TkDefaultFont', 16, 'bold')

        st = self._load_settings()
        self.folder = st.get('folder') if st.get('folder') and os.path.isdir(st.get('folder')) else os.getcwd()
        self.state = {'channel': int(st.get('channel', 2)) if st.get('channel') in (1, 2) else 2,
                      'interval': float(st.get('interval', 0.25)) if isinstance(st.get('interval'), (int, float)) else 0.25}
        self.state['interval'] = min(max(self.state['interval'], 0.05), 60.0)
        self.mode = MODE_FORCE
        self.force_gain = ORIGINAL_FORCE_MN_PER_V
        self.length_gain = ORIGINAL_LENGTH_UM_PER_V
        self.zero_v = 0.0
        self.dims = None          # (L0, W, T) mm

        self.q = queue.Queue()
        self.acq = None
        self.connecting = False
        self.connected_name = ''
        self.t_conn0 = None
        self.live_t = deque(maxlen=LIVE_BUFFER_MAX)
        self.live_v = deque(maxlen=LIVE_BUFFER_MAX)
        self._live_cache = None
        self.last_v = None
        self.rec = None
        self.recording = False
        self._stopping = False
        self.rec_t0 = None
        self.autosave_f = None
        self.pending_events = []    # [t, kind] not yet written to the backup file
        self.conn_attempt = 0       # bumps on every connect / cancel; stale results are dropped
        self.old_acqs = []          # stopped readers that may still hold the port
        self.reconnecting = False   # connection lost during a recording -> retrying
        self._retry_id = None
        self.cur_cand = None        # (kind, address) of the current/last connection
        self.last_port = st.get('last_port') if isinstance(st.get('last_port'), list) else None
        self.view = 'live'
        self.redraw_pending = False
        self.last_error_shown = 0
        self.ports = []

        self._build_ui()
        self.refresh_ports()
        self.update_buttons()
        root.protocol('WM_DELETE_WINDOW', self.on_close)
        self._after_id = root.after(100, self._tick)
        if sim:
            self.port_var.set('Simulated scope')

    # ---------------- settings ----------------
    def _load_settings(self):
        try:
            with open(SETTINGS_PATH, encoding='utf-8') as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _save_settings(self):
        try:
            with open(SETTINGS_PATH, 'w', encoding='utf-8') as f:
                json.dump({'folder': self.folder, 'channel': self.state['channel'],
                           'interval': self.state['interval'], 'last_port': self.last_port}, f)
        except Exception:
            pass

    # dialogs go through these so tests can stub them
    def ask_yesno(self, title, msg):
        return messagebox.askyesno(title, msg, parent=self.root)

    def ask_yesnocancel(self, title, msg):
        return messagebox.askyesnocancel(title, msg, parent=self.root)

    def show_error(self, title, msg):
        messagebox.showerror(title, msg, parent=self.root)

    def ask_folder(self):
        return filedialog.askdirectory(parent=self.root, initialdir=self.folder, title='Choose a folder to save in')

    def ask_open_csv(self):
        return filedialog.askopenfilename(parent=self.root, initialdir=self.folder, title='Load a scope CSV',
                                          filetypes=[('CSV files', '*.csv'), ('All files', '*.*')])

    # ---------------- UI ----------------
    def _build_ui(self):
        r = self.root
        pad = dict(padx=4, pady=3)

        top = ttk.Frame(r)
        top.pack(fill='x', padx=6, pady=(6, 0))
        ttk.Label(top, text='Scope:').pack(side='left')
        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(top, textvariable=self.port_var, width=34, state='readonly')
        self.port_box.pack(side='left', **pad)
        self.btn_refresh = ttk.Button(top, text='Rescan', width=7, command=self.refresh_ports)
        self.btn_refresh.pack(side='left')
        self.btn_connect = ttk.Button(top, text='Connect', command=self.toggle_connect)
        self.btn_connect.pack(side='left', **pad)
        ttk.Label(top, text='  Channel:').pack(side='left')
        self.ch_var = tk.StringVar(value='CH%d' % self.state['channel'])
        self.ch_box = ttk.Combobox(top, textvariable=self.ch_var, values=['CH1', 'CH2'], width=5, state='readonly')
        self.ch_box.pack(side='left', **pad)
        self.ch_box.bind('<<ComboboxSelected>>', lambda e: self._set_channel())
        ttk.Label(top, text='  Every').pack(side='left')
        self.int_var = tk.StringVar(value=('%g' % self.state['interval']))
        e = ttk.Entry(top, textvariable=self.int_var, width=6)
        e.pack(side='left', **pad)
        e.bind('<Return>', lambda ev: self._set_interval())
        e.bind('<FocusOut>', lambda ev: self._set_interval())
        ttk.Label(top, text='s').pack(side='left')
        self.conn_lbl = ttk.Label(top, text='Not connected', foreground='#888888')
        self.conn_lbl.pack(side='left', padx=10)

        ctl = ttk.Frame(r)
        ctl.pack(fill='x', padx=6, pady=(4, 0))
        self.btn_rec = tk.Button(ctl, text='\u25cf  Record', fg='#b3261e', font=('TkDefaultFont', 11, 'bold'),
                                 command=self.start_recording, width=10)
        self.btn_rec.pack(side='left', **pad)
        self.btn_stop = tk.Button(ctl, text='\u25a0  Stop', font=('TkDefaultFont', 11, 'bold'),
                                  command=self.stop_recording, width=8)
        self.btn_stop.pack(side='left', **pad)
        ttk.Separator(ctl, orient='vertical').pack(side='left', fill='y', padx=6)
        self.btn_on = tk.Button(ctl, text='\u25b2 Stim ON', fg='#d62728', command=lambda: self.add_event(EV_ON))
        self.btn_on.pack(side='left', **pad)
        self.btn_off = tk.Button(ctl, text='\u25bc Stim OFF', fg='#d62728', command=lambda: self.add_event(EV_OFF))
        self.btn_off.pack(side='left', **pad)
        self.rec_lbl = tk.Label(ctl, text='', font=('TkDefaultFont', 12, 'bold'), fg='#b3261e')
        self.rec_lbl.pack(side='right', padx=6)

        ctl = ttk.Frame(r)
        ctl.pack(fill='x', padx=6, pady=(2, 0))
        self.btn_mode = ttk.Button(ctl, text='', width=24, command=self.toggle_mode)
        self.btn_mode.pack(side='left', **pad)
        self.btn_zero = ttk.Button(ctl, text='Zero', width=6, command=self.zero_now)
        self.btn_zero.pack(side='left', **pad)
        ttk.Button(ctl, text='Calibration...', command=self.calibration_dialog).pack(side='left', **pad)
        ttk.Button(ctl, text='Dimensions...', command=self.dimensions_dialog).pack(side='left', **pad)
        ttk.Separator(ctl, orient='vertical').pack(side='left', fill='y', padx=6)
        self.btn_view = ttk.Button(ctl, text='', width=16, command=self.toggle_view)
        self.btn_view.pack(side='left', **pad)
        self.btn_full = ttk.Button(ctl, text='Full view', command=lambda: self.plot.reset_zoom())
        self.btn_full.pack(side='left', **pad)

        read = ttk.Frame(r)
        read.pack(fill='x', padx=10, pady=(4, 0))
        self.readout = tk.Label(read, text='--', font=self.f_big, anchor='w')
        self.readout.pack(side='left')

        mid = ttk.Frame(r)
        mid.pack(fill='both', expand=True, padx=6, pady=4)
        self.plot = Plot(mid, self)
        self.plot.c.pack(fill='both', expand=True)

        bot = ttk.Frame(r)
        bot.pack(fill='x', padx=6, pady=(0, 2))
        # packed right-first so they are never squeezed off a narrow / scaled window
        self.btn_load = ttk.Button(bot, text='Load CSV...', command=self.load_csv)
        self.btn_load.pack(side='right', **pad)
        self.btn_export = ttk.Button(bot, text='Export CSV', command=self.export_csv)
        self.btn_export.pack(side='right', **pad)
        ttk.Label(bot, text='Folder:').pack(side='left')
        self.folder_lbl = ttk.Label(bot, text='', width=30, anchor='w', foreground='#1f4e79')
        self.folder_lbl.pack(side='left', **pad)
        ttk.Button(bot, text='Choose folder...', command=self.choose_folder).pack(side='left', **pad)
        ttk.Label(bot, text='   Name:').pack(side='left')
        self.name_var = tk.StringVar()
        self.name_entry = ttk.Entry(bot, textvariable=self.name_var, width=26)
        self.name_entry.pack(side='left', fill='x', expand=True, **pad)
        self.name_entry.bind('<Return>', lambda e: self.export_csv())
        ttk.Label(bot, text='.csv').pack(side='left')

        self.status = tk.Label(r, text='', anchor='w', fg='#555555', font=self.f_small)
        self.status.pack(fill='x', padx=8, pady=(0, 4))
        self._show_folder()

    def _show_folder(self):
        f = self.folder
        self.folder_lbl.config(text=('...' + f[-33:]) if len(f) > 36 else f)

    def set_status(self, msg, bad=False):
        self.status.config(text='[%s] %s' % (datetime.now().strftime('%H:%M:%S'), msg),
                           fg='#b3261e' if bad else '#555555')

    # ---------------- derived quantities ----------------
    def gain(self):
        return self.force_gain if self.mode == MODE_FORCE else self.length_gain

    def to_q(self, v):
        return calibrated(v, self.zero_v, self.gain())

    def to_q2(self, v):
        return second_quantity(self.mode, self.to_q(v), self.dims)

    def quantity_label(self):
        return 'Force (mN)' if self.mode == MODE_FORCE else 'Displacement (\u00b5m)'

    def second_axis_label(self):
        if second_quantity(self.mode, 1.0, self.dims) is None:
            return None
        return 'Stress (kPa)' if self.mode == MODE_FORCE else 'Strain (%)'

    def readout_text(self, v):
        q = self.to_q(v)
        s = ('%.3f mN' % q) if self.mode == MODE_FORCE else ('%.2f \u00b5m' % q)
        q2 = self.to_q2(v)
        if q2 is not None:
            s += ('   %.3f kPa' % q2) if self.mode == MODE_FORCE else ('   %.4f %%' % q2)
        return s

    def view_channel(self):
        if self.view == 'record' and self.rec is not None:
            return self.rec.channel
        return self.state['channel']

    def view_data(self):
        if self.view == 'record' and self.rec is not None:
            return self.rec.t, self.rec.v, self.rec.events
        if self._live_cache is None:
            self._live_cache = (list(self.live_t), list(self.live_v))
        return self._live_cache[0], self._live_cache[1], []

    def empty_message(self):
        if self.view == 'record':
            return 'Recording - waiting for the first sample...' if self.recording else 'No recording yet'
        if self.acq:
            return 'Waiting for the first sample...'
        return 'Not connected - pick the scope above and press Connect'

    # ---------------- connection ----------------
    def refresh_ports(self):
        try:
            self.ports = list_ports()
        except Exception as e:
            self.ports = []
            self.set_status('Port scan failed: %s' % e, bad=True)
        labels = ['Auto-detect'] + [p[0] for p in self.ports] + ['Simulated scope']
        self.port_box['values'] = labels
        if self.port_var.get() not in labels:
            self.port_var.set('Auto-detect')

    def toggle_connect(self):
        if self.connecting:
            self.cancel_connect()
        elif self.acq:
            self.disconnect()
        else:
            self.connect()

    def cancel_connect(self):
        self.conn_attempt += 1          # the worker's result will be discarded
        self.connecting = False
        self.set_status('Connecting cancelled.')
        self.update_buttons()

    def _start_attempt(self, cands, quiet=False):
        self.conn_attempt += 1
        self.connecting = True
        old, self.old_acqs = self.old_acqs, []
        threading.Thread(target=self._connect_worker, args=(cands, self.conn_attempt, old, quiet),
                         daemon=True).start()
        self.update_buttons()

    def connect(self):
        if self.acq or self.connecting:
            return
        sel = self.port_var.get()
        if sel == 'Simulated scope':
            cands = [('sim', '')]
        elif sel == 'Auto-detect' or not sel:
            self.refresh_ports()
            cands = [(k, a) for l, k, a in self.ports if '(Bluetooth' not in l]
            if self.last_port and tuple(self.last_port) in cands:   # last port that worked goes first
                cands.remove(tuple(self.last_port))
                cands.insert(0, tuple(self.last_port))
            if not cands:
                self.show_error('No scope found',
                                'No serial (COM) port or USB scope was found.\n\n'
                                '- Is the scope on, with the USB cable in the rear "Device" port?\n'
                                '- On the scope: Utility -> I/O -> USB Device Port = Computer.\n'
                                '- On Windows the GW Instek USB driver must be installed once so the\n'
                                '  scope shows up as a COM port (Device Manager -> Ports).\n\n'
                                'Then press Rescan. (Choose "Simulated scope" to try the program.)')
                return
        else:
            cands = [(k, a) for l, k, a in self.ports if l == sel]
        self.set_status('Connecting...  (press Cancel to stop trying)')
        self._start_attempt(cands)

    def _connect_worker(self, cands, attempt, old_acqs, quiet):
        for a in old_acqs:              # let a previous reader release the port first
            a.stop_event.set()
            a.join(timeout=10)
        errs = []
        for kind, addr in cands:
            if attempt != self.conn_attempt:
                return                  # cancelled
            scope = None
            try:
                scope = open_scope(kind, addr)
                idn = scope.idn()
                if kind == 'sim' or looks_like_scope(idn):
                    self.q.put(('connected', attempt, scope, idn, [kind, addr]))
                    return
                errs.append('%s: no scope reply (%r)' % (addr or kind, idn[:40]))
            except Exception as e:
                errs.append('%s: %s' % (addr or kind, e))
            if scope is not None:
                try:
                    scope.close()
                except Exception:
                    pass
        self.q.put(('connect_failed', attempt, errs, quiet))

    def disconnect(self):
        if self.recording:
            if not self.ask_yesno('Disconnect', 'A recording is running. Stop it and disconnect?'):
                return
            self.stop_recording()
        self._stop_acq()
        self.connected_name = ''
        self.conn_lbl.config(text='Not connected', foreground='#888888')
        self.set_status('Disconnected.')
        self.update_buttons()

    def _stop_acq(self):
        if self.acq:
            self.acq.stop_event.set()
            self.old_acqs.append(self.acq)
            self.acq = None
        self.old_acqs = [a for a in self.old_acqs if a.is_alive()]

    def _retry_reconnect(self):
        self._retry_id = None
        if self.reconnecting and self.recording and not self.acq and not self.connecting and self.cur_cand:
            self._start_attempt([tuple(self.cur_cand)], quiet=True)

    def _set_channel(self):
        ch = 1 if self.ch_var.get() == 'CH1' else 2
        if ch == self.state['channel']:
            return
        if self.recording:
            self.ch_var.set('CH%d' % self.state['channel'])
            self.set_status('Channel cannot change during a recording.', bad=True)
            return
        self.state['channel'] = ch
        self.live_t.clear()
        self.live_v.clear()
        self._live_cache = None
        self._save_settings()
        self.request_redraw()

    def _set_interval(self):
        try:
            v = float(self.int_var.get())
            if not math.isfinite(v):
                raise ValueError
        except ValueError:
            self.int_var.set('%g' % self.state['interval'])
            return
        v = min(max(v, 0.05), 60.0)
        self.state['interval'] = v
        self.int_var.set('%g' % v)
        self._save_settings()

    # ---------------- recording ----------------
    def has_unsaved(self):
        return self.rec is not None and len(self.rec) > 0 and not self.rec.saved

    def start_recording(self):
        if self.recording:
            return
        if not self.acq:
            self.show_error('Not connected', 'Connect to the scope first.')
            return
        if self.has_unsaved() and not self.ask_yesno(
                'Unsaved recording', 'The last recording has not been exported.\n\nDiscard it and start a new one?'):
            return
        self._discard_autosave()
        self.rec = Recording(channel=self.state['channel'])
        self.recording = True
        self.rec_t0 = time.monotonic()
        self.pending_events = []
        self.view = 'record'
        self.plot.manual = None
        self.name_var.set(default_name())
        self._open_autosave()
        self.ch_box.config(state='disabled')
        self.set_status('Recording CH%d.%s' % (self.rec.channel,
                        ('  Backup copy: ' + self.rec.autosave_path) if self.rec.autosave_path else ''))
        self.update_buttons()
        self.request_redraw()

    def stop_recording(self):
        if not self.recording or self._stopping:
            return
        self._stopping = True
        try:
            self._drain()      # keep samples still waiting in the queue
        finally:
            self._stopping = False
        if not self.recording:
            return
        self.recording = False
        if self.reconnecting:
            self.reconnecting = False
            if self._retry_id:
                self.root.after_cancel(self._retry_id)
                self._retry_id = None
            if self.connecting:
                self.conn_attempt += 1
                self.connecting = False
            self.conn_lbl.config(text='Not connected', foreground='#888888')
        self._close_autosave()
        self.ch_box.config(state='readonly')
        n = len(self.rec)
        self.set_status('Stopped: %d samples, %.1f s. Type a name and press Export CSV.' %
                        (n, self.rec.t[-1] if n else 0))
        self.update_buttons()
        self.request_redraw()

    def add_event(self, kind):
        if not self.recording:
            return
        t = time.monotonic() - self.rec_t0
        self.rec.events.append([len(self.rec), t, kind])
        self.pending_events.append([t, kind])
        self.set_status('Marker %s at %.2f s' % ('STIM ON' if kind == EV_ON else 'STIM OFF', t))
        self.request_redraw()

    def _open_autosave(self):
        """Crash backup: raw rows appended as they arrive; removed after a successful export."""
        name = 'autosave_%s.csv' % datetime.now().strftime('%Y%m%d_%H%M%S')
        for d in (self.folder, os.path.join(os.path.expanduser('~'), 'scope_logger_autosave')):
            try:
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, name)
                f = open(p, 'w', newline='', encoding='utf-8')
                f.write('elapsed_s,timestamp,ch1_MEAN_V,ch2_MEAN_V,event\n')
                f.flush()
                self.autosave_f = f
                self.rec.autosave_path = p
                return
            except OSError:
                continue
        self.autosave_f = None

    def _close_autosave(self):
        if self.autosave_f:
            try:
                self.autosave_f.close()
            except OSError:
                pass
            self.autosave_f = None

    def _discard_autosave(self):
        if self.rec is not None and self.rec.autosave_path:
            try:
                os.remove(self.rec.autosave_path)
            except OSError:
                pass
            self.rec.autosave_path = None

    # ---------------- markers, mode, zero ----------------
    def toggle_mode(self):
        self.mode = MODE_LENGTH if self.mode == MODE_FORCE else MODE_FORCE
        self.update_buttons()
        self.request_redraw()

    def zero_now(self):
        if self.view == 'record' and self.rec is not None and len(self.rec) and not self.recording:
            vals = self.rec.v[:8]
            where = 'start of the recording'
        else:
            vals = list(self.live_v)[-8:]
            where = 'current reading'
        if not vals:
            self.set_status('Nothing to zero on yet.', bad=True)
            return
        self.zero_v = sum(vals) / len(vals)
        self.set_status('Zero set to %.5f V (%s).' % (self.zero_v, where))
        self.request_redraw()

    def calibration_dialog(self):
        d = tk.Toplevel(self.root)
        d.title('Calibration')
        d.transient(self.root)
        d.resizable(False, False)
        vals = {}
        rows = [('Force gain (mN per V)', 'fg', self.force_gain),
                ('Length gain (\u00b5m per V)', 'lg', self.length_gain),
                ('Zero (V)', 'z', self.zero_v)]
        for i, (lab, key, val) in enumerate(rows):
            ttk.Label(d, text=lab).grid(row=i, column=0, sticky='w', padx=8, pady=4)
            vals[key] = tk.StringVar(value='%g' % val)
            ttk.Entry(d, textvariable=vals[key], width=12).grid(row=i, column=1, padx=8, pady=4)
        ttk.Label(d, text='Calibrated value = (V - zero) x gain.\nOriginal: force 56.7 mN/V, length 413 \u00b5m/V.\n'
                          'If displacement goes the wrong way for your mount, flip the length sign.',
                  foreground='#666666', justify='left').grid(row=3, column=0, columnspan=2, padx=8, sticky='w')

        def originals():
            vals['fg'].set('%g' % ORIGINAL_FORCE_MN_PER_V)
            vals['lg'].set('%g' % ORIGINAL_LENGTH_UM_PER_V)

        def ok():
            try:
                fg, lg, z = float(vals['fg'].get()), float(vals['lg'].get()), float(vals['z'].get())
                if not all(math.isfinite(x) for x in (fg, lg, z)) or fg == 0 or lg == 0:
                    raise ValueError
            except ValueError:
                self.show_error('Calibration', 'Gains must be non-zero numbers and the zero a number.')
                return
            self.force_gain, self.length_gain, self.zero_v = fg, lg, z
            d.destroy()
            self.update_buttons()
            self.request_redraw()

        b = ttk.Frame(d)
        b.grid(row=4, column=0, columnspan=2, pady=8)
        ttk.Button(b, text='Original values', command=originals).pack(side='left', padx=4)
        ttk.Button(b, text='OK', command=ok).pack(side='left', padx=4)
        ttk.Button(b, text='Cancel', command=d.destroy).pack(side='left', padx=4)
        d.bind('<Return>', lambda e: ok())
        d.bind('<Escape>', lambda e: d.destroy())
        return d

    def dimensions_dialog(self):
        d = tk.Toplevel(self.root)
        d.title('Sample dimensions')
        d.transient(self.root)
        d.resizable(False, False)
        cur = self.dims or ('', '', '')
        vals = {}
        rows = [('Length L0 (mm)  - for strain', 'L', cur[0]), ('Width (mm)  - for stress', 'W', cur[1]),
                ('Thickness (mm)  - for stress', 'T', cur[2])]
        for i, (lab, key, val) in enumerate(rows):
            ttk.Label(d, text=lab).grid(row=i, column=0, sticky='w', padx=8, pady=4)
            vals[key] = tk.StringVar(value=('%g' % val) if val != '' else '')
            ttk.Entry(d, textvariable=vals[key], width=12).grid(row=i, column=1, padx=8, pady=4)
        ttk.Label(d, text='Optional. Stress = force / (width x thickness) in kPa;\n'
                          'strain = displacement / L0 in %. Leave a box empty if unknown.',
                  foreground='#666666', justify='left').grid(row=3, column=0, columnspan=2, padx=8, sticky='w')

        def num(s):
            s = s.strip()
            if not s:
                return 0.0
            x = float(s)
            if not math.isfinite(x) or x < 0:
                raise ValueError
            return x

        def ok():
            try:
                L, W, T = num(vals['L'].get()), num(vals['W'].get()), num(vals['T'].get())
            except ValueError:
                self.show_error('Dimensions', 'Please enter positive numbers (mm), or leave a box empty.')
                return
            self.dims = (L, W, T) if (L > 0 or (W > 0 and T > 0)) else None
            d.destroy()
            self.request_redraw()

        def clear():
            self.dims = None
            d.destroy()
            self.request_redraw()

        b = ttk.Frame(d)
        b.grid(row=4, column=0, columnspan=2, pady=8)
        ttk.Button(b, text='Clear', command=clear).pack(side='left', padx=4)
        ttk.Button(b, text='OK', command=ok).pack(side='left', padx=4)
        ttk.Button(b, text='Cancel', command=d.destroy).pack(side='left', padx=4)
        d.bind('<Return>', lambda e: ok())
        d.bind('<Escape>', lambda e: d.destroy())
        return d

    def toggle_view(self):
        if self.view == 'live':
            if self.rec is None:
                self.set_status('No recording to show yet.')
                return
            self.view = 'record'
        else:
            self.view = 'live'
        self.plot.manual = None
        self.update_buttons()
        self.request_redraw()

    # ---------------- files ----------------
    def choose_folder(self):
        p = self.ask_folder()
        if p:
            self.folder = os.path.normpath(p)
            self._show_folder()
            self._save_settings()

    def export_csv(self):
        if self.rec is None or not len(self.rec):
            self.show_error('Export', 'There is no recording to export yet.')
            return
        if self.recording:
            self.show_error('Export', 'Stop the recording first.')
            return
        fname = clean_filename(self.name_var.get())
        if not fname:
            self.show_error('Export', 'Please type a file name.')
            return
        if not os.path.isdir(self.folder):
            self.show_error('Export', 'The folder no longer exists:\n%s\n\nChoose another folder.' % self.folder)
            return
        path = os.path.join(self.folder, fname)
        if os.path.exists(path) and not self.ask_yesno(
                'File exists', '%s already exists in\n%s\n\nOverwrite it?' % (fname, self.folder)):
            self.set_status('Export cancelled - nothing was written.')
            return
        try:
            write_csv(path, self.rec, self.mode, self.zero_v, self.gain(), self.dims)
        except OSError as e:
            self.show_error('Export failed', 'Could not write %s:\n%s\n\n(Is the file open in Excel?)' % (path, e))
            return
        self.rec.saved = True
        if self.rec.autosave_path and (os.path.normcase(os.path.abspath(self.rec.autosave_path))
                                       != os.path.normcase(os.path.abspath(path))):
            self._discard_autosave()
        self.name_var.set(fname[:-4])
        self.set_status('Saved %d samples to %s' % (len(self.rec), path))
        self.update_buttons()

    def load_csv(self):
        if self.recording:
            self.show_error('Load', 'Stop the recording first.')
            return
        if self.has_unsaved() and not self.ask_yesno(
                'Unsaved recording', 'The current recording has not been exported.\n\nDiscard it and load a file?'):
            return
        p = self.ask_open_csv()
        if not p:
            return
        try:
            rec, info = read_csv(p)
        except (OSError, UnicodeDecodeError, LoadError, csv.Error) as e:
            self.show_error('Load failed', 'Could not read %s:\n%s' % (os.path.basename(p), e))
            return
        self._discard_autosave()
        rec.source = 'loaded: ' + os.path.basename(p)
        self.rec = rec
        if info:
            self.mode = info['mode']
            if info['mode'] == MODE_FORCE:
                self.force_gain = info['gain']
            else:
                self.length_gain = info['gain']
            self.zero_v = info.get('zero', self.zero_v)
        self.folder = os.path.dirname(os.path.abspath(p))
        self._show_folder()
        self._save_settings()
        self.name_var.set(os.path.splitext(os.path.basename(p))[0])
        self.view = 'record'
        self.plot.manual = None
        cal = ''
        if info:
            cal = '  Calibration from file: %g %s/V, zero %.5f V%s.' % (
                info['gain'], 'mN' if info['mode'] == MODE_FORCE else 'um', self.zero_v,
                '' if info.get('exact') else ' (estimated)')
        self.set_status('Loaded %d samples (CH%d) from %s.%s' % (len(rec), rec.channel, os.path.basename(p), cal))
        self.update_buttons()
        self.request_redraw()

    # ---------------- state, loop ----------------
    def update_buttons(self):
        conn = self.acq is not None
        self.btn_connect.config(text='Cancel' if self.connecting else 'Disconnect' if conn else 'Connect')
        self.port_box.config(state='disabled' if (conn or self.connecting) else 'readonly')
        self.btn_refresh.state(['disabled'] if (conn or self.connecting) else ['!disabled'])
        self.btn_rec.config(state='normal' if (conn and not self.recording) else 'disabled')
        self.btn_stop.config(state='normal' if self.recording else 'disabled')
        self.btn_on.config(state='normal' if self.recording else 'disabled')
        self.btn_off.config(state='normal' if self.recording else 'disabled')
        has = self.rec is not None and len(self.rec) > 0
        self.btn_export.state(['!disabled'] if (has and not self.recording) else ['disabled'])
        self.btn_load.state(['disabled'] if self.recording else ['!disabled'])
        self.btn_mode.config(text=('FORCE  (click for length)' if self.mode == MODE_FORCE
                                   else 'LENGTH  (click for force)'))
        self.btn_view.config(text='Show recording' if self.view == 'live' else 'Show live view')
        if self.recording:
            self.rec_lbl.config(text='')   # set in _tick
        elif self.rec is not None and len(self.rec):
            src = 'recording' if self.rec.source == 'recording' else self.rec.source
            self.rec_lbl.config(text='%s - %d samples%s' % (src, len(self.rec), '' if self.rec.saved else '  (NOT SAVED)'),
                                fg='#2e7d32' if self.rec.saved else '#b3261e')
        else:
            self.rec_lbl.config(text='')

    def request_redraw(self):
        self.redraw_pending = True

    def _drain(self):
        changed = False
        for _ in range(5000):
            try:
                msg = self.q.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == 'sample':
                _, src, tm, iso, ch, v = msg
                if src is not self.acq or ch != self.state['channel']:
                    continue   # stale sample from a previous channel / connection
                if self.t_conn0 is None:
                    self.t_conn0 = tm
                self.live_t.append(tm - self.t_conn0)
                self.live_v.append(v)
                self._live_cache = None
                self.last_v = v
                if self.recording and tm >= self.rec_t0:   # skip samples taken before Record
                    el = tm - self.rec_t0
                    if self.rec.t and el < self.rec.t[-1]:
                        el = self.rec.t[-1]
                    self.rec.t.append(el)
                    self.rec.ts.append(iso)
                    self.rec.v.append(v)
                    evs = [k for t_ev, k in self.pending_events if t_ev <= el]
                    self.pending_events = [e for e in self.pending_events if e[0] > el]
                    if self.autosave_f:
                        ch1, ch2 = (v, 0.0) if ch == 1 else (0.0, v)
                        try:
                            self.autosave_f.write('%.4f,%s,%.6f,%.6f,%s\n' % (el, iso, ch1, ch2, '+'.join(evs)))
                            self.autosave_f.flush()
                        except OSError:
                            self._close_autosave()
                            self.set_status('Backup copy stopped (disk problem); data is still in memory.', bad=True)
                changed = True
            elif kind == 'error':
                if msg[1] is not self.acq:
                    continue
                if time.monotonic() - self.last_error_shown > 1:
                    self.set_status('Scope read problem: %s' % msg[2], bad=True)
                    self.last_error_shown = time.monotonic()
            elif kind == 'lost':
                if msg[1] is not self.acq:
                    continue
                self._stop_acq()
                if self.recording and self.cur_cand:
                    # keep recording; retry the same port every few seconds until Stop
                    self.reconnecting = True
                    self.conn_lbl.config(text='Connection lost - reconnecting...', foreground='#b3261e')
                    self.set_status('Connection lost (%s). Recording continues; reconnecting automatically. '
                                    'If it does not come back: power-cycle the scope, or press Stop.' % msg[2], bad=True)
                    self._retry_reconnect()
                else:
                    was_rec = self.recording
                    if was_rec:
                        self.stop_recording()
                    self.conn_lbl.config(text='Connection lost', foreground='#b3261e')
                    self.update_buttons()
                    self.show_error('Scope connection lost',
                                    '%s\n\n%s' % (msg[2], 'The recording was stopped and is kept - export it now.'
                                                  if was_rec else 'Reconnect when the scope is back.'))
                self.update_buttons()
            elif kind == 'connected':
                _, attempt, scope, idn, cand = msg
                if attempt != self.conn_attempt or self.acq is not None:
                    try:
                        scope.close()       # cancelled / superseded attempt
                    except Exception:
                        pass
                    continue
                self.connecting = False
                self.connected_name = scope.name
                self.cur_cand = cand
                if cand[0] != 'sim':
                    self.last_port = cand
                    self._save_settings()
                if not self.reconnecting:
                    self.t_conn0 = None
                    self.live_t.clear()
                    self.live_v.clear()
                    self._live_cache = None
                self.acq = Acquirer(scope, self.state, self.q)
                self.acq.start()
                self.conn_lbl.config(text='Connected: %s' % scope.name, foreground='#2e7d32')
                if self.reconnecting:
                    self.reconnecting = False
                    self.set_status('Reconnected to %s - the recording carries on (there is a gap in the data).' % scope.name)
                else:
                    self.set_status('Connected to %s via %s' % (idn, scope.name))
                if self.view == 'record' and not self.has_unsaved() and not self.recording:
                    self.view = 'live'
                self.update_buttons()
                changed = True
            elif kind == 'connect_failed':
                _, attempt, errs, quiet = msg
                if attempt != self.conn_attempt:
                    continue
                self.connecting = False
                self.update_buttons()
                if self.reconnecting:
                    self.set_status('Still reconnecting (%s)... recording continues; press Stop to end it.'
                                    % (errs[0] if errs else 'no reply'), bad=True)
                    self._retry_id = self.root.after(3000, self._retry_reconnect)
                    continue
                self.set_status('Could not connect.', bad=True)
                self.show_error('Could not connect',
                                'No scope answered.\n\n' + '\n'.join(errs[:8]) +
                                '\n\nCheck: scope on, Utility -> I/O -> USB Device Port = Computer, '
                                'no other program (e.g. the browser logger) using the port.')
        return changed

    def _tick(self):
        try:
            if self._drain():
                self.request_redraw()
            if self.last_v is not None and self.acq:
                self.readout.config(text='CH%d  %.5f V     %s' % (self.state['channel'], self.last_v,
                                                                 self.readout_text(self.last_v)))
            elif not self.acq:
                self.readout.config(text='--')
            if self.recording:
                el = time.monotonic() - self.rec_t0
                hh, mm, ss = int(el // 3600), int(el % 3600 // 60), int(el % 60)
                self.rec_lbl.config(text='\u25cf REC  %02d:%02d:%02d   %d samples' % (hh, mm, ss, len(self.rec)),
                                    fg='#b3261e')
            if self.redraw_pending:
                self.redraw_pending = False
                self.plot.draw()
                if not self.recording:
                    self.update_buttons()
        except Exception as e:   # never let the UI loop die
            self.set_status('Internal error: %s: %s' % (type(e).__name__, e), bad=True)
        n = len(self.rec) if (self.recording and self.rec is not None) else 0
        self._after_id = self.root.after(250 if n < 50_000 else 500, self._tick)

    def on_close(self):
        if self.recording or self.has_unsaved():
            ans = self.ask_yesnocancel('Quit', 'You have a recording that has not been exported.\n\n'
                                               'Export it now before quitting?')
            if ans is None:
                return
            if ans:
                if self.recording:
                    self.stop_recording()
                self.export_csv()
                if self.has_unsaved():
                    return
            else:
                if self.recording:
                    self.stop_recording()
        self.conn_attempt += 1
        self._stop_acq()
        self._close_autosave()
        self._save_settings()
        for aid in (self._after_id, self._retry_id):
            try:
                if aid:
                    self.root.after_cancel(aid)
            except Exception:
                pass
        self.root.destroy()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '-h' in argv or '--help' in argv:
        print(__doc__)
        return
    if sys.platform == 'win32':
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    try:
        ttk.Style().theme_use('vista' if sys.platform == 'win32' else 'clam' if sys.platform.startswith('linux') else 'aqua')
    except tk.TclError:
        pass
    app = App(root, sim='--sim' in argv)
    w = min(int(1200 * app.scale), root.winfo_screenwidth() - 40)
    h = min(int(760 * app.scale), root.winfo_screenheight() - 80)
    root.geometry('%dx%d+20+20' % (w, h))
    root.mainloop()


if __name__ == '__main__':
    main()
