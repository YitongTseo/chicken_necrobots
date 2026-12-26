#!/usr/bin/env python3
"""Stress tests for scope_logger_gui.py (standard library only).

    python test_scope_logger_gui.py            # everything
    python test_scope_logger_gui.py -k Csv     # a subset

The GUI tests open (and close) real Tk windows.
"""
import csv
import glob
import math
import os
import queue
import random
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scope_logger_gui as g  # noqa: E402

SEED = int(os.environ.get('SEED', '12345'))
RNG = random.Random(SEED)


def make_block(codes, vscale, header_extra=''):
    data = struct.pack('>%dh' % len(codes), *codes)
    cnt = str(len(data))
    head = ('Format,2.0E;Memory Length,%d;Source,CH2;%sVertical Scale,%.3e;Waveform Data;\n'
            % (len(codes), header_extra, vscale)).encode()
    return head + b'#' + str(len(cnt)).encode() + cnt.encode() + data


def expected_mean(codes, vscale):
    return sum(codes) / len(codes) * vscale / 25


# ------------------------------------------------------------------ pure helpers
class TestParseBlock(unittest.TestCase):
    def test_random_blocks_fragmented(self):
        for trial in range(300):
            n = RNG.choice([1, 2, 7, 100, 5000, 10000])
            codes = [RNG.randint(-32768, 32767) for _ in range(n)]
            vs = RNG.choice([0.002, 0.05, 0.5, 1.0, 5.0])
            blk = make_block(codes, vs)
            # feed in random fragments: None until complete, then exact
            buf = bytearray()
            pos = 0
            res = None
            while pos < len(blk):
                k = RNG.randint(1, 3000)
                buf += blk[pos:pos + k]
                pos += k
                res = g.parse_block(buf)
                if pos < len(blk):
                    self.assertIsNone(res, 'premature result at %d/%d' % (pos, len(blk)))
            self.assertIsNotNone(res)
            self.assertAlmostEqual(res[0], expected_mean(codes, vs), places=9)
            self.assertEqual(res[2], n)

    def test_hash_bytes_in_data_and_trailing_newline(self):
        codes = [0x2323] * 50 + [-1, 0x0023, 0x2300]
        blk = make_block(codes, 0.5) + b'\n'
        r = g.parse_block(bytearray(blk))
        self.assertAlmostEqual(r[0], expected_mean(codes, 0.5), places=12)

    def test_every_byte_boundary_of_header(self):
        blk = make_block([5, -5, 100], 0.2)
        for k in range(len(blk)):
            self.assertIsNone(g.parse_block(bytearray(blk[:k])))

    def test_malformed(self):
        with self.assertRaises(g.BlockError):
            g.parse_block(bytearray(b'Vertical Scale,1;#x123'))
        with self.assertRaises(g.BlockError):
            g.parse_block(bytearray(b'Vertical Scale,1;#3a2b' + b'\0' * 10))
        # no header yet -> keep waiting (read_mean then times out with a clear message)
        self.assertIsNone(g.parse_block(bytearray(b'Format,1;#14' + b'\0' * 4)))
        with self.assertRaises(g.BlockError):
            g.parse_block(bytearray(b'Vertical Scale,abc;#14' + b'\0' * 4))
        with self.assertRaises(g.BlockError):
            g.parse_block(bytearray(b'Vertical Scale,1;#10'))        # empty
        with self.assertRaises(g.BlockError):
            g.parse_block(bytearray(b'Vertical Scale,nan;#12\0\0'))

    def test_stale_junk_before_reply_is_skipped(self):
        codes = [10, 20, 30]
        for junk in [b'stale junk #9999 after reply\n', b'#3123', b'##', b'x#1', b'\n#']:
            r = g.parse_block(bytearray(junk + make_block(codes, 0.5)))
            self.assertAlmostEqual(r[0], expected_mean(codes, 0.5), places=12, msg=junk)

    def test_odd_byte_count_ignores_last_byte(self):
        r = g.parse_block(bytearray(b'Vertical Scale,25;#13\x00\x02\xff'))
        self.assertAlmostEqual(r[0], 2.0)


class TestTicks(unittest.TestCase):
    def test_random_ranges(self):
        for _ in range(5000):
            a = RNG.uniform(-1, 1) * 10 ** RNG.uniform(-6, 6)
            b = a + RNG.choice([0, 1e-9, 1e-6, 1e-3, 1, 1000, 1e6]) * RNG.uniform(0, 3)
            if RNG.random() < 0.3:
                a, b = b, a
            ticks, step = g.nice_ticks(a, b, RNG.randint(1, 12))
            self.assertGreater(step, 0)
            self.assertTrue(ticks, (a, b))
            self.assertLess(len(ticks), 200)
            self.assertEqual(ticks, sorted(ticks))
            lo, hi = min(a, b), max(a, b)
            if hi - lo > max(abs(lo), abs(hi)) * 1e-9:
                for t in ticks:
                    self.assertGreaterEqual(t, lo - step * 1e-6)
                    self.assertLessEqual(t, hi + step * 1e-6)
            for t in ticks:
                s = g.fmt_tick(t, step)
                self.assertNotEqual(s.lstrip('-').strip('0.'), 'nan')
                self.assertFalse(s.startswith('-') and float(s) == 0, s)

    def test_nonfinite(self):
        self.assertEqual(g.nice_ticks(float('nan'), 1)[0], [])
        self.assertEqual(g.nice_ticks(0, float('inf'))[0], [])


class TestDecimate(unittest.TestCase):
    def test_keeps_extremes_and_order(self):
        for _ in range(200):
            n = RNG.randint(0, 20000)
            ts = sorted(RNG.uniform(0, 100) for _ in range(n))
            vs = [RNG.gauss(0, 1) for _ in range(n)]
            if n > 10:
                vs[RNG.randrange(n)] = 50.0     # spike must survive
            i0 = RNG.randint(0, n)
            i1 = RNG.randint(i0, n)
            nb = RNG.randint(1, 1500)
            dt, dv = g.decimate(ts, vs, i0, i1, nb)
            self.assertEqual(len(dt), len(dv))
            self.assertLessEqual(len(dt), max(2 * nb, i1 - i0))
            self.assertEqual(list(dt), sorted(dt))
            if i1 > i0:
                self.assertEqual(max(dv), max(vs[i0:i1]))
                self.assertEqual(min(dv), min(vs[i0:i1]))


class TestFilename(unittest.TestCase):
    def test_cases(self):
        c = g.clean_filename
        self.assertEqual(c('run1'), 'run1.csv')
        self.assertEqual(c('run1.csv'), 'run1.csv')
        self.assertEqual(c('run1.CSV'), 'run1.csv')
        self.assertEqual(c('  a/b\\c:d*e?f"g<h>i|j  '), 'a_b_c_d_e_f_g_h_i_j.csv')
        self.assertEqual(c(''), '')
        self.assertEqual(c('   '), '')
        self.assertEqual(c('.csv'), '')
        self.assertEqual(c('...'), '')
        self.assertEqual(c('con'), '_con.csv')
        self.assertEqual(c('COM3'), '_COM3.csv')
        self.assertEqual(c('con.x'), '_con.x.csv')
        self.assertEqual(c('nul.txt'), '_nul.txt.csv')
        self.assertEqual(c('console'), 'console.csv')
        self.assertEqual(c('sample 4 ALONG 1.5mm'), 'sample 4 ALONG 1.5mm.csv')
        self.assertEqual(c('µ-strain'), 'µ-strain.csv')
        self.assertEqual(c(None), '')


# ------------------------------------------------------------------ CSV
def random_rec(n, ch):
    r = g.Recording(channel=ch)
    t = 0.0
    for i in range(n):
        t += RNG.uniform(0.2, 0.3)
        r.t.append(round(t, 4))
        r.ts.append('2026-12-15T12:00:%09.6f' % (t % 60))
        r.v.append(round(RNG.uniform(-5, 5), 6))
    for _ in range(RNG.randint(0, 6)):
        idx = RNG.randint(0, n)   # may equal n (pressed after last sample)
        r.events.append([idx, r.t[min(idx, n - 1)] if n else 0, RNG.choice([g.EV_ON, g.EV_OFF])])
    return r


class TestCsv(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_roundtrip_random(self):
        for trial in range(120):
            n = RNG.choice([1, 2, 3, 50, 1000])
            ch = RNG.choice([1, 2])
            rec = random_rec(n, ch)
            mode = RNG.choice([g.MODE_FORCE, g.MODE_LENGTH])
            gain = RNG.choice([56.7, -413.0, 113.4, 536.9])
            zero = RNG.uniform(-2, 2)
            dims = RNG.choice([None, (5.0, 3.0, 0.1), (0, 3.8, 0.0935), (4.0, 0, 0)])
            p = os.path.join(self.d, 'r%d.csv' % trial)
            g.write_csv(p, rec, mode, zero, gain, dims)
            self.assertFalse(os.path.exists(p + '.tmp'))
            back, info = g.read_csv(p)
            # all-zero voltages on the chosen channel are ambiguous, otherwise channel must match
            if any(v != 0 for v in rec.v):
                self.assertEqual(back.channel, ch)
            self.assertEqual(len(back), n)
            for a, b in zip(rec.t, back.t):
                self.assertAlmostEqual(a, b, places=4)
            for a, b in zip(rec.v, back.v):
                self.assertAlmostEqual(a, b, places=6)
            self.assertEqual(back.ts, rec.ts)
            want = sorted((min(e[0], n - 1), e[2]) for e in rec.events)
            got = sorted((e[0], e[2]) for e in back.events)
            self.assertEqual(got, want)
            self.assertEqual(info['mode'], mode)
            if max(rec.v) - min(rec.v) > 0.1:
                self.assertAlmostEqual(info['gain'], gain, delta=abs(gain) * 1e-3)
                self.assertAlmostEqual(info['zero'], zero, delta=1e-3)
            with open(p, newline='') as f:
                head = next(csv.reader(f))
            self.assertEqual(head[:4], ['elapsed_s', 'timestamp', 'ch1_MEAN_V', 'ch2_MEAN_V'])
            has2 = g.second_quantity(mode, 1.0, dims) is not None
            self.assertEqual(('stress_kPa' in head) or ('strain_pct' in head), has2)

    def test_values_in_file_are_correct(self):
        rec = g.Recording(channel=2)
        rec.t, rec.ts, rec.v = [0.0, 1.0], ['a', 'b'], [1.25, 1.35]
        p = os.path.join(self.d, 'x.csv')
        g.write_csv(p, rec, g.MODE_FORCE, 1.25, 56.7, (5.0, 2.0, 0.1))
        rows = list(csv.DictReader(open(p, newline='')))
        self.assertAlmostEqual(float(rows[1]['force_mN']), 5.67, places=4)
        self.assertAlmostEqual(float(rows[1]['stress_kPa']), 5.67 / 0.2, places=3)   # mN/mm^2 = kPa
        g.write_csv(p, rec, g.MODE_LENGTH, 1.25, -413.0, (5.0, 2.0, 0.1))
        rows = list(csv.DictReader(open(p, newline='')))
        self.assertAlmostEqual(float(rows[1]['displacement_um']), -41.3, places=4)
        self.assertAlmostEqual(float(rows[1]['strain_pct']), -41.3 / 5000 * 100, places=5)
        self.assertEqual(rows[0]['ch1_MEAN_V'], '0.000000')

    def test_real_lab_logs(self):
        """Every scope_log CSV in the repo (Mac script + web logger formats) must load."""
        files = sorted(set(glob.glob(os.path.join(HERE, '..', '*.csv'))) |
                       set(glob.glob(os.path.join(HERE, '..', '..', '*', 'scope_log*.csv'))) |
                       set(glob.glob(os.path.join(HERE, '..', '..', '*', '*', 'scope_log*.csv'))))
        files = [f for f in files if 'calibration' not in os.path.basename(f)]
        self.assertGreater(len(files), 20)
        for f in files:
            with self.subTest(f=os.path.basename(f)):
                with open(f, newline='', encoding='utf-8-sig') as fh:
                    head = next(csv.reader(fh), [])
                if not head or 'elapsed_s' not in head[0]:
                    continue
                try:
                    rec, info = g.read_csv(f)
                except g.LoadError as e:
                    # only acceptable for header-only files
                    with open(f) as fh:
                        self.assertLessEqual(sum(1 for _ in fh), 2, (f, e))
                    continue
                self.assertGreater(len(rec), 0)
                self.assertEqual(rec.t, sorted(rec.t))
                self.assertTrue(all(math.isfinite(v) for v in rec.v))

    def test_malformed_files(self):
        cases = {
            'empty': '',
            'header_only': 'elapsed_s,timestamp,ch1_MEAN_V,ch2_MEAN_V\n',
            'no_cols': 'a,b,c\n1,2,3\n',
            'garbage': 'elapsed_s,ch2_MEAN_V\nfoo,bar\n,\n',
            'nan': 'elapsed_s,ch2_MEAN_V\n0,nan\n1,inf\n',
        }
        for k, txt in cases.items():
            p = os.path.join(self.d, k + '.csv')
            open(p, 'w').write(txt)
            with self.assertRaises(g.LoadError, msg=k):
                g.read_csv(p)
        p = os.path.join(self.d, 'binary.csv')
        open(p, 'wb').write(bytes(range(256)) * 10)
        with self.assertRaises((g.LoadError, UnicodeDecodeError, csv.Error)):
            g.read_csv(p)

    def test_tolerant_files(self):
        p = os.path.join(self.d, 'bom.csv')
        open(p, 'w', encoding='utf-8-sig', newline='').write(
            'elapsed_s,timestamp,ch1_MEAN_V,ch2_MEAN_V\r\n2,x,0,1.5\r\n1,y,0,1.0\r\n\r\n3,z,0,bad\r\n4,w\r\n')
        rec, info = g.read_csv(p)
        self.assertEqual(rec.t, [1.0, 2.0])     # sorted, bad/short rows skipped
        self.assertEqual(rec.v, [1.0, 1.5])
        self.assertIsNone(info)
        p = os.path.join(self.d, 'ch1.csv')
        open(p, 'w').write('elapsed_s,timestamp,ch1_MEAN_V,ch2_MEAN_V\n0,a,1.1,0\n1,b,1.2,0\n')
        self.assertEqual(g.read_csv(p)[0].channel, 1)
        p = os.path.join(self.d, 'unsorted_events.csv')
        open(p, 'w').write('elapsed_s,ch2_MEAN_V,event\n2,1,stim_off\n1,2,stim_on\n')
        rec, _ = g.read_csv(p)
        self.assertEqual([(e[0], e[2]) for e in rec.events], [(1, 'stim_off'), (0, 'stim_on')])
        self.assertEqual(rec.v[rec.events[1][0]], 2.0)

    def test_event_goes_to_first_sample_after_press(self):
        rec = g.Recording(channel=2)
        rec.t, rec.ts, rec.v = [0.0, 1.0, 2.0, 3.0], [''] * 4, [1.0] * 4
        rec.events = [[1, 1.4, g.EV_ON], [1, 2.0, g.EV_OFF], [3, 9.0, g.EV_ON], [0, -1, g.EV_OFF]]
        p = os.path.join(self.d, 'ev.csv')
        g.write_csv(p, rec, g.MODE_FORCE, 0, 56.7, None)
        ev = [r['event'] for r in csv.DictReader(open(p, newline=''))]
        self.assertEqual(ev, ['stim_off', '', 'stim_on+stim_off', 'stim_on'])

    def test_calibration_roundtrip_exact(self):
        rec = g.Recording(channel=2)
        rec.t, rec.ts, rec.v = [0.0, 1.0], ['', ''], [1.5, 1.5]      # flat signal
        p = os.path.join(self.d, 'cal.csv')
        g.write_csv(p, rec, g.MODE_LENGTH, 1.2, -500.0, None)
        _, info = g.read_csv(p)
        self.assertEqual((info['mode'], info['gain'], info['zero'], info['exact']), (g.MODE_LENGTH, -500.0, 1.2, True))

    def test_calibration_estimated_for_files_without_cal_columns(self):
        p = os.path.join(self.d, 'old.csv')
        with open(p, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['elapsed_s', 'timestamp', 'ch1_MEAN_V', 'ch2_MEAN_V', 'force_mN', 'event'])
            for i in range(200):
                v = 1.25 + 0.001 * RNG.gauss(0, 1) + (0.1 if i > 100 else 0)
                w.writerow([i, '', 0, '%.6f' % v, '%.4f' % ((v - 1.25) * 56.7), ''])
        _, info = g.read_csv(p)
        self.assertEqual(info['gain'], 56.7)          # snapped to the original
        self.assertAlmostEqual(info['zero'], 1.25, places=4)
        self.assertFalse(info['exact'])

    def test_failed_write_leaves_no_tmp_and_keeps_old_file(self):
        p = os.path.join(self.d, 'keep.csv')
        open(p, 'w').write('old')
        rec = random_rec(10, 2)
        rec.v[3] = None    # forces a TypeError mid-write
        with self.assertRaises(TypeError):
            g.write_csv(p, rec, g.MODE_FORCE, 0, 56.7, None)
        self.assertEqual(open(p).read(), 'old')
        self.assertFalse(os.path.exists(p + '.tmp'))


# ------------------------------------------------------------------ fake GDS on a pty
class FakeGDS(threading.Thread):
    """Answers *IDN? and :ACQuire<n>:MEMory? on the master side of a pty, chopping
    replies into random fragments with random delays, sometimes adding junk."""

    def __init__(self, master_fd, junk=False, drop_every=0):
        super().__init__(daemon=True)
        self.fd = master_fd
        self.stop = threading.Event()
        self.expected = queue.Queue()
        self.junk, self.drop_every = junk, drop_every
        self.count = 0

    def send(self, data):
        i = 0
        while i < len(data):
            k = RNG.randint(1, 4096)
            os.write(self.fd, data[i:i + k])
            i += k
            if RNG.random() < 0.05:
                time.sleep(RNG.uniform(0, 0.02))

    def run(self):
        import select
        buf = b''
        while not self.stop.is_set():
            r, _, _ = select.select([self.fd], [], [], 0.05)
            if not r:
                continue
            try:
                buf += os.read(self.fd, 4096)
            except OSError:
                return
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                cmd = line.strip().decode()
                if cmd == '*IDN?':
                    self.send(b'GW,GDS-2302A,FAKE123,V1.30\n')
                elif cmd.startswith(':ACQuire'):
                    self.count += 1
                    n = RNG.choice([1000, 5000])
                    codes = [RNG.randint(-200, 200) + 40 for _ in range(n)]
                    vs = RNG.choice([0.1, 0.5, 2.0])
                    self.expected.put(expected_mean(codes, vs))
                    blk = make_block(codes, vs) + b'\n'
                    if self.drop_every and self.count % self.drop_every == 0:
                        self.send(blk[:len(blk) // 2])         # truncated reply
                        continue
                    if self.junk and RNG.random() < 0.3:
                        self.send(blk + b'stale junk #9999 after reply\n')
                    else:
                        self.send(blk)


@unittest.skipIf(sys.platform == 'win32', 'pty test needs Mac/Linux')
class TestSerialProtocol(unittest.TestCase):
    def _open(self, **kw):
        m, s = os.openpty()
        path = os.ttyname(s)
        fake = FakeGDS(m, **kw)
        fake.start()
        tr = g.PosixSerialTransport(path)
        self.addCleanup(lambda: (fake.stop.set(), tr.close(), os.close(s)))
        return g.Scope(tr), fake

    def test_many_reads_with_fragmentation_and_junk(self):
        sc, fake = self._open(junk=True)
        self.assertTrue(g.looks_like_scope(sc.idn()))
        for i in range(150):
            v = sc.read_mean(2)
            self.assertAlmostEqual(v, fake.expected.get(timeout=1), places=9)
        self.assertTrue(g.looks_like_scope(sc.idn()))   # still in sync after junk

    def test_truncated_reply_times_out_then_recovers(self):
        sc, fake = self._open(drop_every=3)
        ok = bad = 0
        for i in range(9):
            try:
                v = sc.read_mean(1, timeout=0.8)
                exp = fake.expected.get(timeout=1)
                self.assertAlmostEqual(v, exp, places=9)
                ok += 1
            except TimeoutError:
                fake.expected.get(timeout=1)
                bad += 1
        self.assertEqual((ok, bad), (6, 3))

    def test_unplugged_raises_transport_error(self):
        m, s = os.openpty()
        tr = g.PosixSerialTransport(os.ttyname(s))
        os.close(s)
        os.close(m)
        with self.assertRaises((g.TransportError, TimeoutError)):
            g.Scope(tr).read_mean(2, timeout=1.0)
        tr.close()

    def test_open_missing_port(self):
        with self.assertRaises(g.TransportError):
            g.PosixSerialTransport('/dev/does_not_exist_123')


# ------------------------------------------------------------------ GUI
class FastSim(g.SimScope):
    def __init__(self):
        super().__init__(delay=0.0)


class FailingScope:
    name = 'failing'

    def __init__(self, ok_reads):
        self.left = ok_reads

    def idn(self):
        return 'GW'

    def read_mean(self, ch, timeout=8):
        time.sleep(0.03)
        if self.left <= 0:
            raise g.TransportError('scope unplugged (test)')
        self.left -= 1
        return 1.0

    def close(self):
        pass


class GuiBase(unittest.TestCase):
    def setUp(self):
        import gc
        import tkinter as tk
        gc.disable()     # collect Tk objects on the main thread only (in tearDown)
        self.d = tempfile.mkdtemp()
        self._settings = g.SETTINGS_PATH
        g.SETTINGS_PATH = os.path.join(self.d, 'settings.json')
        self.root = tk.Tk()
        self.root.geometry('1200x720')
        self.app = g.App(self.root, sim=True)
        self.app.folder = self.d
        self.dialogs = []
        self.answers = []
        a = self.app
        a.ask_yesno = lambda t, m: self._ans('yesno', t, m)
        a.ask_yesnocancel = lambda t, m: self._ans('yesnocancel', t, m)
        a.show_error = lambda t, m: self.dialogs.append(('error', t, m))
        a.ask_folder = lambda: self.d
        a.ask_open_csv = lambda: self.open_path
        self.open_path = ''
        self.pump(0.2)

    def _ans(self, kind, t, m):
        self.dialogs.append((kind, t, m))
        return self.answers.pop(0)

    def tearDown(self):
        import gc
        try:
            if self.app.acq:
                self.app.acq.stop_event.set()
            self.root.after_cancel(self.app._after_id)
            self.root.destroy()
        except Exception:
            pass
        gc.collect()
        gc.enable()
        g.SETTINGS_PATH = self._settings
        shutil.rmtree(self.d, ignore_errors=True)

    def pump(self, secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.root.update()
            time.sleep(0.01)

    def connect_sim(self, interval=0.02, factory=None):
        self.app.state['interval'] = interval
        self.app.port_var.set('Simulated scope')
        orig = g.open_scope
        g.open_scope = factory or (lambda k, a: FastSim())
        self.addCleanup(setattr, g, 'open_scope', orig)
        try:
            self.app.connect()
            for _ in range(300):
                self.pump(0.02)
                if self.app.acq and len(self.app.live_v) > 3:
                    break
        finally:
            if factory is None:
                g.open_scope = orig
        self.assertIsNotNone(self.app.acq)

    def wait_for(self, cond, secs=8.0):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.pump(0.03)
            if cond():
                return True
        return False


class TestGui(GuiBase):
    def test_full_session(self):
        a = self.app
        # nothing to do yet
        a.export_csv()
        self.assertEqual(self.dialogs[-1][0], 'error')
        a.start_recording()                      # not connected
        self.assertIsNone(a.rec)
        self.connect_sim()
        self.assertEqual(str(a.btn_rec['state']), 'normal')
        a.start_recording()
        self.assertTrue(a.recording)
        self.assertTrue(os.path.exists(a.rec.autosave_path))
        self.pump(0.3)
        a.add_event(g.EV_ON)
        self.pump(0.3)
        a.add_event(g.EV_OFF)
        # channel change refused while recording
        a.ch_var.set('CH1')
        a._set_channel()
        self.assertEqual(a.state['channel'], 2)
        self.assertEqual(a.ch_var.get(), 'CH2')
        # export refused while recording
        a.export_csv()
        self.assertIn('Stop', self.dialogs[-1][2])
        self.pump(0.3)
        a.stop_recording()
        n = len(a.rec)
        self.assertGreater(n, 10)
        self.assertEqual(a.rec.t, sorted(a.rec.t))
        self.pump(0.3)
        self.assertEqual(len(a.rec), n)          # no samples after stop
        self.assertTrue(a.has_unsaved())
        auto = a.rec.autosave_path
        auto_rows = list(csv.reader(open(auto)))[1:]
        self.assertEqual(len(auto_rows), n)
        self.assertEqual(sorted(r[4] for r in auto_rows if r[4]), sorted([g.EV_ON, g.EV_OFF]))

        # export with a messy name
        a.name_var.set('  my run: 1/2  ')
        a.export_csv()
        p = os.path.join(self.d, 'my run_ 1_2.csv')
        self.assertTrue(os.path.exists(p))
        self.assertFalse(os.path.exists(auto), 'autosave should be removed after export')
        self.assertFalse(a.has_unsaved())
        rows = list(csv.DictReader(open(p, newline='')))
        self.assertEqual(len(rows), n)
        self.assertEqual(sorted(r['event'] for r in rows if r['event']), sorted([g.EV_ON, g.EV_OFF]))
        self.assertIn('force_mN', rows[0])

        # overwrite: No keeps the file, Yes replaces it
        before = open(p).read()
        a.mode = g.MODE_LENGTH
        self.answers = [False]
        a.export_csv()
        self.assertEqual(self.dialogs[-1][0], 'yesno')
        self.assertEqual(open(p).read(), before)
        self.answers = [True]
        a.export_csv()
        self.assertIn('displacement_um', open(p).readline())

        # load it back (wipes nothing unsaved -> no question)
        a.mode = g.MODE_FORCE
        self.open_path = p
        nd = len(self.dialogs)
        a.load_csv()
        self.assertEqual(len(self.dialogs), nd)
        self.assertEqual(a.mode, g.MODE_LENGTH)
        self.assertEqual(len(a.rec), n)
        self.assertEqual(len(a.rec.events), 2)
        self.assertAlmostEqual(a.length_gain, 413.0, delta=0.5)
        self.pump(0.3)

    def test_unsaved_guards(self):
        a = self.app
        self.connect_sim()
        a.start_recording()
        self.pump(0.3)
        a.stop_recording()
        n = len(a.rec)
        # new recording asks; No keeps the old one
        self.answers = [False]
        a.start_recording()
        self.assertFalse(a.recording)
        self.assertEqual(len(a.rec), n)
        # load asks; No keeps it
        self.answers = [False]
        a.load_csv()
        self.assertEqual(len(a.rec), n)
        # close asks; Cancel keeps the window
        self.answers = [None]
        a.on_close()
        self.assertTrue(self.root.winfo_exists())
        # disconnect while recording asks
        self.answers = [True]
        a.start_recording()
        self.assertTrue(a.recording)
        self.pump(0.3)
        self.answers = [False]
        a.disconnect()
        self.assertTrue(a.recording and a.acq is not None)
        self.answers = [True]
        a.disconnect()
        self.assertFalse(a.recording)
        self.assertIsNone(a.acq)
        self.assertTrue(a.has_unsaved())          # data kept

    def test_stop_keeps_queued_samples(self):
        a = self.app
        self.connect_sim()
        a.start_recording()
        self.pump(0.05)
        a.acq.stop_event.set()           # freeze the producer
        time.sleep(0.1)
        queued = sum(1 for m in list(a.q.queue) if m[0] == 'sample' and m[1] is a.acq and m[2] >= a.rec_t0)
        n0 = len(a.rec)
        a.stop_recording()
        self.assertEqual(len(a.rec), n0 + queued)
        self.assertEqual(len(list(csv.reader(open(a.rec.autosave_path)))) - 1, len(a.rec))

    def test_close_with_export(self):
        a = self.app
        self.connect_sim()
        a.start_recording()
        self.pump(0.2)
        a.name_var.set('on_close')
        self.answers = [True]
        a.on_close()
        self.assertTrue(os.path.exists(os.path.join(self.d, 'on_close.csv')))

    def test_lost_while_recording_reconnects_and_continues(self):
        a = self.app
        scopes = [FailingScope(30), FastSim()]
        made = []

        def factory(k, addr):
            sc = scopes.pop(0) if scopes else FastSim()
            made.append(sc)
            return sc
        self.connect_sim(factory=factory)
        a.start_recording()
        first_acq = a.acq
        self.assertTrue(self.wait_for(lambda: len(made) == 2 and a.acq is not None and a.acq is not first_acq))
        self.assertTrue(a.recording, 'recording must survive a lost connection')
        self.assertFalse(a.reconnecting)
        n_gap = len(a.rec)
        self.assertGreater(n_gap, 0)
        self.assertTrue(self.wait_for(lambda: len(a.rec) > n_gap + 10))
        self.assertTrue(a.recording)
        self.assertEqual(a.rec.t, sorted(a.rec.t))
        self.assertEqual(len(made), 2)
        self.assertFalse([d for d in self.dialogs if d[0] == 'error'])   # no popup while recording
        a.stop_recording()
        self.assertTrue(a.has_unsaved())

    def test_reconnect_keeps_failing_then_stop(self):
        a = self.app
        calls = []

        def factory(k, addr):
            calls.append(1)
            if len(calls) == 1:
                return FailingScope(40)
            raise g.TransportError('still unplugged (test)')
        self.connect_sim(factory=factory)
        a.start_recording()
        self.assertTrue(self.wait_for(lambda: len(calls) >= 3, secs=12), 'should keep retrying')
        self.assertTrue(a.recording and a.reconnecting)
        n = len(a.rec)
        a.stop_recording()
        self.assertFalse(a.reconnecting)
        self.assertIsNone(a._retry_id)
        k = len(calls)
        self.pump(4.0)
        self.assertEqual(len(calls), k, 'no retries after Stop')
        self.assertEqual(len(a.rec), n)
        self.assertTrue(a.has_unsaved())
        self.assertEqual(str(a.btn_connect['text']), 'Connect')

    def test_lost_while_not_recording_shows_error(self):
        a = self.app
        self.connect_sim(factory=lambda k, addr: FailingScope(20))
        self.assertTrue(self.wait_for(lambda: a.acq is None))
        self.assertFalse(a.reconnecting)
        self.assertIn('lost', self.dialogs[-1][1].lower())

    def test_cancel_connect(self):
        a = self.app

        class SlowScope(FastSim):
            closed = False

            def idn(self, timeout=2):
                time.sleep(0.8)
                return 'GW'

            def close(self):
                SlowScope.closed = True
        orig = g.open_scope
        g.open_scope = lambda k, addr: SlowScope()
        self.addCleanup(setattr, g, 'open_scope', orig)
        a.port_var.set('Simulated scope')
        a.connect()
        self.assertEqual(str(a.btn_connect['text']), 'Cancel')
        a.toggle_connect()          # = Cancel
        self.assertFalse(a.connecting)
        self.pump(1.5)
        self.assertIsNone(a.acq, 'cancelled attempt must not connect')
        self.assertTrue(SlowScope.closed, 'cancelled scope must be closed (port released)')
        self.assertEqual(str(a.btn_connect['text']), 'Connect')

    def test_samples_before_record_are_skipped(self):
        a = self.app
        self.connect_sim()
        a.acq.stop_event.set()
        time.sleep(0.05)
        a._drain()
        t_before = time.monotonic()
        a.start_recording()
        a.q.put(('sample', a.acq, t_before - 0.01, 'x', 2, 5.0))
        a.q.put(('sample', a.acq, a.rec_t0 + 0.5, 'y', 2, 6.0))
        a.add_event(g.EV_ON)        # pressed now, i.e. before the 0.5 s sample
        a._drain()
        self.assertEqual(a.rec.v, [6.0])
        self.assertAlmostEqual(a.rec.t[0], 0.5, places=6)
        a.stop_recording()
        rows = list(csv.reader(open(a.rec.autosave_path)))
        self.assertEqual(rows[1][4], g.EV_ON)

    def test_stale_messages_ignored(self):
        a = self.app
        self.connect_sim()
        stale = object()
        n = len(a.live_v)
        a.acq.stop_event.set()
        live_acq = a.acq
        a.q.put(('sample', stale, time.monotonic(), 'x', 2, 99.0))
        a.q.put(('lost', stale, 'old'))
        a.q.put(('error', stale, 'old'))
        a._drain()
        self.assertIs(a.acq, live_acq)
        self.assertNotIn(99.0, a.live_v)
        a.q.put(('sample', a.acq, time.monotonic(), 'x', 1, 77.0))   # wrong channel
        a._drain()
        self.assertNotIn(77.0, a.live_v)

    def test_mode_zero_dims_zoom_view(self):
        a = self.app
        self.connect_sim()
        self.pump(0.3)
        a.zero_now()
        self.assertAlmostEqual(a.to_q(a.zero_v), 0.0)
        a.dims = (5.0, 3.0, 0.1)
        self.assertEqual(a.second_axis_label(), 'Stress (kPa)')
        a.toggle_mode()
        self.assertEqual(a.second_axis_label(), 'Strain (%)')
        a.dims = (0, 3.0, 0.1)
        self.assertIsNone(a.second_axis_label())
        a.toggle_mode()
        self.assertEqual(a.second_axis_label(), 'Stress (kPa)')
        self.pump(0.3)
        # drag-zoom with real mouse events
        c = a.plot.c
        _, _, _, _, L, R, T, B = a.plot.geom
        c.event_generate('<ButtonPress-1>', x=int(L + 50), y=int(T + 40))
        c.event_generate('<B1-Motion>', x=int(L + 200), y=int(B - 40))
        c.event_generate('<ButtonRelease-1>', x=int(L + 200), y=int(B - 40))
        self.assertIsNotNone(a.plot.manual)
        x0, x1, y0, y1 = a.plot.manual
        self.assertLess(x0, x1)
        self.assertLess(y0, y1)
        self.pump(0.3)
        # tiny drag = click, does not zoom
        m = a.plot.manual
        self.pump(0.8)    # longer than the double-click time (a double-click resets zoom)
        c.event_generate('<ButtonPress-1>', x=int(L + 300), y=int(T + 140))
        c.event_generate('<ButtonRelease-1>', x=int(L + 302), y=int(T + 141))
        self.assertEqual(a.plot.manual, m)
        c.event_generate('<Motion>', x=int(L + 100), y=int(T + 100))
        self.assertTrue(c.find_withtag('hover'))
        c.event_generate('<Button-3>', x=int(L + 10), y=int(T + 10))
        self.assertIsNone(a.plot.manual)
        # view toggle without a recording stays live
        a.toggle_view()
        self.assertEqual(a.view, 'live')

    def test_default_view_is_whole_run(self):
        a = self.app
        self.connect_sim()
        self.pump(0.6)
        a.plot.draw()
        x0, x1 = a.plot.geom[:2]
        self.assertAlmostEqual(x0, a.live_t[0], places=6)
        self.assertGreaterEqual(x1, a.live_t[-1] - 1e-9)
        # zoomed stays fixed while data keeps arriving; reset returns to the whole run
        _, _, _, _, L, R, T, B = a.plot.geom
        c = a.plot.c
        c.event_generate('<ButtonPress-1>', x=int(L + 20), y=int(T + 5))
        c.event_generate('<B1-Motion>', x=int(L + 120), y=int(B - 5))
        c.event_generate('<ButtonRelease-1>', x=int(L + 120), y=int(B - 5))
        m = a.plot.manual
        self.assertIsNotNone(m)
        self.pump(0.6)
        self.assertEqual(a.plot.manual, m)
        self.assertEqual(a.plot.geom[:4], m)
        a.btn_full.invoke()
        self.pump(0.4)
        self.assertAlmostEqual(a.plot.geom[0], a.live_t[0], places=6)
        # recording view: whole recording too
        a.start_recording()
        self.pump(0.6)
        a.stop_recording()
        a.plot.draw()
        self.assertEqual(a.plot.geom[:2], (a.rec.t[0], max(a.rec.t[-1], a.rec.t[0] + 1.0)))

    def test_dialogs(self):
        a = self.app
        d = a.calibration_dialog()
        self.pump(0.1)
        d.destroy()
        d = a.dimensions_dialog()
        self.pump(0.1)
        ents = [w for w in d.winfo_children() if w.winfo_class() == 'TEntry']
        for e, val in zip(ents, ['5', '3', '0.1']):
            e.delete(0, 'end')
            e.insert(0, val)
        d.event_generate('<Return>')
        self.pump(0.1)
        self.assertEqual(a.dims, (5.0, 3.0, 0.1))
        d = a.dimensions_dialog()
        self.pump(0.1)
        ents = [w for w in d.winfo_children() if w.winfo_class() == 'TEntry']
        ents[0].delete(0, 'end')
        ents[0].insert(0, '-2')
        d.event_generate('<Return>')
        self.pump(0.1)
        self.assertEqual(self.dialogs[-1][0], 'error')
        self.assertEqual(a.dims, (5.0, 3.0, 0.1))
        d.destroy()
        d = a.calibration_dialog()
        self.pump(0.1)
        ents = [w for w in d.winfo_children() if w.winfo_class() == 'TEntry']
        ents[0].delete(0, 'end')
        ents[0].insert(0, '0')
        d.event_generate('<Return>')
        self.pump(0.1)
        self.assertEqual(a.force_gain, g.ORIGINAL_FORCE_MN_PER_V)
        ents[0].delete(0, 'end')
        ents[0].insert(0, '100')
        d.event_generate('<Return>')
        self.pump(0.1)
        self.assertEqual(a.force_gain, 100.0)

    def test_bad_entries(self):
        a = self.app
        for txt, want in [('abc', 0.25), ('nan', 0.25), ('0', 0.05), ('-5', 0.05), ('1e9', 60.0), ('0.5', 0.5)]:
            a.state['interval'] = 0.25
            a.int_var.set(txt)
            a._set_interval()
            self.assertEqual(a.state['interval'], want, txt)
        a.name_var.set('')
        a.rec = random_rec(5, 2)
        a.export_csv()
        self.assertIn('name', self.dialogs[-1][2])
        a.name_var.set('x')
        a.folder = os.path.join(self.d, 'gone')
        a.export_csv()
        self.assertIn('no longer exists', self.dialogs[-1][2])

    def test_export_to_locked_path(self):
        a = self.app
        a.rec = random_rec(5, 2)
        os.mkdir(os.path.join(self.d, 'adir.csv'))   # a folder where the file should go
        a.name_var.set('adir')
        self.answers = [True]
        a.export_csv()
        self.assertEqual(self.dialogs[-1][1], 'Export failed')
        self.assertFalse(a.rec.saved)
        self.assertEqual([f for f in os.listdir(self.d) if f.endswith('.tmp')], [])

    def test_settings_persist_and_survive_corruption(self):
        a = self.app
        a.choose_folder()
        a.ch_var.set('CH1')
        a._set_channel()
        a.on_close()
        self.root = __import__('tkinter').Tk()
        self.app = app2 = g.App(self.root)
        self.assertEqual(app2.folder, os.path.normpath(self.d))
        self.assertEqual(app2.state['channel'], 1)
        self.root.after_cancel(app2._after_id)
        self.root.destroy()
        for junk in ['{', '[]', '{"folder": 5, "channel": "x", "interval": "y"}', '{"interval": -3}']:
            open(g.SETTINGS_PATH, 'w').write(junk)
            self.root = __import__('tkinter').Tk()
            self.app = app3 = g.App(self.root)
            self.assertIn(app3.state['channel'], (1, 2))
            self.assertGreaterEqual(app3.state['interval'], 0.05)
            self.root.after_cancel(app3._after_id)
            self.root.destroy()
        self.root = __import__('tkinter').Tk()
        self.app = g.App(self.root)


class TestScaledLayout(unittest.TestCase):
    def test_150pct_scaling_on_small_laptop_screen(self):
        import gc
        import tkinter as tk
        d = tempfile.mkdtemp()
        old = g.SETTINGS_PATH
        g.SETTINGS_PATH = os.path.join(d, 's.json')
        gc.disable()
        root = tk.Tk()
        try:
            root.tk.call('tk', 'scaling', 1.5 * 96 / 72)      # what Windows at 150 % reports
            app = g.App(root)
            self.assertAlmostEqual(app.scale, 1.5, places=2)
            root.geometry('1366x740')
            for _ in range(20):
                root.update()
                time.sleep(0.01)
            W = root.winfo_width()
            must_fit = [app.btn_export, app.btn_load, app.btn_rec, app.btn_stop, app.btn_on, app.btn_off,
                        app.btn_mode, app.btn_zero, app.btn_view, app.btn_full, app.btn_connect, app.ch_box]
            for w in must_fit:
                x = w.winfo_rootx() - root.winfo_rootx()
                self.assertGreaterEqual(w.winfo_width(), w.winfo_reqwidth() - 2, str(w))
                self.assertLessEqual(x + w.winfo_width(), W + 1, '%s cut off' % w)
            self.assertGreater(app.plot.c.winfo_height(), 250)
            root.after_cancel(app._after_id)
        finally:
            root.destroy()
            gc.collect()
            gc.enable()
            g.SETTINGS_PATH = old
            shutil.rmtree(d, ignore_errors=True)


class TestPerformance(GuiBase):
    def test_14h_recording_redraw(self):
        a = self.app
        n = 14 * 3600 * 4             # 14 h at 4 Hz (= 201,600 samples)
        rec = g.Recording(channel=2)
        rec.t = [i * 0.25 for i in range(n)]
        rec.ts = [''] * n
        rec.v = [1.25 + 0.1 * math.sin(i / 500) + RNG.gauss(0, 0.002) for i in range(n)]
        rec.events = [[i, rec.t[i], g.EV_ON if k % 2 == 0 else g.EV_OFF] for k, i in enumerate(range(0, n, 2400))]
        a.rec, a.view = rec, 'record'
        a.dims = (5, 3, 0.1)
        self.pump(0.2)
        t0 = time.perf_counter()
        for _ in range(5):
            a.plot.draw()
            self.root.update()
        dt = (time.perf_counter() - t0) / 5
        print('\n  full 14 h redraw: %.0f ms' % (dt * 1000))
        self.assertLess(dt, 1.0)
        p = os.path.join(self.d, 'big.csv')
        t0 = time.perf_counter()
        g.write_csv(p, rec, g.MODE_FORCE, 1.25, 56.7, a.dims)
        back, _ = g.read_csv(p)
        print('  14 h export+load: %.1f s' % (time.perf_counter() - t0))
        self.assertEqual(len(back), n)

    def test_long_live_run_memory_bound(self):
        a = self.app
        self.connect_sim(interval=0.0)
        self.pump(2.0)
        self.assertLessEqual(len(a.live_v), g.LIVE_BUFFER_MAX)
        self.assertEqual(list(a.live_t), sorted(a.live_t))


if __name__ == '__main__':
    unittest.main(verbosity=2)
