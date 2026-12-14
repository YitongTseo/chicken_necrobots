"""Burn real time and the nominal CV potential into the two 100x clips (1 frame = 3.337 s). Potential assumes the video
started at the CV start (+1 V, sweeping down); the true offset is unknown but <= ~40 s for MVI_0040-0043."""
import cv2, numpy as np, subprocess
from pathlib import Path
SPF = 100 / (30000 / 1001)
for src, dst, period, rate, ncyc in [("good_stuff/2.5mVpersec_4cycles_MVI_0040-0043_100x.mp4", "good_stuff/2.5mVpersec_4cycles_MVI_0040-0043_100x_realtime.mp4", 1600, "2.5 mV/s", 4),
                                      ("good_stuff/10.08.26_10mVpersec_CV_good_construct_MVI_0035_100x.mp4", "good_stuff/10.08.26_10mVpersec_CV_MVI_0035_100x_realtime.mp4", 400, "~10 mV/s", 3)]:
    c = cv2.VideoCapture(src); N = int(c.get(7)); W, H = int(c.get(3)), int(c.get(4)); tmp = "cv_clips_motion/_tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30000 / 1001, (W, H)); i = 0
    while True:
        ok, f = c.read()
        if not ok: break
        t = i * SPF; E = 4 * abs((t / period) % 1 - 0.5) - 1; cyc = min(int(t // period) + 1, ncyc)
        cv2.rectangle(f, (0, H - 70), (W, H), (0, 0, 0), -1)
        cv2.putText(f, f"real time {int(t//60):02d}:{int(t%60):02d}   100x: 1 frame = 3.3 s", (20, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(f, f"CV {rate}, cycle {cyc}/{ncyc}: nominal E = {E:+.2f} V (if video start = CV start)", (760, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        # potential bar: -1 .. +1 V
        bx0, bx1, by = W - 330, W - 30, H - 35; cv2.line(f, (bx0, by), (bx1, by), (200, 200, 200), 2); xe = int(bx0 + (E + 1) / 2 * (bx1 - bx0)); cv2.circle(f, (xe, by), 10, (0, 255, 255), -1)
        cv2.putText(f, "-1 V", (bx0 - 5, by - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1); cv2.putText(f, "+1 V", (bx1 - 30, by - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        vw.write(f); i += 1
    vw.release(); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", dst], check=True); Path(tmp).unlink(); print("wrote", dst, i, "frames")
