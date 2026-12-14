"""SEM image of the electropol cross-section with the electropol_02 EDS line-scan path, drawn from AZtec's own data.

Source: the AZtec project 7.24.26_FIB_SEM_EDS/aztec_project/Yitong_24JULY2026_EDS.oipx (SQLite, copied from
~/Downloads/24/Yitong_24JULY2026_EDS). Sample "electropol" > Site 1 holds the electron image electropol_03_SE
(1024 x 768, 16-bit, raw pixels in data/8c5ca42f-....dat) and three line scans drawn on it. The line exported as
electropol_02_Line.csv is SmartLine 03FC81DC-... (100 points, the only diagonal one); its Start/End are stored
as fractions of the image:  start (0.533997, 0.077266)  ->  end (0.814217, 0.517170).

Scale: the image is the same 16.10 um field as electropol_04.tif (SmartSEM bar, 7.10 kX), and registers onto it
with an isotropic transform, so pixels are square: 16.10 / 1024 um per px.
Note: AZtec's exported distances are TILT-CORRECTED along the image y axis (x 1.343): the drawn line is 6.97 um
in projection, and becomes exactly 8.41 um with that y factor -- the same factor turns the two vertical lines on
this site (3.72 / 4.58 um projected) into their exported 5.00 / 6.15 um.

BEAM OFFSET (inferred, 2026-11-27): the beam did not scan exactly where AZtec draws the lines. All three line scans
on this site agree only if the real path sits ~(+30, +60) px (right, down; ~0.47 / 0.94 um in projection) from the
stored coordinates: line 02 then leaves the Pt-coated crust at 2.58 um (data: Pt drops at 2.6 um), line 03 (running
up) reaches the crust at ~4.1 um (data: C drops at ~4.1 um), and line 01 starts on the face (data: no Pt at all).
Drawn where stored, all three disagree (02 at 4.22 um, 03 at 2.63 um, 01 starting on Pt crust). The 10:43 Pt X-ray
map, sampled along the shifted line 02, also drops at 2.5 um (3.8 um unshifted). Image-to-image drift over the
next 7.5 min was only ~11 px, so this is a beam-placement offset, not specimen drift. dy is tight (55-64 px);
dx is loose (14-47 px). The line is drawn at the shifted position.

Output: paper_figures/sem_electropol_02_linescan.png (native 1024 x 768): line with a tick every 1 um of scan
distance (0-8 um): black over the bright Pt-coated crust (0-FACE_UM), white with a thin black border over the
dark FIB face (FACE_UM-8.41 um). No labels, no scale bar. The EDS plot's x-axis carries the same two-tone strip.
Run:  python paper_figures/sem_electropol_02_linescan.py
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "sem_electropol_02_linescan.png"
DAT = ROOT / "7.24.26_FIB_SEM_EDS/aztec_project/data/8c5ca42f-ea6e-4198-9287-36f5d51aa2df.dat"

W, H = 1024, 768
UM_PER_PX = 16.10 / W
START, END = (0.533997, 0.077266), (0.814217, 0.517170)
SCAN_UM = 8.41
BEAM_OFFSET_PX = np.array([30.0, 60.0])   # inferred beam-placement offset (see docstring)

FACE_UM = 2.60   # crust -> face along the SHIFTED line (brightness check printed below; Pt drop in the data: 2.6 um)
LINE_PX, TICK_PX, TICK_HALF, EDGE_PX = 5, 4, 10, 1   # widths / tick half-length / black border on white (px)


def main():
    raw = np.frombuffer(DAT.read_bytes()[: W * H * 2], dtype="<u2").reshape(H, W).astype(float)
    lo, hi = np.percentile(raw, [0.2, 99.8])
    img = Image.fromarray((np.clip((raw - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).convert("RGB")

    p0 = np.array([START[0] * W, START[1] * H]) + BEAM_OFFSET_PX
    p1 = np.array([END[0] * W, END[1] * H]) + BEAM_OFFSET_PX
    print(f"start {p0.round(1)}  end {p1.round(1)}  projected length {np.hypot(*(p1 - p0)) * UM_PER_PX:.2f} um")

    # check FACE_UM: first point after the crust where the smoothed brightness falls below the crust/face midpoint
    f = np.linspace(0, 1, 1001)
    v = np.array([raw[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4].mean() for x, y in p0 + f[:, None] * (p1 - p0)])
    v = np.convolve(v, np.ones(9) / 9, mode="same")
    thr = (np.median(v[(f > 0.02) & (f < 0.25)]) + np.median(v[f > 0.5])) / 2
    dark = v < thr                                                # face from the first point that STAYS dark
    first_dark = next(i for i in range(len(f)) if dark[i:i + 60].all())   # (60 samples ~0.5 um; skips crust pores)
    print(f"crust -> face at {f[first_dark] * SCAN_UM:.2f} um (FACE_UM = {FACE_UM})")

    at = lambda d: p0 + (d / SCAN_UM) * (p1 - p0)            # scan distance (tilt-corrected um) -> pixel
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    n = np.array([-u[1], u[0]])                               # perpendicular
    ticks = np.arange(0, SCAN_UM + 1e-9, 1.0)
    dr = ImageDraw.Draw(img)
    # light part (crust): solid black
    dr.line([tuple(at(0)), tuple(at(FACE_UM))], fill="black", width=LINE_PX)
    for d in ticks[ticks <= FACE_UM]:
        c = at(d); dr.line([tuple(c - n * TICK_HALF), tuple(c + n * TICK_HALF)], fill="black", width=TICK_PX)
    # dark part (cut face): white with a thin black border (black drawn first, slightly wider and longer)
    dark = ticks[ticks > FACE_UM]
    dr.line([tuple(at(FACE_UM)), tuple(at(SCAN_UM) + u * EDGE_PX)], fill="black", width=LINE_PX + 2 * EDGE_PX)
    for d in dark:
        c = at(d); h = TICK_HALF + EDGE_PX
        dr.line([tuple(c - n * h), tuple(c + n * h)], fill="black", width=TICK_PX + 2 * EDGE_PX)
    dr.line([tuple(at(FACE_UM)), tuple(at(SCAN_UM))], fill="white", width=LINE_PX)
    for d in dark:
        c = at(d); dr.line([tuple(c - n * TICK_HALF), tuple(c + n * TICK_HALF)], fill="white", width=TICK_PX)
    img.save(OUT)
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
