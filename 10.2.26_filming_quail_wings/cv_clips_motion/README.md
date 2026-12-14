# Does the quail wing move with the CV? (10.08 clips, analysed 2026-11-30)

Clips (100x: 1 frame = 100/29.97 = 3.337 s real):
- `good_stuff/2.5mVpersec_4cycles_MVI_0040-0043_100x.mp4` - 1930 frames = 107.3 min; PalmSens export `SLOW_CV_4cycles` (start 19:21:13, 2.5 mV/s, +1 -> -1 -> +1 V, 4 cycles = 6400 s, period 1600 s, reversal every 800 s).
- `good_stuff/10.08.26_10mVpersec_CV_good_construct_MVI_0035_100x.mp4` - 390 frames = 21.7 min; export `goingbacktoolder_quail_wing_CV` (18:29:15, ~10 mV/s, 3 cycles, period 400 s).
Video-to-CV offset is unknown (<= ~40 s for 0040-0043 from the durations); the CV phase is fitted, so the test does not depend on it.

Scripts: `../cv_clips_motion.py` (tracking: Shi-Tomasi corners in the wing box on a reference frame after the initial camera adjustment,
NCC 31 px templates, +-25 px search, sub-pixel; static refs = beaker rim x2, grey box; saves all tracks) -> `../cv_clips_analyse.py`
(rejects lost points: NCC < 0.6 or match at the search border, keeps points locked >= 90 % of frames; camera = median of refs; group medians
for muscle / mid / tip thirds; 2nd-order detrend; best-phase CV-triangle fit; amplitude spectrum) -> `*_motion_clean.png`, `summary_clean.csv`.
`../cv_clips_overlay.py` -> `good_stuff/*_realtime.mp4` with real time and the nominal potential burned in.

Camera: both clips start with 10-15 s of camera adjustment (frames 1-5 / 2-3), then static to < 0.1 px frame-to-frame. In 0040-0043 the
image goes dark / is occluded briefly at 55.1-57.3 min and 93.5-96 min (someone in front of the light; spikes in all traces) and at 77.4 min
the wing shifts ~1.5 px and a crumpled black piece hanging under the muscle (present small from ~57 min) becomes much larger: an intervention
in the beaker. The white reference-electrode rod moved 18 px during the run and is excluded from the camera refs.

Result: no motion at the CV period in either clip.
- 0035 (10 mV/s): all groups drift < 3 px total, rms about trend 0.1-0.3 px, best CV-triangle amplitude <= 0.11 px.
- 0040-0043 (2.5 mV/s): muscle/tip rms about trend ~1 px (dominated by the occlusion spikes), best CV-triangle amplitude <= 0.27 px (tip y).
  That 0.15-0.3 px lock-in is what the slow wander gives at ANY period: on the clean first 55 min (2 full cycles) the best amplitude at 1600 s
  is 0.148 px vs median 0.116 / 95th pct 0.174 px for arbitrary periods 900-3000 s. Not distinguishable from noise.
Scale ~0.09 mm/px (beaker ~800 px wide if 70 mm), so the upper bound on CV-locked tip motion is ~0.03 mm; the earlier 11.28 run 1 bound was ~1 px.
First-pass tracker figures without lost-point rejection showed a fake 20 px "mid" square wave: points on the reflective upper wing edge
jumping to the search border. Always reject border hits.
