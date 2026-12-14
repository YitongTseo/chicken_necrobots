# MVI_0020 motion analysis (filmed 2026-10-07, ~17:00-17:22 NZDT; analysed 2026-11-30)

Question: do the "bicep" (the black PPy-infused upper arm) and the wing tip move in good-stuff--MVI_0020_500x_loop5.mp4?

Source used: MVI_0020_30x.mp4 (1443 frames = 24.1 min real time, 1 frame = 1.001 s). The 500x clip is the same footage
(87 frames x 16.7 s) looped five times. Camera static (< 1 px drift, phase correlation on the styrofoam background).

Files
- good-stuff--MVI_0020_500x_loop5_realtime.mp4 (parent folder): the loop movie with real elapsed time burned in and thin yellow
  marks at the t = 0 positions of the wing tip and the muscle's upper edge, so drift shows against something fixed.
- points.jpg: where the tracked points sit.  tracks.csv / tracks.png: template (NCC) tracks, reference-corrected.
- kymographs.png: raw pixel slices through each feature stacked over time (the honest view; a moving edge = a sloped line).
- motion_edges.csv / motion_summary.png: edge positions read from the raw pixels + one-way settling fits + the triangle a
  2.5 mV/s CV would impose.  frames_0_5min_24min.jpg, diffs_0-5_5-24_0-24.jpg: frame crops and difference images.

Result
- Wing tip: drifts LEFT (toward the muscle) 6.6 px over 24 min, monotonic, no reversal (settling fit tau ~ 1240 s).
- Black muscle upper edge: moves DOWN 5.6 px, 4 of them in the first 5 min, then nearly flat (tau ~ 260 s).
- Lower edge of the black muscle: template tracker toggled +-3 px with a 1-2 min period -> NOISE (featureless black region;
  the kymograph through it is flat). Not real motion.
- Blue reference-electrode tip (control): 0.2 px. Beaker rim, black clip: still.
- The alligator clip and the wing outline light up in the 0-5 min difference image: the assembly was still settling after
  being placed/clipped. The black cable on the bench also moved between frames (someone touched it).
- Scale: not calibrated. If the beaker is ~70 mm across (600 px at the rim) 1 px ~ 0.12 mm, so 6.6 px ~ 0.8 mm at the tip,
  ~1.5 % of the visible clip-to-tip wing length (~430 px).

Against a CV: a 2.5 mV/s sweep over +-1 V has a 1600 s period and would reverse direction every 800 s; the video spans
1443 s and shows no reversal in anything. The motion is one-way settling, not a potential-driven swing. No PalmSens export
exists for this time slot (the chronopotentiometry in electrical_signals starts at 19:06 on 10.07, after the video; the
2.5 mV/s SLOW CV is from 10.08 19:21 and belongs to MVI_0040-0043), so what was applied during MVI_0020 is unrecorded.

## Follow-up (2026-11-30): lateral "sway" of the gold strip circled in `../this_part_sways.png`
The circle is the gold strip just under the waterline at frame px (837, 599) of the 30x file (located by template-matching the annotated
crop, scale 1.075). Scripts `../mvi0020_lateral_sway.py` (x-centroid, kymographs, controls, both files) and `../mvi0020_lateral_sway2.py`
(sub-pixel left/right edges of the strip, loop-to-loop check, magnified clip).
- `lateral_sway.png`: horizontal kymograph through the circle for the 30x source and for the 500x loop5 file; x-centroid traces.
- `lateral_strip_edges.png` + `lateral_strip_edges_30x.csv` / `_500x_loop5.csv`: sub-pixel edges every second (30x) and every 16.7 s (loop file).
- `circled_strip_0_5_12_24min.jpg`: the circled region at 0, 5, 12, 24 min, 2x.
- `../this_part_sways_zoom_30x_realtime.mp4`: the circled region x4 from the 30x source (1 frame = 1 s, 48 s long, NO loop restart) with the
  t = 0 edge positions drawn as fixed yellow lines.
Result: the strip's left edge (dark gap -> gold) moves -4.7 px over 24 min, monotonic apart from a +0.5 px hump at 14-15 min, frame-to-frame
noise 0.11 px, no periodic component (strongest periods carry < 6 % of the detrended power each). Right edge (gold -> glass) -4.1 px, same shape,
noise 0.5 px (1-px level-crossing flicker). The same strip above the waterline moves -0.2 px, the black muscle's left edge on the same rows
-1.2 px, the beaker wall 0. The five loops of the loop5 file are pixel-identical and match the 30x source to 0.2 px (left) / 0.6 px (right):
no re-encoding wobble. What the eye sees as swaying is the loop: within each 2.9 s loop the strip drifts 4-5 px left (and the muscle drops
~5 px), then at the seam everything snaps back right by the same amount, five times in 14.5 s. A 2.5 mV/s +-1 V CV (1600 s period) would reverse
every 800 s; nothing reverses.
Correction: the circled "string" is the thin BLACK strip between the orange stripe and the gold (frame x 830-846, rows 585-615), not the gold.
`../mvi0020_black_strip2.py` -> `black_strip_lateral.png`, `black_strip_edges_30x.csv`, `black_strip_frames.jpg` (x4 crops at 0/3/6/9/12/24 min,
yellow lines = its two edges at t = 0). Its left edge (orange -> black) -3.9 px, right edge (black -> gold) -4.7 px, centre -4.3 px over 24 min,
width constant at 16 px (+-0.8), frame-to-frame noise 0.09 px, monotonic apart from a +0.5 px hump at min 13-15; no periodic component (top
period 206 s carries 5 % of the detrended power). The orange stripe's own left edge goes +1.3 px by min 2 and back to 0 by min 20 (different,
slower shape). Same conclusion: one-way settling; the perceived sway is the 2.9 s loop restart.
