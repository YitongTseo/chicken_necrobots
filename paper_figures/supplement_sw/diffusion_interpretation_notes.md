# What the square-wave τ does (and doesn't) say — discussion notes, 2026-12-05

Companion to `sw_diffusion_fits.py`, `sw_diffusion_fits_equations.pdf`, `sw_diffusion_fits_tau_combined.csv`.

## 1. Numbers in hand

| | thickness | τ (50–200 s holds, strain+stress pooled) | D = L²/(π²τ) |
|---|---|---|---|
| PPy film #2, #4 | ~25 µm | 11–19 s | ~0.05 × 10⁻⁶ cm²/s |
| ALONG 2–4 | 95–155 µm | 30–34 s | ~0.3–0.8 × 10⁻⁶ |
| AGAINST 2–3 | | 25–30 s | ~0.4–1.8 × 10⁻⁶ |

- τ vs hold time is a weak power law: τ ∝ hold^0.30 (ALONG), ^0.36 (AGAINST), ^0.10 (PPy film).
- **Read the exponent as:** 0 = one intrinsic time constant; 1 = τ just tracks the measurement window.
  0.1–0.36 → τ is mostly a property of the sample + cell. This does NOT prove diffusion: RC charging also gives ~0.
  The tissue's nonzero exponent means longer holds pick up a slower tail (creep / second process / spread of τ).
- **τ is similar for film and tissue; D is not.** The tissue's D comes out 10–30× higher only because a larger L
  goes into L²/(π²τ). The real finding is "τ barely changes with thickness". Compare τ, not D.

## 2. Comparison with Harjo et al. 2020 (PLoS ONE, Fig 5)

- Same slab model, but they fit charge (ln(1 − Q/Q_t) vs t) and normalise to the charge at the END of each step.
- Their D is linear in f → their τ ≈ 4–6 % of the hold at every f (0.3 s at 5 s holds, 8 s at 200 s). That is
  most likely a measurement-window artefact. Our fits (free amplitude, τ ≤ hold) don't force this.
- Their dashed lines are visual guides ("shown for orientations"). For us, don't draw linear D–f lines; a
  log–log power-law line on τ vs hold, with the exponent printed, is the meaningful version.
- No positive strain-rate vs D trend in our data (r = 0.19 ALONG, −0.63 AGAINST and PPy), unlike their Fig 5b.
- Our tissue D is ~3–20× below theirs at matching f (convention h vs h/2 in their paper unverified).

## 3. Why τ might not scale with thickness — three explanations (not exclusive)

1. **RC-limited.** Rs(EIS) × C(CV) ≈ 8–31 s ≈ τ. The step response would then be the cell's charging time,
   and the square wave doesn't see diffusion at all.
2. **Diffusion length ≠ piece thickness (porous scaffold).** Electrolyte soaks the tissue; ions only cross the
   local PPy coating on the fibres, which may be about film-thin. (Harjo's argument for nanofibre scaffolds.)
   If true: the tissue adds no kinetic penalty.
3. **Only a surface skin is active** (PPy, or the part ions reach within a hold, is a layer on each face).
   Then τ is set by skin thickness, which similar electropolymerisation would keep about constant.

Also: the tissue thickness range is narrow (95–155 µm, L² varies only 2.7×), so most of the thickness
lever arm comes from the film-vs-tissue comparison.

## 4. What the existing capacitance data say about "surface only"

From `11.03.26_BIG_DATA_MARATHON/results/ecsa/ecsa_by_piece.csv` (CV half-gap / scan rate at 2.5 mV/s):

| | C per piece volume (F/cm³) | C per footprint (mF/cm²) |
|---|---|---|
| PPy film #2–4 | 36–157 (mean ~94) | 209–368 |
| ALONG 2–4 | 82–141 | 767–1364 |
| AGAINST 2–3 | 24–30 | 370–424 |

- **Against skin-only:** ALONG matches the film per total volume and stores 2–4× more per footprint. In a slow
  CV, charge reaches well into the ALONG pieces.
- **For skin-only / partial penetration:** AGAINST stores ~3× less per volume than the film.
  Stress per charge: film 0.85, AGAINST 0.10, ALONG 0.04 kPa per C/cm³, which fits an active skin pulling a passive core.
- **The test isn't sharp:** the film's own spread (36–157 F/cm³) is too wide to detect a 2× dilution.
- **Depth may depend on timescale:** C drops ~70× from 2.5 to 200 mV/s. A slow CV (~800 s per sweep) can reach
  deep while a 20–100 s hold sees mostly the outer part.
- So if the square wave is surface-dominated and the slow CV is bulk-active, both readings can be true at once.

## 5. Planned experiments

### a) Redox-probe (ferricyanide) area test — planned
- Randles–Sevcik: i_p = 2.69×10⁵ n^{3/2} A D^{1/2} C v^{1/2} → A = area where the probe's diffusion layer forms
  (~√(Dt) ≈ 20–60 µm at 5–100 mV/s), i.e. mostly the outer, solution-facing envelope, not internal surface.
- **Key comparison:** C (capacitance; all stored charge) / A_probe (outer area), constructs vs film.
  Much higher for constructs → active material behind the surface (against skin-only). Similar → skin-like.
- **i_p vs v:** ∝ √v = semi-infinite diffusion to the outer surface; ∝ v at slow scans = thin-layer behaviour
  in pores (solution gets inside).
- Pitfalls:
  - **Background:** pieces store 50–130 mF → charging current ~0.5–5 mA at 50 mV/s, as big as or bigger than a 5 mM
    ferricyanide peak on ~1 cm² (~0.8 mA). Run blank CVs and subtract them, use 5–10 mM, and favour slow scans
    (i_p ∝ √v beats i_c ∝ v).
  - **Ferricyanide is a PPy dopant** (multiply charged anion) and can exchange into the film.
    Ferrocenemethanol (~1 mM, neutral, outer-sphere) is the cleaner probe; Ru(NH₃)₆³⁺ sits where PPy is less conductive.
  - **Electrolyte:** needs aqueous supporting electrolyte (0.1 M KCl), so treat it as structural, not in-operation, if actuating in LiTFSI-PC.
  - **Order:** do it after actuation, or on sister pieces.
- Design:
  - pieces: film, ALONG, AGAINST, plus bare decell as a negative control (should give ~no signal)
  - calibration: a flat GC or Pt electrode of known area to confirm D
  - CVs: 5, 10, 20, 50, 100, 200 mV/s, each with a blank
  - report: A_probe per footprint, C / A_probe, and whether i_p follows √v or v
- Won't give PPy penetration depth. Only a cross-section (FIB-SEM or EDS for S/N/dopant, or staining) does.

### b) RC tests — if possible
- Change cell RC without touching the sample: electrolyte concentration (changes Rs) or a larger counter electrode.
  If τ follows Rs·C, the step response is RC-limited.
- No new data needed: plot τ against each piece's own Rs·C (EIS Rs × CV C). A ~1:1 trend → RC.

### c) Cross-section / loading
- PPy depth through the thickness (FIB-SEM or EDS, staining). The 7.24 FIB-SEM crust (~few µm) was a different sample.
- PPy mass gain vs footprint area vs volume across pieces of different thickness: loading ∝ area → surface layer.

## 6. Suggested wording (current state)

"Response time constants were similar for films and constructs (τ ≈ 10–35 s) and scaled weakly with hold time
(τ ∝ hold^0.1–0.36). They did not scale with thickness and are comparable to the cell RC time, so the apparent
D values are upper-bound kinetic descriptors, not material diffusion coefficients."

## 5. Update 2026-12-09: RC test (series resistor, PPy 6)
Explanation 1 (RC-limited) is ruled out for STRAIN.
- Adding series R slows the current (tau 28 -> 61 s), but strain t50 stays at 21-27 s. Only the strain amplitude falls.
- The current tau is the cell's charging time. That is why it is the same for film, tissue and even decell, which has no PPy.
- The strain tau is an intrinsic material response that follows the potential/charge with its own lag. Two candidates, not yet separable:
  - solvent/osmotic swelling kinetics
  - viscoelastic response of the network
- Test to separate them: a voltage-free force step in LENGTH mode, then compare the creep tau with the actuation tau. Also repeat the RC test on a tissue piece.
