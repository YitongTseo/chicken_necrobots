SCOPE LOGGER  (GW Instek GDS-2302A + Aurora lever)
==================================================

Only scope_logger_gui.py is needed. It uses plain Python 3 (python.org installer),
with nothing to pip install.

START
  Windows: double-click run_scope_logger.bat
           or in a terminal:  python scope_logger_gui.py
  Mac:     python3 scope_logger_gui.py
  To try it without a scope:  python scope_logger_gui.py --sim

ONE-TIME SETUP (Windows)
  - On the scope: Utility -> I/O -> USB Device Port = Computer.
  - Install the GW Instek USB driver once, so the scope shows up as a COM port
    (Device Manager -> Ports). Then choose "Auto-detect" and press Connect.

USE
  Connect -> Record -> (Stim ON / Stim OFF markers) -> Stop -> type a name -> Export CSV
  - FORCE / LENGTH button: switches the right axis between force (mN) and
    displacement (um). The left axis is always the raw scope voltage.
  - Zero: sets the current reading as 0 mN / 0 um.
  - Dimensions...: optional; adds a third axis (stress in kPa or strain in %).
  - Drag a box on the graph to zoom in. "Full view" (or double-click) shows the whole run.
  - Export asks before overwriting. A backup file (autosave_*.csv) is written while
    recording and removed after a successful export.
  - If the USB connection drops mid-recording, the recording keeps going and the
    program reconnects automatically. If the scope stays silent, power-cycle it.

CALIBRATION (original values; change them under Calibration...)
  force = (V - zero) x 56.7 mN/V
  displacement = (V - zero) x 413 um/V   (0.4130 mm/V). The sign depends on the
  mount, so flip it if displacement goes the wrong way.

CSV columns: elapsed_s, timestamp, ch1_MEAN_V, ch2_MEAN_V, force_mN or displacement_um,
[stress_kPa or strain_pct], event, cal_gain, cal_zero_V
(the first four match the older scope_logger.py, so existing notebooks still read it)
