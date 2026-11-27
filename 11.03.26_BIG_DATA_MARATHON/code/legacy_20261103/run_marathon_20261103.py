"""Run both 11.03.26 marathon runs (LENGTH = strain, FORCE = stress) through marathon_pipeline."""
from marathon_pipeline import Config, run

strain = run(Config(pot="11.03.26-strain_potentials.csv", scope="11.03.26_pure_ppy_strain_scope_log_20261103_120400.csv",
                    mode="LENGTH", out="marathon_20261103_strain_", title="11.03.26 pure PPy, LENGTH (isotonic)",
                    length_gain_um_per_V=+413.0))
print("\n\n")
stress = run(Config(pot="11.03.26-stress_data_pureppy.csv", scope="11.03.26_stress_pure_ppy_scope_log_20261103_150459.csv",
                    mode="FORCE", out="marathon_20261103_stress_", title="11.03.26 pure PPy, FORCE (isometric)"))
