import pandas as pd
import matplotlib.pyplot as plt

# === INPUT (από το Stage 11) ===
CSV_PATH = r"C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage11_20260116_134835\stage11_admin_level_x_topic_percentages.csv"

# === OUTPUT (βάλε το όπου θες για Chapter 4 figures) ===
OUT_PNG = r"C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage11_20260116_134835\fig_4_8_admin_level_x_topic_stacked.png"

# Load
df = pd.read_csv(CSV_PATH)

# Αναμένουμε 1η στήλη = admin_level και οι υπόλοιπες = topic ids
# Κάνε set index στο admin_level
admin_col = df.columns[0]
df_plot = df.set_index(admin_col)

# Τα topics ως αριθμοί (αν είναι strings), και ταξινόμηση Topic 0..9
def _topic_sort_key(c):
    # πιάνει "0", "1", ... ή "topic_0" κλπ
    s = str(c).lower().replace("topic", "").replace("_", "").strip()
    try:
        return int(s)
    except:
        return 999

df_plot = df_plot[sorted(df_plot.columns, key=_topic_sort_key)]

# Plot
ax = df_plot.plot(kind="bar", stacked=True, figsize=(9, 4))

ax.set_xlabel("")  # καθαρό
ax.set_ylabel("% within admin level")
ax.set_title("Dominant topic distribution by administrative level (stacked %)")

# Legend
ax.legend(title="Topic ID", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
plt.close()

print(f"Saved: {OUT_PNG}")
