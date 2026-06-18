#EIS Ion Conductivity Analyzer
##Instrument: Biologic HTCC (two Pt electrodes)
##ion conductivity of liquid electrolytes for lithium-ion batteries.
##to run: python eis_analyzer.py your_data.xlsx

import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats
from openpyxl.styles import Font, Border

# ─── Constants ────────────────────────────────────────────────────────────────

DEFAULT_CELL_CONSTANT = 1.05   # cm⁻¹
DEFAULT_R2_THRESHOLD  = 0.9990


# ─── Column detection ─────────────────────────────────────────────────────────

def _match(col: str, patterns: list[str]) -> bool:
    c = col.lower().replace(" ", "").replace("(", "").replace(")", "").replace("/", "").replace("-", "").replace("_", "")
    return any(p in c for p in patterns)


def detect_columns(df: pd.DataFrame) -> tuple[str, str, str]:

    freq_patterns = ["freq", "hz", "fhz", "frequency"]
    zre_patterns  = ["zre", "rez", "realz", "re(z)", "zr", "zreal"]
    zim_patterns  = ["zim", "imz", "imagz", "im(z)", "zimag", "negzim", "minuszim", "-zim", "zimg"]

    freq_col = zre_col = zim_col = None
    for col in df.columns:
        if not freq_col and _match(col, freq_patterns):
            freq_col = col
        elif not zre_col and _match(col, zre_patterns):
            zre_col = col
        elif not zim_col and _match(col, zim_patterns):
            zim_col = col

    missing = [name for name, val in [("Frequency", freq_col), ("Zre", zre_col), ("Zim", zim_col)] if val is None]
    if missing:
        raise ValueError(
            f"Could not auto-detect columns: {missing}.\n"
            f"Available columns: {list(df.columns)}\n"
            "Rename your columns to contain 'Freq', 'Zre', 'Zim' (case-insensitive)."
        )
    return freq_col, zre_col, zim_col


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data(path: str, sheet=0) -> pd.DataFrame:

    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=sheet)

    freq_col, zre_col, zim_col = detect_columns(df)
    print(f"  Detected columns → Freq: '{freq_col}' | Zre: '{zre_col}' | Zim: '{zim_col}'")

    out = pd.DataFrame({
        "freq": pd.to_numeric(df[freq_col], errors="coerce"),
        "Zre":  pd.to_numeric(df[zre_col],  errors="coerce"),
        "Zim":  pd.to_numeric(df[zim_col],  errors="coerce").abs(),
    }).dropna().query("freq > 0").sort_values("freq", ascending=False).reset_index(drop=True)

    print(f"  Loaded {len(out)} valid points  |  "
          f"freq range: {out['freq'].max():.1f} – {out['freq'].min():.4f} Hz")
    return out


# ─── Linear region detection ──────────────────────────────────────────────────

def _R2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    ##Return (slope, intercept, R2) for a simple OLS fit.
    res = stats.linregress(x, y)
    return res.slope, res.intercept, res.rvalue ** 2


def find_linear_region(df: pd.DataFrame, R2_thresh: float = DEFAULT_R2_THRESHOLD) -> dict:
    #Exhaustively search all contiguous sub-windows of the data and find the
    #one that maximises (n_points x log10_freq_span) while satisfying R2 ≥ threshold.
    #Falls back to a lower threshold (−0.005 per step) if nothing is found.

    x = df["Zre"].values
    y = df["Zim"].values
    n = len(x)
    best = None

    for start in range(n - 4):
        for end in range(start + 4, n):
            xi, yi = x[start:end+1], y[start:end+1]
            slope, intercept, R2 = _R2(xi, yi)
            if R2 >= R2_thresh:
                span = np.log10(max(df["freq"].iloc[start] / df["freq"].iloc[end], 1.001))
                score = (end - start + 1) * span
                if best is None or score > best["score"]:
                    best = dict(start=start, end=end, slope=slope, intercept=intercept, R2=R2, score=score)

    if best is None:
        if R2_thresh > 0.950:
            print(f"  No region found at R2≥{R2_thresh:.4f}, relaxing threshold…")
            return find_linear_region(df, R2_thresh - 0.005)
        raise RuntimeError("Could not find a linear region even at R2≥0.95.")

    best["sub"] = df.iloc[best["start"]:best["end"]+1].copy()
    best["x_intercept"] = -best["intercept"] / best["slope"]
    return best


# ─── Conductivity calculation ─────────────────────────────────────────────────

def ion_conductivity(r_bulk: float, cell_constant: float = DEFAULT_CELL_CONSTANT) -> float:
    #σ (mS/cm) = K (cm⁻¹) / R_bulk (Ω)   →   result in mS/cm.
    return cell_constant / r_bulk


# ─── Excel export ─────────────────────────────────────────────────────────────
 
def export_results(df: pd.DataFrame, region: dict, conductivity: float, cell_constant: float, out_path: str):
    #Write all analysis results to a multi-sheet Excel file:
    #'All Data'   : every point with a flag showing if it was used in the fit
    #'Fit Summary': equation, x-intercept, R², conductivity, etc.
  
    start, end = region["start"], region["end"]
    slope, intercept, R2 = region["slope"], region["intercept"], region["R2"]
    x_int = region["x_intercept"]
 
    # ── Sheet 1: all data points with usage flag ──
    all_df = df.copy()
    status = []
    for i in range(len(all_df)):
        if i < start:
            status.append("Excluded (high-f)")
        elif i <= end:
            status.append("Fitted")
        else:
            status.append("Excluded (low-f)")
    all_df["Status"] = status
    all_df["Fitted -Zim (Ω)"] = np.where(
        all_df["Status"] == "Fitted",
        slope * all_df["Zre"] + intercept,
        np.nan
    )
    all_df = all_df.rename(columns={"freq": "Freq. (Hz)", "Zre": "Zre (Ω)", "Zim": "-Zim (Ω)"})
 
    # ── Sheet 2: fit summary ──
    lin = region["sub"]
    summary_df = pd.DataFrame({
        "Parameter": [
            "Linear fit equation",
            "Slope (m)",
            "Intercept (b)",
            "R2 (COD)",
            "X-intercept / Bulk resistance (R_bulk)",
            "Cell constant (K)",
            "Ion conductivity (σ)",
            "Points used in fit",
            "Total points in dataset",
            "Linear region freq. max",
            "Linear region freq. min",
        ],
        "Value": [
            f"-Zim = {slope:.6f} * Zre + ({intercept:.6f})",
            slope,
            intercept,
            R2,
            x_int,
            cell_constant,
            conductivity,
            len(lin),
            len(df),
            lin["freq"].max(),
            lin["freq"].min(),
        ],
        "Unit": [
            "", "", "Ω", "", "Ω", "cm⁻¹", "mS/cm", "", "", "Hz", "Hz"
        ]
    })
 
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Fit Summary", index=False)
        all_df.to_excel(writer, sheet_name="All Data", index=False)

        for sheet_name in ["Fit Summary", "All Data"]:
            ws = writer.sheets[sheet_name]
            for row in ws.iter_rows():
                for cell in row:
                    cell.font = Font(size=11, bold=False, )
                    cell.border = Border()

    print(f"  Results exported → {out_path}")


# ─── Plotting ─────────────────────────────────────────────────────────────────

COLORS = dict(
    all_pts  = "#B4B2A9",
    linear   = "#1D9E75",
    hi_excl  = "#D85A30",
    lo_excl  = "#378ADD",
    fit_line = "#D85A30",
    intercept= "#BA7517",
)


def plot_eis(df: pd.DataFrame, region: dict, conductivity: float, cell_constant: float, save_path: str | None = None):

    start, end = region["start"], region["end"]
    slope, intercept = region["slope"], region["intercept"]
    x_int, R2 = region["x_intercept"], region["R2"]

    hi_excl = df.iloc[:start]
    linear  = df.iloc[start:end+1]
    lo_excl = df.iloc[end+1:]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("EIS Analysis – Ion Conductivity", fontsize=14, fontweight="bold", y=0.98)

    # ── Left: Nyquist plot ────────────────────────────────────────────────────
    ax = axes[0]
    ax.scatter(df["Zre"], df["Zim"], color=COLORS["all_pts"], s=30, zorder=1, label="_all")

    if not hi_excl.empty:
        ax.scatter(hi_excl["Zre"], hi_excl["Zim"], color=COLORS["hi_excl"], s=60, zorder=3, label=f"Excluded high-f  ({len(hi_excl)} pts)")

    ax.scatter(linear["Zre"], linear["Zim"], color=COLORS["linear"], s=80, zorder=4, label=f"Linear region  ({len(linear)} pts)")

    if not lo_excl.empty:
        ax.scatter(lo_excl["Zre"], lo_excl["Zim"], color=COLORS["lo_excl"], s=60, zorder=3, label=f"Excluded low-f  ({len(lo_excl)} pts)")

    # regression line
    x_plot = np.linspace(max(0, x_int * 0.9), df["Zre"].max() * 1.05, 300)
    y_plot = slope * x_plot + intercept
    mask = y_plot >= 0
    ax.plot(x_plot[mask], y_plot[mask], color=COLORS["fit_line"], linestyle="--", linewidth=1.5, zorder=5, label=f"Linear fit  R2={R2:.5f}")

    # x-intercept marker
    ax.axvline(x_int, color=COLORS["intercept"], linestyle=":", linewidth=1.2, zorder=2)
    ax.annotate(f"R$_{{bulk}}$ = {x_int:.3f} Ω",
                xy=(x_int, 0), xytext=(x_int + (df["Zre"].max()-df["Zre"].min())*0.03, df["Zim"].max()*0.06),
                fontsize=9, color=COLORS["intercept"],
                arrowprops=dict(arrowstyle="->", color=COLORS["intercept"], lw=1))

    ax.set_xlabel("Z$_{re}$  (Ω)", fontsize=11)
    ax.set_ylabel("−Z$_{im}$  (Ω)", fontsize=11)
    ax.set_title("Nyquist Plot", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, framealpha=0.6)
    ax.grid(True, alpha=0.2)

    # ── Right: summary panel ──────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.axis("off")

    freq_min = linear["freq"].min()
    freq_max = linear["freq"].max()

    summary = [
        ("RESULTS", None, True),
        ("", None, False),
        ("Ion conductivity (σ)", f"{conductivity:.4f} mS/cm", False),
        ("Bulk resistance (R_bulk)", f"{x_int:.4f} Ω", False),
        ("Cell constant (K)", f"{cell_constant:.4f} cm⁻¹", False),
        ("Formula", "σ = K / R_bulk", False),
        ("", None, False),
        ("REGRESSION", None, True),
        ("", None, False),
        ("Slope", f"{slope:.6f}", False),
        ("Intercept", f"{intercept:.6f}", False),
        ("R2 (COD)", f"{R2:.7f}", False),
        ("", None, False),
        ("LINEAR REGION", None, True),
        ("", None, False),
        ("Points used", f"{len(linear)} / {len(df)}", False),
        ("Freq. range", f"{freq_max:.1f} – {freq_min:.4f} Hz", False),
        ("Freq. span", f"{np.log10(freq_max/freq_min):.2f} decades", False),
    ]

    y_pos = 0.97
    for label, value, is_header in summary:
        if is_header:
            ax2.text(0.02, y_pos, label, fontsize=10, fontweight="bold", color="#2C2C2A", transform=ax2.transAxes, va="top")
            ax2.plot([0.02, 0.98], [y_pos - 0.01, y_pos - 0.01], color="#B4B2A9", linewidth=0.5, transform=ax2.transAxes)
            y_pos -= 0.05
        elif label == "":
            y_pos -= 0.02
        else:
            ax2.text(0.04, y_pos, label, fontsize=9.5, color="#5F5E5A", transform=ax2.transAxes, va="top")
            ax2.text(0.96, y_pos, value, fontsize=9.5, color="#2C2C2A", transform=ax2.transAxes, va="top", ha="right", fontweight="500")
            y_pos -= 0.055

    # R2 bar
    bar_y = y_pos - 0.04
    ax2.text(0.04, bar_y + 0.025, "R2 quality", fontsize=8, color="#888780", transform=ax2.transAxes, va="bottom")
    bar_rect_bg = mpatches.FancyBboxPatch((0.04, bar_y - 0.01), 0.92, 0.022, boxstyle="round,pad=0.002", facecolor="#D3D1C7", transform=ax2.transAxes, zorder=2)
    bar_rect_fg = mpatches.FancyBboxPatch((0.04, bar_y - 0.01), 0.92 * R2, 0.022, boxstyle="round,pad=0.002", facecolor="#1D9E75", transform=ax2.transAxes, zorder=3)
    ax2.add_patch(bar_rect_bg)
    ax2.add_patch(bar_rect_fg)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved → {save_path}")
    plt.show()



# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="EIS Ion Conductivity Analyzer for Li-ion liquid electrolytes."
    )
    parser.add_argument("file", nargs="?", default=None,
                        help="Path to Excel (.xlsx/.xls) or CSV file")
    parser.add_argument("--sheet", default=0,
                        help="Sheet name or index (default: 0)")
    parser.add_argument("--R2", type=float, default=DEFAULT_R2_THRESHOLD,
                        help=f"R2 threshold for linear region (default: {DEFAULT_R2_THRESHOLD})")
    parser.add_argument("--cell-constant", type=float, default=DEFAULT_CELL_CONSTANT,
                        help=f"Cell constant K in cm⁻¹ (default: {DEFAULT_CELL_CONSTANT})")
    parser.add_argument("--save", default=None,
                        help="Save plot to file path (e.g. result.png)")
    parser.add_argument("--export", default=None,
                        help="Export fitted data + results to an Excel file (e.g. results.xlsx)")
    args = parser.parse_args()

    print("\n╔══════════════════════════════════════╗")
    print("║   EIS Ion Conductivity Analyzer      ║")
    print("╚══════════════════════════════════════╝\n")

    # Load data
    if args.file:
        print(f"Loading: {args.file}")
        try:
            sheet = int(args.sheet)
        except ValueError:
            sheet = args.sheet
        df = load_data(args.file, sheet=sheet)
    else:
        print("No file provided — please provide file.")

    # Detect linear region
    print(f"\nSearching for linear region  (R2 ≥ {args.R2:.4f}) …")
    region = find_linear_region(df, R2_thresh=args.R2)
    print(f"  Found: points {region['start']}–{region['end']}  "
          f"({len(region['sub'])} pts)  R2 = {region['R2']:.6f}")

    # Calculate conductivity
    R_bulk = region["x_intercept"]
    sigma  = ion_conductivity(R_bulk, args.cell_constant)*1000

    print("\n─── Results ───────────────────────────────────────────")
    print(f"  Bulk resistance  R_bulk = {R_bulk:.4f} Ω")
    print(f"  Cell constant    K      = {args.cell_constant:.4f} cm⁻¹")
    print(f"  Ion conductivity σ      = K / R = {sigma:.4f} mS/cm")
    print(f"  R2 (COD)                = {region['R2']:.6f}")
    lin = region['sub']
    print(f"  Linear freq range       = {lin['freq'].max():.1f} – {lin['freq'].min():.4f} Hz")
    print("───────────────────────────────────────────────────────\n")

    if args.export:
        export_results(df, region, sigma, args.cell_constant, args.export)

    plot_eis(df, region, sigma, args.cell_constant, save_path=args.save)

 
if __name__ == "__main__":
    main()

