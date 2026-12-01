"""Paper figures 1--5, regenerated from the packaged final data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
LABEL = {"SAA-D": "SAA-D", "SAA_S": "SAA-S", "DRO_S": "DRO-S", "DRO_AM": "AM", "DRO_AD": "AD"}
MAIN_MODELS = ["SAA-D", "SAA_S", "DRO_AM", "DRO_AD"]
SCAN_MODELS = ["SAA-D", "DRO_S", "DRO_AM", "DRO_AD"]
BOX_COLORS = {"SAA-D": "#FFD4A3", "SAA_S": "#C1E1C1", "DRO_AM": "#ADD8E6", "DRO_AD": "#D8BFD8"}
COLORS = {"SAA-D": "#4C78A8", "DRO_S": "#72B7B2", "DRO_AM": "#F58518", "DRO_AD": "#6F4CC3"}
FAMILIES = ["uniform", "normal", "lognormal"]
SCENARIOS = [("normal", 0.0), ("normal", 0.3), ("lognormal", 0.0), ("lognormal", 0.3)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.labelsize": 14,
                     "axes.titlesize": 15, "legend.fontsize": 12, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.unicode_minus": False})

def configure(folder):
    global FIG, DATA
    FIG=Path(folder); DATA=FIG/'plot_data'
    DATA.mkdir(parents=True,exist_ok=True)

def record_check(name,condition,detail):
    if not condition: raise AssertionError(f'{name}: {detail}')

def write_csv(frame,name):
    frame.to_csv(DATA/name,index=False)

def save_figure(fig,name):
    for ext in ('png','pdf','svg'):
        fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def common_axes(ax):
    ax.tick_params(length=4, width=1)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)

def boxplot(ax, values, position, color, width=0.16):
    bp = ax.boxplot([values], positions=[position], widths=width, patch_artist=True,
                    manage_ticks=False, showmeans=True, meanline=True, showfliers=True,
                    medianprops={"color": "black", "linewidth": 1.6},
                    meanprops={"color": "#c62828", "linestyle": "--", "linewidth": 1.6},
                    flierprops={"marker": "o", "markerfacecolor": "#888888", "markeredgecolor": "#555555",
                                "markersize": 3.0, "alpha": 0.45},
                    whiskerprops={"color": "#333333", "linewidth": 1.0},
                    capprops={"color": "#333333", "linewidth": 1.0})
    bp["boxes"][0].set_facecolor(color)
    bp["boxes"][0].set_alpha(0.82)
    bp["boxes"][0].set_edgecolor("#555555")

def main_plot(raw):
    x = raw[raw.experiment.eq("cost_ratio") & raw.alpha.round(2).isin([.4, .5, .6]) & raw.model.isin(MAIN_MODELS)]
    counts = x.groupby(["distribution", "alpha", "model"]).size()
    record_check("main_box_counts", len(counts) == 36 and counts.eq(200).all(), counts.to_dict().__str__())
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 4.1))
    centers, offsets = np.array([1., 2.35, 3.70]), np.linspace(-.36, .36, 4)
    for ax, family in zip(axes, FAMILIES):
        local = x[x.distribution.eq(family)]
        for center, alpha in zip(centers, [.4, .5, .6]):
            for offset, model in zip(offsets, MAIN_MODELS):
                values = 100 * local[local.alpha.eq(alpha) & local.model.eq(model)].regret.to_numpy()
                boxplot(ax, values, center + offset, BOX_COLORS[model], .14)
        ax.set_xticks(centers, ["0.4", "0.5", "0.6"])
        ax.set_xlim(.35, 4.35)
        upper = max(10, np.ceil(local.regret.max() * 108 / 10) * 10)
        ax.set_ylim(-2, upper)
        record_check("main_full_range_"+family, 100*local.regret.max() < upper,
                     f"largest observation {100*local.regret.max():.6f}%; upper limit {upper:g}%")
        ax.set_xlabel(r"Critical ratio $\alpha$")
        ax.set_title(family.capitalize(), loc="left")
        common_axes(ax)
    axes[0].set_ylabel("Cost regret (%)")
    handles = [Patch(facecolor=BOX_COLORS[m], alpha=.82, label=LABEL[m]) for m in MAIN_MODELS]
    handles += [Line2D([], [], color="#c62828", ls="--", label="Mean"), Line2D([], [], color="black", label="Median")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.03), ncol=3, frameon=False, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, .84], w_pad=1.3)
    save_figure(fig, "main_regret_original_style")

def scan_summary(raw, experiment, variable):
    x = raw[raw.experiment.eq(experiment) & raw.model.isin(SCAN_MODELS)]
    return x.groupby([variable, "model"], as_index=False).agg(n=("regret", "size"),
        mean_regret=("regret", "mean"), q25=("regret", lambda v: v.quantile(.25)), q75=("regret", lambda v: v.quantile(.75)))

def draw_scan(ax, summary, variable, title, xlabel):
    full_range = summary[variable].max() - summary[variable].min()
    cap = full_range * .009
    for model in SCAN_MODELS:
        q = summary[summary.model.eq(model)].sort_values(variable)
        xv, q1, q3 = q[variable].to_numpy(), 100*q.q25.to_numpy(), 100*q.q75.to_numpy()
        ax.vlines(xv, q1, q3, color=COLORS[model], lw=1.25, alpha=.65)
        ax.hlines(q1, xv-cap, xv+cap, color=COLORS[model], lw=1.25, alpha=.65)
        ax.hlines(q3, xv-cap, xv+cap, color=COLORS[model], lw=1.25, alpha=.65)
        ax.plot(xv, 100*q.mean_regret, "o-", ms=5, lw=1.8, color=COLORS[model], label=LABEL[model])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.23)
    common_axes(ax)

def sensitivity_plots(raw):
    specs = [("sample_size", "n_platform", "(a) Platform samples", r"Platform sample size $N_P$"),
             ("cost_ratio", "alpha", "(b) Cost structure", r"Critical ratio $\alpha$"),
             ("cv_sensitivity", "cv", "(c) Demand variability", "Parent coefficient\nof variation")]
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.4))
    for ax, (ex, variable, title, xlabel) in zip(axes, specs):
        summary = scan_summary(raw, ex, variable)
        record_check(ex + "_counts", summary.n.eq(600).all(), "600 instances for every model and value")
        write_csv(summary, ex + "_plotted_summary.csv")
        draw_scan(ax, summary, variable, title, xlabel)
    axes[0].set_ylabel("Mean cost regret (%)")
    axes[-1].legend(frameon=False)
    fig.tight_layout(w_pad=1.3)
    save_figure(fig, "sensitivity_original_style")
    summary = scan_summary(raw, "shift_sensitivity", "shift_level")
    record_check("shift_counts", summary.n.eq(400).all(), "400 instances for every model and shift value")
    write_csv(summary, "shift_sensitivity_plotted_summary.csv")
    fig, ax = plt.subplots(figsize=(8.1, 4.8))
    draw_scan(ax, summary, "shift_level", "", r"Shift intensity $\theta$")
    ax.set_ylabel("Mean cost regret (%)")
    ax.set_xticks([0, .15, .30, .45])
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    save_figure(fig, "shift_sensitivity_original_style")

def quality_plot(raw):
    x = raw[raw.experiment.eq("information_quality") & raw.model.isin(SCAN_MODELS)]
    summary = x.groupby(["platform_noise", "retailer_noise", "model"], as_index=False).agg(
        n=("regret", "size"), mean_regret=("regret", "mean"))
    record_check("quality_counts", len(summary) == 64 and summary.n.eq(400).all(), "16 noise pairs × 4 models × 400 observations")
    wide = summary.pivot(index=["platform_noise", "retailer_noise"], columns="model", values="mean_regret").reset_index()
    wide["benefit_DROS_pp"] = 100*(wide.DRO_S-wide.DRO_AD)
    wide["benefit_SAAD_pp"] = 100*(wide["SAA-D"]-wide.DRO_AD)
    write_csv(wide, "information_quality_plotted_cells.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 6.3))
    for ax, metric, title, cmap in [(axes[0, 0], "DRO_AD", "(a) AD mean regret (%)", "viridis"),
                                  (axes[0, 1], "benefit_DROS_pp", "(b) Benefit over DRO-S (pp)", "RdBu")]:
        matrix = wide.pivot(index="platform_noise", columns="retailer_noise", values=metric).sort_index().sort_index(axis=1)
        values = matrix.to_numpy() * (100 if metric == "DRO_AD" else 1)
        lim = np.max(np.abs(values))
        im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=0 if metric == "DRO_AD" else -lim, vmax=lim)
        ax.set_xticks(range(4), [f"{v:g}" for v in matrix.columns])
        ax.set_yticks(range(4), [f"{v:g}" for v in matrix.index])
        ax.set_xlabel("Retailer noise")
        ax.set_ylabel("Platform noise")
        ax.set_title(title, loc="left", fontsize=12)
        for i in range(4):
            for j in range(4):
                rgba = im.cmap(im.norm(values[i, j]))
                luminance = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=12.5,
                        color="white" if luminance < .48 else "black")
        ax.add_patch(Rectangle((.5, .5), 1, 1, fill=False, edgecolor="black", lw=1.8))
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    pcolors = {0.05: "#2A6FBB", 0.10: "#2CA25F", 0.20: "#F28E2B", 0.30: "#B33C3C"}
    for ax, col, title, ylabel in [(axes[1, 0], "benefit_DROS_pp", "(c) Value of platform information", "DRO-S regret − AD regret (pp)"),
                                   (axes[1, 1], "benefit_SAAD_pp", "(d) Difference from SAA-D", "SAA-D regret − AD regret (pp)")]:
        for noise, g in wide.groupby("platform_noise"):
            g = g.sort_values("retailer_noise")
            ax.plot(g.retailer_noise, g[col], "o-", color=pcolors[noise], lw=1.9, label=f"{noise:.2f}")
        ax.axhline(0, color="black", lw=1)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Retailer noise")
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(alpha=.22)
        if col == "benefit_DROS_pp":
            ax.set_ylim(top=max(wide[col].max()*1.3, wide[col].max()+8))
            ax.legend(title="Platform noise", title_fontsize=12, ncol=2, columnspacing=.8, handlelength=1.5,
                      loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=12)
    fig.tight_layout(w_pad=1.8, h_pad=1.8)
    save_figure(fig, "information_quality_original_style")

def weight_plot(omega, means):
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.9), sharey=True)
    for ax, alpha in zip(axes, [.4, .5, .6]):
        q = omega[omega.alpha.eq(alpha)].sort_values("omega")
        ax.plot(q.omega, 100*q.mean_regret, color=COLORS["SAA-D"], lw=1.8, label="SAA-D")
        ad = means[means.alpha.eq(alpha) & means.model.eq("DRO_AD")].mean_regret.item()
        ax.axhline(100*ad, color=COLORS["DRO_AD"], ls="--", lw=1.8, label="AD")
        for w, c, marker in [(.6, "#666666", "s"), (.9, COLORS["SAA-D"], "o")]:
            val = q[np.isclose(q.omega, w)].mean_regret.item()
            ax.plot(w, 100*val, marker=marker, ms=6, color=c)
        ax.axvline(.9, color="#777777", ls=":", lw=1)
        ax.set_title(rf"$\alpha={alpha:.1f}$", loc="left")
        ax.set_xlabel(r"Platform weight $\omega$")
        ax.set_xlim(-.02, 1.02)
        ax.grid(alpha=.23)
        common_axes(ax)
    axes[0].set_ylabel("Mean cost regret (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], marker="s", color="#666666", ls="None"), Line2D([], [], marker="o", color=COLORS["SAA-D"], ls="None")]
    labels += [r"Original $\omega=0.60$", r"Calibrated $\omega=0.90$"]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, .82], w_pad=1.3)
    save_figure(fig, "saa_weight_original_style")
