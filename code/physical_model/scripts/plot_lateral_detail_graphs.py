"""Supplementary line graphs for the two terms of the lateral process, computed with the same formulas as
final_physical_model.jl (SFCDIF1 stability functions and the implicit upwind march of advected_air_anomaly)."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "lateral_processes_graphs")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
SHADOW, RED, BLUE, PURPLE = "#7f93ad", "#c0392b", "#2c7fb8", "#7b3fb3"
x0, x1 = 0.0, 6.0; xs, xe = 2.25, 4.35
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(wspace=0.22))

# ---------------------------------------------------------------------------------------------
# Detailed panels: numbers from the same formulas as final_physical_model.jl
# ---------------------------------------------------------------------------------------------
VKC, Z0M, DX, LG, LE, PHI = 0.40, 0.03, 0.1556, 1.0, 2.5, 3.0

def ch_ratio(zeta):
    """C_H / C_H,neutral from SFCDIF1 (Noah-MP stability functions) at 2 m above z0 = 0.03 m."""
    tmpcm = np.log((2.0 + Z0M) / Z0M); tmpch = tmpcm
    if zeta < 0:
        t1 = (1 - 16 * zeta) ** 0.25; t2 = np.log((1 + t1 * t1) / 2); t3 = np.log((1 + t1) / 2)
        fm = 2 * t3 + t2 - 2 * np.arctan(t1) + np.pi / 2; fh = 2 * t2
    else:
        fm = fh = -5.0 * zeta
    fm = min(fm, 0.9 * tmpcm); fh = min(fh, 0.9 * tmpch)
    ch = VKC ** 2 / ((tmpcm - fm) * (tmpch - fh)); chn = VKC ** 2 / (tmpcm * tmpch)
    return ch / chn

def detail_turbulence(ax):
    xx = np.linspace(x0, x1, 600); inshade = (xx >= xs) & (xx <= xe)
    r_sun, r_shade = ch_ratio(-0.5), ch_ratio(1.0)          # unstable over hot sand; stable cap (zeta = 1) over cold shade
    nol = np.where(inshade, r_shade, r_sun); lat = np.maximum(nol, 1.0)
    ax.axvspan(xs, xe, color=SHADOW, alpha=0.3, lw=0)
    ax.axhline(1.0, color="#555", lw=1.0, ls="--")
    ax.plot(xx, nol, color=RED, lw=2.4, label="without lateral")
    ax.plot(xx, lat, color=PURPLE, lw=1.8, label="with lateral (floor)")
    ax.set_xlim(x0, x1); ax.set_ylim(0, 2.6)
    ax.set_xlabel("distance along the wind (m)", fontsize=8); ax.set_ylabel(r"mixing strength  $C_H\,/\,C_{H,\mathrm{neutral}}$", fontsize=8)
    ax.tick_params(labelsize=7.5); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="upper left", frameon=False, handlelength=1.6)
    ax.text(1.1, r_sun - 0.1, "hot ground, unstable air:\nbuoyancy adds mixing\n(same in both models)", ha="center", va="top", fontsize=7, color="#333")
    ax.text(xs + 1.05, 1.08, "floor: wind shear keeps\nmixing at the neutral value", ha="center", va="bottom", fontsize=7, color=PURPLE)
    ax.text(xs + 1.05, r_shade + 0.08, "cold ground, stable air:\nmixing collapses", ha="center", va="bottom", fontsize=7, color=RED)
    ax.text(x1 - 0.05, 0.9, "neutral", ha="right", va="top", fontsize=7, color="#555")
    ax.text(x1 - 0.05, 2.55, r"$C_H = \max\left[\,C_H(\zeta),\; k^2 / \ln^2(z/z_0)\,\right]$" "\n" r"$\zeta$: stability from the pixel's own heat flux",
            ha="right", va="top", fontsize=7.3, color="#333", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb", lw=0.6))
    return r_sun, r_shade

def detail_advection(ax):
    xx = np.arange(x0, x1 + DX / 2, DX)
    tg = np.where((xx >= xs) & (xx <= xe), 1.0, 12.0)                     # ground above the station air (K): hot sand, cool shade
    local = LE * tg / (LG + LE)                                           # local (homogeneous) air-layer solution, T_ref = 0
    a, b = DX / LG, DX / LE; ta = np.empty_like(tg); ta[0] = local[0]
    for i in range(1, len(xx)):
        ta[i] = (ta[i - 1] + a * tg[i] + b * 0.0) / (1 + a + b)           # implicit upwind march, as in advected_air_anomaly()
    anom = ta - local
    ax.axvspan(xs, xe, color=SHADOW, alpha=0.3, lw=0)
    ax.plot(xx, tg, color="#8a5a2b", lw=2.4, label=r"ground  $T_g - T_\mathrm{ref}$")
    ax.plot(xx, local, color="#777", lw=1.2, ls="--", label=r"air layer over uniform ground  $T_{a,\mathrm{local}}$")
    ax.plot(xx, ta, color="#e8702a", lw=2.0, label="air layer carried by the wind  $T_a$")
    ax.fill_between(xx, local, ta, where=anom > 0, color="#e8702a", alpha=0.3, lw=0)
    ax.fill_between(xx, local, ta, where=anom < 0, color=BLUE, alpha=0.3, lw=0)
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.set_xlim(x0, x1); ax.set_ylim(-4.8, 16.5); ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("distance along the wind (m)", fontsize=8); ax.set_ylabel("temperature above station air (K)", fontsize=8)
    ax.tick_params(labelsize=7.5); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="lower left", frameon=False, handlelength=1.6)
    ax.annotate("warm memory of the sunlit sand\ncarried into the shade", xy=(xs + 0.45, 0.5 * (ta + local)[np.searchsorted(xx, xs + 0.45)]),
                xytext=(xs + 0.3, 6.4), fontsize=7, color="#b4541a", ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color="#b4541a", lw=0.7))
    ax.annotate("cool memory of the shade\ncarried onto the sand", xy=(xe + 0.45, 0.5 * (ta + local)[np.searchsorted(xx, xe + 0.45)]),
                xytext=(xe + 0.15, 3.2), fontsize=7, color=BLUE, ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    ax.text(0.08, 15.9, r"$\dfrac{dT_a}{ds} = \dfrac{T_g - T_a}{L_g} - \dfrac{T_a - T_\mathrm{ref}}{L_e}$,   $L_g$ = 1 m, $L_e$ = 2.5 m at 2 m s$^{-1}$"
            "\n" r"ground exchanges heat with  $T_\mathrm{ref} + \varphi\,(T_a - T_{a,\mathrm{local}})$,  $\varphi$ = 3",
            ha="left", va="top", fontsize=7.3, color="#333", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb", lw=0.6))
    ax.text(0.95, 10.6, "far from edges the memory\nis zero: open ground unchanged", ha="center", va="top", fontsize=7, color="#555")
    return anom.max(), anom.min()

amax, amin = detail_advection(axes[0]); r_sun, r_shade = detail_turbulence(axes[1])
axes[1].set_title("(b) Turbulent exchange near a shadow", loc="left", fontsize=10.5, fontweight="bold", pad=4)
axes[0].set_title("(a) Advected near-surface air layer", loc="left", fontsize=10.5, fontweight="bold", pad=4)
fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight"); fig.savefig(OUT + ".pdf", bbox_inches="tight")
print(f"saved   C_H/neutral: hot sand {r_sun:.2f}, shade without floor {r_shade:.2f}, shade with floor 1.00;  memory max {amax:+.1f} K min {amin:+.1f} K")
