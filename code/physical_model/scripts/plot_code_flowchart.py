"""Where the two terms of the lateral process enter the non-lateral model: a flowchart of final_physical_model.jl
(grey = non-lateral model, identical in both runs; purple = the two insertions active with LATERAL=on)
next to the code of the two terms, condensed to the lines that matter, with the file's line numbers."""
import os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, ConnectionPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "code_and_flowchart")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
PURPLE, PFILL, PHL, GREY, GFILL, INK, COMMENT, MONO = "#7b3fb3", "#f0e7f9", "#e9dbf7", "#555555", "#f3f4f6", "#222222", "#5f7f5f", "DejaVu Sans Mono"
FW, FH = 15.0, 9.0
fig = plt.figure(figsize=(FW, FH))
axF = fig.add_axes([0.02, 0.035, 0.40, 0.925]); axF.set_xlim(0, 100); axF.set_ylim(0, 100); axF.axis("off")
fig.canvas.draw(); R = fig.canvas.get_renderer()
pt = lambda p: p / 72.0                                              # points -> inches

# ------------------------------------------------------------------ flowchart (left): boxes stacked from the top
W_in, H_in = axF.get_position().width * FW, axF.get_position().height * FH
XIN, YIN = W_in / 100, H_in / 100                                    # inches per data unit
MA = W_in / H_in                                                     # mutation aspect: round corners stay round
TFS, BFS, TLH, BLH = 8.3, 6.9, pt(8.3 * 1.45) / YIN, pt(6.9 * 1.42) / YIN   # fonts and line heights (data units)
XC, WB, XP, WP, GAP = 31.0, 56.0, 82.0, 32.0, 2.3                    # main column, insertion column, arrow gap

def fbox(ax, xc, ytop, w, title, body=(), fc=GFILL, ec=GREY, lw=1.0, tfs=TFS, bfs=BFS, tcol=INK, bcol="#333", z=2):
    """Box whose top edge is at ytop; height follows the text. Returns (bottom, centre, [y of each body line])."""
    tlh, blh = pt(tfs * 1.45) / YIN, pt(bfs * 1.42) / YIN
    h = 1.0 + tlh + len(body) * blh + 0.6
    ax.add_patch(FancyBboxPatch((xc - w / 2, ytop - h), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=lw, zorder=z, mutation_aspect=MA))
    y = ytop - 0.9
    ax.text(xc, y, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=tcol, zorder=z + 1)
    y -= tlh; ys = []
    for line in body:
        ax.text(xc, y, line, ha="center", va="top", fontsize=bfs, color=bcol, zorder=z + 1)
        ys.append(y - 0.62 * blh); y -= blh
    return ytop - h, ytop - h / 2, ys

def varrow(ax, x, y0, y1, color=GREY):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2, zorder=3, shrinkA=0, shrinkB=0))

axF.text(0, 100, "Non-lateral model (grey) and the two insertion points (purple)", ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
y = 97.2
b, _, _ = fbox(axF, XC, y, WB, "Inputs", ["drone maps at 15.6 cm: shade, sky view, solar radiation,", "vegetation height, TGI",
                                         "weather station at flight time: $T_{air}$, $T_{AH}$, $T_V$, wind,", "humidity, pressure, soil temperature and moisture"])
varrow(axF, XC, b, b - GAP); y = b - GAP
b, _, _ = fbox(axF, XC, y, WB, "Soil initialisation (spin-up)", ["one open soil column driven through the previous 24 h", "(ERA5-Land hourly forcing, station-adjusted)", "gives the initial soil profile of every pixel"])
varrow(axF, XC, b, b - GAP); y = b - GAP
b, _, _ = fbox(axF, XC, y, WB, "Initial surface diagnosis", ["surface energy balance per pixel, soil column held fixed"])
varrow(axF, XC, b, b - GAP); y = b - GAP
ctop = y; y -= 2.6
axF.text(XC + WB / 2, ctop - 0.7, "repeated for two time steps of 300 s", ha="right", va="top", fontsize=7.2, color="#666", fontstyle="italic")
b, y_air, _ = fbox(axF, XC, y, WB, "Air temperature the ground exchanges heat with", ["$T_{air,sfc}$ = $T_{AH}$, the weather-station air, for every pixel"])
varrow(axF, XC, b, b - GAP); y = b - GAP
b, _, ys = fbox(axF, XC, y, WB, "Surface energy balance, pixel by pixel",
                ["(ENERGY and Ground_Flux: Newton iteration, 10 passes)",
                 "wind sheltering in shade, roughness $z_0$ = 0.03 m, soil conductivity",
                 "$C_M$, $C_H$ from the pixel's own stability (SFCDIF1)",
                 "$r_{ah}$ = 1 / ($C_H$ u),   SH = $\\rho c_p$ / $r_{ah}$ $\\cdot$ ($T_G$ $-$ $T_{air,sfc}$)",
                 "radiation, evaporation, heat into the soil",
                 "S $-$ L $-$ SH $-$ E $-$ G = 0  $\\rightarrow$  new $T_G$"])
y_floor = ys[2]
varrow(axF, XC, b, b - GAP); y = b - GAP
b, _, _ = fbox(axF, XC, y, WB, "Soil column update", ["heat conduction through 66 layers of 3 cm (TSNOSOI),", "phase change"])
varrow(axF, XC, b, b - GAP); y = b - GAP
b, y_re, _ = fbox(axF, XC, y, WB, "Surface re-diagnosis", ["energy balance again with the updated column,", "soil held fixed"])
cbot = b - 1.6
axF.add_patch(FancyBboxPatch((1.0, cbot), XC + WB / 2 + 2.0 - 1.0, ctop - cbot, boxstyle="round,pad=0,rounding_size=1.3", fc="none", ec="#999", lw=1.0, ls=(0, (4, 3)), zorder=1, mutation_aspect=MA))
axF.plot([XC - WB / 2, 2.0, 2.0], [y_re, y_re, y_air], color=GREY, lw=1.1, zorder=3)
axF.add_patch(FancyArrowPatch((2.0, y_air), (XC - WB / 2, y_air), arrowstyle="-|>", mutation_scale=11, color=GREY, lw=1.1, zorder=3, shrinkA=0, shrinkB=0))
axF.text(2.0, 0.5 * (y_re + y_air), "step 2", rotation=90, ha="center", va="center", fontsize=6.6, color=GREY, bbox=dict(fc="white", ec="none", pad=1.0), zorder=4)
varrow(axF, XC, cbot, cbot - GAP); y = cbot - GAP
fbox(axF, XC, y, WB, "Output", ["$T_G$ map (GeoTIFF) for each submap:", "predictions/no_lateral/ or predictions/with_lateral/"])
# the two insertions, level with the lines they act on
_, _, _ = fbox(axF, XP, y_air + 5.0, WP, "① replaces this", ["$T_{air,sfc}$ = $T_{AH}$ + 3 $\\times$ memory", "memory: advected_air_anomaly of", "the current $T_G$ map along the wind"], fc=PFILL, ec=PURPLE, lw=1.3, tcol=PURPLE, bcol="#4a2a6a", tfs=7.9, bfs=6.6)
_, _, _ = fbox(axF, XP, y_floor + 4.8, WP, "② inserted here", ["$C_M$, $C_H$ never below their", "neutral values (wind shear alone):", "$C$ = max($C$, $C_{neutral}$)"], fc=PFILL, ec=PURPLE, lw=1.3, tcol=PURPLE, bcol="#4a2a6a", tfs=7.9, bfs=6.6)
for yy in (y_air, y_floor):
    axF.add_patch(FancyArrowPatch((XP - WP / 2, yy), (XC + WB / 2, yy), arrowstyle="-|>", mutation_scale=12, color=PURPLE, lw=1.5, zorder=3, shrinkA=0, shrinkB=0))
# legend and note, bottom right of the flowchart
ly = y_floor - 9.0
axF.add_patch(Rectangle((XP - WP / 2, ly - 1.2), 4.0, 2.4, fc=GFILL, ec=GREY, lw=1.0)); axF.text(XP - WP / 2 + 5.5, ly, "non-lateral model, identical in both runs", va="center", fontsize=6.6, color="#333")
axF.add_patch(Rectangle((XP - WP / 2, ly - 5.2), 4.0, 2.4, fc=PFILL, ec=PURPLE, lw=1.3)); axF.text(XP - WP / 2 + 5.5, ly - 4.0, "only with LATERAL = on", va="center", fontsize=6.6, color=PURPLE)
axF.text(XP - WP / 2, ly - 8.0, "Nothing else differs between the two runs:\nsame inputs, spin-up, radiation, evaporation,\nsoil conduction and time stepping.", va="top", fontsize=6.6, color="#555", linespacing=1.35)

# ------------------------------------------------------------------ code boxes (right): stacked from the top, heights from the text
CFS = 7.9; CLH = pt(CFS * 1.42)                                      # code font and line height (inches)
X0, CW = 0.445, 0.54                                                 # axes left and width (figure fraction)
ytop_fig = 0.955

def code_box(title, lines):
    global ytop_fig
    n_title = title.count("\n") + 1
    h_in = 0.08 + n_title * pt(8.3 * 1.3) + 0.5 * CLH + len(lines) * CLH + 0.1
    ax = fig.add_axes([X0, ytop_fig - h_in / FH, CW, h_in / FH]); ytop_fig -= h_in / FH + 0.3 / FH
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w_in = CW * FW
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.012", fc="#fcfcfe", ec="#aaa", lw=0.9, transform=ax.transAxes, mutation_aspect=w_in / h_in, zorder=0))
    ax.text(0.012, 1 - 0.08 / h_in, title, ha="left", va="top", fontsize=8.3, fontweight="bold", color=PURPLE, zorder=3, linespacing=1.3)
    lh = CLH / h_in
    y = 1 - (0.08 + n_title * pt(8.3 * 1.3) + 0.5 * CLH) / h_in
    ax.plot([0.012, 0.988], [y + 0.25 * lh, y + 0.25 * lh], color="#ddd", lw=0.6, zorder=1)
    axw_px = ax.get_window_extent(R).width
    for ln, text, hl in lines:
        if hl:
            ax.add_patch(Rectangle((0.006, y - 0.86 * lh), 0.988, lh, fc=PHL, ec="none", zorder=1))
            ax.add_patch(Rectangle((0.006, y - 0.86 * lh), 0.004, lh, fc=PURPLE, ec="none", zorder=1.5))
        ax.text(0.016, y, f"{ln:>3}" if ln else "", ha="left", va="top", fontsize=CFS - 0.9, family=MONO, color="#999", zorder=2)
        k = text.find("#")
        code, comment = (text, "") if k < 0 else (text[:k], text[k:])
        t = ax.text(0.05, y, code, ha="left", va="top", fontsize=CFS, family=MONO, color=INK, zorder=2)
        if comment:
            ax.text(0.05 + t.get_window_extent(R).width / axw_px, y, comment, ha="left", va="top", fontsize=CFS, family=MONO, color=COMMENT, zorder=2)
        y -= lh
    return ax

def L(ln, code, comment="", hl=False, col=58):
    return (ln, code if not comment else f"{code:<{col}}  # {comment}", hl)

fig.text(X0 + CW / 2, 0.985, "Code of the two terms of the lateral process (final_physical_model.jl), in execution order", ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
axC2 = code_box("① Advected near-surface air layer: memory of the ground upwind\n"
                "advected_air_anomaly (lines 371-416, condensed) and its call in run_model at the start of each time step (lines 786-788)", [
    L(371, 'function advected_air_anomaly(TG, T_ref, wind_spd, wind_dir_deg)', hl=True),
    L(373, '    f = clamp(wind_spd / 2.0, 0.5, 2.0)', 'length scales grow with wind speed (0.5x to 2x)', True),
    L(374, '    Lg = ADV_LG * f', '1.0 m at 2 m/s: relaxation toward the ground', True),
    L(375, '    Le = ADV_LE * f', '2.5 m at 2 m/s: relaxation toward the station air', True),
    L(380, '    local_sol = (Le .* TG .+ Lg .* T_ref) ./ (Lg + Le)', 'the layer over uniform ground', True),
    L(381, '    Ta = copy(local_sol)', 'upwind boundary condition', True),
    L(383, '    ds = DX / abs(drow)', 'ray length per pixel row along the wind', True),
    L(384, '    a = ds / Lg; b = ds / Le', hl=True),
    L(388, '    for i in rows', 'rows in downwind order', True),
    L(390, '        for j in 1:W', hl=True),
    L(394, '            Tup = (1 - wj) * Ta[iu, j0] + wj * Ta[iu, j1]', 'value at the upwind point', True),
    L(395, '            Ta[i, j] = (Tup + a * TG[i, j] + b * T_ref) / (1 + a + b)', 'implicit upwind step', True),
    L("",  '    end; end', '(same march along columns for east-west winds)', True),
    L(415, '    return Ta .- local_sol', 'memory of the upwind ground: zero over uniform ground', True),
    L(416, 'end', hl=True),
    L("",  '# run_model: the air temperature every pixel exchanges heat with, set once per 300 s step'),
    L(786, 'T_air_sfc_2D = LATERAL == "on" ?'),
    L(787, '    TAH .+ ADV_GAIN .* advected_air_anomaly(TG_2D, TAH, WIND, wind_dir) :', 'with lateral: station air + 3 x memory', True, col=72),
    L(788, '    fill(TAH, H, W)', 'without: station air everywhere', col=72),
])
axC1 = code_box("② Turbulent exchange near a shadow: a floor on the exchange coefficients\n"
                "inserted in Ground_Flux, inside the Newton iteration of every pixel (lines 470-513, condensed)", [
    L(470, 'for ITER in 1:10', 'Newton iteration of the surface energy balance'),
    L(473, '    MOZ, MOZSGN, FM, FH, CM, CH, FV = SFCDIF1(ITER, T2, RHOAIR, H, QAIR, ZLVL, Z0M, Z0H, UR,'),
    L(474, '                                  MPE, MOZ, MOZSGN, FV, FM, FH)', 'C_M, C_H from this pixel\'s own stability', col=64),
    L(475, '    if LATERAL == "on"', hl=True),
    L(476, '        # Lateral process 1: neutral-stability floor (advected turbulence).', hl=True),
    L(477, '        TMPCM = log((2.0 + Z0M) / Z0M); TMPCH = log((2.0 + Z0H) / Z0H)', 'neutral profile functions', True, col=68),
    L(478, '        CM = max(CM, VKC * VKC / (TMPCM * TMPCM))', 'momentum: never below neutral', True),
    L(479, '        CH = max(CH, VKC * VKC / (TMPCM * TMPCH))', 'heat: never below neutral', True),
    L(480, '    end', hl=True),
    L(484, '    RAHB = max(1.0, 1.0 / (CH * UR))', 'aerodynamic resistance r_ah'),
    L(498, '    CSH = RHOAIR * CPAIR / RAHB', 'conductance rho c_p / r_ah'),
    L(504, '    SH = CSH * (TG - T_air_sfc)', 'sensible heat against the air this pixel sees'),
    L(511, '    B = SAG - IR - SH - EV - GH', 'energy-balance residual'),
    L(513, '    DTG = B / A', 'Newton update of TG'),
    L("",  'end'),
])
axC0 = code_box("Constants of the two runs (lines 107-116)", [
    L(107, 'const SPINUP_CYCLES = 1', 'one pass through the 24 h of antecedent forcing', col=30),
    L(110, 'const Z0_GROUND = 0.03', 'm: gravel, stones, sparse shrubs (both runs)', col=30),
    L(114, 'const ADV_LG = 1.0', 'm, relaxation toward the ground, at 2 m/s', True, col=30),
    L(115, 'const ADV_LE = 2.5', 'm, relaxation toward the reference air, at 2 m/s', True, col=30),
    L(116, 'const ADV_GAIN = 3.0', 'ratio of resistances to the thin layer and to 2 m', True, col=30),
])
# connectors: code box -> insertion point in the flowchart (level with the call site / the floor lines)
n2 = 19; y787 = 1 - (0.08 + 2 * pt(8.3 * 1.3) + 0.5 * CLH + 17.4 * CLH) / (axC2.get_position().height * FH)
n1 = 15; y477 = 1 - (0.08 + 2 * pt(8.3 * 1.3) + 0.5 * CLH + 5.4 * CLH) / (axC1.get_position().height * FH)
for axC, ya, yb in ((axC2, y787, y_air), (axC1, y477, y_floor)):
    fig.add_artist(ConnectionPatch(xyA=(0.0, ya), coordsA=axC.transAxes, xyB=(XP + WP / 2, yb), coordsB=axF.transData,
                                   arrowstyle="-|>", mutation_scale=14, color=PURPLE, lw=1.5, shrinkA=0, shrinkB=0, zorder=5))
print(f"bottom of the right column at figure y = {ytop_fig + 0.3 / FH:.3f}")
fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight"); fig.savefig(OUT + ".pdf", bbox_inches="tight"); print("saved")
