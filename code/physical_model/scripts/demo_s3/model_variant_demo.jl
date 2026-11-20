# ==============================================================================
# FINAL PHYSICAL GROUND-TEMPERATURE MODEL FOR REVISION
#
# One-dimensional Noah-MP-derived surface energy balance per pixel (unchanged from
# the original model), with:
#   * ERA5-Land spin-up of the soil column (one open column through the 24 h of
#     station-adjusted hourly forcing; its profile initialises every pixel);
#   * ground roughness length z0 = 0.03 m (gravel, stones, sparse shrubs);
#   * and, when LATERAL=on, one lateral process with two terms acting on the sensible
#     heat term of every pixel:
#       1. a neutral-stability floor on the exchange coefficients (advected
#          turbulence: a small shadow is never calmer than well-mixed ground);
#       2. an advected near-surface air layer, u dTa/ds = (TG - Ta)/tau_g
#          - (Ta - Tref)/tau_e, solved by an implicit upwind march along the wind
#          and applied as a gain-3 anomaly on the reference air temperature.
#
# Everything else that existed in the development version (lateral soil
# conduction, obstacle longwave at the open-ground temperature, upwind footprint
# blend, shadow-age initialisation, diurnal-wave initialisation, footprint floor)
# has been removed. Obstacles radiate at the reference temperature TV.
#
# Run:   LATERAL=on  julia --startup-file=no final_physical_model.jl
#        LATERAL=off julia --startup-file=no final_physical_model.jl
# Optional: FLIGHTS=Zeelim_23.9.19_1510,Zeelim_23.9.19_1410 to restrict flights;
#           JULIA_NUM_THREADS=12 for parallel columns.
# Outputs: predictions/with_lateral/<flight>_<submap>.tif (Kelvin), or no_lateral/.
# ==============================================================================

using ArchGDAL
using Statistics
using CSV
using DataFrames
using Base.Threads
const AG = ArchGDAL

# ------------------------------------------------------------------------------
# Physical Constants (exact from the original model)
# ------------------------------------------------------------------------------
const GRAV   = 9.80616
const SB     = 5.67E-08
const VKC    = 0.40
const TFRZ   = 273.16
const HSUB   = 2.8440E06
const HVAP   = 2.5104E06
const HFUS   = 0.3336E06
const CWAT   = 4.188E06
const CICE   = 2.094E06
const CPAIR  = 1004.64
const TKWAT  = 0.6
const TKICE  = 2.2
const TKAIR  = 0.023
const RAIR   = 287.04
const RW     = 461.269
const DENH2O = 1000.0
const DENICE = 917.0
const M      = 1.0
const Z0SNO  = 0.002
const SSI    = 0.03
const SWEMX  = 1.00
const CSOIL  = 2.00E+6

# Noah-MP configuration
const OPT_FRZ  = 1.0
const OPT_STC  = 1.0
const OPT_SFC  = 1.0
const OPT_TBOT = 1.0
const wrfNSNOW = 3.0
const wrfNSOIL = 4.0
const IST      = 1.0
const ZLVL     = 2.0
const dt       = 300.0

# Soil parameters for Zeelim (Soil type 4: Sandy Loam / Loamy Sand)
const EXPB_ALL   = [2.79, 4.26, 4.74, 5.33, 5.33, 5.25, 6.66, 8.72, 8.17, 10.73, 10.39, 11.55, 5.25, 0.0, 2.79, 4.26, 11.55, 2.79, 2.79]
const MAXSMC_ALL = [0.339, 0.421, 0.434, 0.476, 0.476, 0.439, 0.404, 0.464, 0.465, 0.406, 0.468, 0.468, 0.439, 1.0, 0.20, 0.421, 0.468, 0.200, 0.339]
const SATPSI_ALL = [0.069, 0.036, 0.141, 0.759, 0.759, 0.355, 0.135, 0.617, 0.263, 0.098, 0.324, 0.468, 0.355, 0.0, 0.069, 0.036, 0.468, 0.069, 0.069]
const WLTSMC_ALL = [0.010, 0.028, 0.047, 0.084, 0.084, 0.066, 0.067, 0.120, 0.103, 0.100, 0.126, 0.138, 0.066, 0.0, 0.006, 0.028, 0.030, 0.006, 0.01]
const QTZ_ALL    = [0.92, 0.82, 0.60, 0.25, 0.10, 0.40, 0.60, 0.10, 0.35, 0.52, 0.10, 0.25, 0.05, 0.60, 0.07, 0.25, 0.60, 0.52, 0.92]

# Grid parameters
const DX = 0.1556
const DZ = 0.03
const DAIR = 0.03

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
const LATERAL = get(ENV, "LATERAL", "on")
LATERAL in ("on", "off") || error("LATERAL must be on or off")

# Input data (override with environment variables if the data live elsewhere)
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))
const BASE_DATA_DIR = get(ENV, "BASE_DATA_DIR", joinpath(REPO_ROOT, "data", "submaps_cropped"))
const MET_DIR = get(ENV, "MET_DIR", joinpath(REPO_ROOT, "data", "physical_model_forcing", "met_data"))
const FORCING_DIR = get(ENV, "FORCING_DIR", joinpath(REPO_ROOT, "data", "physical_model_forcing", "24hr_weather_files"))
const OUT_DIR = get(ENV, "OUT_DIR", joinpath(@__DIR__, "predictions", get(ENV, "VARIANT", LATERAL == "on" ? "with_lateral" : "no_lateral")))
const MAPS = haskey(ENV, "MAPS") ? parse.(Int, split(ENV["MAPS"], ",")) : collect(1:5)
mkpath(OUT_DIR)

# Soil spin-up: number of passes through the antecedent 24 h forcing series (one pass:
# a second pass changes the surface by < 0.05 K and only drifts the deep soil).
const SPINUP_CYCLES = 1

# Ground roughness length (m): gravel, stones and sparse shrubs.
const Z0_GROUND = 0.03

# Advected near-surface air layer (LATERAL=on only). Length scales at a wind
# speed of 2 m/s; both scale with wind speed, clamped to 0.5x-2x.
const ADV_LG = parse(Float64, get(ENV, "ADV_LG", "1.0"))     # m, relaxation toward the ground
const ADV_LE = parse(Float64, get(ENV, "ADV_LE", "2.5"))     # m, relaxation toward the reference air
const ADV_GAIN = parse(Float64, get(ENV, "ADV_GAIN", "3.0")) # ratio of resistances to the thin layer and to 2 m
# Experiment hooks (edge-gradient variants):
#   ADV_MODE   march (final model) | isotropic (Gaussian mixing of the local air solution, sigma = ADV_L * wind factor)
#   FLOOR_MODE on (final model) | off | decay (floor weight exp(-d_in/FLOOR_L) inside shade, full in the open)
const ADV_MODE = get(ENV, "ADV_MODE", "march")
const ADV_L = parse(Float64, get(ENV, "ADV_L", "1.0"))
const FLOOR_MODE = get(ENV, "FLOOR_MODE", "on")
const FLOOR_L = parse(Float64, get(ENV, "FLOOR_L", "1.0"))
#   SOFT_SIGMA_M > 0 blurs the incoming solar raster with a Gaussian of that width (m): a soft, porous-crown shadow.
const SOFT_SIGMA_M = parse(Float64, get(ENV, "SOFT_SIGMA_M", "0.0"))
#   ADV_ITERS > 1 iterates the surface-air coupling to convergence within each step (soil fixed),
#   damping the anomaly update by ADV_RELAX; 1 reproduces the final model (one pass per step).
const ADV_ITERS = parse(Int, get(ENV, "ADV_ITERS", "1"))
const ADV_RELAX = parse(Float64, get(ENV, "ADV_RELAX", "0.5"))
const ADV_CLAMP = parse(Float64, get(ENV, "ADV_CLAMP", "20.0"))   # K, bound on the thin-layer air anomaly in the iteration
#   DEMO hooks: NSTEPS (default 2 = final model) and DUMP_DIR; when DUMP_DIR is set, the thin-layer air
#   temperature, surface temperature, first soil-layer temperature and the sensible/ground heat fluxes are
#   written (Float32 GeoTIFF, K and W m-2) after every stage: init, s<k>_col (after the column update of
#   step k) and s<k>_diag (after the surface re-diagnosis of step k).
const NSTEPS = parse(Int, get(ENV, "NSTEPS", "2"))
const DUMP_DIR = get(ENV, "DUMP_DIR", "")
DUMP_DIR == "" || mkpath(DUMP_DIR)

const TEST_FLIGHTS = [
    "Zeelim_23.9.19_0610", "Zeelim_23.9.19_0700", "Zeelim_23.9.19_0800", "Zeelim_23.9.19_1410",
    "Zeelim_23.9.19_1510", "Zeelim_23.9.19_1610", "Zeelim_12.04.21_1118", "Zeelim_31.05.21_1516",
    "Zeelim_31.05.21_1712", "Zeelim_31.05.21_1805"
]

# ------------------------------------------------------------------------------
# I/O Helper Functions
# ------------------------------------------------------------------------------
function get_raster_data(name)
    raster = 1
    try
        raster = AG.read(name * ".tif")
    catch
        raster = AG.read(name * ".tiff")
    end
    band = AG.getband(raster, 1)
    map = AG.read(band)
    return map
end

function fix_raster_NA(data)
    d = replace(data, NaN => missing)
    med = Statistics.median(skipmissing(d))
    replace(data, NaN => med)
end

get_map_data(name) = fix_raster_NA(get_raster_data(name))

# ------------------------------------------------------------------------------
# Original Noah-MP Physical Subroutines (from model.jl)
# ------------------------------------------------------------------------------
function ESAT(T)
    A0=6.107799961; A1=4.436518521E-01; A2=1.428945805E-02; A3=2.650648471E-04; 
    A4=3.031240396E-06; A5=2.034080948E-08; A6=6.136820929E-11;

    B0=6.109177956; B1=5.034698970E-01; B2=1.886013408E-02; B3=4.176223716E-04;
    B4=5.824720280E-06; B5=4.838803174E-08; B6=1.838826904E-10;

    C0= 4.438099984E-01; C1=2.857002636E-02; C2= 7.938054040E-04; C3=1.215215065E-05;
    C4= 1.036561403E-07; C5=3.532421810e-10; C6=-7.090244804E-13;

    D0=5.030305237E-01; D1=3.773255020E-02; D2=1.267995369E-03; D3=2.477563108E-05; 
    D4=3.005693132E-07; D5=2.158542548E-09; D6=7.131097725E-12;
    
    ESW  = 100.0*(A0+T*(A1+T*(A2+T*(A3+T*(A4+T*(A5+T*A6))))))
    ESI  = 100.0*(B0+T*(B1+T*(B2+T*(B3+T*(B4+T*(B5+T*B6))))))
    DESW = 100.0*(C0+T*(C1+T*(C2+T*(C3+T*(C4+T*(C5+T*C6))))))
    DESI = 100.0*(D0+T*(D1+T*(D2+T*(D3+T*(D4+T*(D5+T*D6))))))
    return ESW, ESI, DESW, DESI
end

function TDFCND(SMC, SH2O, SMCMAX, QUARTZ)
    SATRATIO = SMC / SMCMAX
    THKW = 0.57
    THKO = 2.0
    THKQTZ = 7.7
    THKS = (THKQTZ ^ QUARTZ) * (THKO ^ (1.0 - QUARTZ))
    XUNFROZ = SH2O / SMC
    XU = XUNFROZ * SMCMAX
    THKSAT = THKS ^ (1.0 - SMCMAX) * TKICE ^ (SMCMAX - XU) * THKW ^ (XU)
    GAMMD = (1.0 - SMCMAX) * 2700.0
    THKDRY = (0.135 * GAMMD + 64.7) / (2700.0 - 0.947 * GAMMD)

    if (SH2O + 0.0005) < SMC
        AKE = SATRATIO
    else
        if SATRATIO > 0.1
            AKE = log10(SATRATIO) + 1.0
        else
            AKE = 0.0
        end
    end
    DF = AKE * (THKSAT - THKDRY) + THKDRY
    return DF
end

function CSNOW(NSOIL, NSNOW, ISNOW, DZSNSO, SNICE, SNLIQ)
    CVSNO = fill(0.0, NSNOW+1)
    TKSNO = fill(0.0, NSNOW+1)
    SNICEV = fill(0.0, NSNOW+1)
    SNLIQV = fill(0.0, NSNOW+1)
    EPORE = fill(0.0, NSNOW+1)
    return TKSNO, CVSNO, SNICEV, SNLIQV, EPORE
end

function Thermo_Prop(NSOIL, NSNOW, ISNOW, DZSNSO, SNOWH, SNICE, SNLIQ, CSOIL,
    SMC, SH2O, TG, STC, UR, Z0M, SMCMAX, QUARTZ)

    TKSNO, CVSNO, SNICEV, SNLIQV, EPORE = CSNOW(NSOIL, NSNOW, ISNOW, DZSNSO, SNICE, SNLIQ)

    SICE = fill(0.0, NSOIL)
    DF = fill(0.0, (NSNOW+NSOIL))
    HCPCT = fill(0.0, (NSNOW+NSOIL))
    FACT = fill(0.0, (NSNOW+NSOIL))

    for iz in 1:NSOIL
        SICE[iz] = SMC[iz] - SH2O[iz]
        HCPCT[iz] = SH2O[iz] * CWAT + (1.0 - SMCMAX)*CSOIL + (SMCMAX - SMC[iz]) * CPAIR + SICE[iz] * CICE
        DF[iz] = TDFCND(SMC[iz], SH2O[iz], SMCMAX, QUARTZ)
    end

    for iz in ISNOW+1:NSOIL
        FACT[iz] = dt / (HCPCT[iz] * DZSNSO[iz])
    end

    DF[1] = (DF[1]*DZSNSO[1] + 0.35 * SNOWH) / (SNOWH + DZSNSO[1])

    return DF, HCPCT, FACT
end

function ROSR12(P, A, B, C, D, DELTA, NTOP, NSOIL, NSNOW)
    # Thomas algorithm. C is an input coefficient and must not be zeroed here.
    P = fill(0.0, NSNOW + NSOIL)
    DELTA = fill(0.0, NSNOW + NSOIL)

    C[NSOIL] = 0.0
    P[NTOP] = -C[NTOP] / B[NTOP]
    DELTA[NTOP] = D[NTOP] / B[NTOP]

    for k in NTOP+1:NSOIL
        P[k] = -C[k] * (1.0 / (B[k] + A[k] * P[k-1]))
        DELTA[k] = (D[k] - A[k] * DELTA[k-1]) * (1.0 / (B[k] + A[k] * P[k-1]))
    end

    P[NSOIL] = DELTA[NSOIL]

    for k in NTOP+1:NSOIL
        kk = NSOIL - k + (NTOP - 1) + 1
        P[kk] = P[kk] * P[kk+1] + DELTA[kk]
    end

    return C, P, DELTA
end

function HSTEP(NSOIL, NSNOW, ISNOW, AI, BI, CI, RHSTS, STC)
    RHSTS .*= dt
    AI .*= dt
    BI .= 1.0 .+ dt .* BI
    CI .*= dt

    RHSTSIN = copy(RHSTS)
    CIIN = copy(CI)

    CIIN, CI, RHSTS = ROSR12(CI, AI, BI, CIIN, RHSTSIN, RHSTS, floor(Int, ISNOW+1), NSOIL, NSNOW)
    STC .+= CI
    return AI, BI, CI, RHSTS, STC
end

function HRT(NSOIL, ISNOW, ZSNSO, STC, DF, HCPCT, SSOIL)
    ISNOW == 0 || throw(ArgumentError("This soil-only solver requires ISNOW == 0"))
    dz = [-ZSNSO[1]; ZSNSO[1:NSOIL-1] .- ZSNSO[2:NSOIL]]
    capacity = HCPCT[1:NSOIL] .* dz
    AI = zeros(NSOIL)
    BI = zeros(NSOIL)
    CI = zeros(NSOIL)
    RHSTS = zeros(NSOIL)
    RHSTS[1] = SSOIL / capacity[1]
    for k in 1:NSOIL-1
        # Two half-layers in series; g has units W m^-2 K^-1.
        g = (DF[k] > 0 && DF[k+1] > 0) ?
            1.0 / (dz[k] / (2DF[k]) + dz[k+1] / (2DF[k+1])) : 0.0
        flux = g * (STC[k+1] - STC[k])
        RHSTS[k] += flux / capacity[k]
        RHSTS[k+1] -= flux / capacity[k+1]
        CI[k] = -g / capacity[k]
        AI[k+1] = -g / capacity[k+1]
    end
    BI .= .-(AI .+ CI)
    return AI, BI, CI, RHSTS, 0.0
end

function TSNOSOI(NSOIL, NSNOW, ISNOW, ZSNSO, DZSNSO, SSOIL, DF, HCPCT, STC)
    AI, BI, CI, RHSTS, EFLXB = HRT(NSOIL, ISNOW, ZSNSO, STC, DF, HCPCT, SSOIL)
    AI, BI, CI, RHSTS, STC = HSTEP(NSOIL, NSNOW, ISNOW, AI, BI, CI, RHSTS, STC)
    return STC
end

function Phase_Change(NSOIL, NSNOW, ISNOW, FACT, DZSNSO, HCPCT, SNEQV, SNOWH, STC, SH2O, SMC, SNICE, SNLIQ)
    IMELT = fill(0.0, NSOIL)
    QMELT = 0.0
    PONDING = 0.0
    return IMELT, QMELT, PONDING, STC, SH2O
end


function SFCDIF1(ITER, SFCTMP, RHOAIR, H, QAIR, ZLVL, Z0M, Z0H, UR, MPE, MOZ, MOZSGN, FV, FM, FH)
    TMPCM = log((2.0 + Z0M) / Z0M)
    TMPCH = log((2.0 + Z0H) / Z0H)
    MOZOLD = MOZ

    if ITER == 1
        FV = 0.0
        MOZ = 0.0
        FM = 0.0
    else
        TVIR = (1.0 + 0.61 * QAIR) * SFCTMP
        TMP1 = VKC * (GRAV / TVIR) * H / (RHOAIR * CPAIR)
        if abs(TMP1) <= MPE
            TMP1 = MPE
        end
        MOL = -1.0 * FV^3 / TMP1
        MOZ = min((2.0 + Z0H) / MOL, 1.0)
    end

    if MOZOLD * MOZ < 0.0
        MOZSGN = MOZSGN + 1
    end
    if MOZSGN >= 2
        MOZ = 0.0
        FM = 0.0
        FH = 0.0
    end

    if MOZ < 0.0
        TMP1 = (1.0 - 16.0 * MOZ)^0.25
        TMP2 = log((1.0 + TMP1 * TMP1) / 2.0)
        TMP3 = log((1.0 + TMP1) / 2.0)
        FMNEW = 2.0 * TMP3 + TMP2 - 2.0 * atan(TMP1) + 1.5707963
        FHNEW = 2.0 * TMP2
    else
        FMNEW = -5.0 * MOZ
        FHNEW = FMNEW
    end

    if ITER == 1
        FM = FMNEW
        FH = FHNEW
    else
        FM = 0.5 * (FM + FMNEW)
        FH = 0.5 * (FH + FHNEW)
    end

    FH = min(FH, 0.9 * TMPCH)
    FM = min(FM, 0.9 * TMPCM)

    CMFM = TMPCM - FM
    CHFH = TMPCH - FH
    if abs(CMFM) <= MPE; CMFM = MPE; end
    if abs(CHFH) <= MPE; CHFH = MPE; end
    CM = VKC * VKC / (CMFM * CMFM)
    CH = VKC * VKC / (CMFM * CHFH)
    FV = UR * sqrt(CM)

    return MOZ, MOZSGN, FM, FH, CM, CH, FV
end


# ------------------------------------------------------------------------------
# Experiment helpers: exact Euclidean distance transform (Meijster) and a separable
# Gaussian blur with reflecting borders.
# ------------------------------------------------------------------------------
function edt_2d(mask::BitMatrix)
    m, n = size(mask)
    dt = fill(1e9, m, n)
    for j in 1:n
        d = 1e9
        for i in 1:m
            d = mask[i, j] ? d + 1.0 : 0.0
            dt[i, j] = d^2
        end
        d = 1e9
        for i in m:-1:1
            d = mask[i, j] ? d + 1.0 : 0.0
            dt[i, j] = min(dt[i, j], d^2)
        end
    end
    res = zeros(Float64, m, n)
    s = zeros(Int, n); t = zeros(Float64, n)
    for i in 1:m
        q = 1; s[1] = 1; t[1] = 0.0
        for u in 2:n
            while q > 0
                v = s[q]
                w = (dt[i, u] - dt[i, v] + u^2 - v^2) / (2.0 * (u - v))
                if w <= t[q]
                    q -= 1
                else
                    q += 1; s[q] = u; t[q] = w
                    break
                end
            end
            if q == 0
                q = 1; s[1] = u; t[1] = 0.0
            end
        end
        idx = 1
        for u in 1:n
            while idx < q && t[idx+1] <= u
                idx += 1
            end
            v = s[idx]
            res[i, u] = sqrt(dt[i, v] + (u - v)^2)
        end
    end
    return res
end

function gaussian_blur(A::Matrix{Float64}, sigma_px::Float64)
    sigma_px <= 0 && return copy(A)
    r = ceil(Int, 3 * sigma_px)
    k = [exp(-0.5 * (x / sigma_px)^2) for x in -r:r]; k ./= sum(k)
    H, W = size(A)
    refl(i, n) = i < 1 ? 2 - i : (i > n ? 2n - i : i)
    B = similar(A)
    @threads for j in 1:W
        for i in 1:H
            acc = 0.0
            for (q, x) in enumerate(-r:r)
                acc += k[q] * A[refl(i + x, H), j]
            end
            B[i, j] = acc
        end
    end
    C = similar(A)
    @threads for i in 1:H
        for j in 1:W
            acc = 0.0
            for (q, x) in enumerate(-r:r)
                acc += k[q] * B[i, refl(j + x, W)]
            end
            C[i, j] = acc
        end
    end
    return C
end

function dump_stage(tag, flight, map_idx, ref_tif, fields::Dict{String,Matrix{Float64}})
    DUMP_DIR == "" && return
    dataset = AG.read(ref_tif)
    for (name, A) in fields
        out = joinpath(DUMP_DIR, "$(flight)_$(map_idx)_$(LATERAL)_$(tag)_$(name).tif")
        AG.create(out, driver = AG.getdriver("GTiff"), width = AG.width(dataset), height = AG.height(dataset),
                  nbands = 1, dtype = Float32) do raster
            AG.setgeotransform!(raster, AG.getgeotransform(dataset)); AG.setproj!(raster, AG.getproj(dataset))
            AG.write!(raster, Float32.(A), 1)
        end
    end
end

# ------------------------------------------------------------------------------
# Lateral process 2: advected near-surface air layer
# ------------------------------------------------------------------------------
# Steady near-surface air layer advected along the wind (see ADVECT above).
# wind_dir_deg is the direction the wind blows FROM (meteorological). Returns the
# anomaly T_a - T_a,local (K), zero over homogeneous ground.
function advected_air_anomaly(TG::Matrix{Float64}, T_ref::Float64, wind_spd::Float64, wind_dir_deg::Float64)
    H, W = size(TG)
    f = clamp(wind_spd / 2.0, 0.5, 2.0)
    Lg = ADV_LG * f
    Le = ADV_LE * f
    theta = deg2rad(wind_dir_deg)
    # downwind unit vector in (row, col): upwind is (-cos, +sin), so downwind is (cos, -sin)
    drow = cos(theta)
    dcol = -sin(theta)
    local_sol = (Le .* TG .+ Lg .* T_ref) ./ (Lg + Le)
    if ADV_MODE == "isotropic"
        # Experiment: the thin air layer is mixed isotropically over a length ADV_L (scaled by wind)
        # instead of being marched along the wind. Zero over homogeneous ground, like the march.
        return gaussian_blur(local_sol, ADV_L * f / DX) .- local_sol
    end
    Ta = copy(local_sol)                     # upwind boundary: homogeneous solution
    if abs(drow) >= abs(dcol)
        ds = DX / abs(drow)                  # ray length per row step
        a = ds / Lg; b = ds / Le
        si = drow > 0 ? 1 : -1
        rows = si > 0 ? (2:H) : (H-1:-1:1)
        off = dcol / abs(drow)               # fractional column shift of the upwind point
        for i in rows
            iu = i - si
            for j in 1:W
                ju = j - off
                j0 = clamp(floor(Int, ju), 1, W); j1 = clamp(j0 + 1, 1, W)
                wj = clamp(ju - j0, 0.0, 1.0)
                Tup = (1 - wj) * Ta[iu, j0] + wj * Ta[iu, j1]
                Ta[i, j] = (Tup + a * TG[i, j] + b * T_ref) / (1 + a + b)
            end
        end
    else
        ds = DX / abs(dcol)
        a = ds / Lg; b = ds / Le
        sj = dcol > 0 ? 1 : -1
        cols = sj > 0 ? (2:W) : (W-1:-1:1)
        off = drow / abs(dcol)
        for j in cols
            ju = j - sj
            for i in 1:H
                iu = i - off
                i0 = clamp(floor(Int, iu), 1, H); i1 = clamp(i0 + 1, 1, H)
                wi = clamp(iu - i0, 0.0, 1.0)
                Tup = (1 - wi) * Ta[i0, ju] + wi * Ta[i1, ju]
                Ta[i, j] = (Tup + a * TG[i, j] + b * T_ref) / (1 + a + b)
            end
        end
    end
    return Ta .- local_sol
end

# ------------------------------------------------------------------------------
# Surface energy balance (Newton-Raphson) and column update
# ------------------------------------------------------------------------------
function Ground_Flux(SHADE, TGI, HVEG, SKYVIEW, ISNOW, NAIR, DZSNSO, SWDOWN, ALBEDO, LWDN, UR,
    QAIR, RHOAIR, PSFC, SNOWH, Z0M, dair, EMG, EMV, EMISS, STC, DF, RSURF,
    LATHEA, GAMMA, RHSUR, T2M, TAH, TV, TG, T_air_sfc; floor_w::Float64=1.0)

    TDC(T) = T - TFRZ
    MPE = 1E-6
    DTG = 0.0
    H = 0.0
    FV = 0.1
    T2 = T2M

    tairs = fill(0.0, NAIR)
    UVH = fill(0.0, NAIR)

    SAG = (1.0 - ALBEDO / 100.0) * SWDOWN
    L_g_sky = EMG * SKYVIEW * LWDN

    # Longwave from the objects blocking the sky, radiating at TV. Bare terrain
    # (TGI < 0.01 or low cover) uses the ground emissivity for the obstacle,
    # vegetated terrain the canopy emissivity.
    if TGI < 0.01 || HVEG < 1.0
        obstacle_radiosity = EMG * SB * TV^4 + (1.0 - EMG) * LWDN
        L_g_canopy = (1.0 - SKYVIEW) * EMG * obstacle_radiosity
    else
        L_g_canopy = (1.0 - SKYVIEW) * EMG * ((1.0 - EMV) * LWDN + EMV * SB * TV^4.0)
    end

    L_c = -L_g_sky - L_g_canopy
    CIR = EMG * SB

    if ISNOW < 0
        CGH = 2.0 * DF[ISNOW+1] / DZSNSO[ISNOW+1]
    else
        CGH = 2.0 * DF[1] / DZSNSO[1]
    end

    MOZ = 0.0
    MOZSGN = 0
    FV = 0.0
    FM = 0.0
    FH = 0.0
    Z0H = Z0M
    SH = 0.0
    EV = 0.0
    GH = 0.0
    IR = 0.0
    CSH = 0.0
    CEV = 0.0

    for ITER in 1:10
        Z0H = Z0M
        if OPT_SFC == 1
            MOZ, MOZSGN, FM, FH, CM, CH, FV = SFCDIF1(ITER, T2, RHOAIR, H, QAIR, ZLVL, Z0M, Z0H, UR,
            MPE, MOZ, MOZSGN, FV, FM, FH)
            if LATERAL == "on" && FLOOR_MODE != "off"
                # Lateral process 1: neutral-stability floor (advected turbulence), weighted by
                # floor_w (1 in the final model; exp(-d_in/FLOOR_L) inside shade when FLOOR_MODE=decay).
                TMPCM = log((2.0 + Z0M) / Z0M); TMPCH = log((2.0 + Z0H) / Z0H)
                CMn = VKC * VKC / (TMPCM * TMPCM); CHn = VKC * VKC / (TMPCM * TMPCH)
                CM = CM + floor_w * (max(CM, CMn) - CM)
                CH = CH + floor_w * (max(CH, CHn) - CH)
            end
        end

        RAMB = max(1.0, 1.0 / (CM * UR))
        RAHB = max(1.0, 1.0 / (CH * UR))
        RAWB = RAHB
        EHB = 1.0 / RAHB

        T = TDC(TG)
        ESATW, ESATI, DSATW, DSATI = ESAT(T)
        if T > 0
            ESTG = ESATW
            DESTG = DSATW
        else
            ESTG = ESATI
            DESTG = DSATI
        end

        CSH = RHOAIR * CPAIR / RAHB
        CEV = RHOAIR * CPAIR / GAMMA / (RSURF + RAWB)
        IR = CIR * TG^4 + L_c

        # Sensible heat against the air temperature this pixel sees (reference air,
        # or reference air plus the advected anomaly when LATERAL=on).
        SH = CSH * (TG - T_air_sfc)

        EAIR = QAIR * PSFC / (0.622 + 0.378 * QAIR)
        EAH = EAIR
        EV = CEV * (ESTG * RHSUR - EAIR * (1.0 - SHADE) - EAH * SHADE)
        GH = CGH * (TG - STC[ISNOW+1])

        B = SAG - IR - SH - EV - GH
        A = 4.0 * CIR * TG^3 + CSH + CEV * DESTG + CGH
        DTG = B / A

        TG = TG + DTG
        IR = IR + 4.0 * CIR * TG^3 * DTG
        SH = SH + CSH * DTG
        EV = EV + CEV * DESTG * DTG
        GH = GH + CGH * DTG

        T = TDC(TG)
        ESATW, ESATI, DSATW, DSATI = ESAT(T)
        if T > 0
            ESTG = ESATW
        else
            ESTG = ESATI
        end

        if OPT_SFC == 1 || OPT_SFC == 2
            EHB2 = FV * VKC / log((2.0 + Z0H) / Z0H)
            if EHB2 < 1e-5
                T2 = TG
            else
                T2 = TG - SH / (RHOAIR * CPAIR) * 1.0 / EHB2
            end
        end

        CH = EHB
        H = CSH * (TG - T2)
    end

    return TG, GH, tairs, UVH, SAG, SH, EV, IR, GH
end

function ENERGY(SHADE, dair, SKYVIEW, HVEG, TGI, NAIR, NSOIL, NSNOW, ISNOW, RHOAIR, SFCPRS, QAIR, TAIR, WIND, SWDOWN, ZSNSO,
    CSOIL, DZSNSO, EMG, EMV, EMISS, SNOWH, TAH, TV, SNEQV, SH2O, SMC, SNICE, SNLIQ, ALBEDO, TG, STC, HCPCT, DF,
    T_air_sfc, SKYEMISS, CLD, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT;
    advance_soil::Bool=true, floor_w::Float64=1.0)

    # Wind attenuated by canopy drag and by sheltering in shade.
    canopy_drag = exp(-0.4 * min(2.0, HVEG))
    UR = max(0.35 * WIND, WIND * canopy_drag * (1.0 - 0.3 * SHADE))
    T2 = TAIR
    Z0 = Z0_GROUND

    FSNO = 0.0
    Z0MG = Z0 * (1.0 - FSNO) + FSNO * Z0SNO

    if TGI >= 0.01
        Z0M = max(Z0MG, 0.02 * HVEG)
        UR = max(0.25 * WIND, 0.6 * UR)
    else
        Z0M = Z0MG
    end

    DF, HCPCT, FACT = Thermo_Prop(NSOIL, NSNOW, ISNOW, DZSNSO, SNOWH, SNICE, SNLIQ, CSOIL, SMC, SH2O, TG, STC, UR, Z0M, SMCMAX, QUARTZ)

    L_RSURF = (0.1) * (exp((1.0 - min(1.0, SH2O[1] / SMCMAX))^5) - 1.0) / (2.71828 - 1.0)
    D_RSURF = 2.2E-5 * SMCMAX * SMCMAX * (1.0 - SMCWLT / SMCMAX)^(2.0 + 3.0 / BEXP)
    RSURF = L_RSURF / D_RSURF
    if SH2O[1] < 0.01 && SNOWH == 0.0
        RSURF = 1e6
    end

    PSI = -PSISAT * (max(0.01, SH2O[1]) / SMCMAX)^(-BEXP)
    RHSUR = FSNO + (1.0 - FSNO) * exp(PSI * GRAV / (RW * TG))

    LATHEA = T2 > TFRZ ? HVAP : HSUB
    GAMMA = CPAIR * SFCPRS / (0.622 * LATHEA)
    LWDN = SKYEMISS * SB * (1.0 - CLD) * (TAIR)^4 + SB * CLD * (TAIR - 2.0)^4

    TG, GH, TAIRS, UVH, xSAG, xSH, xEV, xIR, xGH = Ground_Flux(SHADE, TGI, HVEG, SKYVIEW, ISNOW, NAIR,
    DZSNSO, SWDOWN, ALBEDO, LWDN, UR, QAIR, RHOAIR, SFCPRS, SNOWH, Z0M,
    dair, EMG, EMV, EMISS, STC, DF, RSURF, LATHEA, GAMMA, RHSUR, T2, TAH, TV, TG, T_air_sfc; floor_w=floor_w)

    if advance_soil
        STC = TSNOSOI(NSOIL, NSNOW, ISNOW, ZSNSO, DZSNSO, GH, DF, HCPCT, STC)
        IMELT, QMELT, PONDING, STC, SH2O = Phase_Change(NSOIL, NSNOW, ISNOW, FACT, DZSNSO, HCPCT,
            SNEQV, SNOWH, STC, SH2O, SMC, SNICE, SNLIQ)
    end

    return SNEQV, SH2O, SMC, SNICE, SNLIQ, TG, STC, HCPCT, DF, TAIRS, UVH, xSAG, xSH, xEV, xIR, xGH
end

# ------------------------------------------------------------------------------
# Soil initialisation: ERA5-Land spin-up
# ------------------------------------------------------------------------------
# Hourly forcing for the 24 h before the flight, from the station-adjusted
# ("Forced_") ERA5-Land columns. Returns hours relative to the flight (-23..0)
# and the forcing series. Longwave has no station adjustment, so the ERA5 value
# is used and expressed as an effective sky emissivity for ENERGY.
function read_antecedent_forcing(flight)
    f = joinpath(FORCING_DIR, "weather_antecedent_24h_$(flight).csv")
    isfile(f) || error("antecedent forcing file missing: $f")
    df = CSV.read(f, DataFrame)
    hours = [-parse(Float64, replace(string(x), "T-" => "", "h" => "")) for x in df.Step]
    order = sortperm(hours)
    return (; hours = hours[order],
        tair = Float64.(df.Forced_Tair_C[order]) .+ TFRZ,
        swdown = Float64.(df.Forced_Solar_Wm2[order]),
        lwdown = Float64.(df.ERA5_LW_Wm2[order]),
        rh = Float64.(df.Forced_RH_pct[order]),
        wind = Float64.(df.Forced_Wind_ms[order]),
        pres = Float64.(df.Forced_Pres_kPa[order]) .* 1000.0)
end

lininterp(x, xs, ys) = begin
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    k = searchsortedlast(xs, x)
    ys[k] + (ys[k+1] - ys[k]) * (x - xs[k]) / (xs[k+1] - xs[k])
end

# One-column spin-up of the soil temperature profile. The column is open, bare
# ground with the map's median open sky view. Air, canopy-air and vegetation
# temperatures follow the hourly series with the flight-time offsets TAH-TAIR
# and TV-TAIR held constant. Returns the soil profile at flight time, the surface
# temperature at flight time, and the hourly surface temperature of the final day.
function spinup_soil_profile(flight, met, skyview_open, stc0, NSOIL, NAIR, xZSNSO, DZSNSO,
    SH2O_base, SMC_base, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT)
    fc = read_antecedent_forcing(flight)
    dTAH = met.TAH - met.TAIR
    dTV  = met.TV - met.TAIR
    stc = copy(stc0)
    hc = zeros(NSOIL); df = zeros(NSOIL)
    tg = fc.tair[1]
    t_start = -SPINUP_CYCLES * 24.0 * 3600.0
    nsteps = round(Int, -t_start / dt)
    hourly_tg = Float64[]
    for n in 1:nsteps
        t = t_start + n * dt                       # seconds relative to flight
        # Same clock time on every cycled day: h in (-24, 0], with 0 = flight time.
        hm = mod(t / 3600.0, 24.0)
        h = hm == 0.0 ? 0.0 : hm - 24.0
        tair = lininterp(h, fc.hours, fc.tair)
        sw   = max(0.0, lininterp(h, fc.hours, fc.swdown))
        lw   = lininterp(h, fc.hours, fc.lwdown)
        rh   = lininterp(h, fc.hours, fc.rh)
        wind = max(0.1, lininterp(h, fc.hours, fc.wind))
        pres = lininterp(h, fc.hours, fc.pres)
        esw, _, _, _ = ESAT(tair - TFRZ)
        e = 0.01 * rh * esw
        qair = 0.622 * e / (pres - 0.378 * e)
        rhoair = pres / (RAIR * tair * (1.0 + 0.61 * qair))
        skyemiss = lw / (SB * tair^4)
        r = ENERGY(0.0, DAIR, skyview_open, 0.0, 0.0, NAIR, NSOIL, 0, 0, rhoair, pres, qair, tair, wind,
            sw, xZSNSO, CSOIL, DZSNSO, met.EMG, met.EMV, skyemiss, 0.0, tair + dTAH, tair + dTV, 0.0,
            copy(SH2O_base), copy(SMC_base), 0.0, 0.0, met.ALBEDO, tg, stc, hc, df,
            tair + dTAH, skyemiss, 0.0, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT)
        tg = r[6]; stc = r[7]; hc = r[8]; df = r[9]
        if t > -24.0 * 3600.0 - 1.0 && abs(mod(t, 3600.0)) < 1.0
            push!(hourly_tg, tg)
        end
    end
    return stc, tg, hourly_tg
end

# ------------------------------------------------------------------------------
# Wind direction from the raw station logger (self-contained: move into the final model as is)
# ------------------------------------------------------------------------------
# Flight names are <site>_<d.m.yy>_<HHMM> in IST, the logger's clock. The logger CSV has a TIMESTAMP
# column "dd/mm/yyyy H:MM" (10-min averages) and Direction_AVG, the direction the wind blows FROM in
# degrees. Returns that direction (Float64) for the latest record at or before the flight time and
# within 10 min of it (11:18 -> 11:10, 15:16 -> 15:10, 17:12 -> 17:10, 18:05 -> 18:00), and errors
# when no such record exists. Needs only the CSV package.
function station_wind_direction(flight::AbstractString;
        logger_csv::AbstractString = joinpath(REPO_ROOT, "data", "physical_model_forcing", "relevant_station_data.csv"),
        verbose::Bool = true)
    isfile(logger_csv) || error("station logger file not found: $(logger_csv)")
    parts = split(flight, "_")
    length(parts) >= 3 || error("cannot parse date and time from flight name $(flight)")
    d, m, y = parse.(Int, split(parts[2], "."))
    y < 100 && (y += 2000)
    hhmm = parts[3]
    target = parse(Int, hhmm[1:end-2]) * 60 + parse(Int, hhmm[end-1:end])
    best = nothing                      # (direction, speed, minutes before the flight, timestamp)
    for row in CSV.File(logger_csv; select = ["TIMESTAMP", "Speed_AVG", "Direction_AVG"])
        dpart, tpart = split(strip(String(row.TIMESTAMP)), " ")
        dd, mm, yy = parse.(Int, split(dpart, "/"))
        (dd == d && mm == m && yy == y) || continue
        hh, mi = parse.(Int, split(tpart, ":"))
        off = hh * 60 + mi - target
        (-10 <= off <= 0) || continue
        if best === nothing || off > best[3]
            best = (Float64(row.Direction_AVG), Float64(row.Speed_AVG), off, String(row.TIMESTAMP))
        end
    end
    best === nothing && error("no station-logger record within 10 min before $(flight) in $(logger_csv)")
    verbose && println("Wind direction for $(flight): station logger $(best[1]) deg (record $(best[4]), " *
                       "$(-best[3]) min before the flight, logger speed $(best[2]) m/s)")
    return best[1]
end

# ------------------------------------------------------------------------------
# Main driver
# ------------------------------------------------------------------------------
function run_model()
    println("==================================================================")
    println("EDGE-GRADIENT VARIANT  (LATERAL = $(LATERAL), ADV_MODE = $(ADV_MODE), ADV_L = $(ADV_L), ADV_LG = $(ADV_LG), ADV_LE = $(ADV_LE), ADV_GAIN = $(ADV_GAIN), ADV_ITERS = $(ADV_ITERS), FLOOR_MODE = $(FLOOR_MODE), FLOOR_L = $(FLOOR_L), SOFT_SIGMA_M = $(SOFT_SIGMA_M))   threads: ", Threads.nthreads())
    println("Outputs: ", OUT_DIR)
    println("==================================================================")

    soiltype = 4
    BEXP = EXPB_ALL[soiltype]
    SMCMAX = MAXSMC_ALL[soiltype]
    PSISAT = SATPSI_ALL[soiltype]
    SMCWLT = WLTSMC_ALL[soiltype]
    QUARTZ = QTZ_ALL[soiltype]

    NSOIL = UInt8(floor(2 / DZ))
    NAIR = UInt8(floor(2 / DAIR))
    NSNOW = 0; ISNOW = 0; SNOWH = 0.0; SNEQV = 0.0; SNICE = 0.0; SNLIQ = 0.0

    xZSNSO = fill(0.0, NSOIL)
    DZSNSO = fill(0.0, NSOIL)
    for iz in 1:NSOIL
        xZSNSO[iz] = iz == 1 ? -DZ : xZSNSO[iz-1] - DZ
        DZSNSO[iz] = iz == 1 ? -xZSNSO[iz] : xZSNSO[iz-1] - xZSNSO[iz]
    end

    flights = haskey(ENV, "FLIGHTS") ? split(ENV["FLIGHTS"], ",") : TEST_FLIGHTS
    for flight in flights
        flight_dir = joinpath(BASE_DATA_DIR, flight)
        met_file = joinpath(MET_DIR, "$(flight)_input_meteorological_data_1701.csv")
        if !isfile(met_file) || !isdir(flight_dir)
            println("Skipping $flight (missing inputs)")
            continue
        end
        meteoro = CSV.read(met_file, DataFrame)

        TG_init = meteoro.TG[1]
        ALBEDO = meteoro.Albedo[1]
        TSLB = [meteoro.ST10[1], meteoro.ST40[1], meteoro.ST100[1], meteoro.ST200[1]]
        SMOIS = [meteoro.SM10[1], meteoro.SM40[1], meteoro.SM100[1], meteoro.SM200[1]]
        WIND = meteoro.Wind[1]
        EMG = meteoro.IR_em_G[1]
        EMV = meteoro.IR_em_C[1]
        PSFC = meteoro.P[1]
        TAIR = meteoro.TAIR[1]
        QAIR = meteoro.QAIR[1]
        RHOAIR = meteoro.RHOAIR[1]
        TV = meteoro.TV[1]
        TAH = meteoro.TAH[1]
        SKYEMISS = meteoro.IR_em_S[1]
        CLD = meteoro.Cloud_cover[1]

        # Wind direction (FROM): station logger at flight time (final model since 2026-10-16), or the old prescribed rule.
        wind_dir = (occursin("_0610", flight) || occursin("_0700", flight) || occursin("_0800", flight)) ? 120.0 : 300.0
        if get(ENV, "WIND_DIR_MODE", "station") == "station"
            wind_dir = station_wind_direction(flight; logger_csv = get(ENV, "STATION_LOGGER", joinpath(REPO_ROOT, "data", "physical_model_forcing", "relevant_station_data.csv")))
        end

        SMC_base = fill(0.0, NSOIL)
        for i in 1:NSOIL
            depth = i * DZ
            level = depth < 0.1 ? 1 : (depth < 0.4 ? 2 : (depth < 1.0 ? 3 : 4))
            SMC_base[i] = SMOIS[level]
        end
        SMC_base[1] /= 3.0          # prescribed dry surface
        SH2O_base = copy(SMC_base)

        for map_idx in MAPS
            outfile = joinpath(OUT_DIR, "$(flight)_$(map_idx).tif")
            hveg_file = joinpath(flight_dir, "height_$(map_idx)")
            isfile("$(hveg_file).tif") || continue

            HVEG_map = get_map_data(hveg_file)
            SWDOWN_map = get_map_data(joinpath(flight_dir, "real_solar_$(map_idx)"))
            SHADE_map = get_map_data(joinpath(flight_dir, "shade_$(map_idx)"))
            SKYVIEW_map = get_map_data(joinpath(flight_dir, "skyview_$(map_idx)"))
            TGI_map = get_map_data(joinpath(flight_dir, "TGI_$(map_idx)"))

            H, W = size(SHADE_map)
            is_shade = BitMatrix(SHADE_map .> 0.5)
            if SOFT_SIGMA_M > 0
                sw = Float64.(SWDOWN_map); bad = isnan.(sw); sw[bad] .= mean(sw[.!bad])
                sw = gaussian_blur(sw, SOFT_SIGMA_M / DX); sw[bad] .= NaN; SWDOWN_map = sw
                println("  Soft shadow: solar raster blurred, sigma = $(SOFT_SIGMA_M) m")
            end
            FLOORW = FLOOR_MODE == "decay" ? exp.(-(edt_2d(is_shade) .* DX) ./ FLOOR_L) : fill(1.0, H, W)
            if FLOOR_MODE == "decay"
                println("  Floor decay: mean weight in shade $(round(mean(FLOORW[is_shade]), digits=2))")
            end

            # --- Soil initialisation: ERA5-Land spin-up of one open column ---
            stc0 = zeros(NSOIL)
            for i in 1:NSOIL
                depth = i * DZ
                level = depth < 0.1 ? 1 : (depth < 0.4 ? 2 : (depth < 1.0 ? 3 : 4))
                stc0[i] = TSLB[level]
            end
            met = (; TAIR, TAH, TV, EMG, EMV, ALBEDO)
            skyview_open = median(SKYVIEW_map[.!is_shade])
            stc_init, tg_spun, hourly_tg = spinup_soil_profile(flight, met, skyview_open, stc0, NSOIL, NAIR,
                xZSNSO, DZSNSO, SH2O_base, SMC_base, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT)

            TG_2D = fill(TG_init, H, W)
            STC_3D = zeros(Float64, H, W, NSOIL)
            HCPCT_3D = zeros(Float64, H, W, NSOIL)
            DF_3D = zeros(Float64, H, W, NSOIL)
            for i in 1:NSOIL
                STC_3D[:, :, i] .= stc_init[i]
            end
            println("Spin-up for $(flight)_$(map_idx): surface at flight time = $(round(tg_spun-273.15, digits=1)) C " *
                "(station TG = $(round(TG_init-273.15, digits=1)) C), layers 1-4 = $(round.(stc_init[1:4] .- 273.15, digits=1)) C")

            # --- Initial surface diagnosis consistent with the spun soil column ---
            SH_2D = zeros(H, W); GH_2D = zeros(H, W)
            @threads for j in 1:W
                for i in 1:H
                    r = ENERGY(SHADE_map[i, j], DAIR, SKYVIEW_map[i, j], HVEG_map[i, j], TGI_map[i, j],
                        NAIR, NSOIL, 0, 0, RHOAIR, PSFC, QAIR, TAIR, WIND,
                        SWDOWN_map[i, j], xZSNSO, CSOIL, DZSNSO, EMG, EMV, SKYEMISS, 0.0,
                        TAH, TV, 0.0, copy(SH2O_base), copy(SMC_base), 0.0, 0.0,
                        ALBEDO, TG_2D[i, j], STC_3D[i, j, :], zeros(NSOIL), zeros(NSOIL),
                        TAH, SKYEMISS, CLD, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT;
                        advance_soil=false, floor_w=FLOORW[i, j])
                    TG_2D[i, j] = r[6]
                    SH_2D[i, j] = r[13]; GH_2D[i, j] = r[16]
                end
            end
            dump_stage("init", flight, map_idx, "$(hveg_file).tif", Dict("tg" => copy(TG_2D), "tair" => fill(TAH, H, W), "stc1" => copy(STC_3D[:, :, 1]), "sh" => copy(SH_2D), "gh" => copy(GH_2D)))

            # --- NSTEPS 300 s steps (final model: 2): surface + column update, then surface re-diagnosis ---
            for step in 1:NSTEPS
                # Lateral process 2: advected near-surface air layer (anomaly on TAH).
                T_air_sfc_2D = LATERAL == "on" ?
                    TAH .+ ADV_GAIN .* advected_air_anomaly(TG_2D, TAH, WIND, wind_dir) :
                    fill(TAH, H, W)
                if LATERAL == "on" && ADV_ITERS > 1
                    # Experiment: damped fixed-point iteration of surface temperature and air anomaly
                    anom = T_air_sfc_2D .- TAH
                    change = 0.0
                    for it in 2:ADV_ITERS
                        @threads for j in 1:W
                            for i in 1:H
                                r = ENERGY(SHADE_map[i, j], DAIR, SKYVIEW_map[i, j], HVEG_map[i, j], TGI_map[i, j],
                                    NAIR, NSOIL, NSNOW, ISNOW, RHOAIR, PSFC, QAIR, TAIR, WIND,
                                    SWDOWN_map[i, j], xZSNSO, CSOIL, DZSNSO, EMG, EMV, SKYEMISS, SNOWH,
                                    TAH, TV, SNEQV, copy(SH2O_base), copy(SMC_base), SNICE, SNLIQ,
                                    ALBEDO, TG_2D[i, j], STC_3D[i, j, :], HCPCT_3D[i, j, :], DF_3D[i, j, :],
                                    T_air_sfc_2D[i, j], SKYEMISS, CLD, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT;
                                    advance_soil=false, floor_w=FLOORW[i, j])
                                TG_2D[i, j] = r[6]
                            end
                        end
                        anom_new = clamp.(ADV_GAIN .* advected_air_anomaly(TG_2D, TAH, WIND, wind_dir), -ADV_CLAMP, ADV_CLAMP)
                        change = maximum(abs.(anom_new .- anom))
                        anom = (1 - ADV_RELAX) .* anom .+ ADV_RELAX .* anom_new
                        T_air_sfc_2D = TAH .+ anom
                    end
                    println("  Coupling iteration (step $step): $(ADV_ITERS) passes, last max |d anomaly| = $(round(change, digits=3)) K")
                end
                if LATERAL == "on" && step == 2 && map_idx == 1
                    an = T_air_sfc_2D .- TAH
                    println("  Advected-air anomaly (step 2): shade mean $(round(mean(an[is_shade]), digits=2)) K, " *
                        "open mean $(round(mean(an[.!is_shade]), digits=2)) K, range $(round(minimum(an), digits=1)) to $(round(maximum(an), digits=1)) K")
                end

                @threads for j in 1:W
                    SH2O_local = copy(SH2O_base)
                    SMC_local = copy(SMC_base)
                    xHCPCT_local = fill(0.0, NSOIL)
                    xDF_local = fill(0.0, NSOIL)
                    for i in 1:H
                        _, _, _, _, _, tg_new, stc_new, hcpct_new, df_new, _, _, _, _, _, _, _ = ENERGY(
                            SHADE_map[i, j], DAIR, SKYVIEW_map[i, j], HVEG_map[i, j], TGI_map[i, j],
                            NAIR, NSOIL, NSNOW, ISNOW, RHOAIR, PSFC, QAIR, TAIR, WIND,
                            SWDOWN_map[i, j], xZSNSO, CSOIL, DZSNSO, EMG, EMV, SKYEMISS, SNOWH,
                            TAH, TV, SNEQV, SH2O_local, SMC_local, SNICE, SNLIQ,
                            ALBEDO, TG_2D[i, j], STC_3D[i, j, :], xHCPCT_local, xDF_local,
                            T_air_sfc_2D[i, j], SKYEMISS, CLD, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT; floor_w=FLOORW[i, j])
                        TG_2D[i, j] = tg_new
                        STC_3D[i, j, :] .= stc_new
                        HCPCT_3D[i, j, :] .= hcpct_new
                        DF_3D[i, j, :] .= df_new
                    end
                end
                # physical thin-layer air of the march, recovered from the (gain-scaled) anomaly: Ta = anomaly/gain + local solution
                fw = clamp(WIND / 2.0, 0.5, 2.0)
                tamarch = LATERAL == "on" ? (T_air_sfc_2D .- TAH) ./ ADV_GAIN .+ (ADV_LE * fw .* TG_2D .+ ADV_LG * fw .* TAH) ./ (ADV_LG * fw + ADV_LE * fw) : fill(NaN, H, W)
                dump_stage("s$(step)_col", flight, map_idx, "$(hveg_file).tif", Dict("tg" => copy(TG_2D), "tair" => copy(T_air_sfc_2D), "stc1" => copy(STC_3D[:, :, 1]), "tamarch" => tamarch))

                @threads for j in 1:W
                    for i in 1:H
                        result = ENERGY(
                            SHADE_map[i, j], DAIR, SKYVIEW_map[i, j], HVEG_map[i, j], TGI_map[i, j],
                            NAIR, NSOIL, NSNOW, ISNOW, RHOAIR, PSFC, QAIR, TAIR, WIND,
                            SWDOWN_map[i, j], xZSNSO, CSOIL, DZSNSO, EMG, EMV, SKYEMISS, SNOWH,
                            TAH, TV, SNEQV, copy(SH2O_base), copy(SMC_base), SNICE, SNLIQ,
                            ALBEDO, TG_2D[i, j], STC_3D[i, j, :], HCPCT_3D[i, j, :], DF_3D[i, j, :],
                            T_air_sfc_2D[i, j], SKYEMISS, CLD, SMCMAX, QUARTZ, BEXP, PSISAT, SMCWLT;
                            advance_soil=false, floor_w=FLOORW[i, j])
                        TG_2D[i, j] = result[6]
                        SH_2D[i, j] = result[13]; GH_2D[i, j] = result[16]
                    end
                end
                dump_stage("s$(step)_diag", flight, map_idx, "$(hveg_file).tif", Dict("tg" => copy(TG_2D), "tair" => copy(T_air_sfc_2D), "stc1" => copy(STC_3D[:, :, 1]), "sh" => copy(SH_2D), "gh" => copy(GH_2D), "tamarch" => tamarch))
            end

            dataset = AG.read("$(hveg_file).tif")
            ref = AG.getproj(dataset)
            geotransform = AG.getgeotransform(dataset)
            AG.create(outfile, driver = AG.getdriver("GTiff"), width = ArchGDAL.width(dataset),
                      height = ArchGDAL.height(dataset), nbands = 1, dtype = Float64) do raster
                AG.setgeotransform!(raster, geotransform)
                AG.setproj!(raster, ref)
                AG.write!(raster, TG_2D, 1)
            end
            println("Saved: $outfile (mean = $(round(mean(TG_2D), digits=2)) K, min = $(round(minimum(TG_2D), digits=2)) K, max = $(round(maximum(TG_2D), digits=2)) K)")
        end
    end
    println("DONE")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_model()
end
