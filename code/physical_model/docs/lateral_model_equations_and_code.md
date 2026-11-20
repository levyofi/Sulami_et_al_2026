# Lateral heat-exchange model: equations S24 to S28 and the corresponding code

Equations are numbered as in the supplementary information (`supp.tex`, Section S3.2, "Coupled 2D Lateral Heat Exchange Between Patches"). Code is quoted verbatim from [`final_physical_model.jl`](../final_physical_model.jl); the number at the start of each line is its line number in that file. Setting `LATERAL=off` switches both lateral terms off and leaves the 1D model.

## 1. Overview

The lateral process changes the two factors of the sensible heat flux (Eq. S20), $H = c_{sh}\,(T_g - T_a)$ with $c_{sh} = \rho C_p C_H u$:

| Factor of $H$ | What changes | Equations | Function / place in the code |
|---|---|---|---|
| Air temperature $T_a$ | Air blown into a shadow has just crossed hot ground, so the ground exchanges heat with warmer air than the reference air | S24, S25, S26, S27 | `advected_air_anomaly` (line 371) and the call in `run_model` (line 786) |
| Exchange coefficient $C_H$ | Stirring carried in from the surrounding hot ground keeps $C_H$ from collapsing over the shade | S28 (with S21) | the `LATERAL == "on"` block inside `Ground_Flux` (lines 475-480) |

Symbols: $T_g$ ground skin temperature (K); $T_{\mathrm{ref}}$ reference air temperature (the station's $T_{AH}$); $T_{\mathrm{air}}$ temperature of the advected thin air layer (K); $u_{\mathrm{station}}$ station wind speed; $s$ distance along the wind; $\tau_g,\tau_e$ relaxation times toward the ground and toward the reference air; $L_g = u_{\mathrm{station}}\tau_g$, $L_e = u_{\mathrm{station}}\tau_e$ the corresponding relaxation lengths; $\phi$ the gain.

## 2. Equation S24: advection of the thin air layer

$$
u_{\mathrm{station}} \frac{d T_{\mathrm{air}}}{d s} = \frac{T_g - T_{\mathrm{air}}}{\tau_g} - \frac{T_{\mathrm{air}} - T_{\mathrm{ref}}}{\tau_e}
$$

The ground pulls the layer toward $T_g$ and mixing with the air above relaxes it toward $T_{\mathrm{ref}}$, while the wind carries it along $s$. Multiplying by $\tau$ and using $L = u_{\mathrm{station}}\tau$ gives the form that is solved:

$$
\frac{d T_{\mathrm{air}}}{d s} = \frac{T_g - T_{\mathrm{air}}}{L_g} - \frac{T_{\mathrm{air}} - T_{\mathrm{ref}}}{L_e}
$$

Length scales are set at 2 m/s and scaled with wind speed, $L = L_{2}\, f$ with $f = \mathrm{clamp}(u_{\mathrm{station}}/2,\,0.5,\,2)$, where $u_{\mathrm{station}}$ is the station wind speed applied uniformly over the map. Values: $L_g = 1.0$ m, $L_e = 2.5$ m at 2 m/s.

**Code.** Constants and the wind scaling (the differential equation itself is not coded; its discretisation S26 is):

```julia
 112  # Advected near-surface air layer (LATERAL=on only). Length scales at a wind
 113  # speed of 2 m/s; both scale with wind speed, clamped to 0.5x-2x.
 114  const ADV_LG = 1.0     # m, relaxation toward the ground
 115  const ADV_LE = 2.5     # m, relaxation toward the reference air
 116  const ADV_GAIN = 3.0   # ratio of resistances to the thin layer and to 2 m
```
```julia
 373      f = clamp(wind_spd / 2.0, 0.5, 2.0)
 374      Lg = ADV_LG * f
 375      Le = ADV_LE * f
 376      theta = deg2rad(wind_dir_deg)
```

## 3. Equation S25: steady state over uniform ground

$$
T_{\mathrm{air,uniform}} = \frac{L_e\, T_g + L_g\, T_{\mathrm{ref}}}{L_g + L_e}
$$

Setting the right-hand side of S24 to zero gives this weighted mean. It is dominated by $T_g$ because $L_g < L_e$. Across a step in $T_g$ (a shadow margin) the layer relaxes to it over $L_g L_e/(L_g+L_e) \approx 0.7$ m at 2 m/s.

**Code.** `local_sol` is $T_{\mathrm{air,uniform}}$ computed pixel by pixel from the pixel's own $T_g$. It is also the starting value of the march (the upwind boundary):

```julia
 377      # downwind unit vector in (row, col): upwind is (-cos, +sin), so downwind is (cos, -sin)
 378      drow = cos(theta)
 379      dcol = -sin(theta)
 380      local_sol = (Le .* TG .+ Lg .* T_ref) ./ (Lg + Le)
 381      Ta = copy(local_sol)                     # upwind boundary: homogeneous solution
 382      if abs(drow) >= abs(dcol)
```

## 4. Equation S26: implicit upwind march along the wind

$$
T_{\mathrm{air}}(s+\Delta s) = \frac{T_{\mathrm{air}}(s) + a\,T_g + b\,T_{\mathrm{ref}}}{1 + a + b},
\qquad a = \frac{\Delta s}{L_g},\quad b = \frac{\Delta s}{L_e}
$$

This is a backward (implicit) upwind discretisation of S24: $\dfrac{T_{n+1}-T_n}{\Delta s} = \dfrac{T_g - T_{n+1}}{L_g} - \dfrac{T_{n+1}-T_{\mathrm{ref}}}{L_e}$, which rearranges to S26. It is unconditionally stable and reduces to S25 when $T_g$ is constant. $\Delta s$ is the distance along the wind per pixel row (or column) step, $\Delta s = \Delta x / |\cos\theta|$ (or $\Delta x/|\sin\theta|$), where $\theta$ is the direction the wind blows from. When the wind is oblique to the grid, the upwind value is interpolated bilinearly between the two neighbouring pixels.

**Code.** The grid spacing and the wind direction, then the march itself (the branch shown is for winds closer to the row direction; the `else` branch is the same march along columns):

```julia
  81  const DX = 0.1556
 722          wind_dir = (occursin("_0610", flight) || occursin("_0700", flight) || occursin("_0800", flight)) ? 120.0 : 300.0
```
```julia
 371  function advected_air_anomaly(TG::Matrix{Float64}, T_ref::Float64, wind_spd::Float64, wind_dir_deg::Float64)
 372      H, W = size(TG)
 373      f = clamp(wind_spd / 2.0, 0.5, 2.0)
 374      Lg = ADV_LG * f
 375      Le = ADV_LE * f
 376      theta = deg2rad(wind_dir_deg)
 377      # downwind unit vector in (row, col): upwind is (-cos, +sin), so downwind is (cos, -sin)
 378      drow = cos(theta)
 379      dcol = -sin(theta)
 380      local_sol = (Le .* TG .+ Lg .* T_ref) ./ (Lg + Le)
 381      Ta = copy(local_sol)                     # upwind boundary: homogeneous solution
 382      if abs(drow) >= abs(dcol)
 383          ds = DX / abs(drow)                  # ray length per row step
 384          a = ds / Lg; b = ds / Le
 385          si = drow > 0 ? 1 : -1
 386          rows = si > 0 ? (2:H) : (H-1:-1:1)
 387          off = dcol / abs(drow)               # fractional column shift of the upwind point
 388          for i in rows
 389              iu = i - si
 390              for j in 1:W
 391                  ju = j - off
 392                  j0 = clamp(floor(Int, ju), 1, W); j1 = clamp(j0 + 1, 1, W)
 393                  wj = clamp(ju - j0, 0.0, 1.0)
 394                  Tup = (1 - wj) * Ta[iu, j0] + wj * Ta[iu, j1]
 395                  Ta[i, j] = (Tup + a * TG[i, j] + b * T_ref) / (1 + a + b)
 396              end
 397          end
 398      else
 399          ds = DX / abs(dcol)
 400          a = ds / Lg; b = ds / Le
 401          sj = dcol > 0 ? 1 : -1
 402          cols = sj > 0 ? (2:W) : (W-1:-1:1)
 403          off = drow / abs(dcol)
 404          for j in cols
 405              ju = j - sj
 406              for i in 1:H
 407                  iu = i - off
 408                  i0 = clamp(floor(Int, iu), 1, H); i1 = clamp(i0 + 1, 1, H)
 409                  wi = clamp(iu - i0, 0.0, 1.0)
 410                  Tup = (1 - wi) * Ta[i0, ju] + wi * Ta[i1, ju]
 411                  Ta[i, j] = (Tup + a * TG[i, j] + b * T_ref) / (1 + a + b)
 412              end
 413          end
 414      end
 415      return Ta .- local_sol
```

The wind direction is prescribed from the observed daily regime (120 degrees for the 06:10, 07:00 and 08:00 flights, 300 degrees for all others), not read from the station record.

## 5. Equation S27: coupling to the surface energy balance

$$
T_a = T_{\mathrm{ref}} + \phi \left( T_{\mathrm{air}} - T_{\mathrm{air,uniform}} \right), \qquad \phi = 3.0
$$

Only the departure from the local steady state is passed to the surface, so the anomaly is zero over uniform ground and the lateral model leaves open plains unchanged. The gain $\phi$ accounts for height: the thin layer lies within centimetres of the ground, where the aerodynamic resistance is about one third of that to the 2 m reference height. $T_a$ replaces $T_{\mathrm{ref}}$ in the sensible heat term only; longwave fluxes still use $T_{\mathrm{ref}}$.

**Code.** The anomaly is returned by `advected_air_anomaly` (line 415, `Ta .- local_sol`). `run_model` adds `ADV_GAIN` times the anomaly to `TAH` at every time step, and the result `T_air_sfc` is the air temperature in the sensible heat flux inside the Newton iteration:

```julia
 785                  # Lateral process 2: advected near-surface air layer (anomaly on TAH).
 786                  T_air_sfc_2D = LATERAL == "on" ?
 787                      TAH .+ ADV_GAIN .* advected_air_anomaly(TG_2D, TAH, WIND, wind_dir) :
 788                      fill(TAH, H, W)
```
```julia
 503          # or reference air plus the advected anomaly when LATERAL=on).
 504          SH = CSH * (TG - T_air_sfc)
```

## 6. Equation S28: neutral-stability floor on the exchange coefficient

$$
C_H = \max\!\left( C_{H,\mathrm{stability}},\; C_{H,\mathrm{neutral}} \right),
\qquad
C_{H,\mathrm{neutral}} = \frac{\kappa^2}{\left[\ln\!\left(\dfrac{z + z_0}{z_0}\right)\right]^2}
$$

($C_{H,\mathrm{neutral}}$ is Eq. S21, with $\kappa = 0.40$, $z = 2$ m and equal roughness lengths for momentum and heat, $z_{0h} = z_{0m} = z_0 = 0.03$ m.) A small patch of ground is never calmer than flat, well-mixed terrain, because it receives turbulence from the surrounding landscape. Over sunlit unstable ground $C_{H,\mathrm{stability}}$ already exceeds the neutral value, so the maximum changes nothing there. Over shade, where stability would suppress $C_H$ to about one third of the open-ground value, the floor restores the neutral value.

**Code.** The Monin-Obukhov value comes from `SFCDIF1`; the floor is applied right after it, at every iteration of the surface energy balance:

```julia
 471          Z0H = Z0M
 472          if OPT_SFC == 1
 473              MOZ, MOZSGN, FM, FH, CM, CH, FV = SFCDIF1(ITER, T2, RHOAIR, H, QAIR, ZLVL, Z0M, Z0H, UR,
 474              MPE, MOZ, MOZSGN, FV, FM, FH)
 475              if LATERAL == "on"
 476                  # Lateral process 1: neutral-stability floor (advected turbulence).
 477                  TMPCM = log((2.0 + Z0M) / Z0M); TMPCH = log((2.0 + Z0H) / Z0H)
 478                  CM = max(CM, VKC * VKC / (TMPCM * TMPCM))
 479                  CH = max(CH, VKC * VKC / (TMPCM * TMPCH))
 480              end
 481          end
```

## 7. Order of operations in the time loop

For each sub-map, `run_model` first diagnoses $T_g$ with $T_a = T_{AH}$ (no anomaly) from the spun-up soil profile. It then makes two 300 s steps. In each step it (1) computes the advected-air anomaly from the current $T_g$ map (S24-S27), (2) updates the surface and the soil column pixel by pixel using $T_a$ from step 1 and the floored $C_H$ inside `Ground_Flux` (S28), and (3) re-diagnoses $T_g$ with the same $T_a$ and the updated soil. With `LATERAL=off`, `T_air_sfc_2D` is filled with `TAH` and no floor is applied.

## 8. Points where the code differs from a simple reading of the equations

Items 1 to 3 were checked against the supplement on 2026-10-13 and the supplement text (Section S3.2) was changed to state them.

1. **The floor is applied to the momentum coefficient as well.** The code floors $C_M$ as well as $C_H$ (line 478, `CM = max(CM, VKC * VKC / (TMPCM * TMPCM))`). With $z_{0h} = z_{0m}$ the neutral values are equal. $C_M$ sets the friction velocity `FV = UR * sqrt(CM)`, which enters the Monin-Obukhov length in the next iteration and the 2 m temperature diagnostic. The supplement now says so after Eq. S28.
2. **Wind speed in the advection equation and its length scales is the station wind.** `advected_air_anomaly` receives `WIND`, uniform over the map, whereas the sensible heat flux uses the local wind `UR`, reduced by canopy drag and shade sheltering. The supplement now writes $u_{\mathrm{station}}$ in Eq. S24 and in the scaling factor $f$.
3. **The air anomaly is computed once per time step, not iterated to consistency.** The anomaly is computed from the $T_g$ map at the start of each of the two steps and held fixed during that step's surface updates, so it lags the ground temperature by one step. The supplement previously said that the two were iterated to mutual consistency and now describes the lagged coupling.
4. **The reference air temperature is `TAH`.** $T_{\mathrm{ref}}$ is the station's canopy-air temperature (the supplement notes this, "$T_{AH}$ in the station data"), not the 2 m air temperature `TAIR`.
5. **Grid spacing.** The code uses `DX = 0.1556` m, whereas the paper states 0.15 m.
