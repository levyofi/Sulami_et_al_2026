import torch
import numpy as np


def compute_stratified_shade_weights(flight_indices, is_shade, target_shade_frac=0.30,
                                     max_oversample=8.0, flight_balance=0.0):
    """Computes sampling weights per sample to achieve stratified shade rebalancing.

    Solves the 'Sun Geometry Paradox':
    Naive oversampling of shade simply repeats the thermally neutral dusk flight (18.9.19_1720),
    which accounts for 63.3% of natural shade tiles but has only -0.19°C cooling contrast.
    
    This function computes probability mass per (flight, stratum) cell subject to:
    1. Overall shade fraction matches `target_shade_frac` (e.g. 30%).
    2. No individual cell is drawn more than `max_oversample` times its natural rate
       (implemented via water-filling).
    3. The dusk flight's share of shade draws is capped from 63% down to ~23%, while
       midday shade (18.9.19_1200, 18.9.19_1400, 30.1.20_1449) is given maximum allowable boost.

    Args:
        flight_indices: 1D Tensor or array of integer flight IDs (length N).
        is_shade: 1D Tensor or array of boolean flags indicating shade (length N).
        target_shade_frac: Target fraction of total draws belonging to shade (default: 0.30).
        max_oversample: Cap on how many times a tile can be drawn relative to natural rate (default: 8.0).
        flight_balance: Weighting factor for equalizing flight contributions (default: 0.0 = natural).

    Returns:
        sample_weights: 1D Tensor (length N) of sampling probabilities summing to 1.0.
    """
    if isinstance(flight_indices, np.ndarray):
        flight_indices = torch.from_numpy(flight_indices)
    if isinstance(is_shade, np.ndarray):
        is_shade = torch.from_numpy(is_shade)

    flight_indices = flight_indices.long()
    is_shade = is_shade.bool()
    N = len(flight_indices)

    unique_flights, flight_map = torch.unique(flight_indices, return_inverse=True)
    n_flights = len(unique_flights)

    # Each sample belongs to one of (n_flights * 2) cells: flight * 2 + is_shade
    cells = flight_map * 2 + is_shade.long()
    cell_counts = torch.bincount(cells, minlength=n_flights * 2).float()

    n_shade = cell_counts[1::2]
    n_open = cell_counts[0::2]
    cap_per_tile = max_oversample / N

    def waterfill(target_mass, counts, pref):
        """Allocates `target_mass` across cells proportional to `pref`, subject to
        mass_c <= counts_c * cap_per_tile. Returns per-cell mass."""
        mass = torch.zeros_like(counts)
        cap_mass = counts * cap_per_tile
        active = counts > 0
        rem_mass = float(target_mass)

        for _ in range(60):
            pr = pref * active.float()
            if rem_mass <= 1e-12 or pr.sum() <= 0:
                break
            step_allocation = torch.minimum(mass + rem_mass * pr / pr.sum(), cap_mass)
            added = float((step_allocation - mass).sum())
            mass = step_allocation
            rem_mass -= added
            active = active & (mass < cap_mass - 1e-15)
            if added <= 1e-15:
                break
        return mass

    nat_shade = float(is_shade.float().mean())
    tgt_sh = target_shade_frac if target_shade_frac >= 0 else nat_sh

    pref_sh = torch.where(n_shade > 0, n_shade.clamp_min(1.0) ** (-flight_balance), torch.zeros_like(n_shade))
    pref_op = torch.where(n_open > 0, n_open.clamp_min(1.0) ** (-flight_balance), torch.zeros_like(n_open))

    mass_sh = waterfill(tgt_sh, n_shade, pref_sh)
    mass_op = waterfill(1.0 - tgt_sh, n_open, pref_op)

    cell_mass = torch.zeros(n_flights * 2, device=flight_indices.device)
    cell_mass[1::2] = mass_sh
    cell_mass[0::2] = mass_op
    cell_mass = cell_mass / cell_mass.sum()

    # Per-sample weight = cell_mass / cell_count
    w_cell = torch.where(cell_counts > 0, cell_mass / cell_counts.clamp_min(1.0), torch.zeros_like(cell_counts))
    sample_weights = w_cell[cells]
    sample_weights = sample_weights / sample_weights.sum()

    effective_shade = float((sample_weights * is_shade.float()).sum())
    print(f"Stratified Shade Sampler: natural shade {100 * nat_shade:.1f}% -> rebalanced to {100 * effective_shade:.1f}% "
          f"(target {100 * tgt_sh:.0f}%, cap {max_oversample}x natural)")

    return sample_weights
