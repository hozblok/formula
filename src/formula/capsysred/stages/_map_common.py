"""Normalized coherence of an intensity map and its cross map with a reference cell."""

import numpy as np


def normalized_coherence(intensity, cross, reference):
    mu = np.full(intensity.shape, np.nan+1j*np.nan)
    ref_i = intensity[reference]
    valid = np.isfinite(intensity) & np.isfinite(cross) & (intensity > 0)
    if np.isfinite(ref_i) and ref_i > 0:
        mu[valid] = cross[valid]/np.sqrt(intensity[valid]*ref_i)
    return mu
