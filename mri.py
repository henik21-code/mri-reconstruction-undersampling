"""Centered Cartesian operators and single-channel complex reconstruction."""

import numpy as np
from scipy.ndimage import gaussian_filter


def fft(image):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image), norm="ortho"))


def ifft(kspace):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace), norm="ortho"))


def gradient(image):
    return np.stack([np.roll(image, -1, axis=a) - image for a in (0, 1)])


def gradient_adjoint(field):
    return sum(np.roll(field[a], 1, axis=a) - field[a] for a in (0, 1))


def mask_lines(n, rate, pattern, rng, center=0.08, support=None):
    """Sample exactly floor(n/rate) rows, including a common central band."""
    eligible = np.ones(n, dtype=bool) if support is None else np.asarray(support, dtype=bool)
    if eligible.shape != (n,) or rate < 1:
        raise ValueError("Invalid line support or acceleration.")
    count = int(eligible.sum()) // rate
    central_count = max(1, round(n * center))
    if rate < 1 or count < central_count:
        raise ValueError("Sampling budget must cover the central band.")
    start = n // 2 - central_count // 2
    mask = np.zeros(n, dtype=bool)
    mask[start:start + central_count] = True
    if not np.all(eligible[mask]):
        raise ValueError("Input support must include the complete central band.")
    outer = np.flatnonzero(eligible & ~mask)
    remaining = count - central_count
    if pattern == "equispaced":
        indices = np.floor((np.arange(remaining) + 0.5) * len(outer) /
                           max(remaining, 1)).astype(int)
        mask[outer[indices]] = True
    elif pattern == "variable_density":
        weights = 0.15 + np.exp(-0.5 * ((outer - n // 2) / (0.18 * n))**2)
        mask[rng.choice(outer, remaining, replace=False,
                        p=weights / weights.sum())] = True
    else:
        raise ValueError(f"Unknown sampling pattern: {pattern}")
    return mask[:, None]


def noise(shape, rng):
    """Circular complex noise with E|noise|² = 1."""
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


def objective(x, data, mask, lam):
    residual = mask * fft(x) - data
    return (0.5 * np.sum(np.abs(residual)**2)
            + lam * np.sqrt(np.sum(np.abs(gradient(x))**2, axis=0)).sum())


def reconstruct(data, mask, method, lam=0.0, iterations=240, trace=None):
    """Data must be zero outside the acquired rows; lambda is in image units."""
    if method == "zero_fill":
        return ifft(data)
    if method == "quadratic":
        rows, cols = data.shape
        ky = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
        kx = np.fft.fftshift(np.fft.fftfreq(cols))[None, :]
        eigenvalues = 4 * (np.sin(np.pi * ky)**2 + np.sin(np.pi * kx)**2)
        return ifft(data / (mask + lam * eigenvalues))
    if method != "tv":
        raise ValueError(f"Unknown reconstruction method: {method}")
    # Chambolle–Pock for K=(MF,D), with ||K||² <= 1+8.
    step = 0.32
    x = ifft(data)
    extrapolated = x
    dual_data = np.zeros_like(data)
    dual_tv = np.zeros((2, *data.shape), dtype=data.dtype)
    for index in range(iterations):
        dual_data = (dual_data + step * (mask * fft(extrapolated) - data)) / (1 + step)
        dual_tv += step * gradient(extrapolated)
        norm = np.sqrt(np.sum(np.abs(dual_tv)**2, axis=0))
        dual_tv /= np.maximum(1, norm / lam)
        updated = x - step * (ifft(mask * dual_data) + gradient_adjoint(dual_tv))
        extrapolated = 2 * updated - x
        x = updated
        if trace is not None and (index == 0 or (index + 1) % 40 == 0):
            trace.append((index + 1, objective(x, data, mask, lam)))
    return x


def phantom(seed, n=96):
    """Varied ellipse phantom with a separate horizontal calibration step."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((n, n))
    mag = 0.58 * (((x-34)/27)**2 + ((y-44)/34)**2 <= 1).astype(float)
    for _ in range(10):
        cx, cy = rng.uniform([16, 23], [53, 65])
        rx, ry = rng.uniform(2, 12, 2)
        angle = rng.uniform(0, np.pi)
        a = (x-cx)*np.cos(angle) + (y-cy)*np.sin(angle)
        b = -(x-cx)*np.sin(angle) + (y-cy)*np.cos(angle)
        mag += rng.uniform(-0.20, 0.36) * ((a/rx)**2 + (b/ry)**2 <= 1)
    mag = np.clip(mag, 0, None)
    mag[18:50, 70:86] = 0.78
    mag[61:68, 70:83] = 0.55
    mag[70:73, 70:83] = 0.55
    mag[75:76, 70:83] = 0.55
    mag /= mag.max()
    phase = (rng.uniform(-1, 1)*x/48 + rng.uniform(-1, 1)*y/48
             + 0.5*np.sin(x/17 + y/23))
    return mag * np.exp(1j*phase)


def edge_width(image):
    """Local 10–90% vertical step width in pixels, with fixed plateau ROIs."""
    profile = image[:, 73:83].mean(axis=1)
    low, high = profile[7:13].mean(), profile[24:30].mean()
    if high - low <= 0.05:
        return np.nan
    positions = []
    for fraction in (0.1, 0.9):
        threshold = low + fraction * (high - low)
        crossings = [i + (threshold-profile[i])/(profile[i+1]-profile[i])
                     for i in range(12, 24) if profile[i] < threshold <= profile[i+1]]
        if not crossings:
            return np.nan
        positions.append(min(crossings, key=lambda p: abs(p - 17.5)))
    width = positions[1] - positions[0]
    return width if width > 0 else np.nan


def measure(image, reference, synthetic=False):
    """Magnitude metrics in reference intensity units; no rescaling of estimates."""
    mag, truth = np.abs(image), np.abs(reference)
    error = mag - truth
    result = {"nrmse": np.linalg.norm(error) / np.linalg.norm(truth)}
    rmse = np.sqrt(np.mean(error**2))
    peak = truth.max()
    result["psnr_db"] = 20 * np.log10(peak / max(rmse, np.finfo(float).tiny))
    mu_x, mu_y = gaussian_filter(mag, 1.5, truncate=3.5), gaussian_filter(truth, 1.5, truncate=3.5)
    vx = gaussian_filter(mag**2, 1.5, truncate=3.5) - mu_x**2
    vy = gaussian_filter(truth**2, 1.5, truncate=3.5) - mu_y**2
    cov = gaussian_filter(mag*truth, 1.5, truncate=3.5) - mu_x*mu_y
    c1, c2 = (0.01 * peak)**2, (0.03 * peak)**2
    ssim = ((2*mu_x*mu_y+c1)*(2*cov+c2) /
            ((mu_x**2+mu_y**2+c1)*(vx+vy+c2)))
    result["ssim"] = ssim[5:-5, 5:-5].mean()
    if synthetic:
        result["complex_nrmse"] = np.linalg.norm(image-reference) / np.linalg.norm(reference)
        result["background_rmse"] = np.sqrt(np.mean(mag[truth < 1e-12]**2))
        result["edge_width_px"] = edge_width(mag)
        contrast = lambda a: a[75, 72:81].mean() - a[76:79, 72:81].mean()
        result["one_pixel_contrast_ratio"] = contrast(mag) / contrast(truth)
    return result
