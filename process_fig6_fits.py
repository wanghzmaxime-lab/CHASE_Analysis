#!/usr/bin/env python3
"""Recompute and verify Data S4 scan metrics from Level-1 FITS."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Dict, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from chase_inputs import DATA_DIR, source_path

try:
    from astropy.io import fits
except ImportError:
    fits = None


DEFAULT_HA_A = 6562.82
DEFAULT_CENTRAL_R_FRACTION = 0.80
DEFAULT_STRIP_HALF_X = 5
DEFAULT_REF_HALF_Y = 20
DEFAULT_WIN_HALF_A = 0.5
DEFAULT_MIN_VALID_FRACTION = 0.95

# Uniform Level-1 configuration used for the long-term comparison.
EXPECTED_BIN = 2
EXPECTED_EXP_TIME = 0.005
EXPECTED_STEPTIME = 0.010
EXPECTED_CDELT1 = 1.04
EXPECTED_CDELT2 = 1.04
EXPECTED_CDELT3 = 0.048404602

# Tolerances for configuration verification.
TOL_TIME = 1e-6
TOL_SPATIAL = 0.02
TOL_SPECTRAL_REL = 0.01  # ±1% relative sanity band for calibrated CDELT3

def parse_obs_time_from_filename(path: Path) -> Optional[pd.Timestamp]:
    m = re.search(
        r"RSM(\d{8})T(\d{6}).*?_HA\.fits(?:\..*)?$",
        path.name,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    try:
        return pd.to_datetime(
            m.group(1) + m.group(2),
            format="%Y%m%d%H%M%S",
            utc=True,
        )
    except Exception:
        return None


def robust_sigma_mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad


def hdu_shape(hdu) -> Optional[Tuple[int, ...]]:
    try:
        sh = hdu.shape
        if sh is not None:
            return tuple(sh)
    except Exception:
        pass

    try:
        naxis = int(hdu.header.get("NAXIS", 0))
        dims = [
            int(hdu.header.get(f"NAXIS{i}", 0))
            for i in range(1, naxis + 1)
        ]
        return tuple(reversed(dims)) if dims else None
    except Exception:
        return None


def find_image_hdus(hdul):
    img2d_hdu = None
    cube3d_hdu = None
    for h in hdul:
        sh = hdu_shape(h)
        if sh is None:
            continue
        if len(sh) == 2 and img2d_hdu is None:
            img2d_hdu = h
        elif len(sh) == 3 and cube3d_hdu is None:
            cube3d_hdu = h
    return img2d_hdu, cube3d_hdu


def read_hdu_section(hdu, slices, dtype=np.float32):
    """
    Prefer HDU.section so a Rice-compressed FITS does not need to be
    completely decompressed into memory.
    """
    try:
        return np.asarray(hdu.section[slices], dtype=dtype)
    except Exception as e:
        warnings.warn(
            f"HDU.section failed ({type(e).__name__}: {e}); "
            "falling back to hdu.data slicing."
        )
        return np.asarray(hdu.data[slices], dtype=dtype)


def compression_label(hdu) -> str:
    if fits is not None and isinstance(hdu, fits.CompImageHDU):
        ctype = getattr(hdu, "compression_type", None)
        if ctype:
            return str(ctype)
        zcmp = hdu.header.get("ZCMPTYPE", None)
        return str(zcmp) if zcmp else "CompImageHDU"
    return "uncompressed_image_hdu"


def wavelength_axis(header, nw: int) -> Tuple[np.ndarray, bool]:
    crval = header.get("CRVAL3", None)
    cdelt = header.get("CDELT3", None)
    crpix = header.get("CRPIX3", None)
    if any(v is None for v in (crval, cdelt, crpix)):
        return np.arange(nw, dtype=float), False

    i = np.arange(nw, dtype=float)
    lam = float(crval) + (i + 1.0 - float(crpix)) * float(cdelt)
    return lam, True


def normalize_profile(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    finite = p[np.isfinite(p)]
    if finite.size < 5:
        return np.full_like(p, np.nan, dtype=float)

    q90 = np.quantile(finite, 0.90)
    top = finite[finite >= q90]
    cont = np.median(top) if top.size else np.nanmedian(finite)

    if not np.isfinite(cont) or cont == 0:
        return np.full_like(p, np.nan, dtype=float)

    return p / cont

def _close(value, expected, tol) -> bool:
    try:
        return np.isfinite(float(value)) and abs(float(value) - expected) <= tol
    except Exception:
        return False


def check_uniform_configuration(hdr) -> Tuple[bool, str]:
    """
    Verify that the FITS belongs to the uniform BIN=2 configuration used
    for the longitudinal comparison.
    """
    problems = []

    try:
        binning = int(hdr.get("BIN"))
        if binning != EXPECTED_BIN:
            problems.append(f"BIN={binning}")
    except Exception:
        problems.append("BIN missing")

    if not _close(hdr.get("EXP_TIME"), EXPECTED_EXP_TIME, TOL_TIME):
        problems.append(f"EXP_TIME={hdr.get('EXP_TIME')}")

    if not _close(hdr.get("STEPTIME"), EXPECTED_STEPTIME, TOL_TIME):
        problems.append(f"STEPTIME={hdr.get('STEPTIME')}")

    if not _close(hdr.get("CDELT1"), EXPECTED_CDELT1, TOL_SPATIAL):
        problems.append(f"CDELT1={hdr.get('CDELT1')}")

    if not _close(hdr.get("CDELT2"), EXPECTED_CDELT2, TOL_SPATIAL):
        problems.append(f"CDELT2={hdr.get('CDELT2')}")

    # CDELT3 is NOT treated as a fixed acquisition constant.
    # Since the CHASE Level-1 wavelength correction was introduced,
    # the calibrated wavelength increment can vary slightly from file to file.
    # The actual per-file CDELT3 is used later to convert spectral-pixel shifts
    # into wavelength shifts. Here we only reject a grossly incompatible
    # spectral sampling (for example the ~0.0242 Å/pix BIN=1 products).
    cdelt3 = hdr.get("CDELT3", None)
    try:
        cdelt3 = float(cdelt3)
        if (
            not np.isfinite(cdelt3)
            or cdelt3 <= 0
            or abs(cdelt3 / EXPECTED_CDELT3 - 1.0) > TOL_SPECTRAL_REL
        ):
            problems.append(f"CDELT3={hdr.get('CDELT3')}")
    except Exception:
        problems.append(f"CDELT3={hdr.get('CDELT3')}")

    if problems:
        return False, "; ".join(problems)

    return True, ""

def xcorr_shift_and_quality(
    ref: np.ndarray,
    tgt: np.ndarray,
) -> Tuple[float, float, bool]:
    """
    Returns
    -------
    shift_pix : float
        Sub-pixel spectral lag.
    quality : float
        Pearson correlation coefficient at the best integer-lag overlap.
    boundary_peak : bool
        True if the cross-correlation maximum is at the mathematical
        lag boundary. Such a solution is treated as a failed match.
    """
    ref = np.asarray(ref, dtype=float)
    tgt = np.asarray(tgt, dtype=float)

    finite = np.isfinite(ref) & np.isfinite(tgt)
    if finite.sum() < max(5, int(0.8 * len(ref))):
        return np.nan, np.nan, False

    if not np.all(np.isfinite(ref)):
        ref = ref.copy()
        ref[~np.isfinite(ref)] = np.nanmedian(ref)

    if not np.all(np.isfinite(tgt)):
        tgt = tgt.copy()
        tgt[~np.isfinite(tgt)] = np.nanmedian(tgt)

    if np.std(ref) == 0 or np.std(tgt) == 0:
        return np.nan, np.nan, False

    refz = (ref - np.mean(ref)) / np.std(ref)
    tgtz = (tgt - np.mean(tgt)) / np.std(tgt)

    corr = np.correlate(tgtz, refz, mode="full")
    k = int(np.argmax(corr))
    lag_int = k - (len(refz) - 1)

    # The pathological ±(N-1) solution seen in the pilot is a correlation
    # boundary hit, not a credible line-center measurement.
    boundary_peak = (k == 0) or (k == len(corr) - 1)
    if boundary_peak:
        return np.nan, np.nan, True

    # Parabolic sub-pixel peak interpolation.
    y1, y2, y3 = corr[k - 1], corr[k], corr[k + 1]
    denom = y1 - 2.0 * y2 + y3
    delta = 0.5 * (y1 - y3) / denom if denom != 0 else 0.0

    # Correlation quality at best integer lag.
    if lag_int >= 0:
        a = tgt[lag_int:]
        b = ref[:len(ref) - lag_int]
    else:
        a = tgt[:len(tgt) + lag_int]
        b = ref[-lag_int:]

    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() >= 5 and np.std(a[good]) > 0 and np.std(b[good]) > 0:
        quality = float(np.corrcoef(a[good], b[good])[0, 1])
    else:
        quality = np.nan

    return float(lag_int + delta), quality, False

def infer_rsun_pixels(hdr, ny: int) -> Tuple[float, str]:
    """Read R_SUN directly in CCD pixels."""
    r_sun = hdr.get("R_SUN", None)

    if r_sun is None:
        raise ValueError("R_SUN missing from FITS header.")

    r = float(r_sun)
    if not np.isfinite(r) or r <= 0:
        raise ValueError(f"Invalid R_SUN={r_sun}")

    if not (0.20 * ny <= r <= 0.49 * ny):
        raise ValueError(
            f"R_SUN={r} pixels is geometrically inconsistent with ny={ny}."
        )

    return r, "R_SUN_pixels_from_header"


def central_disk_y_indices(
    hdr,
    ny: int,
    central_fraction: float,
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Return the central-disk indices, arcsecond coordinates and radius metadata."""
    crpix2 = float(hdr.get("CRPIX2", (ny + 1) / 2.0))
    y0 = crpix2 - 1.0

    r_sun_pix, radius_source = infer_rsun_pixels(hdr, ny)
    half_width_pix = central_fraction * r_sun_pix

    y_all = np.arange(ny, dtype=int)
    dy_pix = y_all.astype(float) - y0
    mask = np.abs(dy_pix) <= half_width_pix
    y_idx = y_all[mask]

    cdelt2 = hdr.get("CDELT2", np.nan)
    if cdelt2 is not None and np.isfinite(float(cdelt2)):
        coord_arcsec = dy_pix[mask] * float(cdelt2)
    else:
        coord_arcsec = np.full(y_idx.size, np.nan)

    return y_idx, coord_arcsec, r_sun_pix, radius_source

def robust_linear_baseline(
    x: np.ndarray,
    y: np.ndarray,
    clip_sigma: float = 6.0,
    max_iter: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a linear baseline on MAD-clipped inliers and evaluate it at every valid step."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 20:
        raise ValueError("Too few finite points for robust linear baseline.")

    inlier = good.copy()

    for _ in range(max_iter):
        if inlier.sum() < 20:
            break

        p = np.polyfit(x[inlier], y[inlier], 1)
        trend = np.polyval(p, x)
        res = y - trend

        r = res[inlier]
        med = np.nanmedian(r)
        sig = robust_sigma_mad(r)

        if not np.isfinite(sig) or sig <= 0:
            break

        new_inlier = good & (np.abs(res - med) <= clip_sigma * sig)

        if np.array_equal(new_inlier, inlier):
            inlier = new_inlier
            break

        inlier = new_inlier

    if inlier.sum() < 20:
        raise ValueError("Robust detrending retained fewer than 20 inliers.")

    p = np.polyfit(x[inlier], y[inlier], 1)
    trend = np.polyval(p, x)
    return trend, inlier, p

def compute_scan_metric(
    fits_path: Path,
    central_fraction: float = DEFAULT_CENTRAL_R_FRACTION,
    strip_half_x: int = DEFAULT_STRIP_HALF_X,
    ref_half_y: int = DEFAULT_REF_HALF_Y,
    win_half_A: float = DEFAULT_WIN_HALF_A,
    min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION,
    enforce_uniform_config: bool = True,
) -> Tuple[Dict, Dict]:

    obs_utc = parse_obs_time_from_filename(fits_path)

    metric = {
        "observation_utc": obs_utc.isoformat() if obs_utc is not None else "",
        "product_filename": fits_path.name,
        "month": obs_utc.strftime("%Y-%m") if obs_utc is not None else "",
        "robust_sigma_mA": np.nan,
        "robust_3sigma_mA": np.nan,
        "spectral_sampling_mA_pix": np.nan,
        "n_analysis_steps": 0,
        "n_valid_steps": 0,
        "valid_fraction": np.nan,
        "processing_valid": False,
        "qc_note": "",
    }

    diag = {
        "product_filename": fits_path.name,
        "observation_utc": metric["observation_utc"],
        "file_size_mb": fits_path.stat().st_size / (1024 ** 2),
        "compression": "",
        "cube_shape": "",
        "BIN": np.nan,
        "EXP_TIME": np.nan,
        "STEPTIME": np.nan,
        "CDELT1": np.nan,
        "CDELT2": np.nan,
        "CDELT3_A_pix": np.nan,
        "CDELT3_rel_dev_pct": np.nan,
        "R_SUN": np.nan,
        "r_sun_pix_inferred": np.nan,
        "r_sun_inference": "",
        "configuration_valid": False,
        "configuration_note": "",
        "central_disk_fraction": central_fraction,
        "n_analysis_steps": 0,
        "n_valid_steps": 0,
        "valid_fraction": np.nan,
        "boundary_peak_rejections": 0,
        "boundary_peak_fraction": np.nan,
        "xcorr_quality_median": np.nan,
        "xcorr_quality_q05": np.nan,
        "trend_inlier_fraction": np.nan,
        "linear_slope_mA_per_scan_pixel": np.nan,
        "robust_sigma_mA": np.nan,
        "robust_3sigma_mA": np.nan,
        "error": "",
    }

    try:
        with fits.open(
            fits_path,
            memmap=True,
            lazy_load_hdus=True,
            do_not_scale_image_data=True,
        ) as hdul:

            _, cube_hdu = find_image_hdus(hdul)
            if cube_hdu is None:
                raise ValueError("No 3D spectral cube HDU found.")

            sh = hdu_shape(cube_hdu)
            if sh is None or len(sh) != 3:
                raise ValueError(f"Unexpected cube shape: {sh}")

            nw, ny, nx = sh
            hdr = cube_hdu.header

            diag["compression"] = compression_label(cube_hdu)
            diag["cube_shape"] = f"{nw}x{ny}x{nx}"

            for key in ["BIN", "EXP_TIME", "STEPTIME",
                        "CDELT1", "CDELT2", "CDELT3", "R_SUN"]:
                val = hdr.get(key, np.nan)
                diag["CDELT3_A_pix" if key == "CDELT3" else key] = val

            try:
                cd3_now = float(hdr.get("CDELT3"))
                diag["CDELT3_rel_dev_pct"] = (
                    (cd3_now / EXPECTED_CDELT3 - 1.0) * 100.0
                )
            except Exception:
                diag["CDELT3_rel_dev_pct"] = np.nan

            config_ok, config_note = check_uniform_configuration(hdr)
            diag["configuration_valid"] = config_ok
            diag["configuration_note"] = config_note

            if enforce_uniform_config and not config_ok:
                raise ValueError(
                    "Uniform-configuration check failed: " + config_note
                )

            x0 = int(round(float(
                hdr.get("CRPIX1", (nx + 1) / 2.0)
            ) - 1))
            x0 = int(np.clip(x0, 0, nx - 1))

            x1 = max(0, x0 - strip_half_x)
            x2 = min(nx - 1, x0 + strip_half_x)

            # Spectral axis.
            lam, wcs_ok = wavelength_axis(hdr, nw)
            if not wcs_ok:
                raise ValueError(
                    "Spectral WCS CRVAL3/CDELT3/CRPIX3 is incomplete."
                )

            line_center = float(hdr.get("WAVE_LEN", DEFAULT_HA_A))
            wi = np.where(
                (lam >= line_center - win_half_A) &
                (lam <= line_center + win_half_A)
            )[0]

            if wi.size < 5:
                raise ValueError(
                    f"Too few wavelength samples ({wi.size}) "
                    f"in ±{win_half_A} Å window."
                )

            w1, w2 = int(wi[0]), int(wi[-1]) + 1
            lam_win = lam[w1:w2]
            dlambda = float(np.median(np.diff(lam_win)))

            metric["spectral_sampling_mA_pix"] = abs(dlambda) * 1e3

            # Central-disk y selection from solar radius geometry.
            y_analysis, scan_coord_arcsec, r_sun_pix, r_source = \
                central_disk_y_indices(
                    hdr, ny, central_fraction
                )

            diag["r_sun_pix_inferred"] = r_sun_pix
            diag["r_sun_inference"] = r_source
            diag["n_analysis_steps"] = int(y_analysis.size)
            metric["n_analysis_steps"] = int(y_analysis.size)

            if y_analysis.size < 100:
                raise ValueError(
                    "Too few central-disk scan steps."
                )

            # Read ONLY the required wavelength window, central-disk y range,
            # and narrow central x-strip.
            y1 = int(y_analysis[0])
            y2 = int(y_analysis[-1]) + 1

            chunk = read_hdu_section(
                cube_hdu,
                (
                    slice(w1, w2),
                    slice(y1, y2),
                    slice(x1, x2 + 1),
                ),
            )  # (nw_win, ny_central, nx_strip)

            # One representative spectrum per central-disk y scan step.
            spec = np.nanmean(chunk, axis=2).T
            spec_norm = np.vstack(
                [normalize_profile(p) for p in spec]
            )

            local_y = np.arange(y1, y2, dtype=int)
            if local_y.size != spec_norm.shape[0]:
                raise RuntimeError(
                    "Central-disk y geometry does not match extracted cube."
                )

            # Disk-center reference profile.
            crpix2 = float(
                hdr.get("CRPIX2", (ny + 1) / 2.0)
            )
            y0 = int(round(crpix2 - 1.0))

            ref_lo = max(y1, y0 - ref_half_y)
            ref_hi = min(y2 - 1, y0 + ref_half_y)
            ref_mask = (
                (local_y >= ref_lo) &
                (local_y <= ref_hi)
            )

            if ref_mask.sum() < 5:
                raise ValueError(
                    "Too few spectra in central reference region."
                )

            ref_profile = np.nanmean(
                spec_norm[ref_mask, :],
                axis=0,
            )

            shifts_pix = []
            qualities = []
            used_y = []
            boundary_rejections = 0

            for yi, profile in zip(local_y, spec_norm):
                shift, q, boundary = xcorr_shift_and_quality(
                    ref_profile, profile
                )

                if boundary:
                    boundary_rejections += 1
                    continue

                if np.isfinite(shift):
                    shifts_pix.append(float(shift))
                    qualities.append(
                        float(q) if np.isfinite(q) else np.nan
                    )
                    used_y.append(int(yi))

            shifts_pix = np.asarray(shifts_pix, dtype=float)
            qualities = np.asarray(qualities, dtype=float)
            used_y = np.asarray(used_y, dtype=int)

            n_total = int(y_analysis.size)
            n_valid = int(used_y.size)
            valid_fraction = (
                n_valid / n_total if n_total else np.nan
            )

            diag["n_valid_steps"] = n_valid
            diag["valid_fraction"] = valid_fraction
            diag["boundary_peak_rejections"] = \
                int(boundary_rejections)
            diag["boundary_peak_fraction"] = (
                boundary_rejections / n_total
                if n_total else np.nan
            )

            metric["n_valid_steps"] = n_valid
            metric["valid_fraction"] = valid_fraction

            if n_valid < 20:
                raise ValueError(
                    "Fewer than 20 valid central-disk "
                    "cross-correlation scan steps."
                )

            if np.any(np.isfinite(qualities)):
                diag["xcorr_quality_median"] = \
                    float(np.nanmedian(qualities))
                diag["xcorr_quality_q05"] = \
                    float(np.nanquantile(qualities, 0.05))

            dlam_mA = shifts_pix * dlambda * 1e3

            # Robust baseline instead of ordinary least squares.
            trend_mA, trend_inlier, p = robust_linear_baseline(
                used_y.astype(float),
                dlam_mA.astype(float),
                clip_sigma=6.0,
                max_iter=5,
            )
            residual_mA = dlam_mA - trend_mA

            diag["trend_inlier_fraction"] = \
                float(trend_inlier.sum() / len(trend_inlier))
            diag["linear_slope_mA_per_scan_pixel"] = \
                float(p[0])

            sig = robust_sigma_mad(residual_mA)
            sig3 = 3.0 * sig if np.isfinite(sig) else np.nan

            diag["robust_sigma_mA"] = sig
            diag["robust_3sigma_mA"] = sig3

            processing_valid = (
                np.isfinite(sig3) and
                np.isfinite(valid_fraction) and
                valid_fraction >= min_valid_fraction
            )

            qc_note = ""
            if not processing_valid:
                qc_note = (
                    f"valid_fraction<{min_valid_fraction:.2f}"
                )

            metric.update({
                "robust_sigma_mA":
                    float(sig) if np.isfinite(sig) else np.nan,
                "robust_3sigma_mA":
                    float(sig3) if np.isfinite(sig3) else np.nan,
                "processing_valid": bool(processing_valid),
                "qc_note": qc_note,
            })

    except Exception as e:
        metric["processing_valid"] = False
        metric["qc_note"] = f"{type(e).__name__}: {e}"
        diag["error"] = f"{type(e).__name__}: {e}"

    return metric, diag


SCAN_COLUMNS = (
    "observation_utc", "product_filename", "month",
    "robust_sigma_mA", "robust_3sigma_mA", "spectral_sampling_mA_pix",
    "n_analysis_steps", "n_valid_steps",
)
VALUE_COLUMNS = SCAN_COLUMNS[3:6]
STEP_COLUMNS = SCAN_COLUMNS[6:]
PRODUCT_PATTERN = re.compile(r"RSM\d{8}T\d{6}_\d+_HA\.fits")
CHECK_ATOL = 1e-6  # mÅ, or mÅ per pixel for spectral sampling


def read_scan_reference(workbook: Path) -> pd.DataFrame:
    """Read the final selected FITS manifest and its reference metrics."""
    reference = pd.read_excel(workbook, sheet_name="ScanMetrics")
    names = reference["product_filename"].astype("string")
    if (
        reference.empty
        or not names.str.fullmatch(PRODUCT_PATTERN).fillna(False).all()
        or names.duplicated().any()
    ):
        raise ValueError("Data S4 must list unique RSM-Hα FITS product filenames")
    return reference.loc[:, list(SCAN_COLUMNS)]


def verify_scan_metrics(computed: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Check product identity, date, counts and values against Data S4."""
    if not set(SCAN_COLUMNS).issubset(computed.columns):
        raise ValueError("The recomputed table must contain the Data S4 ScanMetrics columns")
    actual = computed.set_index("product_filename", verify_integrity=True)
    expected = reference.set_index("product_filename", verify_integrity=True)
    if set(actual.index) != set(expected.index):
        raise ValueError(
            f"FITS product list differs from Data S4: "
            f"{len(expected.index.difference(actual.index))} missing and "
            f"{len(actual.index.difference(expected.index))} unexpected"
        )
    actual = actual.loc[expected.index]
    timestamps = pd.to_datetime(actual["observation_utc"], utc=True)
    expected_timestamps = pd.to_datetime(expected["observation_utc"], utc=True)
    checks = {
        "observation_utc": timestamps.eq(expected_timestamps),
        "month": actual["month"].astype(str).eq(expected["month"].astype(str)),
    }
    checks.update({key: actual[key].eq(expected[key]) for key in STEP_COLUMNS})
    checks.update({
        key: pd.Series(
            np.isclose(actual[key], expected[key], atol=CHECK_ATOL, rtol=0),
            index=expected.index,
        )
        for key in VALUE_COLUMNS
    })
    differences = [
        f"{name}, {column}: got {actual.at[name, column]}, expected {expected.at[name, column]}"
        for column, check in checks.items()
        for name in check.index[~check]
    ]
    if differences:
        raise ValueError(
            f"{len(differences)} scan-metric fields differ from Data S4:\n"
            + "\n".join(differences[:12])
        )


def find_selected_fits(fits_dir: Path, names: list[str]) -> list[Path]:
    """Resolve each selected product once, including any gzip outer wrapper."""
    if not fits_dir.is_dir():
        raise FileNotFoundError(f"FITS directory not found: {fits_dir}")
    by_name: dict[str, Path] = {}
    selected = set(names)
    for path in fits_dir.rglob("*"):
        name = path.name.removesuffix(".gz")
        if name not in selected or not path.is_file():
            continue
        if name in by_name:
            raise ValueError(f"Two local copies of {name}: {by_name[name]} and {path}")
        by_name[name] = path
    missing = [name for name in names if name not in by_name]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} selected FITS files missing in {fits_dir}: "
            + ", ".join(missing[:8])
        )
    return [by_name[name] for name in names]


def recompute_scan_metrics(fits_dir: Path, reference: pd.DataFrame) -> pd.DataFrame:
    if fits is None:
        raise ImportError('FITS processing requires Astropy: python -m pip install "astropy>=6.1"')
    names = reference["product_filename"].tolist()
    paths = find_selected_fits(fits_dir, names)
    rows = []
    for name, path in zip(names, paths, strict=True):
        metric, _ = compute_scan_metric(path)
        if not metric["processing_valid"]:
            raise ValueError(f"{name}: {metric['qc_note']}")
        metric["product_filename"] = name
        rows.append(metric)
    computed = pd.DataFrame(rows, columns=list(SCAN_COLUMNS))
    verify_scan_metrics(computed, reference)
    print(f"Verified {len(computed)} Level-1 FITS products against Data S4.")
    return computed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", type=Path, required=True, help="Folder containing Level-1 FITS")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Folder containing Data S4")
    parser.add_argument("--product", action="append", metavar="FILENAME", help="Verify a selected Data S4 product")
    parser.add_argument("--output", type=Path, metavar="CSV", help="Optionally save verified scan metrics")
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".csv":
        parser.error("--output must be a .csv path")
    reference = read_scan_reference(source_path("S4", args.data_dir))
    if args.product:
        unknown = sorted(set(args.product) - set(reference["product_filename"]))
        if unknown:
            parser.error("Products absent from Data S4: " + ", ".join(unknown))
        reference = reference.loc[reference["product_filename"].isin(args.product)]
    try:
        computed = recompute_scan_metrics(args.fits_dir, reference)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            computed.to_csv(args.output, index=False)
            print(f"Saved {args.output}")
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
