#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plot payload and support-module attitude spectra (Figure 4)."""

from __future__ import annotations

from pathlib import Path

from chase_inputs import DATA_DIR, RESULTS_DIR, parse_paths

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt

from chase_windows import load_windows, assert_overview_value
from matplotlib.gridspec import GridSpec

from scipy.signal import (
    detrend,
    savgol_filter,
    welch,
)


FS = 8.0
NFFT = 256

SMOOTH_BOUNDARY_HZ = 0.5
SMOOTH_WINDOW = 11
SMOOTH_POLYORDER = 2

PLOT_MAX_HZ = 4.0


COLOR_SM = "#808080"
COLOR_PM = "#00458A"
COLOR_SEPARATION = "#B3262E"
COLOR_FILL = "#73A9D8"

FONT_SIZE_AXIS = 9.5
FONT_SIZE_LABEL = 10.5
FONT_SIZE_TITLE = 11.0
FONT_SIZE_LEGEND = 8.5


def find_column(df: pd.DataFrame, key: str) -> np.ndarray:
    """
    Return the unique numeric dataframe column whose name contains `key`.
    """
    matches = [
        col for col in df.columns
        if key in str(col)
    ]

    if len(matches) == 0:
        raise KeyError(
            f'No column contains "{key}".'
        )

    if len(matches) > 1:
        raise KeyError(
            f'Multiple columns contain "{key}": {matches}'
        )

    values = pd.to_numeric(
        df[matches[0]],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f'Column "{matches[0]}" contains non-finite values.'
        )

    return values


def load_source_data(data_dir: Path = DATA_DIR):
    """Return the 401-point representative windows and full 12-window sets."""
    steady_windows, steady_rep = load_windows('steady', data_dir)
    raster_windows, raster_rep = load_windows('raster', data_dir)
    return steady_rep['data'], raster_rep['data'], steady_windows, raster_windows


def rotation_x(phi: float) -> np.ndarray:
    """Passive X rotation in the Z-Y-X convention."""
    c = np.cos(phi)
    s = np.sin(phi)

    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c,   s],
            [0.0, -s,  c],
        ]
    )


def rotation_y(theta: float) -> np.ndarray:
    """Passive coordinate transformation for rotation about Y."""
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array(
        [
            [c,   0.0, -s],
            [0.0, 1.0, 0.0],
            [s,   0.0, c],
        ]
    )


def rotation_z(psi: float) -> np.ndarray:
    """Passive coordinate transformation for rotation about Z."""
    c = np.cos(psi)
    s = np.sin(psi)

    return np.array(
        [
            [c,   s,   0.0],
            [-s,  c,   0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def euler_zyx_to_transform(
    phi: float,
    theta: float,
    psi: float,
) -> np.ndarray:
    """Passive transform R_x(phi) @ R_y(theta) @ R_z(psi), with angles in radians."""
    return (
        rotation_x(phi)
        @ rotation_y(theta)
        @ rotation_z(psi)
    )


def transform_to_euler_zyx(
    T: np.ndarray,
) -> np.ndarray:
    """Return roll, pitch and yaw in radians from a passive Z-Y-X matrix."""

    # Numerical protection against a tiny floating-point excursion
    # outside [-1, 1].
    s_theta = np.clip(
        T[0, 2],
        -1.0,
        1.0,
    )

    theta = -np.arcsin(s_theta)

    phi = np.arctan2(
        T[1, 2],
        T[2, 2],
    )

    psi = np.arctan2(
        T[0, 1],
        T[0, 0],
    )

    return np.array(
        [phi, theta, psi],
        dtype=float,
    )


def reconstruct_sm_attitude(
    pm_euler_deg: np.ndarray,
    relative_euler_deg: np.ndarray,
) -> np.ndarray:
    """Recover SM absolute Z-Y-X angles from PM absolute and SM-relative angles.

    Inputs and output use degrees. The relation is T_i_sm = T_sm_pm.T @ T_i_pm.
    """

    pm_euler_deg = np.asarray(
        pm_euler_deg,
        dtype=float,
    )

    relative_euler_deg = np.asarray(
        relative_euler_deg,
        dtype=float,
    )

    if pm_euler_deg.shape != relative_euler_deg.shape:
        raise ValueError(
            "PM and relative attitude arrays must have the same shape."
        )

    if (
        pm_euler_deg.ndim != 2
        or pm_euler_deg.shape[1] != 3
    ):
        raise ValueError(
            "Attitude arrays must have shape (N, 3)."
        )

    n_samples = pm_euler_deg.shape[0]

    sm_euler_rad = np.empty(
        (n_samples, 3),
        dtype=float,
    )

    pm_rad = np.deg2rad(pm_euler_deg)
    rel_rad = np.deg2rad(relative_euler_deg)

    for k in range(n_samples):

        phi_p, theta_p, psi_p = pm_rad[k]
        phi_rel, theta_rel, psi_rel = rel_rad[k]

        # IF -> PM-BF
        T_i_pb = euler_zyx_to_transform(
            phi_p,
            theta_p,
            psi_p,
        )

        # SM-BF -> PM-BF
        T_sb_pb = euler_zyx_to_transform(
            phi_rel,
            theta_rel,
            psi_rel,
        )

        # IF -> SM-BF
        T_i_sb = T_sb_pb.T @ T_i_pb

        sm_euler_rad[k] = transform_to_euler_zyx(
            T_i_sb
        )

    # Remove possible ±pi representation jumps before spectral processing.
    sm_euler_rad = np.unwrap(
        sm_euler_rad,
        axis=0,
    )

    return np.rad2deg(sm_euler_rad)


def extract_attitude_arrays(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return PM absolute and SM-with-respect-to-PM attitude in degrees."""

    pm = np.column_stack(
        [
            find_column(df, "TMF0910"),
            find_column(df, "TMF0911"),
            find_column(df, "TMF0912"),
        ]
    )

    rel = np.column_stack(
        [
            find_column(df, "TMF0913"),
            find_column(df, "TMF0914"),
            find_column(df, "TMF0915"),
        ]
    )

    return pm, rel


def matlab_pwelch_psd(
    x: np.ndarray,
    fs: float = FS,
    nfft: int = NFFT,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate MATLAB pwelch for Figure 4a,b.

    After global linear detrending, use symmetric Hamming segments and 50% overlap.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "PSD input contains non-finite samples."
        )

    # MATLAB detrend(x): remove best-fit straight line.
    x_detrended = detrend(
        x,
        type="linear",
    )

    n = x_detrended.size

    nperseg = int(
        np.floor(n / 4.5)
    )

    if nperseg < 3:
        raise ValueError(
            "Telemetry record is too short for Welch estimation."
        )

    noverlap = int(
        np.floor(nperseg / 2)
    )

    # MATLAB hamming(n) is symmetric.
    window = np.hamming(
        nperseg
    )

    f, pxx = welch(
        x_detrended,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=False,
        return_onesided=True,
        scaling="density",
        average="mean",
    )

    return f, pxx


def total_three_axis_psd(
    attitude_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the summed X/Y/Z absolute-attitude PSD:

        P_total = P_X + P_Y + P_Z
    """

    attitude_deg = np.asarray(
        attitude_deg,
        dtype=float,
    )

    spectra = []

    f_reference = None

    for axis in range(3):

        f, pxx = matlab_pwelch_psd(
            attitude_deg[:, axis]
        )

        if f_reference is None:
            f_reference = f
        else:
            if not np.allclose(
                f,
                f_reference,
            ):
                raise RuntimeError(
                    "Welch frequency grids are inconsistent."
                )

        spectra.append(
            pxx
        )

    total = (
        spectra[0]
        + spectra[1]
        + spectra[2]
    )

    return f_reference, total


def smooth_total_psd(
    f: np.ndarray,
    psd: np.ndarray,
) -> np.ndarray:
    """Smooth log PSD above the configured boundary and keep lower bins as estimated."""

    f = np.asarray(
        f,
        dtype=float,
    )

    psd = np.asarray(
        psd,
        dtype=float,
    )

    if np.any(psd <= 0):
        raise ValueError(
            "PSD contains non-positive values; log-domain smoothing "
            "cannot be applied."
        )

    log_psd = np.log10(
        psd
    )

    smooth_log_psd = savgol_filter(
        log_psd,
        window_length=SMOOTH_WINDOW,
        polyorder=SMOOTH_POLYORDER,
        mode="interp",
    )

    result = psd.copy()

    high_frequency = (
        f >= SMOOTH_BOUNDARY_HZ
    )

    result[high_frequency] = (
        10.0
        ** smooth_log_psd[high_frequency]
    )

    return result


def process_mode(
    df: pd.DataFrame,
) -> dict[str, np.ndarray]:

    pm_attitude, relative_attitude = (
        extract_attitude_arrays(df)
    )

    sm_attitude = reconstruct_sm_attitude(
        pm_euler_deg=pm_attitude,
        relative_euler_deg=relative_attitude,
    )

    # PM telemetry can also be unwrapped in angle space before detrending.
    pm_attitude_unwrapped = np.rad2deg(
        np.unwrap(
            np.deg2rad(pm_attitude),
            axis=0,
        )
    )

    f_pm, pm_psd = total_three_axis_psd(
        pm_attitude_unwrapped
    )

    f_sm, sm_psd = total_three_axis_psd(
        sm_attitude
    )

    if not np.allclose(
        f_pm,
        f_sm,
    ):
        raise RuntimeError(
            "PM and SM Welch frequency grids are inconsistent."
        )

    # Remove zero frequency.
    nonzero = (
        f_pm > 0
    )

    f = f_pm[nonzero]
    pm_psd = pm_psd[nonzero]
    sm_psd = sm_psd[nonzero]

    # Piecewise SG smoothing.
    pm_psd_processed = smooth_total_psd(
        f,
        pm_psd,
    )

    sm_psd_processed = smooth_total_psd(
        f,
        sm_psd,
    )

    # No additional smoothing is applied to this curve.
    separation_db = (
        10.0
        * np.log10(
            sm_psd_processed
            / pm_psd_processed
        )
    )

    return {
        "frequency": f,
        "pm_psd": pm_psd_processed,
        "sm_psd": sm_psd_processed,
        "separation_db": separation_db,
    }


def window_bandpowers(window: dict) -> list[float]:
    """Integrate unsmoothed Hann PSDs per module before forming SM/PM ratios."""
    from scipy.spatial.transform import Rotation
    from scipy.signal import welch
    d = window['data']
    pm, relative = extract_attitude_arrays(d)
    # Exact same finite Z-Y-X composition as reconstruct_sm_attitude,
    # vectorized for efficient repeated PSD evaluation.
    rpm = Rotation.from_euler('ZYX', pm[:, ::-1], degrees=True)
    rrel = Rotation.from_euler('ZYX', relative[:, ::-1], degrees=True)
    sm = (rrel.inv()*rpm).as_euler('ZYX', degrees=True)[:, ::-1]
    sm = np.rad2deg(np.unwrap(np.deg2rad(sm),axis=0))
    pm = np.rad2deg(np.unwrap(np.deg2rad(pm),axis=0))
    def summed_unsmoothed_psd(a):
        f, power = welch(detrend(a,axis=0,type='linear'),
                         fs=FS, window='hann', nperseg=256,
                         noverlap=128,nfft=256,detrend='constant',
                         scaling='density',axis=0,return_onesided=True)
        return f, np.sum(power,axis=1)
    f, pm_psd = summed_unsmoothed_psd(pm)
    f2, sm_psd = summed_unsmoothed_psd(sm)
    if not np.allclose(f,f2):
        raise RuntimeError('PM/SM Welch frequency grids do not coincide')
    integrate = np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    result = []
    for lo,hi,tag in [(0.125,.5,'0p125_0p5Hz'),(.5,2.0,'0p5_2Hz')]:
        idx=(f>=lo-1e-12)&(f<=hi+1e-12)
        ppm=float(integrate(pm_psd[idx],f[idx]))
        psm=float(integrate(sm_psd[idx],f[idx]))
        db=float(10*np.log10(psm/ppm))
        row=window['overview']
        # Stored summaries and independently derived values must agree.
        assert_overview_value(row,'PM Power '+tag,ppm,atol=1e-18)
        assert_overview_value(row,'SM Power '+tag,psm,atol=1e-18)
        assert_overview_value(row,'SM to PM '+tag,db,atol=0.00015)
        result.append(db)
    return result


def draw_band_panel(ax, steady_windows, raster_windows):
    """Panel 4c: dots, IQR whiskers, medians, illustrative diamonds."""
    rng=np.random.default_rng(20261116)
    groups=[('steady',steady_windows,'#4C78A8'),
            ('raster',raster_windows,'#CC6961')]
    for mode, windows, color in groups:
        values = np.array([window_bandpowers(window) for window in windows])
        representative = next(k for k, window in enumerate(windows) if window["representative"])
        for band in range(2):
            x=(band+1)+(-.13 if mode=='steady' else .13)
            v=values[:,band]
            q1,med,q3=np.percentile(v,[25,50,75],method='linear')
            ax.vlines(x,q1,q3,color=color,lw=4.0,alpha=.9,zorder=2)
            ax.hlines(med,x-.082,x+.082,color=color,lw=2.0,zorder=4)
            ax.scatter(x+rng.uniform(-.045,.045,len(v)),v,s=31,color=color,
                       alpha=.88,edgecolors='white',linewidths=.65,zorder=3)
            ax.scatter(x,v[representative],s=80,marker='d',
                       color='#EFD37E',edgecolor='#A17E33',linewidth=.9,zorder=6)
            # Compact statistics displayed in band-specific columns.
            ax.text(x, .86 if mode=='steady' else .41,
                    f'n = {len(v)} | median {med:.2f} dB\nIQR {q1:.2f}–{q3:.2f} dB',
                    ha='center',va='center',fontsize=7.65,color=color,
                    transform=ax.get_xaxis_transform())
    ax.set_xlim(.51,2.49)
    ax.set_ylim(5,40)
    ax.set_xticks([1,2])
    ax.set_xticklabels(['0.125–0.5 Hz','0.5–2 Hz'],fontsize=9)
    ax.set_ylabel('Band-integrated SM/PM attitude power ratio (dB)',fontsize=9.5)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='0.86',lw=.65)
    ax.tick_params(axis='both',direction='out',labelsize=9)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],marker='o',linestyle='None',color='#4C78A8',label='Steady observation'),
             Line2D([0],[0],marker='o',linestyle='None',color='#CC6961',label='Raster scanning'),
             Line2D([0],[0],marker='d',linestyle='None',markerfacecolor='#EFD37E',
                    markeredgecolor='#A17E33',color='none',label='Representative interval (a,b)')]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.00),
              ncol=2,fontsize=7.8,frameon=False,handletextpad=.2,columnspacing=.8)
    ax.text(-.15,1.04,'c',transform=ax.transAxes,fontsize=12,fontweight='bold')


def make_figure(steady, raster, steady_windows, raster_windows):
    fig=plt.figure(figsize=(18.2,5.45),facecolor='white')
    layout=GridSpec(1,3,figure=fig,width_ratios=[1.20,1.20,.93],
                    left=.055,right=.987,bottom=.17,top=.89,wspace=.48)
    axes=[fig.add_subplot(layout[0]),fig.add_subplot(layout[1])]
    results=[steady,raster]
    titles=['Steady observation','Raster scanning']
    all_psd=np.concatenate([steady['pm_psd'],steady['sm_psd'],raster['pm_psd'],raster['sm_psd']])
    pos=all_psd[(np.isfinite(all_psd))&(all_psd>0)]
    low,high=np.log10(pos.min()),np.log10(pos.max())
    psd_lower=10**(low-.08*(high-low));psd_upper=10**(high+.08*(high-low))
    all_sep=np.concatenate([steady['separation_db'],raster['separation_db']])
    sep_min=float(np.nanmin(all_sep));sep_max=float(np.nanmax(all_sep))
    sep_delta=max(1.,sep_max-sep_min)
    sep_lower=min(0.,sep_min-.08*sep_delta)
    sep_upper=max(0.,sep_max+.08*sep_delta)
    for idx,(ax,res,title) in enumerate(zip(axes,results,titles)):
        f=res['frequency']; p_pm=res['pm_psd'];p_sm=res['sm_psd'];sep=res['separation_db']
        ax.fill_between(f,p_pm,p_sm,color=COLOR_FILL,alpha=.16,lw=0,zorder=1)
        sm_line,=ax.plot(f,p_sm,color=COLOR_SM,lw=1.35,label='Support Module',zorder=3)
        pm_line,=ax.plot(f,p_pm,color=COLOR_PM,lw=1.9,label='Payload Module',zorder=4)
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlim(float(f.min()),PLOT_MAX_HZ)
        ax.set_ylim(psd_lower,psd_upper)
        ax.set_xlabel('Frequency (Hz)',fontsize=10.5)
        ax.set_ylabel(r'Three-axis total attitude PSD (deg$^2$/Hz)',fontsize=10.0)
        ax.set_title(title,fontsize=11,pad=7)
        ax.tick_params(axis='both',which='both',direction='in',labelsize=9)
        ax.grid(True,which='major',color='0.85',lw=.6,alpha=.65)
        ax.grid(True,which='minor',color='0.92',lw=.4,alpha=.40)
        ar=ax.twinx()
        sep_line,=ar.plot(f,sep,'--',color=COLOR_SEPARATION,lw=1.45,
                          label='Spectral separation',zorder=5)
        ar.set_xscale('log');ar.set_ylim(sep_lower,sep_upper)
        ar.set_ylabel(r'Spectral separation, $10\log_{10}(P_{\rm SM}/P_{\rm PM})$ (dB)',
                      fontsize=9.4,color=COLOR_SEPARATION,labelpad=7)
        ar.tick_params(axis='y',direction='in',labelsize=9,colors=COLOR_SEPARATION)
        ar.spines['right'].set_color(COLOR_SEPARATION)
        if sep_lower<0<sep_upper:
            ar.axhline(0,color=COLOR_SEPARATION,linewidth=.65,ls=':',alpha=.45)
        if idx==0:
            ax.legend([sm_line,pm_line,sep_line],
                      ['Support Module','Payload Module','Spectral separation'],
                      loc='lower left',frameon=False,fontsize=8.1,handlelength=2.1)
        ax.text(-.17,1.04,'a' if idx==0 else 'b',transform=ax.transAxes,
                fontsize=12,fontweight='bold')
    ax=fig.add_subplot(layout[2])
    draw_band_panel(ax, steady_windows, raster_windows)
    return fig


def main(data_dir: Path = DATA_DIR, output_dir: Path = RESULTS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    steady_df, raster_df, steady_windows, raster_windows = load_source_data(data_dir)
    fig = make_figure(process_mode(steady_df), process_mode(raster_df), steady_windows, raster_windows)
    pdf_file = output_dir / "Figure4.pdf"
    fig.savefig(pdf_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_file}")


if __name__ == "__main__":
    args = parse_paths(__doc__)
    main(args.data_dir, args.output_dir)
