"""
DLC analysis for the monster task -- Python port of the MATLAB pipeline in
Lesion_Analysis_0625/monster_DLC_newLesion_dataMat_tracked30_plotMonster.m

Produces one tidy row per (animal, session, trial, epoch) with path length,
speed, and tracking-quality columns, ready to merge with the lesion mapping
and feed the same plots / glmer models as the beam-break data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# CONSTANTS -- match the MATLAB script
# ============================================================
VIDEO_FREQ   = 84.0    # Hz
JUMP_CUTOFF  = 1.0     # cm/frame
FLIP_CUTOFF  = 100.0   # degrees/frame
ARENA_X_CM   = 78.0
ARENA_Y_CM   = 20.0
Y_HALF_CM    = 10.0    # |y| beyond this is outside the arena
BEAM64_X_CM  = 30.0    # beam 64 sits 30 cm outside the door
ENTRY_X_MAX  = 5.0     # nose must start near the door, else tracking is suspect

BODYPARTS = ("nose", "ear", "tail", "monster_nose")


# ============================================================
# 1. LOAD
# ============================================================
def load_dlc_parquet(path):
    """Read a DLC parquet into flat columns: nose_x, nose_y, nose_likelihood...

    Handles both the raw DLC export (MultiIndex columns of
    scorer/bodypart/coords) and an already-flat table.
    """
    df = pd.read_parquet(path)

    if df.columns.nlevels == 3:
        df.columns = df.columns.droplevel(0)          # drop scorer
    if df.columns.nlevels == 2:
        df.columns = ['_'.join(str(p) for p in c) for c in df.columns]

    df.columns = [str(c).lower().replace(' ', '_') for c in df.columns]
    df = df.reset_index(drop=True)
    df.insert(0, 'frame', np.arange(len(df)))
    return df


# ============================================================
# 2. CALIBRATE TO ARENA (cm)
# ============================================================
def calibrate_to_arena(df, x_min, x_max, y_min, y_max, bodyparts=BODYPARTS):
    """Pixel -> cm, origin at the door end, x increasing into the arena.

    Mirrors the MATLAB sign flip:
        x_cm = -(x_px - x_max) * x_scale
        y_cm = -(y_px - mean(y_min, y_max)) * y_scale
    """
    x_scale = ARENA_X_CM / (x_max - x_min)
    y_scale = ARENA_Y_CM / (y_max - y_min)
    y_mid   = np.mean([y_max, y_min])

    out = df.copy()
    for bp in bodyparts:
        if f'{bp}_x' in out.columns:
            out[f'{bp}_x'] = -(out[f'{bp}_x'] - x_max) * x_scale
            out[f'{bp}_y'] = -(out[f'{bp}_y'] - y_mid) * y_scale
    return out


# ============================================================
# 3. CLEAN TRACKING
# ============================================================
def _step(x, y):
    return np.hypot(np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan))


def _nan_jumps(x, y, cutoff, pad=0):
    """NaN frames where the step exceeds cutoff, plus `pad` frames either side."""
    d = _step(x, y)
    bad = np.flatnonzero(d > cutoff)
    mask = np.zeros(len(x), dtype=bool)
    for i in bad:
        lo, hi = max(i - pad, 0), min(i + pad + 1, len(x))
        mask[lo:hi] = True
    return mask


def _body_angle_diff(nose_x, nose_y, tail_x, tail_y):
    """Frame-to-frame change in body angle, wrapped to (-180, 180]."""
    ang = np.degrees(np.arctan2(nose_y - tail_y, nose_x - tail_x))
    d = np.diff(ang, prepend=np.nan)
    d = np.where(d > 180, d - 360, d)
    d = np.where(d < -180, d + 360, d)
    return d


def _fillgaps(s, limit):
    """Linear stand-in for MATLAB fillgaps (which fits an AR model)."""
    return pd.Series(s).interpolate(limit=limit, limit_direction='both').to_numpy()


def clean_tracking(df, likelihood_min=None, verbose=True):
    """Four-stage cleanup, in the same order as the MATLAB script.

    1. likelihood mask (optional -- the MATLAB version had no likelihood column)
    2. jump removal      (> JUMP_CUTOFF cm/frame)
    3. flip removal      (> FLIP_CUTOFF deg/frame, nose-tail angle)
    4. out-of-arena mask, interpolate, second jump pass with +/-2 frame padding

    Returns (cleaned_df, qc_dict).
    """
    out = df.copy()
    qc = {}

    cols = {bp: (f'{bp}_x', f'{bp}_y') for bp in BODYPARTS
            if f'{bp}_x' in out.columns}

    # --- 1. likelihood ---
    if likelihood_min is not None:
        for bp, (cx, cy) in cols.items():
            lcol = f'{bp}_likelihood'
            if lcol in out.columns:
                bad = out[lcol] < likelihood_min
                qc[f'p_lowconf_{bp}'] = 100 * bad.mean()
                out.loc[bad, [cx, cy]] = np.nan

    # --- 2. first-pass jumps ---
    for bp, (cx, cy) in cols.items():
        if bp == 'monster_nose':
            continue
        mask = _nan_jumps(out[cx].to_numpy(), out[cy].to_numpy(),
                          JUMP_CUTOFF, pad=0)
        qc[f'p_jump_{bp}'] = 100 * mask.mean()
        out.loc[mask, [cx, cy]] = np.nan

    # --- 3. flips (nose relative to tail) ---
    if 'nose' in cols and 'tail' in cols:
        d_ang = _body_angle_diff(out['nose_x'].to_numpy(), out['nose_y'].to_numpy(),
                                 out['tail_x'].to_numpy(), out['tail_y'].to_numpy())
        flip = np.abs(d_ang) > FLIP_CUTOFF
        qc['p_flip'] = 100 * np.nanmean(flip)
        out.loc[flip, ['nose_x', 'nose_y', 'tail_x', 'tail_y']] = np.nan

    # --- 4. out of arena ---
    for bp, (cx, cy) in cols.items():
        if bp == 'monster_nose':
            continue
        outside = (out[cx] < 0) | (out[cy] < -Y_HALF_CM) | (out[cy] > Y_HALF_CM)
        qc[f'p_outside_{bp}'] = 100 * outside.mean()
        out.loc[outside, [cx, cy]] = np.nan

    # --- interpolate, then a second jump pass with padding ---
    for bp, (cx, cy) in cols.items():
        xf = _fillgaps(out[cx].to_numpy(), limit=10)
        yf = _fillgaps(out[cy].to_numpy(), limit=10)
        if bp != 'monster_nose':
            mask = _nan_jumps(xf, yf, JUMP_CUTOFF, pad=2)
            out.loc[mask, [cx, cy]] = np.nan
        out[cx] = _fillgaps(out[cx].to_numpy(), limit=3)
        out[cy] = _fillgaps(out[cy].to_numpy(), limit=3)
        # this final fill runs after the jump pass above, and interpolating
        # across a gap whose endpoints are far apart creates per-frame steps
        # larger than JUMP_CUTOFF. Re-check so no interpolated frame survives
        # above the ceiling; pad=0 so only the offending frames are dropped.
        if bp != 'monster_nose':
            mask2 = _nan_jumps(out[cx].to_numpy(), out[cy].to_numpy(),
                               JUMP_CUTOFF, pad=0)
            qc[f'p_jump_interp_{bp}'] = 100 * mask2.mean()
            out.loc[mask2, [cx, cy]] = np.nan

    if 'nose_x' in out.columns:
        qc['p_nan_nose'] = 100 * out['nose_x'].isna().mean()
    if verbose:
        print("  QC: " + ", ".join(f"{k}={v:.1f}%" for k, v in qc.items()))

    return out, qc


# ============================================================
# 4. EVENT TIME -> VIDEO FRAME   (port of find_vid_indices.m)
# ============================================================
def frames_for_times(video_time, times):
    """Last frame whose video_time is strictly less than each event time.

    NaN in, NaN out. Negative times clamp to frame 0, as in the MATLAB
    version's door-opening special case.
    """
    video_time = np.asarray(video_time, dtype=float)
    times = np.atleast_1d(np.asarray(times, dtype=float))

    idx = np.full(times.shape, np.nan)
    ok = np.isfinite(times)
    pos = np.searchsorted(video_time, times[ok], side='left') - 1
    idx[ok] = np.where(times[ok] < 0, 0, pos)
    idx[np.isfinite(idx) & (idx < 0)] = np.nan   # event precedes the video
    return idx


# ============================================================
# 5. PER-TRIAL EPOCH METRICS
# ============================================================
def epoch_metrics(x, y, f0, f1, fps=VIDEO_FREQ):
    """Path length, mean/max/95th-pct speed between two frame indices."""
    nan_result = dict(path_length_cm=np.nan, avg_speed=np.nan,
                      max_speed=np.nan, p95_speed=np.nan,
                      duration_s=np.nan, frac_tracked=np.nan)

    if not (np.isfinite(f0) and np.isfinite(f1)):
        return nan_result
    f0, f1 = int(f0), int(f1)
    if f1 <= f0 or f0 < 0 or f1 >= len(x):
        return nan_result

    xt, yt = x[f0:f1 + 1], y[f0:f1 + 1]
    frac_tracked = np.isfinite(xt).mean()

    d = np.hypot(np.diff(xt), np.diff(yt))
    inst_speed = d * fps                       # cm/s
    duration = (f1 - f0) / fps

    path = np.nansum(d)
    return dict(
        path_length_cm=path,
        avg_speed=path / duration if duration > 0 else np.nan,
        max_speed=np.nanmax(inst_speed) if np.isfinite(inst_speed).any() else np.nan,
        p95_speed=np.nanpercentile(inst_speed, 95) if np.isfinite(inst_speed).any() else np.nan,
        duration_s=duration,
        frac_tracked=frac_tracked,
    )


def find_beam64_frame(nose_x, enter_f, exit_f, threshold=BEAM64_X_CM):
    """First frame after entrance where the nose crosses `threshold` cm.

    This is the 'tracked30' definition -- DLC crossing rather than the
    beam-break itself, as in the MATLAB script's comment header.
    """
    if not (np.isfinite(enter_f) and np.isfinite(exit_f)):
        return np.nan
    e, x_ = int(enter_f), int(exit_f)
    if e < 0 or x_ >= len(nose_x) or x_ <= e:
        return np.nan
    if not (np.isfinite(nose_x[e]) and nose_x[e] < ENTRY_X_MAX):
        return np.nan                          # aberrant tracking at entry
    seg = nose_x[e:x_ + 1]
    hit = np.flatnonzero(seg >= threshold)
    return e + hit[0] if hit.size else np.nan


def session_trial_metrics(clean, events, fps=VIDEO_FREQ):
    """One row per (trial, epoch).

    `events` is a DataFrame with one row per trial and frame-index columns:
    enter_f, reward_f, exit_f, monster_f (NaN where the event didn't occur).
    """
    nose_x = clean['nose_x'].to_numpy()
    nose_y = clean['nose_y'].to_numpy()

    rows = []
    for _, ev in events.iterrows():
        beam64_f = find_beam64_frame(nose_x, ev['enter_f'], ev['exit_f'])

        epochs = {
            'E2R':  (ev['enter_f'], ev['reward_f']),   # entrance -> reward
            'E264': (ev['enter_f'], beam64_f),         # entrance -> beam 64
            '642E': (beam64_f,      ev['exit_f']),     # beam 64 -> exit
            'E2X':  (ev['enter_f'], ev['exit_f']),     # whole arena visit
        }
        for name, (f0, f1) in epochs.items():
            rows.append(dict(trial=ev['trial'], epoch=name,
                             beam64_frame=beam64_f,
                             **epoch_metrics(nose_x, nose_y, f0, f1, fps)))
    return pd.DataFrame(rows)


# ============================================================
# 6. ONE SESSION, END TO END
# ============================================================
def process_session(parquet_path, roi, events_sec, video_time,
                    animal, session, session_type,
                    likelihood_min=None, fps=VIDEO_FREQ, verbose=True):
    """
    roi         : dict(x_min=, x_max=, y_min=, y_max=) in pixels
    events_sec  : DataFrame, one row per trial, columns
                  trial, enter_t, reward_t, exit_t, monster_t (seconds)
    video_time  : 1-D array of frame times on the same clock as events_sec
    """
    if verbose:
        print(f"{animal} / {session}")

    raw = load_dlc_parquet(parquet_path)
    cal = calibrate_to_arena(raw, **roi)
    clean, qc = clean_tracking(cal, likelihood_min=likelihood_min, verbose=verbose)

    ev = pd.DataFrame({'trial': events_sec['trial'].to_numpy()})
    for src, dst in [('enter_t', 'enter_f'), ('reward_t', 'reward_f'),
                     ('exit_t', 'exit_f'), ('monster_t', 'monster_f')]:
        ev[dst] = (frames_for_times(video_time, events_sec[src].to_numpy())
                   if src in events_sec.columns else np.nan)

    out = session_trial_metrics(clean, ev, fps=fps)
    out.insert(0, 'animal', animal)
    out.insert(1, 'session', session)
    out.insert(2, 'session_type', session_type)
    for k, v in qc.items():
        out[f'qc_{k}'] = v
    return out, clean


# ============================================================
# 6b. ROI VALIDATION AND REGENERATION
# ============================================================
# Beam bit values -> distance outside the door, from read_monster2501.m
BEAM_CM = {4: 0.0, 8: 5.0, 16: 10.0, 32: 20.0, 64: 30.0, 128: 40.0}


def calibration_report(cal, bodypart='nose'):
    """Cheap sanity checks on calibrated coordinates. No video needed.

    A correct ROI puts x in roughly [0, 78] and y in roughly [-10, 10].
    """
    x = cal[f'{bodypart}_x'].to_numpy()
    y = cal[f'{bodypart}_y'].to_numpy()

    rep = {
        'x_p01': np.nanpercentile(x, 1),
        'x_p99': np.nanpercentile(x, 99),
        'y_p01': np.nanpercentile(y, 1),
        'y_p99': np.nanpercentile(y, 99),
        'pct_x_negative': 100 * np.nanmean(x < -2),
        'pct_x_over_arena': 100 * np.nanmean(x > ARENA_X_CM + 2),
        'pct_y_outside': 100 * np.nanmean(np.abs(y) > Y_HALF_CM + 2),
    }

    flags = []
    if not (-3 < rep['x_p01'] < 10):
        flags.append(f"x_p01={rep['x_p01']:.1f} (expect ~0)")
    if not (ARENA_X_CM - 25 < rep['x_p99'] < ARENA_X_CM + 5):
        flags.append(f"x_p99={rep['x_p99']:.1f} (expect ~{ARENA_X_CM:.0f})")
    if rep['pct_x_negative'] > 5:
        flags.append(f"{rep['pct_x_negative']:.1f}% of x < -2 cm "
                     "(x_min/x_max may be swapped)")
    if rep['pct_y_outside'] > 5:
        flags.append(f"{rep['pct_y_outside']:.1f}% of |y| > {Y_HALF_CM:.0f} cm")
    rep['flags'] = flags
    return rep


def roi_scale_check(roi):
    """cm-per-pixel on each axis. The two should agree to within ~15%
    unless the crop/rotation genuinely distorts the aspect ratio."""
    x_scale = ARENA_X_CM / (roi['x_max'] - roi['x_min'])
    y_scale = ARENA_Y_CM / (roi['y_max'] - roi['y_min'])
    ratio = abs(x_scale / y_scale)
    return {'x_cm_per_px': x_scale, 'y_cm_per_px': y_scale,
            'ratio': ratio, 'ok': 0.85 < ratio < 1.18}


def validate_roi_with_beams(clean, video_time, T_beam, t_beam=None,
                            bodypart='nose'):
    """Ground-truth check: where is the nose when each beam breaks?

    T_beam is the (n, 3) array [time_ms, beam_value, trial].
    t_beam (same length, continuous-clock ms) is preferred when available --
    T_beam's own times are trial-relative and will NOT align with video_time.

    Returns (per_beam_summary, fit). A correct ROI gives slope ~1, intercept ~0
    and small residuals. A slope far from 1 means the pixel->cm scale is wrong;
    a large intercept means the origin (x_max) is wrong; garbage means the
    clock units disagree (ms vs s) rather than the ROI being bad.
    """
    T_beam = np.atleast_2d(np.asarray(T_beam, dtype=float))
    times = (np.asarray(t_beam, dtype=float) if t_beam is not None
             else T_beam[:, 0])
    if len(times) != len(T_beam):
        raise ValueError("t_beam and T_beam must be row-aligned")

    nominal = np.array([BEAM_CM.get(int(v), np.nan) for v in T_beam[:, 1]])
    keep = np.isfinite(nominal) & np.isfinite(times)
    if not keep.any():
        raise ValueError("no single-beam events found (values must be exact "
                         f"members of {sorted(BEAM_CM)})")

    frames = frames_for_times(video_time, times[keep])
    x = clean[f'{bodypart}_x'].to_numpy()

    obs = np.full(frames.shape, np.nan)
    ok = np.isfinite(frames) & (frames < len(x))
    obs[ok] = x[frames[ok].astype(int)]

    out = pd.DataFrame({'nominal_cm': nominal[keep], 'observed_cm': obs}).dropna()
    summary = (out.groupby('nominal_cm')['observed_cm']
                  .agg(n='size', median='median', iqr=lambda s: s.quantile(.75) - s.quantile(.25))
                  .reset_index())
    summary['error_cm'] = summary['median'] - summary['nominal_cm']

    fit = {}
    if len(summary) >= 2:
        slope, intercept = np.polyfit(out['nominal_cm'], out['observed_cm'], 1)
        fit = {'slope': slope, 'intercept_cm': intercept,
               'max_abs_error_cm': summary['error_cm'].abs().max(),
               'ok': abs(slope - 1) < 0.1 and abs(intercept) < 4}
    return summary, fit


def fit_calibration_from_beams(raw_df, video_time, T_beam, t_beam,
                               bodypart='nose', min_beams=3):
    """Derive the pixel->cm calibration from the beam breaks themselves.

    Use this when roi_points_cropped.mat does not match the DLC output -- e.g.
    the ROI was drawn on the cropped/rotated video while DLC ran on the raw
    one. The beams sit at known distances, so regressing pixel x on nominal cm
    recovers the scale and origin with no clicking.

    Returns (roi_dict, info). The roi_dict plugs straight into
    calibrate_to_arena(). y cannot be fixed by beams (they are all on the
    arena's long axis), so y is centred on the observed median and given the
    same cm/pixel as x, which assumes square pixels -- check `info['y_span_cm']`
    against the true arena width as a sanity test.

    The SIGN of y is not identifiable from beams. That only affects which side
    of the arena counts as positive; path length and speed are unaffected.
    """
    T_beam = np.atleast_2d(np.asarray(T_beam, dtype=float))
    t_beam = np.ravel(np.asarray(t_beam, dtype=float))
    if len(t_beam) != len(T_beam):
        raise ValueError("t_beam and T_beam must be row-aligned")

    nominal = np.array([BEAM_CM.get(int(v), np.nan) for v in T_beam[:, 1]])
    keep = np.isfinite(nominal) & np.isfinite(t_beam)
    frames = frames_for_times(video_time, t_beam[keep])

    px_all = raw_df[f'{bodypart}_x'].to_numpy()
    py_all = raw_df[f'{bodypart}_y'].to_numpy()

    ok = np.isfinite(frames) & (frames < len(px_all))
    obs = pd.DataFrame({'cm': nominal[keep][ok],
                        'px': px_all[frames[ok].astype(int)]}).dropna()

    per_beam = obs.groupby('cm')['px'].agg(['size', 'median']).reset_index()
    if len(per_beam) < min_beams:
        raise ValueError(f"only {len(per_beam)} distinct beams with data; "
                         f"need >= {min_beams}")

    # px = a + b*cm   ->   cm = (px - a) / b
    b, a = np.polyfit(per_beam['cm'], per_beam['median'], 1)
    if b == 0:
        raise ValueError("degenerate fit (zero slope)")
    x_cm_per_px = 1.0 / b

    # calibrate_to_arena computes x_cm = -(px - x_max) * ARENA_X/(x_max - x_min)
    # so we need x_max = a (pixel at 0 cm) and ARENA_X/(x_max - x_min) = -1/b
    x_max = a
    x_min = x_max + ARENA_X_CM * b

    y_mid = float(np.nanmedian(py_all))
    half = abs(ARENA_Y_CM / x_cm_per_px) / 2.0
    roi = {'x_min': float(x_min), 'x_max': float(x_max),
           'y_min': float(y_mid - half), 'y_max': float(y_mid + half)}

    resid = obs['px'] - (a + b * obs['cm'])
    info = {
        'n_beam_events': int(len(obs)),
        'beams_used': per_beam['cm'].tolist(),
        'cm_per_px': abs(x_cm_per_px),
        'resid_cm_median': float(np.nanmedian(np.abs(resid)) * abs(x_cm_per_px)),
        'y_span_cm': float((np.nanpercentile(py_all, 99) -
                            np.nanpercentile(py_all, 1)) * abs(x_cm_per_px)),
    }
    return roi, info


def pick_roi_from_video(video_path, frame_index=0, door_first=True):
    """Regenerate an ROI by clicking two diagonally opposite corners.

    Clicks are identified by MEANING, not by pixel magnitude:

        door_first=True  (default) -> click 1 = DOOR end (0 cm),
                                      click 2 = FAR end (78 cm)
        door_first=False           -> the reverse (the old MATLAB order)

    The names x_min / x_max are labels, not magnitudes. The calibration is
    x_cm = -(x_px - x_max) * ARENA_X / (x_max - x_min), so x_max is ALWAYS the
    door (0 cm) and x_min ALWAYS the far end (78 cm) -- even when the door sits
    at the smaller pixel value, as it does in the raw (unrotated) video.

    Needs an interactive backend: run `%matplotlib osx` or `%matplotlib tk`
    first, or the clicks will not register.
    """
    import matplotlib.pyplot as plt
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"could not read frame {frame_index}")
        frame = frame[:, :, ::-1]
    except ImportError:
        import imageio.v3 as iio
        frame = iio.imread(video_path, index=frame_index)

    labels = (("DOOR end (0 cm)", "FAR end (78 cm)") if door_first
              else ("FAR end (78 cm)", "DOOR end (0 cm)"))

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(frame)
    ax.set_title(f"click 1 = {labels[0]}      then      click 2 = {labels[1]}\n"
                 "(two diagonally opposite corners of the arena)")
    pts = plt.ginput(2, timeout=0)
    plt.close(fig)
    if len(pts) != 2:
        raise RuntimeError("need exactly two clicks")

    door_pt, far_pt = (pts[0], pts[1]) if door_first else (pts[1], pts[0])
    roi = {'x_max': float(door_pt[0]), 'y_max': float(door_pt[1]),
           'x_min': float(far_pt[0]),  'y_min': float(far_pt[1])}

    scale = ARENA_X_CM / (roi['x_max'] - roi['x_min'])
    print(f"  door  (  0 cm) at pixel x = {roi['x_max']:7.1f}")
    print(f"  far   ( 78 cm) at pixel x = {roi['x_min']:7.1f}")
    print(f"  {abs(scale):.4f} cm/pixel"
          f"{'   (door is the SMALLER pixel value -- expected on the raw video)' if scale < 0 else ''}")
    print(" ", roi_scale_check(roi))
    return roi

def save_roi_mat(roi, session_dir, filename='roi_points_cropped.mat'):
    """Write an ROI back in the format the MATLAB scripts expect."""
    from scipy.io import savemat
    savemat(str(Path(session_dir) / filename),
            {k: np.array([[v]]) for k, v in roi.items()})


# ============================================================
# 7. AGGREGATE TO PER-ANIMAL, READY FOR THE EXISTING PLOTS
# ============================================================
def to_animal_means(dlc_trials, min_frac_tracked=0.8):
    """Collapse trials -> per (animal, session_type, epoch), dropping
    trials whose tracking coverage is below `min_frac_tracked`."""
    ok = dlc_trials[dlc_trials['frac_tracked'] >= min_frac_tracked]
    dropped = len(dlc_trials) - len(ok)
    if dropped:
        print(f"[info] dropped {dropped}/{len(dlc_trials)} trial-epochs "
              f"below {min_frac_tracked:.0%} tracking coverage")

    return (ok.groupby(['animal', 'session_type', 'epoch'], observed=True)
              .agg(path_length_cm=('path_length_cm', 'mean'),
                   avg_speed=('avg_speed', 'mean'),
                   max_speed=('max_speed', 'mean'),
                   p95_speed=('p95_speed', 'mean'),
                   n_trials=('path_length_cm', 'size'))
              .reset_index())
