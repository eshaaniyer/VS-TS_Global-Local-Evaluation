"""
Read the monster-task DLC data straight out of the existing MATLAB .mat files,
using the same paths as monster_DLC_newLesion_dataMat_tracked30_plotMonster.m.

No parquet. Inputs are exactly what the MATLAB scripts already produce:

  <DLC_SUMMARY_DIRS>/DLC_analysis_results.mat   -> results struct (per session)
  <RAW>/<animal>/<session>/roi_points_cropped.mat
  <RAW>/<animal>/<session>/events/event_<animal>_<session>.mat
  <RAW>/<animal>/<session>/events/absolute_timestamps.mat
  <RAW>/<animal>/<session>/video_time_<session>_<animal>.mat

Processing (calibration, cleanup, epoch metrics) is reused from dlc_monster.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

import dlc_monster as dm

# ============================================================
# PATHS
# ============================================================
DROPBOX = Path.home() / "Uchida Lab Dropbox" / "Isobel Green"

# Each animal folder lives directly under RAW, with Control_N / Monster_N /
# Reward3_N session folders inside, and the DLC .h5, roi_points_cropped.mat,
# video_time_*.mat and events/ all co-located in each session folder.
RAW = DROPBOX / "Isobel_Eshaan" / "Lesion" / "Lesion"

# Optional fallback: the old Melissa summary structs, used only if a session
# folder has no DLC file of its own. Later entries win, as in the MATLAB loop.
MELISSA = DROPBOX / "Isobel_Melissa" / "Melissa_analysis"
DLC_SUMMARY_FILES = [
    MELISSA / "DLC_summary_newLight_shuffle1_lesion(only 5 mice)" / "0_DLC_analysis_results.mat",
    MELISSA / "DLC_summary_newLight_shuffle2_lesion" / "DLC_analysis_results.mat",
    MELISSA / "DLC_summary_oldLight_shuffle22_lesion2(only selected sessions)" / "DLC_analysis_results.mat",
]

# Folders under RAW that are not animals
NOT_ANIMALS = {"Dropbox", "Green", "Lab", "Mockup", "Uchida", "Videos",
               "JustMetabond", "TS_Lesion", "Revision_Experiment_Data"}

N_TRIALS = 10
DLC_FIELDS = ("nose_x", "nose_y", "ear_x", "ear_y",
              "tail_x", "tail_y", "monster_nose_x", "monster_nose_y")


# ============================================================
# 1. THE results STRUCT LIBRARY  (replaces the dataMat1/2/3 loops)
# ============================================================
class DLCLibrary:
    """Loads the DLC_analysis_results .mat files once and indexes them by
    (mouse_name, session), with later files overriding earlier ones."""

    def __init__(self, files=DLC_SUMMARY_FILES, verbose=True):
        self.index = {}
        self.source = {}
        for f in files:
            if not Path(f).exists():
                if verbose:
                    print(f"[warn] missing: {f}")
                continue
            m = loadmat(f, simplify_cells=True)
            recs = m.get("results")
            if recs is None:
                if verbose:
                    print(f"[warn] no 'results' variable in {Path(f).name}")
                continue
            recs = [recs] if isinstance(recs, dict) else list(recs)
            for r in recs:
                key = (str(r["mouse_name"]), str(r["session"]))
                self.index[key] = r              # later file wins
                self.source[key] = Path(f).parent.name
            if verbose:
                print(f"  loaded {len(recs):4d} sessions from {Path(f).parent.name}")
        if verbose:
            print(f"{len(self.index)} unique (animal, session) records")

    def __contains__(self, key):
        return tuple(key) in self.index

    def keys(self):
        return sorted(self.index)

    def catalogue(self):
        """Which animals / sessions are actually available."""
        return pd.DataFrame(
            [{"animal": a, "session": s, "source": self.source[(a, s)],
              "n_frames": len(np.ravel(self.index[(a, s)]["nose_x"]))}
             for a, s in self.keys()]
        )

    def frame(self, animal, session):
        """The record as a DataFrame of raw pixel coordinates."""
        key = (str(animal), str(session))
        if key not in self.index:
            raise KeyError(f"no DLC record for {animal} / {session}")
        rec = self.index[key]

        cols = {}
        for f in DLC_FIELDS:
            if f in rec:
                cols[f] = np.ravel(np.asarray(rec[f], dtype=float))
        if not cols:
            raise KeyError(f"record for {animal}/{session} has none of {DLC_FIELDS}")

        n = max(len(v) for v in cols.values())
        for k, v in cols.items():                # pad ragged fields with NaN
            if len(v) < n:
                cols[k] = np.concatenate([v, np.full(n - len(v), np.nan)])

        df = pd.DataFrame(cols)
        df.insert(0, "frame", np.arange(n))
        return df


# ============================================================
# 1b. PER-SESSION DLC FILES (preferred -- co-located with the events)
# ============================================================
def find_dlc_file(animal, session, raw=RAW, prefer=("h5", "csv")):
    """The session's own DLC output, e.g.
    Boq_Monster_1_..._DLC_resnet50_Monster_202507Jul7shuffle1_3000000.h5

    Skips the *_meta.pickle sidecar and any filtered/unfiltered duplicates by
    preferring .h5, then .csv.

    Some session folders also contain a stray DLC file belonging to a DIFFERENT
    session of the same animal, and it can sort ahead of the right one -- so the
    filename must start with "<animal>_<session>_" to be eligible. A folder with
    no file naming its own session raises rather than silently loading another
    session's tracking.
    """
    d = session_dir(animal, session, raw)
    tag = f"{animal}_{session}_"
    for ext in prefer:
        hits = sorted(p for p in d.glob(f"*DLC*.{ext}") if "_meta" not in p.name)
        if not hits:
            continue
        mine = [p for p in hits if p.name.startswith(tag)]
        stray = [p for p in hits if not p.name.startswith(tag)]
        if not mine:
            raise FileNotFoundError(
                f"no DLC .{ext} naming {animal}/{session} in {d}; "
                f"found only {[p.name for p in stray]}")
        if stray:
            print(f"    [warn] ignoring {len(stray)} DLC .{ext} file(s) from "
                  f"another session in {d.name}: {stray[0].name}")
        if len(mine) > 1:
            print(f"    [warn] {len(mine)} DLC .{ext} files for {d.name}, "
                  f"using {mine[0].name}")
        return mine[0]
    return None


def load_session_dlc(animal, session, raw=RAW):
    """Read the session's own DLC .h5/.csv into flat pixel columns.

    DLC writes a 3-level column MultiIndex (scorer / bodypart / coords); both
    formats collapse to nose_x, nose_y, nose_likelihood, ...
    """
    path = find_dlc_file(animal, session, raw)
    if path is None:
        raise FileNotFoundError(
            f"no DLC .h5/.csv in {session_dir(animal, session, raw)}")

    if path.suffix == ".h5":
        try:
            df = pd.read_hdf(path)
        except ImportError:
            # .h5 needs pytables; fall back to the .csv DLC writes alongside it
            csv = find_dlc_file(animal, session, raw, prefer=("csv",))
            if csv is None:
                raise
            print("    [info] pytables missing, reading .csv instead")
            path = csv
            df = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    else:
        df = pd.read_csv(path, header=[0, 1, 2], index_col=0)

    if df.columns.nlevels == 3:
        df.columns = df.columns.droplevel(0)
    if df.columns.nlevels == 2:
        df.columns = ['_'.join(str(p) for p in c) for c in df.columns]
    df.columns = [str(c).lower().replace(' ', '_') for c in df.columns]

    df = df.reset_index(drop=True).astype(float)

    # --- normalise bodypart names to what the pipeline expects ---
    # this DLC model tracks nose, left_ear, right_ear, spine_1..4, tail_base
    if 'ear_x' not in df and {'left_ear_x', 'right_ear_x'} <= set(df.columns):
        for ax in ('x', 'y'):
            df[f'ear_{ax}'] = df[[f'left_ear_{ax}', f'right_ear_{ax}']].mean(axis=1)
        if {'left_ear_likelihood', 'right_ear_likelihood'} <= set(df.columns):
            df['ear_likelihood'] = df[['left_ear_likelihood',
                                       'right_ear_likelihood']].min(axis=1)
    if 'tail_x' not in df and 'tail_base_x' in df.columns:
        for suf in ('x', 'y', 'likelihood'):
            if f'tail_base_{suf}' in df.columns:
                df[f'tail_{suf}'] = df[f'tail_base_{suf}']

    df.insert(0, 'frame', np.arange(len(df)))
    return df, path.name


def discover_animals(raw=RAW, sessions=None):
    """Animal folders under RAW -- those containing at least one session dir."""
    raw = Path(raw)
    out = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir()):
        if d.name in NOT_ANIMALS or d.name.startswith('.'):
            continue
        subs = {s.name for s in d.iterdir() if s.is_dir()}
        if sessions is None:
            if any(s.startswith(("Control", "Monster", "Reward")) for s in subs):
                out.append(d.name)
        elif subs & set(sessions):
            out.append(d.name)
    return out


# ============================================================
# 2. PER-SESSION MATLAB FILES
# ============================================================
def session_dir(animal, session, raw=RAW):
    return Path(raw) / animal / session


# Which ROI file load_roi reads. The original roi_points_cropped.mat was drawn
# on the CROPPED+ROTATED video, so it does NOT match the new DLC output, which
# ran on the raw mp4. Re-pick on the raw video and save as roi_points_raw.mat,
# then set  dmm.ROI_FILE = "roi_points_raw.mat"  before processing.
ROI_FILE = "roi_points_cropped.mat"


def load_roi(animal, session, raw=RAW, filename=None):
    """Pixel corners of the arena. Reads ROI_FILE unless `filename` is given."""
    name = filename or ROI_FILE          # read at call time, so it is settable
    m = loadmat(session_dir(animal, session, raw) / name)
    return {k: float(np.squeeze(m[k])) for k in ("x_min", "x_max", "y_min", "y_max")}


def load_video_time(animal, session, raw=RAW):
    """video_time_<session>_<animal>.mat -> 1-D array of frame times."""
    d = session_dir(animal, session, raw)
    hits = sorted(d.glob(f"video_time_{session}_{animal}*.mat"))
    if not hits:
        raise FileNotFoundError(f"no video_time_{session}_{animal}*.mat in {d}")
    return np.ravel(loadmat(hits[0])["video_time"]).astype(float)


def _trial_col(T):
    """T_enter/T_reward/T_exit/T_door are [time, trial]; T_beam is [time, beam, trial]."""
    return 2 if np.atleast_2d(T).shape[1] >= 3 else 1


def _padded_abs_times(T, t_abs, n_trials=N_TRIALS):
    """Port of the MATLAB paddedData loops.

    MATLAB walks trials 1..n; when a trial has any row in T, it takes the NEXT
    entry of the absolute-timestamp vector (a running counter, not an index by
    trial). Trials with no event stay NaN.
    """
    out = np.full(n_trials, np.nan)
    if T is None or np.size(T) == 0 or t_abs is None or np.size(t_abs) == 0:
        return out

    T = np.atleast_2d(np.asarray(T, dtype=float))
    t_abs = np.ravel(np.asarray(t_abs, dtype=float))
    tc = _trial_col(T)

    counter = 0
    for i in range(1, n_trials + 1):
        if np.any(T[:, tc] == i):
            if counter < len(t_abs):
                out[i - 1] = t_abs[counter]
            counter += 1
    return out


def load_events(animal, session, raw=RAW, n_trials=N_TRIALS):
    """event_*.mat + absolute_timestamps.mat -> per-trial absolute event times.

    Returns a DataFrame with trial, enter_t, reward_t, exit_t, monster_t,
    beam64_t -- all on the continuous clock that video_time uses.
    """
    d = session_dir(animal, session, raw)
    ev = loadmat(d / "events" / f"event_{animal}_{session}.mat", simplify_cells=False)
    ab = loadmat(d / "events" / "absolute_timestamps.mat", simplify_cells=False)

    g = lambda src, k: src[k] if k in src else None
    T_enter, T_reward = g(ev, "T_enter"), g(ev, "T_reward")
    T_exit, T_beam    = g(ev, "T_exit"),  g(ev, "T_beam")
    T_monster         = g(ev, "T_monster")

    t_enter, t_reward = g(ab, "t_enter"), g(ab, "t_reward")
    t_exit, t_beam    = g(ab, "t_exit"),  g(ab, "t_beam")
    t_monster         = g(ab, "t_monster")

    # monster logs twice per activation -- MATLAB keeps every other row
    if T_monster is not None and np.size(T_monster):
        T_monster = np.atleast_2d(T_monster)[::2]
    if t_monster is not None and np.size(t_monster):
        t_monster = np.ravel(t_monster)[::2]

    # exits: MATLAB collapses to the first exit per trial before computing t_exit
    if T_exit is not None and np.size(T_exit):
        T_exit2 = np.atleast_2d(T_exit)
        first_rows = [np.flatnonzero(T_exit2[:, 1] == t)[0]
                      for t in np.unique(T_exit2[:, 1])]
        T_exit = T_exit2[sorted(first_rows)]

    out = pd.DataFrame({
        "trial":     np.arange(1, n_trials + 1),
        "enter_t":   _padded_abs_times(T_enter,   t_enter,   n_trials),
        "reward_t":  _padded_abs_times(T_reward,  t_reward,  n_trials),
        "exit_t":    _padded_abs_times(T_exit,    t_exit,    n_trials),
        "monster_t": _padded_abs_times(T_monster, t_monster, n_trials),
    })

    # beam 64 (30 cm): first crossing per trial, indexed row-wise into t_beam
    beam64 = np.full(n_trials, np.nan)
    if T_beam is not None and np.size(T_beam) and t_beam is not None:
        TB = np.atleast_2d(np.asarray(T_beam, dtype=float))
        tb = np.ravel(np.asarray(t_beam, dtype=float))
        for i in range(1, n_trials + 1):
            hit = np.flatnonzero((TB[:, 2] == i) & (TB[:, 1] == 64))
            if hit.size and hit[0] < len(tb):
                beam64[i - 1] = tb[hit[0]]
    out["beam64_t"] = beam64
    return out


def load_max_beam(animal, session, raw=RAW, n_trials=N_TRIALS):
    """Port of the Max_beam loop: furthest beam broken per trial, in cm."""
    ev = loadmat(session_dir(animal, session, raw) /
                 "events" / f"event_{animal}_{session}.mat")
    T_beam = ev.get("T_beam")
    out = np.full(n_trials, np.nan)
    if T_beam is None or np.size(T_beam) == 0:
        return out
    TB = np.atleast_2d(np.asarray(T_beam, dtype=float))
    for i in range(1, n_trials + 1):
        rows = TB[TB[:, 2] == i]
        if rows.size:
            out[i - 1] = max(dm.BEAM_CM.get(int(v), 0.0) for v in rows[:, 1])
    return out


# ============================================================
# 3. ONE SESSION, END TO END
# ============================================================
def process_session_mat(animal, session, session_type, raw=RAW, lib=None,
                        beam64_from="dlc", likelihood_min=None,
                        n_trials=N_TRIALS, verbose=True):
    """
    lib         : optional DLCLibrary fallback, used only when the session
                  folder has no DLC file of its own.
    beam64_from : "dlc"  -- first frame the nose crosses 30 cm (the MATLAB
                            'tracked30' definition), or
                  "beam" -- the actual beam-64 break time from the event file.
    Returns (trial_metrics_df, cleaned_coords_df).
    """
    if verbose:
        print(f"{animal} / {session}")

    try:
        raw_df, source = load_session_dlc(animal, session, raw)
    except FileNotFoundError:
        if lib is None or (str(animal), str(session)) not in lib:
            raise
        raw_df, source = lib.frame(animal, session), lib.source[(animal, session)]
    if verbose:
        print(f"  DLC: {source}")

    cal = dm.calibrate_to_arena(raw_df, **load_roi(animal, session, raw))
    clean, qc = dm.clean_tracking(cal, likelihood_min=likelihood_min,
                                  verbose=verbose)

    events = load_events(animal, session, raw, n_trials)
    video_time = load_video_time(animal, session, raw)

    ev = pd.DataFrame({"trial": events["trial"].to_numpy()})
    for src, dst in [("enter_t", "enter_f"), ("reward_t", "reward_f"),
                     ("exit_t", "exit_f"), ("monster_t", "monster_f"),
                     ("beam64_t", "beam64_event_f")]:
        ev[dst] = dm.frames_for_times(video_time, events[src].to_numpy())

    nose_x = clean["nose_x"].to_numpy()
    nose_y = clean["nose_y"].to_numpy()
    max_beam = load_max_beam(animal, session, raw, n_trials)

    rows = []
    for _, r in ev.iterrows():
        if beam64_from == "beam":
            b64 = r["beam64_event_f"]
        else:
            b64 = dm.find_beam64_frame(nose_x, r["enter_f"], r["exit_f"])

        epochs = {
            "E2R":  (r["enter_f"], r["reward_f"]),
            "E264": (r["enter_f"], b64),
            "642E": (b64,          r["exit_f"]),
            "E2X":  (r["enter_f"], r["exit_f"]),
        }
        for name, (f0, f1) in epochs.items():
            rows.append(dict(
                trial=int(r["trial"]), epoch=name, beam64_frame=b64,
                max_beam_cm=max_beam[int(r["trial"]) - 1],
                rewarded=int(np.isfinite(r["reward_f"])),
                **dm.epoch_metrics(nose_x, nose_y, f0, f1),
            ))

    out = pd.DataFrame(rows)
    out.insert(0, "animal", animal)
    out.insert(1, "session", session)
    out.insert(2, "session_type", session_type)
    out["dlc_source"] = source
    for k, v in qc.items():
        out[f"qc_{k}"] = v
    return out, clean


def run_batch(animals, sessions, raw=RAW, lib=None, beam64_from="dlc",
              likelihood_min=None, verbose=True):
    """sessions: dict of {session_folder_name: session_type}."""
    frames, failures = [], []
    for animal in animals:
        for session, stype in sessions.items():
            if not session_dir(animal, session, raw).exists():
                continue
            try:
                t, _ = process_session_mat(animal, session, stype, raw=raw,
                                           lib=lib, beam64_from=beam64_from,
                                           likelihood_min=likelihood_min,
                                           verbose=verbose)
                frames.append(t)
            except Exception as e:
                failures.append((animal, session, f"{type(e).__name__}: {e}"))
                if verbose:
                    print(f"  [skip] {animal} / {session}: {e}")

    if not frames:
        raise RuntimeError("no sessions processed -- check RAW and "
                           "discover_animals()")
    out = pd.concat(frames, ignore_index=True)
    if failures:
        print(f"\n{len(failures)} sessions failed:")
        for a, s, e in failures:
            print(f"  {a:<12} {s:<12} {e}")
    return out, pd.DataFrame(failures, columns=["animal", "session", "error"])
