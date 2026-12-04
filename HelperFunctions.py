import os
import glob
import numpy as np
import scipy.io
import re
import h5py
import cv2
import pandas as pd
import itertools
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, firwin, resample, medfilt
from scipy.ndimage  import percentile_filter, binary_closing, label
import matplotlib.pyplot as plt
from CosineKernelRegression import build_design_matrix, fit_lmer, reconstruct_kernels_emm_by

#Eshaan Iyer 7/14/2025

#Some helper functions to process monster data, some translated from matlab scripts originally developed by Mitsuko, Isobel, and Iku 
#read_monster_file -> parse data output of monster 
#sync_FP -> get the photometry frames that correspond with specific session events 
#process_trace -> fit and filter photometry trace adapted from Mitsuko and Isobel's matlab code 
#getSessionTime -> get the absolute times that each event in each trial happens 
#getLightSync -> use cv2 to find when each light TTL goes off, needed to sync the videos 
#sync_video -> sync the datafile to the video output to get the vido frame where each major session event happens 

def read_lesion_monster_file(filename, mouse, session):
    """
    Parse a Monster log and return:
      - arr: dict of numpy arrays for raw parsed events (last column = trial id)
      - results: dict of continuous (absolute) timestamps per event key computed via:
            offset[trial 1] = 0
            offset[trial k] = last_exit_abs(trial k-1) + 20000
            absolute_time = local_time + offset[trial]
    Also normalizes arr['T_sync'] to always be 3 columns:
        col 0: synthetic t_clock (0, 10000, 20000, ...)
        col 1: continuous time (absolute)
        col 2: local time (within-trial)
    So downstream you can do:
        T_sync_arr = arr['T_sync']
        t_sync_vals = T_sync_arr[:,1]                # continuous
        sync_trials = T_sync_arr[:,2].astype(int)    # local (if desired as int)
    """
    num_trial = 0
    events = {name: [] for name in [
        'Reward_location','Monster_location','T_enter','T_monster',
        'T_reward','T_exit','T_beam','T_sync','T_sound','T_door']}

    def parse_nums(s):
        parts = re.split(r'[,\s]+', s.strip())
        out = []
        for x in parts:
            if not x:
                continue
            try:
                out.append(float(x))
            except ValueError:
                pass
        return out

    with open(filename, 'r') as f:
        for line in f:
            t = line.strip()
            if not t or t.startswith('#'):
                continue

            # location lines (trial +1, as in your original)
            if 'reward_location' in t and ':' in t:
                nums = parse_nums(t.split(':',1)[1])
                events['Reward_location'].append(nums + [num_trial+1])
                continue
            if ('monster_location' in t or 'monster_stimulus.trigger_location' in t) and ':' in t:
                nums = parse_nums(t.split(':',1)[1])
                events['Monster_location'].append(nums + [num_trial+1])
                continue

            # trial counter
            if 'trial,' in t:
                num_trial += 1

            # timestamped event prefixes
            for key, prefix in [
                ('T_enter','in_arena,'),('T_monster','monster,'),
                ('T_reward','reward,'),('T_exit','door_closing,'),
                ('T_beam','fbbs,'),('T_sync','sync,'),
                ('T_sound','sound,'),('T_door','door_open,')
            ]:
                if t.startswith(prefix):
                    # take all numbers after the first comma; we append the trial id as last column
                    nums = parse_nums(t.split(',',1)[1])
                    events[key].append(nums + [num_trial])
                    break

    # Convert lists -> arrays
    arr = {k: (np.array(v, dtype=float) if v else np.empty((0,2), dtype=float)) for k,v in events.items()}

    os.makedirs('events', exist_ok=True)
    # savemat(f'events/event_{mouse}_{session}.mat', arr)  # optional

    # -----------------------------
    # Continuous-time: hard-coded chaining from trial 0 using last door_closing + 20000
    # -----------------------------
    max_trial = int(max((A[:, -1].max() for A in arr.values() if A.size > 0), default=0))
    gap_between_trials = 20000.0

    # Last door_closing per trial (local time). If none, fall back to that trial's max local time.
    last_exit_local = np.zeros(max_trial, dtype=float)
    A_exit = arr['T_exit']
    if A_exit.size > 0:
        if A_exit.shape[0] > 1:
            # keep last row of each trial group
            d = np.diff(A_exit[:, -1])
            keep = np.concatenate((np.where(d)[0], [A_exit.shape[0]-1])).astype(int)
        else:
            keep = np.array([0], dtype=int)
        A_last = A_exit[keep]
        trl = A_last[:, -1].astype(int)
        for tr in range(1, max_trial+1):
            sel = (trl == tr)
            if np.any(sel):
                last_exit_local[tr-1] = float(np.max(A_last[sel, 0]))

    def trial_local_max():
        tmax = np.zeros(max_trial, dtype=float)
        for k in ['T_enter','T_monster','T_reward','T_exit','T_beam','T_sound','T_door']:
            A2 = arr[k]
            if A2.size == 0:
                continue
            tloc = A2[:, 0]
            trl = A2[:, -1].astype(int)
            ok = (trl >= 1) & (trl <= max_trial)
            if not np.any(ok):
                continue
            for tr in np.unique(trl[ok]):
                sel = (trl == tr)
                tmax[tr-1] = max(tmax[tr-1], float(np.max(tloc[sel])))
        return tmax

    if max_trial > 0:
        tmax = trial_local_max()
        missing = (last_exit_local == 0.0) & (tmax > 0.0)
        last_exit_local[missing] = tmax[missing]

    # Offsets anchored at trial 0
    t_sync_diff_trial = np.zeros(max_trial, dtype=float)  # offset[0] = 0
    for tr in range(1, max_trial):
        prev_abs_exit = last_exit_local[tr-1] + t_sync_diff_trial[tr-1]
        t_sync_diff_trial[tr] = prev_abs_exit + gap_between_trials

    # -----------------------------
    # Normalize T_sync to [t_clock, continuous_time, local_time]
    # -----------------------------
    T_sync_raw = arr['T_sync']
    n_sync = T_sync_raw.shape[0]
    if n_sync:
        # local time at each sync row:
        # - if row had >=2 numerics, second-to-last is local (handles "sync,clock,local" style)
        # - else the only numeric is local (handles "sync,local" style)
        local_sync = (T_sync_raw[:, -2] if T_sync_raw.shape[1] >= 2 else T_sync_raw[:, 0]).astype(float)

        # trial id recorded at parse time is always the last column (can be 0 before first 'trial,')
        trials_at_sync = T_sync_raw[:, -1].astype(int)
        if max_trial > 0:
            idx = np.clip(trials_at_sync, 1, max_trial) - 1
            cont_sync = local_sync + t_sync_diff_trial[idx]
        else:
            cont_sync = local_sync.copy()

        # synthetic clock (compatibility with previous usage)
        t_clock = np.arange(n_sync, dtype=float) * 10000.0

        # overwrite with standardized 3-column layout
        arr['T_sync'] = np.column_stack([t_clock, cont_sync, local_sync]).astype(float)
    else:
        arr['T_sync'] = np.empty((0, 3), dtype=float)

    # -----------------------------
    # Map local → absolute using the per-trial offsets
    # -----------------------------
    def cont(k):
        A = arr[k]
        if A.size == 0 or max_trial == 0:
            return np.array([], dtype=float)
        trials = A[:, -1].astype(int)
        valid = (trials >= 1) & (trials <= max_trial)
        out = np.empty(A.shape[0], dtype=float)
        out[~valid] = np.nan
        out[valid] = A[valid, 0] + t_sync_diff_trial[trials[valid] - 1]
        return out

    results = {
        't_door': t_sync_diff_trial,      # per-trial offsets; anchored at trial 0
        't_enter': cont('T_enter'),
        't_reward': cont('T_reward'),
        't_monster': cont('T_monster'),
        't_sound': cont('T_sound'),
        't_beam': cont('T_beam')
    }

    # exit special (keep only the last door_closing per trial if multiple exist)
    if A_exit.shape[0] > 1:
        d = np.diff(A_exit[:, -1])
        keep = np.concatenate((np.where(d)[0], [A_exit.shape[0] - 1])).astype(int)
        trials = A_exit[keep][:, -1].astype(int)
        good = (trials >= 1) & (trials <= max_trial)
        t_abs = np.empty(keep.size, dtype=float)
        t_abs[~good] = np.nan
        if max_trial > 0:
            t_abs[good] = A_exit[keep][good, 0] + t_sync_diff_trial[trials[good] - 1]
        results['t_exit'] = t_abs
    else:
        results['t_exit'] = cont('T_exit')

    # savemat('events/absolute_timestamps.mat', results)  # optional
    return arr, results

def read_monster_file(filename, mouse, session):
    num_trial = 0
    events = {name: [] for name in [
        'Reward_location','Monster_location','T_enter','T_monster',
        'T_reward','T_exit','T_beam','T_sync','T_sound','T_door']}

    def parse_nums(s):
        parts = re.split(r'[,\s]+', s.strip())
        return [float(x) for x in parts if x]

    with open(filename, 'r') as f:
        for line in f:
            t = line.strip()
            if 'reward_location' in t:
                nums = parse_nums(t.split(':',1)[1])
                events['Reward_location'].append(nums + [num_trial+1])
            if 'monster_location' in t or 'monster_stimulus.trigger_location' in t:
                nums = parse_nums(t.split(':',1)[1])
                events['Monster_location'].append(nums + [num_trial+1])
            if 'trial,' in t:
                num_trial += 1
            for key, prefix in [
                ('T_enter','in_arena,'),('T_monster','monster,'),
                ('T_reward','reward,'),('T_exit','door_closing,'),
                ('T_beam','fbbs,'),('T_sync','sync,'),
                ('T_sound','sound,'),('T_door','door_open,')]:
                if t.startswith(prefix):
                    nums = parse_nums(t.split(',',1)[1])
                    events[key].append(nums + [num_trial])

    arr = {}
    for k,v in events.items():
        arr[k] = np.array(v) if v else np.empty((0,2))

    os.makedirs('events', exist_ok=True)
    #scipy.io.savemat(f'events/event_{mouse}_{session}.mat', arr)

    # continuous-time
    T_sync_arr = arr['T_sync']
    n = T_sync_arr.shape[0]
    t_clock = np.arange(n)*10000.0
    t_sync_vals = T_sync_arr[:,1]
    sync_trials = T_sync_arr[:,2].astype(int)
    t_sync_diff = t_clock - t_sync_vals

    idx = np.where(np.diff(sync_trials)==1)[0]
    if sync_trials.size and sync_trials[0]==0:
        t_sync_diff_trial = t_sync_diff[idx+1]
    else:
        t_sync_diff_trial = t_sync_diff[np.concatenate(([0],idx+1))] if idx.size else t_sync_diff[:0]

    def cont(k):
        A = arr[k]
        if A.size==0: return np.array([])
        trials = A[:,-1].astype(int)
        return A[:,0] + t_sync_diff_trial[trials-1]

    results = {
        't_door': t_sync_diff_trial,
        't_enter': cont('T_enter'),
        't_reward': cont('T_reward'),
        't_monster': cont('T_monster'),
        't_sound': cont('T_sound'),
        't_beam': cont('T_beam')
    }
    # exit special
    A = arr['T_exit']
    if A.shape[0]>1:
        d = np.diff(A[:,-1])
        keep = np.concatenate((np.where(d)[0],[A.shape[0]-1])).astype(int)
        trials = A[keep][:,-1].astype(int)
        results['t_exit'] = A[keep][:,0] + t_sync_diff_trial[trials-1]
    else:
        results['t_exit'] = cont('T_exit')

    #scipy.io.savemat('events/absolute_timestamps.mat', results)
    return arr, results

def sync_FP(
    mouse,
    session,
    TS_ROI,
    samp_rate,
    event_times,
    events,
    numTrials=None,
    numROI=None, 
):
    """
    Combined sync routine.
    
    Parameters
    ----------
    mouse : str
    session : str
    TS_ROI : int or list of int
    samp_rate : int
    event_times : array-like
    mode : {'12Hz','20Hz'}
      - '12Hz': three-channel version (CAM1_EXC1, CAM1_EXC2, CAM2_EXC3)
      - '20Hz':    two-channel version (CAM1_EXC1, CAM2_EXC2), requires numTrials, numROI
    numTrials : int, optional (only for mode='20Hz')
    numROI : int, optional    (only for mode='20Hz')
    
    Returns
    -------
    photometry_t : np.ndarray
    session_photometry : np.ndarray
    """
    # 1) locate data file
    files = [f for f in os.listdir('.') if f.startswith(f"{mouse}_{session}")]
    if len(files) > 1:
        for name in files:
            if '.' not in name:
                filename = name
                break
    else:
        filename = files[0]

    # 2) load behavioral events
    #evf = next(f for f in os.listdir('./events') if f.startswith(f"event_{mouse}_{session}"))
    #ev = scipy.io.loadmat(os.path.join('events', evf), squeeze_me=True)
    ev = events
    T_sync    = ev['T_sync']
    T_enter   = ev['T_enter']
    T_reward  = ev['T_reward']
    T_monster = ev['T_monster']
    T_sound   = ev['T_sound']
    T_beam    = ev['T_beam']
    T_exit    = ev['T_exit']

    # 3) clean TTL pulses
    session_clock = T_sync[:,0]
    
    bad = np.where(np.diff(session_clock)<2)[0]
    if bad.size == 1:
        k = bad[0]
        T_sync = np.vstack((T_sync[:k], T_sync[k+2:]))

    if T_sync[0,0] > 0:
        pre = np.where(T_sync[:,2]==0)[0]
        T_sync = T_sync[len(pre):]
        offset = T_sync[0,0] - T_sync[0,1]
        T_sync[:,0] -= offset

    # 4) trial-based → continuous clock
    t_clock = T_sync[:,0]
    full_diff = t_clock - T_sync[:,1]
    sync_idx = np.where(np.diff(T_sync[:,2])==1)[0]
    if T_sync[0,2]==0:
        t_sync_diff = full_diff[sync_idx+1]
    else:
        idxs = np.concatenate(([0], sync_idx+1))
        t_sync_diff = full_diff[idxs]

    t_door = t_sync_diff
    def adjust(T, col=1):
        if T.size==0:
            return np.array([])
        trials = T[:,col].astype(int)
        return T[:,0] + t_sync_diff[trials-1]

    t_enter   = adjust(T_enter)
    t_reward  = adjust(T_reward)  if T_reward.size  else np.array([])
    t_monster = adjust(T_monster) if T_monster.size else np.array([])
    t_sound   = adjust(T_sound)   if T_sound.size   else np.array([])

    beam_tr = T_beam[:,2].astype(int)
    t_beam = T_beam[:,0] + t_sync_diff[beam_tr-1]

    exit_diff = np.where(np.diff(T_exit[:,1]))[0]
    keep = np.concatenate((exit_diff, [T_exit.shape[0]-1]))
    TX = T_exit[keep]
    exit_tr = TX[:,1].astype(int)
    t_exit = TX[:,0] + t_sync_diff[exit_tr-1]

    # 5) read Doric file
    pattern = re.compile(rf"{mouse}_{session}_.*_0000\.doric$")
    #print(pattern)
    doric = next(f for f in os.listdir('.') if pattern.match(f))
    with h5py.File(doric, 'r') as f:
        DIO1      = f['/DataAcquisition/BFPD/Signals/Series0001/DigitalIO/DIO1'][()]
        DIO1_Time = f['/DataAcquisition/BFPD/Signals/Series0001/DigitalIO/Time'][()]

        # channel selection based on mode
        if samp_rate == 12:
            EXC1_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC1/Time'][()]
            EXC2_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC2/Time'][()]
            EXC3_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC3/Time'][()]
            EXC1 = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC1/ROI0{TS_ROI}"][()]
            EXC2 = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC2/ROI0{TS_ROI}"][()]
            EXC3 = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC3/ROI0{TS_ROI}"][()]
            # truncate to common length
            L = min(len(EXC1), len(EXC2), len(EXC3))
            EXC1, EXC2, EXC3 = EXC1[:L], EXC2[:L], EXC3[:L]
            EXC = np.column_stack((EXC1, EXC2, EXC3))
            times = [EXC1_Time[:L], EXC2_Time[:L], EXC3_Time[:L]]
        else:  # '20Hz'
            # need numTrials, numROI
            EXC1_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC1/Time'][()]
            EXC2_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC2/Time'][()]
            EXC1 = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC1/ROI0{TS_ROI}"][()]
            EXC2 = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC2/ROI0{TS_ROI}"][()]
            L = min(len(EXC1), len(EXC2))
            EXC1, EXC2 = EXC1[:L], EXC2[:L]
            EXC = np.column_stack((EXC1, EXC2))
            times = [EXC1_Time[:L], EXC2_Time[:L]]

    # 6) define photometry signals & times
    if samp_rate == 12:
        GCaMP, tdTom = EXC[:,1], EXC[:,2]
        GCaMP_Time, tdTom_Time = times[1], times[0]
    else:  # 20Hz
        GCaMP, tdTom = EXC[:,0], EXC[:,1]
        GCaMP_Time, tdTom_Time = times[0], times[1]

    # 7) (identical) frame‐rate estimation on whichever times were loaded
    FrameRate = []
    for arr in times:
        diffs = np.diff(arr)
        diffs = diffs[diffs>0]
        if diffs.size:
            vals, counts = np.unique(np.round(diffs,6), return_counts=True)
            mode_val = vals[np.argmax(counts)]
            FrameRate.append((1.0/mode_val) if mode_val>0 else np.nan)
        else:
            FrameRate.append(np.nan)

    # 8) detect TTL‐sync pulses
    x = DIO1 / DIO1.max()
    x[0] = 0.9
    a = np.where(x>0.8)[0]; b = np.diff(np.concatenate(([0], a)))
    TTLup = DIO1_Time[a[b>1]]
    a2 = np.where(x<0.1)[0]; b2 = np.diff(np.concatenate(([0], a2)))
    TTLdn = DIO1_Time[a2[b2>1]]

    # 9) build photometry_t
    if T_sync[0,0]==0:
        z0 = np.where(GCaMP_Time>=TTLup[0])[0][0]
        photometry_t = (GCaMP_Time - GCaMP_Time[z0]) * 1000.0
    else:
        offset = TTLup.size - T_sync.shape[0] + 1
        ups2 = TTLup[offset:]
        first_idx = np.where(GCaMP_Time>=ups2[0])[0][0]
        photometry_t = np.empty_like(GCaMP_Time)
        photometry_t[first_idx] = T_sync[0,1]
        dt = 1000.0/samp_rate
        for i in range(first_idx-1, -1, -1):
            photometry_t[i] = photometry_t[i+1] - dt
        for i in range(first_idx+1, len(photometry_t)):
            photometry_t[i] = photometry_t[i-1] + dt


    # 10) map events → frames
    flat = event_times.reshape(-1)
    ev_ph = []
    for t in flat:
        if np.isnan(t):
            ev_ph.append(np.nan)
        else:
            idxs = np.where(photometry_t<=t)[0]
            if idxs.size==0:
                print('event is longer than photometry')
                ev_ph.append(np.nan)
            else:
                ev_ph.append(idxs[-1])

    total = len(ev_ph)
    remainder = total % 5
    if remainder != 0:
        pad = 5 - remainder
        ev_ph.extend([np.nan] * pad)
        total += pad

    n_rows = total // 5
    session_photometry = np.array(ev_ph).reshape(n_rows, 5)

    # 11) save outputs
    # scipy.io.savemat('photometry_time.mat',{
    #     'photometry_t': photometry_t,
    #     'session_photometry': session_photometry
    # })
    # scipy.io.savemat('absolute_timestamps.mat',{
    #     't_door': t_door,
    #     't_enter': t_enter,
    #     't_reward': t_reward,
    #     't_monster': t_monster,
    #     't_beam': t_beam,
    #     't_exit': t_exit,
    #     't_sound': t_sound
    # })
    # scipy.io.savemat('photometry.mat',{
    #     'GCaMP': GCaMP,
    #     'tdTom': tdTom
    # })

    return photometry_t, session_photometry

def process_trace(samp_rate, TS_ROI, mouse, session, mat):
    """
    Combined photometry noise‐adjustment routine.
    
    Parameters
    ----------
    samp_rate : int
    TS_ROI    : int
    mouse     : str
    session   : str
    version   : {'12hz','20hz'}
      - '12hz': analyze_noise_2502_SR_adjust logic (3-channel, separate 60Hz/12Hz filters)
      - '20hz': analyze_noise_2506_SR_adjust_20Hz logic (2-channel, notch-or-lowpass)
    
    Returns
    -------
    GCaMP_zscore : np.ndarray
    """
    R_Greenred = []

    # --- Read photometry raw signals ---
    pattern = re.compile(rf"{mouse}_{session}_.*_0000\.doric$")
    fname = next(fn for fn in os.listdir('.') if pattern.match(fn))
    with h5py.File(fname, 'r') as f:
        if samp_rate == 12:
            # 12: read isos, CAM1_EXC2→GCaMP, CAM2_EXC3→tdTom
            GCaMP = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC2/ROI0{TS_ROI}"][:]
            tdTom = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC3/ROI0{TS_ROI}"][:]
            GCaMP_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC2/Time'][:]
            tdTom_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC3/Time'][:]
        else:
            # 20: read CAM1_EXC1→GCaMP, CAM2_EXC2→tdTom
            GCaMP = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC1/ROI0{TS_ROI}"][:]
            tdTom = f[f"/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC2/ROI0{TS_ROI}"][:]
            GCaMP_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM1_EXC1/Time'][:]
            tdTom_Time = f['/DataAcquisition/BFPD/ROIs/Series0001/CAM2_EXC2/Time'][:]

        TTL = f['/DataAcquisition/BFPD/Signals/Series0001/DigitalIO/DIO1'][:]
        TTL_Time = f['/DataAcquisition/BFPD/Signals/Series0001/DigitalIO/Time'][:]

    L = min(len(GCaMP), len(tdTom))
    GCaMP, tdTom = GCaMP[:L], tdTom[:L]
    GCaMP_Time, tdTom_Time = GCaMP_Time[:L], tdTom_Time[:L]

    # --- Baseline correction ---
    if GCaMP.min() < 0:
        GCaMP -= GCaMP.min()
    if tdTom.min() < 0:
        tdTom -= tdTom.min()

    N = len(GCaMP)
    GCaMP, tdTom = GCaMP[:N], tdTom[:N]

    # --- Load synchronization markers ---
    #mat = scipy.io.loadmat('photometry_time.mat', squeeze_me=True)
    photometry_t       = mat['photometry_t']
    session_photometry = mat['session_photometry']

    # --- Filtering ---
    if samp_rate == 12:
        # 12hz had two separate filters
        if samp_rate == 1000:
            b, a = butter(2, [58/(0.5*samp_rate), 62/(0.5*samp_rate)], btype='bandstop')
            GCaMP = filtfilt(b, a, GCaMP)
            tdTom = filtfilt(b, a, tdTom)
        if samp_rate == 12:
            taps = firwin(5, 1.0/(0.5*samp_rate))
            GCaMP = filtfilt(taps, [1], GCaMP)
            tdTom = filtfilt(taps, [1], tdTom)

    else:
        # 20hz: notch if 1000 else low‐pass
        if samp_rate == 1000:
            b, a = butter(2, [58/(0.5*samp_rate), 62/(0.5*samp_rate)], btype='bandstop')
            GCaMP = filtfilt(b, a, GCaMP)
            tdTom = filtfilt(b, a, tdTom)
        else:
            taps = firwin(5, 1.0/(0.5*samp_rate))
            GCaMP = filtfilt(taps, [1], GCaMP)
            tdTom = filtfilt(taps, [1], tdTom)

    # --- Smoothing (50 ms window) ---
    window = int(round(samp_rate/20.0))
    normG = np.convolve(GCaMP, np.ones(window)/window, mode='same')
    normR = np.convolve(tdTom, np.ones(window)/window, mode='same')

    # --- Remove global decay (100 s median, 50 s buffers) ---
    buf = int(round(50*samp_rate))
    win = int(round(100*samp_rate))

    def running_median(signal):
        ext = np.concatenate([signal[0]*np.ones(buf-1), signal, signal[-1]*np.ones(buf)])
        med = [np.median(ext[i:i+win]) for i in range(0, len(signal), samp_rate)]
        full = np.repeat(med, samp_rate)[:len(signal)]
        return full

    medG = running_median(normG)
    medR = running_median(normR)

    if samp_rate == 12:
        # extra smoothing R‐channel
        medR = np.convolve(medR, np.ones(50)/50, mode='same')
        smallw = max(1, int(round(5*samp_rate/1000.0)))
        medG = np.convolve(medG, np.ones(smallw)/smallw, mode='same')
    else:
        # 20hz uses 20Hz smoothing for G
        smallw = max(1, int(round(5*samp_rate/1000.0)))
        medG = np.convolve(medG, np.ones(smallw)/smallw, mode='same')
        medR = np.convolve(medR, np.ones(50)/50, mode='same')

    normG_div = normG / medG
    normR_div = normR / medR

    # --- Session window (ITI) ---
    # --- Session window (ITI) ---
    ts0 = int(round(session_photometry[0, 0]))

    if samp_rate == 20:
        # ignore NaNs when finding the maximum
        ts1 = int(round(np.nanmax(session_photometry)))
    else:
        # take the last non-NaN in column 4
        col4 = session_photometry[:, 4]
        valid = np.where(~np.isnan(col4))[0]
        if valid.size:
            ts1 = int(round(col4[valid[-1]]))
        else:
            raise ValueError("No valid session_photometry entries in column 4")

    if ts0 > 1:
        ts0 -= 1
        ts1 -= 1
        ts0 = max(1, ts0)
    ts1 = min(ts1, len(GCaMP))

    ITI = np.arange(ts0 - 1, ts1)

    G_ITI = normG_div[ITI]
    R_ITI = normR_div[ITI]
    mG, mR = np.median(G_ITI), np.median(R_ITI)
    G_dFF = G_ITI / mG
    R_dFF = R_ITI / mR

    # --- Downsample and fit ---
    G_ds = G_dFF[::samp_rate]
    R_ds = R_dFF[::samp_rate]


    p2 = np.polyfit(R_ds, G_ds, 1)
    y2 = np.polyval(p2, R_ds)
    Rcorr = np.corrcoef(R_ds, G_ds)[0,1]


    motion = p2[0]*normR_div + p2[1] if Rcorr<0.05 else p2[1]
    G_full = normG_div
    G_sub  = G_full - motion

    meanG = np.mean(G_sub[ITI])
    stdG  = np.std(G_sub[ITI])
    GCaMP_zscore = (G_sub - meanG) / stdG

    #scipy.io.savemat(f'photometry_corrected_{TS_ROI}.mat', {'GCaMP_zscore': GCaMP_zscore})
    return GCaMP_zscore

def pad_session_events(session_name, ev, abs_ts):

    T_door    = ev['T_door']
    T_enter   = ev['T_enter']
    T_reward  = ev['T_reward']
    T_exit    = ev['T_exit']
    T_monster = ev['T_monster']

    t_door    = abs_ts['t_door'].flatten()
    t_enter   = abs_ts['t_enter'].flatten()
    t_reward  = abs_ts['t_reward'].flatten()
    t_exit    = abs_ts['t_exit'].flatten()
    t_monster = abs_ts.get('t_monster', np.array([])).flatten()

    numTrials = T_door.shape[0]

    # helper for padding
    def init_pad():
        return (np.full((numTrials,2), np.nan),
                np.full((numTrials,2), np.nan))

    # T_DOOR
    paddedData_abs, paddedData = init_pad()
    counter = 0
    for i in range(1, T_door.shape[0]+1):
        row = T_door[T_door[:,1] == i]
        if row.size:
            counter += 1
            paddedData_abs[i-1,:] = t_door[counter-1]
            paddedData[i-1,:]     = T_door[counter-1,:]
    T_door_padded     = paddedData
    T_door_padded_abs = paddedData_abs

    # T_ENTER
    paddedData_abs, paddedData = init_pad()
    counter = 0
    for i in range(1, T_door.shape[0]+1):
        row = T_enter[T_enter[:,1] == i]
        if row.size:
            counter += 1
            paddedData_abs[i-1,:] = t_enter[counter-1]
            paddedData[i-1,:]     = T_enter[counter-1,:]
    T_enter_padded     = paddedData
    T_enter_padded_abs = paddedData_abs

    # T_REWARD
    paddedData_abs, paddedData = init_pad()
    counter = 0
    if t_reward.size:
        for i in range(1, T_door.shape[0]+1):
            mask = (T_reward[:,1] == i)
            if np.any(mask):
                counter += 1
                paddedData_abs[i-1,:] = t_reward[counter-1]
                paddedData[i-1,:]     = T_reward[counter-1,:]
    T_reward_padded     = paddedData
    T_reward_padded_abs = paddedData_abs

    # T_EXIT: isolate last exit per trial
    trials = np.unique(T_exit[:,1])
    last_exit_timestamp = np.zeros((trials.size,2))
    for idx, tr in enumerate(trials):
        rows = T_exit[T_exit[:,1]==tr]
        last_exit_timestamp[idx,:] = rows[-1,:]
    T_exit = last_exit_timestamp

    paddedData_abs, paddedData = init_pad()
    counter = 0
    for i in range(1, T_door.shape[0]+1):
        mask = (T_exit[:,1] == i)
        if np.any(mask):
            counter += 1
            paddedData_abs[i-1,:] = t_exit[counter-1]
            paddedData[i-1,:]     = T_exit[counter-1,:]
    T_exit_padded     = paddedData
    T_exit_padded_abs = paddedData_abs

    # T_MONSTER
    paddedData_abs, paddedData = init_pad()
    if 'Monster' in session_name:
        t_mon_slice = t_monster[0:len(T_monster):2]
        T_mon_slice = T_monster[0:len(T_monster):2,:]
        counter = 0
        for i in range(1, T_door.shape[0]+1):
            mask = (T_mon_slice[:,1] == i)
            if np.any(mask):
                counter += 1
                paddedData_abs[i-1,:] = t_mon_slice[counter-1]
                paddedData[i-1,:]     = T_mon_slice[counter-1,:]
    T_monster_padded     = paddedData
    T_monster_padded_abs = paddedData_abs

    return T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs
    # return {
    #     'T_door_padded': T_door_padded,
    #     'T_door_padded_abs': T_door_padded_abs,
    #     'T_enter_padded': T_enter_padded,
    #     'T_enter_padded_abs': T_enter_padded_abs,
    #     'T_reward_padded': T_reward_padded,
    #     'T_reward_padded_abs': T_reward_padded_abs,
    #     'T_exit_padded': T_exit_padded,
    #     'T_exit_padded_abs': T_exit_padded_abs,
    #     'T_monster_padded': T_monster_padded,
    #     'T_monster_padded_abs': T_monster_padded_abs
    # }


def getSessionTime(
    T_door_padded, 
    T_door_padded_abs, 
    T_enter_padded, 
    T_enter_padded_abs, 
    T_reward_padded, 
    T_reward_padded_abs, 
    T_exit_padded, 
    T_exit_padded_abs, 
    T_monster_padded, 
    T_monster_padded_abs
):

    n = T_door_padded_abs.shape[0]
    session_sessiontime = np.column_stack([
        T_door_padded_abs[:, 0],      # col 0
        T_enter_padded[:, 0],         # col 1
        T_monster_padded[:, 0],       # col 2
        T_reward_padded[:, 0],        # col 3
        T_exit_padded[:, 0],          # col 4
        np.ones(n)                    # col 5
    ])

    # ind1: monster or water before arena entrance
    cond1 = ((session_sessiontime[:,2] > 0) & (session_sessiontime[:,1] > session_sessiontime[:,2])) \
            | ((session_sessiontime[:,3] > 0) & (session_sessiontime[:,1] > session_sessiontime[:,3]))
    ind1 = np.where(cond1)[0]
    if ind1.size > 0:
        warnings.warn('monster/water is earlier than arena entrance')
        print('ind1 =', ind1)
        # zero columns 1 through 5 (inclusive) for these rows
        session_sessiontime[ind1, 1:6] = 0

    # ind2: water before monster in a monster trial
    cond2 = (session_sessiontime[:,2] > 0) & (session_sessiontime[:,3] > 0) \
            & (session_sessiontime[:,2] > session_sessiontime[:,3])
    ind2 = np.where(cond2)[0]
    if ind2.size > 0:
        warnings.warn('water is earlier than monster in a monster trial')
        print('ind2 =', ind2)
        # zero columns 1 through 5
        session_sessiontime[ind2, 1:6] = 0

    # ind3: exit before monster or water
    cond3 = ((session_sessiontime[:,2] > 0) & (session_sessiontime[:,2] > session_sessiontime[:,4])) \
            | ((session_sessiontime[:,3] > 0) & (session_sessiontime[:,3] > session_sessiontime[:,4]))
    ind3 = np.where(cond3)[0]
    if ind3.size > 0:
        warnings.warn('exit is earlier than monster/water')
        print('ind3 =', ind3)
        # zero column 5 (the sixth column)
        session_sessiontime[ind3, 5] = 0

    # final recombination: [door_abs, (enter_raw + door_abs), (monster_raw + door_abs),
    #                         (reward_raw + door_abs), (exit_raw + door_abs)]
    door_abs = session_sessiontime[:, 0]
    # take columns 1–4, add door_abs, keep shape (n,4)
    adjusted = session_sessiontime[:, 1:5] + door_abs[:, np.newaxis]
    # stack back into (n,5)
    session_sessiontime = np.column_stack([door_abs, adjusted])

    return session_sessiontime

def getLightSync(videofile):
    threshold=None
    display=False

    cap = cv2.VideoCapture(videofile)
    FPS = int(cap.get(cv2.CAP_PROP_FPS))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {videofile}")
    ret, frame = cap.read()
    if not ret:
        raise IOError("Cannot read first frame.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    frame = np.max(np.dstack([cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY )for i in range(84*60)]), axis=2)
    r = cv2.selectROI("Select LED ROI", frame, showCrosshair=True)
    cv2.destroyWindow("Select LED ROI")
    x, y, w, h = map(int, r)

    intensities = []
    frame_indices = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi_frame = gray[y:y+h, x:x+w]
        mean_val = float(np.mean(roi_frame))
        intensities.append(mean_val)
        frame_indices.append(idx)
        idx += 1

    cap.release()

    intensities = np.array(intensities)

    # Compute threshold if not given
    if threshold is None:
        threshold = (np.min(intensities) + np.max(intensities)) / 2.0

    # Determine on/off states
    states = intensities > threshold

    # Find transitions
    events = []
    prev_state = states[0]
    for i, state in enumerate(states[1:], start=1):
        if state != prev_state:
            evt_type = 'on' if state else 'off'
            events.append((frame_indices[i], evt_type))
            prev_state = state

    on_frames = [frame for frame, state in events if state == 'on']
    plt.plot(states)
    plt.show()

    return on_frames, intensities

def sync_video(
    mouse,
    session_name,
    ev, 
    abs_ts, 
    on_frames, 
    intensities):

    T_sync    = ev['T_sync']
    T_enter   = ev['T_enter']
    T_reward  = ev['T_reward']
    T_monster = ev['T_monster']
    T_sound   = ev['T_sound']
    T_beam    = ev['T_beam']
    T_exit    = ev['T_exit']

    led_measurements = on_frames
    # If T_sync did not properly start at time=0
    if T_sync[0, 0] > 0:
        pre_trial_sync = np.where(T_sync[:, 2] == 0)[0]
        # drop the first len(pre_trial_sync) rows
        T_sync = T_sync[len(pre_trial_sync):, :]
        # drop from led_measurements so it matches the new T_sync length
        led_measurements = on_frames[-T_sync.shape[0]:]

        # update T_sync times to be relative to trial start
        offset = T_sync[0, 0] - T_sync[0, 1]
        T_sync[:, 0] = T_sync[:, 0] - offset

    # account for times when T_sync has two 'first' pulses
    if T_sync.shape[0] >= 2 and T_sync[0, :].mean() == 0 and T_sync[1, :].mean() == 1:
        T_sync = T_sync[1:, :]

    # If led_measurements shorter than T_sync
    if len(led_measurements) < len(T_sync):
        print(f"For mouse {mouse} in session {session_name} led measurements > T_sync")
        start = led_measurements[0]
        # step of 840, length equal to T_sync rows
        led_measurements = start + 840 * np.arange(len(T_sync))
    # If led_measurements longer than T_sync
    if len(led_measurements) > len(T_sync):
        print(f"For mouse {mouse} in session {session_name} led measurements > T_sync")
        start = led_measurements[0]
        led_measurements = start + 840 * np.arange(len(T_sync))

    # Initialize video_time vector
    video_time = np.zeros_like(intensities, dtype=float)

    # Loop through each sync pulse
    n_sync = T_sync.shape[0]
    # precompute median sync interval
    diffs = np.diff(T_sync[:, 0])
    median_sync_interval = np.median(diffs) if diffs.size > 0 else 0.0

    # precompute median LED interval
    if len(led_measurements) > n_sync:
        led_diffs = np.diff(led_measurements[:n_sync])
    else:
        led_diffs = np.diff(led_measurements)
    median_led_interval = np.median(led_diffs) if led_diffs.size > 0 else 1.0

    for i in range(n_sync):
        led_index = int(led_measurements[i])
        sync_timestamp = T_sync[i, 0]

        # compute sync interval for this pulse
        if i < n_sync - 1:
            sync_interval = T_sync[i+1, 0] - sync_timestamp
        else:
            sync_interval = median_sync_interval

        length = video_time.shape[0] - led_index
        video_time[led_index:] = sync_timestamp + np.arange(length) * (sync_interval / median_led_interval)

    # Fix any leading zeros in video_time
    zeros_idx = np.where(video_time == 0)[0]
    if zeros_idx.size > 0:
        max_zero = zeros_idx.max()
        for i in zeros_idx:
            video_time[i] = (
                video_time[led_measurements[0]]
                - ( (max_zero - i) * (sync_interval / median_led_interval) )
            )

    T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
    session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)


    event_t = session_sessiontime.ravel(order = 'F')

    # -- Find the video frame for each event timestamp --
    event_video = []
    for t in event_t:
        if not np.isnan(t):
            # find indices where video_time <= t
            idxs = np.where(video_time <= t)[0]
            if idxs.size == 0:
                print('event is longer than video')
                event_video.append(np.nan)
            else:
                # pick the last such index (zero-based)
                event_video.append(idxs[-1])
        else:
            event_video.append(np.nan)

    # -- Reshape back into (numTrials, 5), matching MATLAB's reshape(event_video, numTrials, 5) --
    numTrials = session_sessiontime.shape[0]
    session_video_frame = np.array(event_video).reshape((numTrials, 5), order='F')

    # -- Zero out entries where the original offsets were zero --
    for col in range(1, 5):
        zero_rows = session_sessiontime[:, col] == 0
        session_video_frame[zero_rows, col] = 0

    return pd.DataFrame(session_video_frame,
                    columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance'])

def sync_video_v2(
    mouse,
    session_name,
    ev, 
    abs_ts, 
    on_frames, 
    intensities):

    T_sync    = ev['T_sync']
    T_enter   = ev['T_enter']
    T_reward  = ev['T_reward']
    T_monster = ev['T_monster']
    T_sound   = ev['T_sound']
    T_beam    = ev['T_beam']
    T_exit    = ev['T_exit']

    T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
    session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

    event_t = session_sessiontime.ravel(order = 'F')

    # -- Find the video frame for each event timestamp --

    event_video = np.ceil((event_t.ravel(order='F')/1000)*84)+on_frames[0] #change if not always 84 fps

    # -- Reshape back into (numTrials, 5), matching MATLAB's reshape(event_video, numTrials, 5) --
    numTrials = session_sessiontime.shape[0]
    session_video_frame = np.array(event_video).reshape((numTrials, 5), order='F')

    # -- Zero out entries where the original offsets were zero --
    for col in range(1, 5):
        zero_rows = session_sessiontime[:, col] == 0
        session_video_frame[zero_rows, col] = 0

    return pd.DataFrame(session_video_frame,
                    columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance'])

def sync_video_manual(
    mouse,
    session_name,
    ev, 
    abs_ts, 
    on_frame,
    fps):

    T_sync    = ev['T_sync']
    T_enter   = ev['T_enter']
    T_reward  = ev['T_reward']
    T_monster = ev['T_monster']
    T_sound   = ev['T_sound']
    T_beam    = ev['T_beam']
    T_exit    = ev['T_exit']

    T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
    session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

    event_t = session_sessiontime.ravel(order = 'F')

    # -- Find the video frame for each event timestamp --

    event_video = np.ceil((event_t.ravel(order='F')/1000)*fps)+on_frame #change if not always 84 fps

    # -- Reshape back into (numTrials, 5), matching MATLAB's reshape(event_video, numTrials, 5) --
    numTrials = session_sessiontime.shape[0]
    session_video_frame = np.array(event_video).reshape((numTrials, 5), order='F')

    # -- Zero out entries where the original offsets were zero --
    for col in range(1, 5):
        zero_rows = session_sessiontime[:, col] == 0
        session_video_frame[zero_rows, col] = 0

    return pd.DataFrame(session_video_frame,
                    columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance'])

def interpolate_dlc_jumps_auto_threshold(df, likelihood_threshold=0.9, std_multiplier=3.0):

    df_interp = df.copy()
    bodyparts = df.columns.get_level_values(0).unique()

    for bp in bodyparts:
        if not {'x', 'y', 'likelihood'}.issubset(df[bp].columns):
            continue  # skip if missing required data

        x = df[bp]['x'].astype(float).values
        y = df[bp]['y'].astype(float).values
        likelihood = df[bp]['likelihood'].astype(float).values

        # Calculate movement
        dx = np.diff(x, prepend=x[0])
        dy = np.diff(y, prepend=y[0])
        movement = np.sqrt(dx**2 + dy**2)

        # Compute adaptive jump threshold
        movement_valid = movement[likelihood >= likelihood_threshold]
        if len(movement_valid) < 2:
            continue
        jump_threshold = np.mean(movement_valid) + std_multiplier * np.std(movement_valid)

        # Identify bad points
        jump_mask = movement > jump_threshold
        bad_mask = (likelihood < likelihood_threshold) | jump_mask

        # Clean and interpolate
        x_clean = x.copy()
        y_clean = y.copy()
        x_clean[bad_mask] = np.nan
        y_clean[bad_mask] = np.nan

        valid = ~np.isnan(x_clean) & ~np.isnan(y_clean)
        if np.sum(valid) < 2:
            continue

        interp_idx = np.arange(len(x))
        fx = interp1d(interp_idx[valid], x_clean[valid], kind='linear', fill_value="extrapolate")
        fy = interp1d(interp_idx[valid], y_clean[valid], kind='linear', fill_value="extrapolate")

        df_interp[(bp, 'x')] = fx(interp_idx)
        df_interp[(bp, 'y')] = fy(interp_idx)

    return df_interp

def getTimeArray(fps, num_samples, event_ix):
    dt = 1 / fps

    # Time of first and last samples relative to zero
    start_time = -event_ix * dt
    end_time = (num_samples - event_ix - 1) * dt

    # Time vector with linspace
    time = np.linspace(start_time, end_time, num_samples)
    
    return time

def getEventLockedDF(
        Folder_Root = 'D:/Uchida Lab Dropbox/Eshaan Iyer', 
        animal_list = ["Chester", "IG62", "IG64", "IG65", "EIVSTS1", "EIVSTS4", "EIVSTS5", "Bumi", "Cosmo", "IG63", "IG67", "IG68", "Timmy", "Wanda"],
        window  = 2):
    
    session_list = ['Reward3', 'Monster_1']
    ref_sheet_folder = os.path.join(Folder_Root, 'Isobel_Melissa', 'Isobel_analysis')
    file_name = ref_sheet_folder+'/session_information2025_monster_allFibers_wFiberLoc'
    sheet_names = ['TSR','TSL','VS']

    masterdf = pd.DataFrame([], columns=['Animal','Session','Time', 'ZScore', 'Region' ,'Event', 'Trial', 'Outcome', 'Monster'])

    for combo in list(itertools.product(animal_list, session_list)):
        animal, session_name = combo[0], combo[1]

        if 'IG' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        elif 'EI' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/Raw/2025_VSTS_Data'
        else:
            samp_rate, numTrials, numROI = 12, 10, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        # fiber locations
        fiber_location = []
        for sheeti in sheet_names:
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            fiber_location.append(sheet.loc[sheet['animal name']==animal].iloc[:, 1].values[0])
        # session folder
        animalfolder = os.path.join(Folder_Root, GCaMP_folder, animal)
        os.chdir(animalfolder)
        foldername = [d for d in os.listdir('.') if d==session_name][0]
        os.chdir(foldername)
        # load events
        files = glob.glob(f"{animal}_{foldername}*")
        filename = [f for f in files if '.' not in f][0]
        ev, abs_ts = read_monster_file(filename, animal, session_name)
        os.chdir('events')
        os.chdir('.')

        T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
        session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

        # photometry
        photometry = [None]*len(sheet_names)
        for i, sheeti in enumerate(sheet_names):
            os.chdir(ref_sheet_folder)
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            cable_n = sheet.loc[sheet['animal name']==animal][session_name].values[0].astype(int)
            os.chdir(animalfolder)
            os.chdir(foldername)
            if cable_n>0:
                phot_t, sess_phot = sync_FP(animal, foldername, cable_n, samp_rate, session_sessiontime, ev, numTrials, numROI)
                z = process_trace(samp_rate, cable_n, animal, foldername, {'photometry_t': phot_t,'session_photometry': sess_phot})

                photometry[i] = {
                    'recording_site': sheeti,
                    'fiber_location': fiber_location[i],
                    'GCaMP_zscore': z,
                    'session_photometry_frame': sess_phot,
                    'photometry_time': phot_t
                }
            else:
                photometry[i] = {}

        frames = window*samp_rate
        target_frames  = window*20
        
        for recording_site in photometry: #go through each fiber 
            if len(recording_site) == 0 :
                continue
            region =  recording_site['recording_site']
            zscore = recording_site['GCaMP_zscore']
            time = recording_site['photometry_time']
            eventdf = pd.DataFrame(recording_site['session_photometry_frame'],
                        columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance'])
            eventdf['Trial'] = np.arange(1,len(eventdf)+1)     
            for trial, events in eventdf.groupby('Trial'): #go though each trial
                fp_reward = 1 if not pd.isna(events.iloc[0]["Reward Delivered"]) else 0
                fp_monster = 1 if not pd.isna(events.iloc[0]["Monster Charge"]) else 0

                for event in events.columns[:-1]: #go through each event 
                    tempdf = pd.DataFrame([], columns=['Animal','Session','Time', 'ZScore', 'Region','Event', 'Trial', 'Outcome', 'Monster'])
                    frame  = events[event].to_numpy()[0]
                    if np.isnan(frame):
                        continue
                    frame = int(frame)
                    
                    if samp_rate == 12:
                        interpolator = interp1d(np.linspace(-2,2,(2*frames)+1), zscore[frame-frames:frame+frames+1], kind='linear')
                        tempdf['ZScore'] = interpolator(np.linspace(-2,2,(2*target_frames)+1))
                    else:
                        tempdf['ZScore'] = zscore[frame-frames:frame+frames+1]
                        
                    tempdf['Time']  = np.linspace(-2,2,(2*target_frames)+1).round(2)
                    tempdf['Animal'], tempdf['Session'],tempdf['Region'], tempdf['Event'],tempdf['Trial'], tempdf['Outcome'], tempdf['Monster'] = animal, session_name, region, event, trial, fp_reward, fp_monster

                    #add extracted events and traces to master df for all animals all trial types 
                    if masterdf.empty:
                        masterdf = tempdf
                    else:
                        masterdf = pd.concat([masterdf,tempdf]) 
        # pd.DataFrame(recording_site['session_photometry_frame'],
        #                 columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance']).to_csv('Events_PhotometryFrames.csv')                
    #pivotmdf = masterdf.pivot_table(index=['Animal', 'Session', 'Trial','Event','Time'],columns='Region', values='ZScore').reset_index()

    return masterdf#, pivotmdf

def getFullTraceDF(
        Folder_Root = 'D:/Uchida Lab Dropbox/Eshaan Iyer', 
        animal_list = ["Chester", "IG62", "IG64", "IG65", "EIVSTS1", "EIVSTS4", "EIVSTS5", "Bumi", "Cosmo", "IG63", "IG67", "IG68", "Timmy", "Wanda"]
        ):
    
    session_list = ['Reward3', 'Monster_1']
    ref_sheet_folder = os.path.join(Folder_Root, 'Isobel_Melissa', 'Isobel_analysis')
    file_name = ref_sheet_folder+'/session_information2025_monster_allFibers_wFiberLoc'
    sheet_names = ['TSR','TSL','VS']

    mdf = pd.DataFrame()

    for combo in list(itertools.product(animal_list, session_list)):
        animal, session_name = combo[0], combo[1]

        if 'IG' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        elif 'EI' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/Raw/2025_VSTS_Data'
        else:
            samp_rate, numTrials, numROI = 12, 10, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        # fiber locations
        fiber_location = []
        for sheeti in sheet_names:
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            fiber_location.append(sheet.loc[sheet['animal name']==animal].iloc[:, 1].values[0])
        # session folder
        animalfolder = os.path.join(Folder_Root, GCaMP_folder, animal)
        os.chdir(animalfolder)
        foldername = [d for d in os.listdir('.') if d==session_name][0]
        os.chdir(foldername)
        # load events
        files = glob.glob(f"{animal}_{foldername}*")
        filename = [f for f in files if '.' not in f][0]
        ev, abs_ts = read_monster_file(filename, animal, session_name)
        os.chdir('events')
        os.chdir('.')

        T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
        session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

        # photometry
        photometry = [None]*len(sheet_names)
        for i, sheeti in enumerate(sheet_names):
            os.chdir(ref_sheet_folder)
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            cable_n = sheet.loc[sheet['animal name']==animal][session_name].values[0].astype(int)
            os.chdir(animalfolder)
            os.chdir(foldername)
            eventdf = pd.read_csv('Events_PhotometryFrames.csv')
            dlc = pd.read_csv(glob.glob('*3000000_transformed.csv')[0], header=[0,1])
            dlc = interpolate_dlc_jumps_auto_threshold(dlc,  likelihood_threshold=0.85, std_multiplier=1.5)
            videodf = pd.read_csv('Events_VideoFrames.csv').astype('Int64')

            nose_x = dlc['nose']['x'].astype(float)
            nose_y = dlc['nose']['y'].astype(float)
            lear_x = dlc['left_ear']['x'].astype(float)
            lear_y = dlc['left_ear']['y'].astype(float)
            rear_x = dlc['right_ear']['x'].astype(float)
            rear_y = dlc['right_ear']['y'].astype(float)
            x = np.mean(np.array([nose_x,lear_x,rear_x]), axis=0)
            y = np.mean(np.array([nose_y,lear_y,rear_y]), axis=0)

            ear_x = np.mean(np.array([lear_x,rear_x]), axis=0)
            ear_y = np.mean(np.array([lear_y,rear_y]), axis=0)

            if cable_n>0:
                phot_t, sess_phot = sync_FP(animal, foldername, cable_n, samp_rate, session_sessiontime, ev, numTrials, numROI)
                z = process_trace(samp_rate, cable_n, animal, foldername, {'photometry_t': phot_t,'session_photometry': sess_phot})

                photometry[i] = {
                    'recording_site': sheeti,
                    'fiber_location': fiber_location[i],
                    'GCaMP_zscore': z,
                    'session_photometry_frame': sess_phot,
                    'photometry_time': phot_t
                }
            else:
                photometry[i] = {}

        for recording_site in photometry: #go through each fiber 
            if len(recording_site) == 0 :
                continue
            region =  recording_site['recording_site']
            zscore = recording_site['GCaMP_zscore']     
            door = np.zeros(len(zscore))
            enter = np.zeros(len(zscore))
            monster = np.zeros(len(zscore))
            reward = np.zeros(len(zscore))
            shelter = np.zeros(len(zscore))

            door[eventdf['Door Open'].dropna().astype(int)] = 1
            enter[eventdf['Arena Entrance'].dropna().astype(int)] = 1
            monster[eventdf['Monster Charge'].dropna().astype(int)] = 1
            reward[eventdf['Reward Delivered'].dropna().astype(int)] = 1
            shelter[eventdf['Shelter Entrance'].dropna().astype(int)] = 1
            time = np.arange(len(zscore))/samp_rate

            target_length = len(zscore)
            xt = resample(x, target_length)
            yt = resample(y, target_length)
            nosext = resample(nose_x, target_length)
            noseyt = resample(nose_y, target_length)
            earxt = resample(ear_x, target_length)
            earyt = resample(ear_y, target_length)

            minidf = pd.DataFrame(np.array([time, zscore, door, enter, monster, reward, shelter, xt,yt, nosext, noseyt, earxt, earyt]).T, 
                                    columns =['Time','Z', 'DoorOpen', 'ArenaEntrance', 'MonsterCharge','RewardDelivered','ShelterEntrance', 'X', 'Y', 'NoseX', 'NoseY', 'EarX', 'EarY'])
            minidf['Animal'], minidf['Session'], minidf['Region'] = animal, session_name, region

            #FOR CROPPING DF, do not use, not compatible with generating residual traces, removing event kernels
            # first_door_idx = minidf.index[minidf['DoorOpen'] == 1][0]
            # last_shelter_idx = minidf.index[minidf['ShelterEntrance'] == 1][-1]
            # start_idx = max(first_door_idx - (samp_rate*5), 0)  # 5 sec before
            # end_idx = min(last_shelter_idx + (samp_rate*5), len(minidf) - 1)  # 5 sec after
            # minidf = minidf.loc[start_idx:end_idx].reset_index(drop=True)

            if mdf.empty:
                mdf = minidf
            else:
                mdf = pd.concat([mdf, minidf])
                
    mdf.rename(columns={'Region': 'Site'}, inplace=True)
    mdf['Region'] = mdf['Site'].str[:2]

    return mdf

def getTrialDF(
        Folder_Root = 'D:/Uchida Lab Dropbox/Eshaan Iyer', 
        animal_list = ["Chester", "IG62", "IG64", "IG65", "EIVSTS1", "EIVSTS4", "EIVSTS5", "Bumi", "Cosmo", "IG63", "IG67", "IG68", "Timmy", "Wanda"]
        ):
    
    session_list = ['Reward3', 'Monster_1']
    ref_sheet_folder = os.path.join(Folder_Root, 'Isobel_Melissa', 'Isobel_analysis')
    file_name = ref_sheet_folder+'/session_information2025_monster_allFibers_wFiberLoc'
    sheet_names = ['TSR','TSL','VS']
    mdf = pd.DataFrame()

    for combo in list(itertools.product(animal_list, session_list)):
        animal, session_name = combo[0], combo[1]

        if 'IG' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        elif 'EI' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/Raw/2025_VSTS_Data'
        else:
            samp_rate, numTrials, numROI = 12, 10, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        # fiber locations
        fiber_location = []
        for sheeti in sheet_names:
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            fiber_location.append(sheet.loc[sheet['animal name']==animal].iloc[:, 1].values[0])
        # session folder
        animalfolder = os.path.join(Folder_Root, GCaMP_folder, animal)
        os.chdir(animalfolder)
        foldername = [d for d in os.listdir('.') if d==session_name][0]
        os.chdir(foldername)
        # load events
        files = glob.glob(f"{animal}_{foldername}*")
        filename = [f for f in files if '.' not in f][0]
        ev, abs_ts = read_monster_file(filename, animal, session_name)
        os.chdir('events')
        os.chdir('.')

        T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
        session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

        # photometry
        photometry = [None]*len(sheet_names)
        for i, sheeti in enumerate(sheet_names):
            os.chdir(ref_sheet_folder)
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            cable_n = sheet.loc[sheet['animal name']==animal][session_name].values[0].astype(int)
            os.chdir(animalfolder)
            os.chdir(foldername)
            eventdf = pd.read_csv('Events_PhotometryFrames.csv')
            dlc = pd.read_csv(glob.glob('*3000000_transformed.csv')[0], header=[0,1])
            dlc = interpolate_dlc_jumps_auto_threshold(dlc,  likelihood_threshold=0.85, std_multiplier=1.5)
            videodf = pd.read_csv('Events_VideoFrames.csv').astype('Int64')

            nose_x = dlc['nose']['x'].astype(float)
            nose_y = dlc['nose']['y'].astype(float)
            lear_x = dlc['left_ear']['x'].astype(float)
            lear_y = dlc['left_ear']['y'].astype(float)
            rear_x = dlc['right_ear']['x'].astype(float)
            rear_y = dlc['right_ear']['y'].astype(float)
            x = np.mean(np.array([nose_x,lear_x,rear_x]), axis=0)
            y = np.mean(np.array([nose_y,lear_y,rear_y]), axis=0)

            ear_x = np.mean(np.array([lear_x,rear_x]), axis=0)
            ear_y = np.mean(np.array([lear_y,rear_y]), axis=0)

            if cable_n>0:
                phot_t, sess_phot = sync_FP(animal, foldername, cable_n, samp_rate, session_sessiontime, ev, numTrials, numROI)
                z = process_trace(samp_rate, cable_n, animal, foldername, {'photometry_t': phot_t,'session_photometry': sess_phot})

                photometry[i] = {
                    'recording_site': sheeti,
                    'fiber_location': fiber_location[i],
                    'GCaMP_zscore': z,
                    'session_photometry_frame': sess_phot,
                    'photometry_time': phot_t
                }
            else:
                photometry[i] = {}

        for recording_site in photometry: #go through each fiber 
            if len(recording_site) == 0 :
                continue
            region =  recording_site['recording_site']
            zscore = recording_site['GCaMP_zscore']     

            for trial, events in eventdf.astype('Int64').iterrows(): #go though each trial
                fp_enter = events['Arena Entrance']
                fp_reward = events['Reward Delivered']
                fp_monster = events['Monster Charge']
                fp_exit = events['Shelter Entrance']

                video_enter = videodf.iloc[trial]['Arena Entrance']
                video_reward = videodf.iloc[trial]['Reward Delivered']
                video_monster = videodf.iloc[trial]['Monster Charge']
                video_exit = videodf.iloc[trial]['Shelter Entrance']

                if (pd.isna(fp_enter)) or (pd.isna(fp_exit)):
                    continue 

                zt = zscore[fp_enter:fp_exit]
                xt = x[video_enter:video_exit]
                yt = y[video_enter:video_exit] * -1

                nosext = nose_x[video_enter:video_exit]
                noseyt = nose_y[video_enter:video_exit] * -1
                earxt = ear_x[video_enter:video_exit]
                earyt = ear_y[video_enter:video_exit] * -1

                target_length = len(zt)
                xt = resample(xt, target_length)
                yt = resample(yt, target_length)
                nosext = resample(nosext, target_length)
                noseyt = resample(noseyt, target_length)
                earxt = resample(earxt, target_length)
                earyt = resample(earyt, target_length)

                minidf = pd.DataFrame(np.array([xt,yt,zt, nosext, noseyt, earxt, earyt]).T, columns =['X','Y','Z', 'NoseX', 'NoseY', 'EarX', 'EarY'])
                minidf['Animal'], minidf['Session'], minidf['Trial'], minidf['Region'] = animal, session_name, trial+1, region
                minidf['Time to Shelter'] = np.linspace((len(zt)/-samp_rate), 0, num=len(zt))
                if pd.isna(fp_monster):
                    minidf['Time to Monster'] = np.nan
                else:  
                    minidf['Time to Monster'] = getTimeArray(samp_rate,len(zt),fp_monster-fp_enter)
                if pd.isna(fp_reward):
                    minidf['Time to Reward'] = np.nan
                else:
                    minidf['Time to Reward'] = getTimeArray(samp_rate,len(zt),fp_reward-fp_enter)

                if mdf.empty:
                    mdf = minidf
                else:
                    mdf = pd.concat([mdf, minidf])

    #Heading to reward
    mdf['hx'] = mdf['NoseX'] - mdf['EarX']
    mdf['hy'] = mdf['NoseY'] - mdf['EarY']
    mdf['rx'] = 40 - mdf['NoseX']
    mdf['ry'] = 0 - mdf['NoseY']
    mdf['dot'] = mdf['hx'] * mdf['rx'] + mdf['hy'] * mdf['ry']
    mdf['det'] = mdf['hx'] * mdf['ry'] - mdf['hy'] * mdf['rx']
    mdf['heading_relative_to_reward'] = np.degrees(np.arctan2(mdf['det'], mdf['dot']))

    #Heading to Monster
    mdf['hx'] = mdf['NoseX'] - mdf['EarX']
    mdf['hy'] = mdf['NoseY'] - mdf['EarY']
    mdf['rx'] = 48 - mdf['NoseX']
    mdf['ry'] = 0 - mdf['NoseY']
    mdf['dot'] = mdf['hx'] * mdf['rx'] + mdf['hy'] * mdf['ry']
    mdf['det'] = mdf['hx'] * mdf['ry'] - mdf['hy'] * mdf['rx']
    mdf['heading_relative_to_monster'] = np.degrees(np.arctan2(mdf['det'], mdf['dot']))

    #Heading to Shelter
    mdf['hx'] = mdf['NoseX'] - mdf['EarX']
    mdf['hy'] = mdf['NoseY'] - mdf['EarY']
    mdf['rx'] = 0 - mdf['NoseX']
    mdf['ry'] = 0 - mdf['NoseY']
    mdf['dot'] = mdf['hx'] * mdf['rx'] + mdf['hy'] * mdf['ry']
    mdf['det'] = mdf['hx'] * mdf['ry'] - mdf['hy'] * mdf['rx']
    mdf['heading_relative_to_shelter'] = np.degrees(np.arctan2(mdf['det'], mdf['dot']))

    mdf['dt'] = np.where(
        mdf['Animal'].str.startswith(('EI','IG')),
        1/20,
        1/12
    )

    mdf['vx'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['X'].diff() / mdf['dt']
    mdf['vy'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['Y'].diff() /mdf['dt']
    mdf['ax'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['vx'].diff() / mdf['dt']
    mdf['ay'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['vy'].diff() / mdf['dt']
    mdf['speed'] = np.sqrt(mdf['vx']**2 + mdf['vy']**2)
    mdf['velocity'] = np.sign(mdf['vx'])*mdf['speed']
    mdf['Distance to Spout'] = (((mdf['X'] - 40)**2 + (mdf['Y'] - 0)**2)**0.5)
    mdf['Distance to Monster'] = (((mdf['X'] - 48)**2 + (mdf['Y'] - 0)**2)**0.5)
    mdf['Distance to Shelter'] = ((mdf['X']**2 + mdf['Y']**2)**0.5)
    mdf['acceleration'] = mdf['speed'].diff() / mdf['dt']
    #mdf['acceleration'] = np.sqrt(mdf['ax']**2 + mdf['ay']**2)
    #mdf['signed acceleration'] = np.sign(mdf['ax'])*mdf['acceleration']
    #mdf['signed acceleration'] = np.sign(mdf['vx'])*np.sign(mdf['ax'])*mdf['acceleration']
    mdf['X_rel'] = mdf['X'] - 40
    mdf['Y_rel'] = mdf['Y']

    # 2. Velocity vector
    mdf['vx'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['X'].diff() / mdf['dt']
    mdf['vy'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['Y'].diff() / mdf['dt']

    # 3. Compute magnitude of r
    mdf['r_mag'] = np.sqrt(mdf['X_rel']**2 + mdf['Y_rel']**2)

    # 4. Compute radial velocity: (r ⋅ v) / |r|
    mdf['v_reward_radial'] = (mdf['X_rel'] * mdf['vx'] + mdf['Y_rel'] * mdf['vy']) / mdf['r_mag']
    mdf['v_reward_lateral'] = (-mdf['Y_rel'] * mdf['vx'] + mdf['X_rel'] * mdf['vy']) /mdf['r_mag']

    # unit vector from spout → animal
    # (you already have X_rel, Y_rel and r_mag = sqrt(X_rel^2 + Y_rel^2))
    eps = 1e-9  # avoid divide-by-zero near the spout
    rhat_x = mdf['X_rel'] / (mdf['r_mag'] + eps)
    rhat_y = mdf['Y_rel'] / (mdf['r_mag'] + eps)

    # radial acceleration = projection of a onto r
    mdf['a_reward_radial'] = (mdf['ax']*mdf['X_rel'] + mdf['ay']*mdf['Y_rel']) / mdf['r_mag']

    # 2. Position vector r = (X, Y) relative to (0, 0)
    mdf['r_mag'] = np.sqrt(mdf['X']**2 + mdf['Y']**2)

    # 3. Radial velocity relative to (0, 0)
    mdf['v_shelter_radial'] = (mdf['X'] * mdf['vx'] + mdf['Y'] * mdf['vy']) / mdf['r_mag']
    mdf['v_shelter_lateral'] = (-mdf['Y'] * mdf['vx'] + mdf['X'] * mdf['vy']) / mdf['r_mag']

    return mdf

def _sec2fr(sec, fps, odd=False):
    n = max(1, int(round(sec * fps)))
    if odd and n % 2 == 0:
        n += 1
    return n

def detect_turns(
    df: pd.DataFrame,
    centroid_cols    = ('EarX','EarY'),
    nose_cols        = ('NoseX','NoseY'),
    fps              = 20.0,
    # —— timing parameters (all in seconds) ——
    median_win_s     = 0.55,    # for smoothing heading
    sweep_win_s      = 0.5,    # for percentile sweep
    gap_max_s        = 0.15,    # to close small gaps in bouts
    min_bout_s       = 0.15,    # minimum bout duration
    # —— angular thresholds ——
    sweep_thresh_deg = 90,    # local heading sweep needed
    min_total_deg    = 45.0     # net heading change in a bout
) -> pd.DataFrame:
    """
    Detects turns from centroid & nose positions only.
    Returns a copy of df with two new columns:
      - Heading_body : unwrapped, median-filtered heading in degrees
      - Turns        : -1=left/CCW, +1=right/CW, 0=no turn
    """
    g = df.copy()

    if 'IG' in g['Animal'].values[0]:
        fps = 20
    elif 'EI' in g['Animal'].values[0]:
        fps = 20
    else:
        fps = 12

    #convert windows to frame counts
    k_med    = _sec2fr(median_win_s, fps, odd=True)
    k_sweep  = _sec2fr(sweep_win_s,  fps)
    gap_max  = _sec2fr(gap_max_s,    fps)
    min_bout = _sec2fr(min_bout_s,   fps)

    #compute raw heading from nose to ear
    cx, cy = g[centroid_cols[0]].to_numpy(), g[centroid_cols[1]].to_numpy()
    nx, ny = g[nose_cols[0]].to_numpy(),     g[nose_cols[1]].to_numpy()

    cx = medfilt(cx, kernel_size=fps-1)
    cy = medfilt(cy, kernel_size=fps-1)
    nx = medfilt(nx, kernel_size=fps-1)
    ny = medfilt(ny, kernel_size=fps-1)

    raw_heading = np.rad2deg(np.arctan2(ny - cy, nx - cx))  # (−180,180]

    #unwrap & median-filter
    heading = np.rad2deg(np.unwrap(np.deg2rad(raw_heading)))
    heading = medfilt(heading, kernel_size=k_med)
    g["Heading_body"] = heading

    #candidate frames by percentile sweep, normalize to degree change/sec
    sweep = (percentile_filter(heading, 90, size=k_sweep)
           - percentile_filter(heading, 10, size=k_sweep)) / (k_sweep / fps)

    #identify turns where movement is at least 60 degrees/sec
    candidate = sweep > sweep_thresh_deg

    #for troubleshooting 
    #g["sweep"] = sweep

    # 5) close tiny gaps
    if gap_max > 0:
        candidate = binary_closing(candidate,
                                   structure=np.ones(gap_max+1, dtype=bool))

    # 6) label contiguous bouts
    lbl, n_lbl = label(candidate)
    turns = np.zeros_like(heading, dtype=int)

    # 7) decide direction once per bout
    for bout_id in range(1, n_lbl+1):
        idx = np.where(lbl == bout_id)[0]
        if len(idx) < min_bout:
            continue
        delta = heading[idx[-1]] - heading[idx[0]]
        if abs(delta) < min_total_deg:
            continue
        turns[idx] = 1 if delta > 0 else -1

    turns = (g['X'] > 0) * turns

    #-1 is right (CW) and 1 is left (CCW)
    g["Turn"] = turns
    return g

def getFullResidualTraceDF(
        Folder_Root = 'D:/Uchida Lab Dropbox/Eshaan Iyer',
        animal_list = ["Chester", "IG62", "IG64", "IG65", "EIVSTS1", "EIVSTS4", "EIVSTS5", "Bumi", "Cosmo", "IG63", "IG67", "IG68", "Timmy", "Wanda"],
        n_bases=20,
        t_win=(0,2),
        event_names=('RewardDelivered',)):
    """Full-session trace per animal x session x site, as getFullTraceDF returns it,
    with Z replaced by the residual after removing the event kernels.
    The original z-score is kept as Z_raw."""

    fulldf = getFullTraceDF(Folder_Root=Folder_Root, animal_list=animal_list)

    out = []
    for (animal, session_name, site), sitedf in fulldf.groupby(['Animal', 'Session', 'Site'], sort=False):
        sitedf = sitedf.sort_values('Time').reset_index(drop=True)

        #get the residual photometry trace, removing reward, door, monster, etc.
        design, info = build_design_matrix(sitedf, n_bases=n_bases, t_win=t_win, event_names=event_names)
        evs = info["event_names"]; K = len(info["basis_names"])
        kernel_terms = [f"{ev}_b{k}" for ev in evs for k in range(1, K+1)]
        kernel_sum   = " + ".join(kernel_terms)
        # fixed-effects only (no random effects; no Session term)
        formula_sub = f"Z ~ ({kernel_sum})"
        fit_sub = fit_lmer(formula_sub, design)  # auto-dispatches to lm() here
        resid = np.asarray(fit_sub['resid'], dtype=float)

        if len(resid) != len(sitedf):
            raise ValueError(f"{animal} {session_name} {site}: {len(resid)} residuals for "
                             f"{len(sitedf)} samples (missing Z values?)")

        sitedf['Z_raw'] = sitedf['Z']
        sitedf['Z'] = resid
        out.append(sitedf)

    return pd.concat(out, ignore_index=True)

def getResidualTrialDF(
        Folder_Root = 'D:/Uchida Lab Dropbox/Eshaan Iyer', 
        animal_list = ["Chester", "IG62", "IG64", "IG65", "EIVSTS1", "EIVSTS4", "EIVSTS5", "Bumi", "Cosmo", "IG63", "IG67", "IG68", "Timmy", "Wanda"],
        n_bases=20,
        t_win=(0,2),
        event_names=('RewardDelivered',)):
    
    session_list = ['Reward3', 'Monster_1']
    ref_sheet_folder = os.path.join(Folder_Root, 'Isobel_Melissa', 'Isobel_analysis')
    file_name = ref_sheet_folder+'/session_information2025_monster_allFibers_wFiberLoc'
    sheet_names = ['TSR','TSL','VS']
    mdf = pd.DataFrame()

    for combo in list(itertools.product(animal_list, session_list)):
        animal, session_name = combo[0], combo[1]

        if 'IG' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        elif 'EI' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/Raw/2025_VSTS_Data'
        else:
            samp_rate, numTrials, numROI = 12, 10, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        # fiber locations
        fiber_location = []
        for sheeti in sheet_names:
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            fiber_location.append(sheet.loc[sheet['animal name']==animal].iloc[:, 1].values[0])
        # session folder
        animalfolder = os.path.join(Folder_Root, GCaMP_folder, animal)
        os.chdir(animalfolder)
        foldername = [d for d in os.listdir('.') if d==session_name][0]
        os.chdir(foldername)
        # load events
        files = glob.glob(f"{animal}_{foldername}*")
        filename = [f for f in files if '.' not in f][0]
        ev, abs_ts = read_monster_file(filename, animal, session_name)
        os.chdir('events')
        os.chdir('.')

        T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
        session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

        # photometry
        photometry = [None]*len(sheet_names)
        for i, sheeti in enumerate(sheet_names):
            os.chdir(ref_sheet_folder)
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            cable_n = sheet.loc[sheet['animal name']==animal][session_name].values[0].astype(int)
            os.chdir(animalfolder)
            os.chdir(foldername)
            eventdf = pd.read_csv('Events_PhotometryFrames.csv')
            dlc = pd.read_csv(glob.glob('*3000000_transformed.csv')[0], header=[0,1])
            dlc = interpolate_dlc_jumps_auto_threshold(dlc,  likelihood_threshold=0.85, std_multiplier=1.5)
            videodf = pd.read_csv('Events_VideoFrames.csv').astype('Int64')

            nose_x = dlc['nose']['x'].astype(float)
            nose_y = dlc['nose']['y'].astype(float)
            lear_x = dlc['left_ear']['x'].astype(float)
            lear_y = dlc['left_ear']['y'].astype(float)
            rear_x = dlc['right_ear']['x'].astype(float)
            rear_y = dlc['right_ear']['y'].astype(float)
            x = np.mean(np.array([nose_x,lear_x,rear_x]), axis=0)
            y = np.mean(np.array([nose_y,lear_y,rear_y]), axis=0)

            ear_x = np.mean(np.array([lear_x,rear_x]), axis=0)
            ear_y = np.mean(np.array([lear_y,rear_y]), axis=0)

            if cable_n>0:
                phot_t, sess_phot = sync_FP(animal, foldername, cable_n, samp_rate, session_sessiontime, ev, numTrials, numROI)
                z = process_trace(samp_rate, cable_n, animal, foldername, {'photometry_t': phot_t,'session_photometry': sess_phot})

                photometry[i] = {
                    'recording_site': sheeti,
                    'fiber_location': fiber_location[i],
                    'GCaMP_zscore': z,
                    'session_photometry_frame': sess_phot,
                    'photometry_time': phot_t
                }
            else:
                photometry[i] = {}

        fulldf = getFullTraceDF(animal_list=[animal])
        fulldf = fulldf[fulldf['Session']==session_name]
        for recording_site in photometry: #go through each fiber 
            if len(recording_site) == 0 :
                continue
            region =  recording_site['recording_site']
            zscore = recording_site['GCaMP_zscore']

            #get the residual photometry trace, removing reward, door, monster, etc.
            sitedf = fulldf[fulldf['Site']==region]
            design, info = build_design_matrix(sitedf, n_bases=n_bases, t_win=t_win, event_names=event_names)
            evs = info["event_names"]; K = len(info["basis_names"])
            kernel_terms = [f"{ev}_b{k}" for ev in evs for k in range(1, K+1)]
            kernel_sum   = " + ".join(kernel_terms)
            # fixed-effects only (no random effects; no Session term)
            formula_sub = f"Z ~ ({kernel_sum})"
            fit_sub = fit_lmer(formula_sub, design)  # auto-dispatches to lm() here
            zscore = fit_sub['resid']# try and calculate residuals manually
            
            for trial, events in eventdf.astype('Int64').iterrows(): #go though each trial
                fp_enter = events['Arena Entrance']
                fp_reward = events['Reward Delivered']
                fp_monster = events['Monster Charge']
                fp_exit = events['Shelter Entrance']

                video_enter = videodf.iloc[trial]['Arena Entrance']
                video_reward = videodf.iloc[trial]['Reward Delivered']
                video_monster = videodf.iloc[trial]['Monster Charge']
                video_exit = videodf.iloc[trial]['Shelter Entrance']

                if (pd.isna(fp_enter)) or (pd.isna(fp_exit)):
                    continue 

                zt = zscore[fp_enter:fp_exit]
                xt = x[video_enter:video_exit]
                yt = y[video_enter:video_exit] * -1

                nosext = nose_x[video_enter:video_exit]
                noseyt = nose_y[video_enter:video_exit] * -1
                earxt = ear_x[video_enter:video_exit]
                earyt = ear_y[video_enter:video_exit] * -1

                target_length = len(zt)
                xt = resample(xt, target_length)
                yt = resample(yt, target_length)
                nosext = resample(nosext, target_length)
                noseyt = resample(noseyt, target_length)
                earxt = resample(earxt, target_length)
                earyt = resample(earyt, target_length)

                minidf = pd.DataFrame(np.array([xt,yt,zt, nosext, noseyt, earxt, earyt]).T, columns =['X','Y','Z', 'NoseX', 'NoseY', 'EarX', 'EarY'])
                minidf['Animal'], minidf['Session'], minidf['Trial'], minidf['Region'] = animal, session_name, trial+1, region
                minidf['Time to Shelter'] = np.linspace((len(zt)/-samp_rate), 0, num=len(zt))
                if pd.isna(fp_monster):
                    minidf['Time to Monster'] = np.nan
                else:  
                    minidf['Time to Monster'] = getTimeArray(samp_rate,len(zt),fp_monster-fp_enter)
                if pd.isna(fp_reward):
                    minidf['Time to Reward'] = np.nan
                else:
                    minidf['Time to Reward'] = getTimeArray(samp_rate,len(zt),fp_reward-fp_enter)

                if mdf.empty:
                    mdf = minidf
                else:
                    mdf = pd.concat([mdf, minidf])

    #Heading to reward
    mdf['hx'] = mdf['NoseX'] - mdf['EarX']
    mdf['hy'] = mdf['NoseY'] - mdf['EarY']
    mdf['rx'] = 40 - mdf['NoseX']
    mdf['ry'] = 0 - mdf['NoseY']
    mdf['dot'] = mdf['hx'] * mdf['rx'] + mdf['hy'] * mdf['ry']
    mdf['det'] = mdf['hx'] * mdf['ry'] - mdf['hy'] * mdf['rx']
    mdf['heading_relative_to_reward'] = np.degrees(np.arctan2(mdf['det'], mdf['dot']))

    #Heading to Monster
    mdf['hx'] = mdf['NoseX'] - mdf['EarX']
    mdf['hy'] = mdf['NoseY'] - mdf['EarY']
    mdf['rx'] = 48 - mdf['NoseX']
    mdf['ry'] = 0 - mdf['NoseY']
    mdf['dot'] = mdf['hx'] * mdf['rx'] + mdf['hy'] * mdf['ry']
    mdf['det'] = mdf['hx'] * mdf['ry'] - mdf['hy'] * mdf['rx']
    mdf['heading_relative_to_monster'] = np.degrees(np.arctan2(mdf['det'], mdf['dot']))

    #Heading to Shelter
    mdf['hx'] = mdf['NoseX'] - mdf['EarX']
    mdf['hy'] = mdf['NoseY'] - mdf['EarY']
    mdf['rx'] = 0 - mdf['NoseX']
    mdf['ry'] = 0 - mdf['NoseY']
    mdf['dot'] = mdf['hx'] * mdf['rx'] + mdf['hy'] * mdf['ry']
    mdf['det'] = mdf['hx'] * mdf['ry'] - mdf['hy'] * mdf['rx']
    mdf['heading_relative_to_shelter'] = np.degrees(np.arctan2(mdf['det'], mdf['dot']))

    mdf['dt'] = np.where(
        mdf['Animal'].str.startswith(('EI','IG')),
        1/20,
        1/12
    )

    mdf['vx'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['X'].diff() / mdf['dt']
    mdf['vy'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['Y'].diff() /mdf['dt']
    mdf['ax'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['vx'].diff() / mdf['dt']
    mdf['ay'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['vy'].diff() / mdf['dt']
    mdf['speed'] = np.sqrt(mdf['vx']**2 + mdf['vy']**2)
    mdf['velocity'] = np.sign(mdf['vx'])*mdf['speed']
    mdf['Distance to Spout'] = (((mdf['X'] - 40)**2 + (mdf['Y'] - 0)**2)**0.5)
    mdf['Distance to Monster'] = (((mdf['X'] - 48)**2 + (mdf['Y'] - 0)**2)**0.5)
    mdf['Distance to Shelter'] = ((mdf['X']**2 + mdf['Y']**2)**0.5)
    mdf['acceleration'] = mdf['speed'].diff() / mdf['dt']
    #mdf['acceleration'] = np.sqrt(mdf['ax']**2 + mdf['ay']**2)
    #mdf['signed acceleration'] = np.sign(mdf['ax'])*mdf['acceleration']
    #mdf['signed acceleration'] = np.sign(mdf['vx'])*np.sign(mdf['ax'])*mdf['acceleration']
    mdf['X_rel'] = mdf['X'] - 40
    mdf['Y_rel'] = mdf['Y']

    # 2. Velocity vector
    mdf['vx'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['X'].diff() / mdf['dt']
    mdf['vy'] = mdf.groupby(['Animal', 'Session', 'Trial','Region'])['Y'].diff() / mdf['dt']

    # 3. Compute magnitude of r
    mdf['r_mag'] = np.sqrt(mdf['X_rel']**2 + mdf['Y_rel']**2)

    # 4. Compute radial velocity: (r ⋅ v) / |r|
    mdf['v_reward_radial'] = (mdf['X_rel'] * mdf['vx'] + mdf['Y_rel'] * mdf['vy']) / mdf['r_mag']
    mdf['v_reward_lateral'] = (-mdf['Y_rel'] * mdf['vx'] + mdf['X_rel'] * mdf['vy']) /mdf['r_mag']

    # unit vector from spout → animal
    # (you already have X_rel, Y_rel and r_mag = sqrt(X_rel^2 + Y_rel^2))
    eps = 1e-9  # avoid divide-by-zero near the spout
    rhat_x = mdf['X_rel'] / (mdf['r_mag'] + eps)
    rhat_y = mdf['Y_rel'] / (mdf['r_mag'] + eps)

    # radial acceleration = projection of a onto r
    mdf['a_reward_radial'] = (mdf['ax']*mdf['X_rel'] + mdf['ay']*mdf['Y_rel']) / mdf['r_mag']

    # 2. Position vector r = (X, Y) relative to (0, 0)
    mdf['r_mag'] = np.sqrt(mdf['X']**2 + mdf['Y']**2)

    # 3. Radial velocity relative to (0, 0)
    mdf['v_shelter_radial'] = (mdf['X'] * mdf['vx'] + mdf['Y'] * mdf['vy']) / mdf['r_mag']
    mdf['v_shelter_lateral'] = (-mdf['Y'] * mdf['vx'] + mdf['X'] * mdf['vy']) / mdf['r_mag']

    return mdf

def getResidualEventLockedDF(
        Folder_Root = 'D:/Uchida Lab Dropbox/Eshaan Iyer', 
        animal_list = ["Chester", "IG62", "IG64", "IG65", "EIVSTS1", "EIVSTS4", "EIVSTS5", "Bumi", "Cosmo", "IG63", "IG67", "IG68", "Timmy", "Wanda"],
        window  = 2, 
        n_bases=20,
        t_win=(0,2),
        event_names=( 'RewardDelivered', )):
    
    session_list = ['Reward3', 'Monster_1']
    ref_sheet_folder = os.path.join(Folder_Root, 'Isobel_Melissa', 'Isobel_analysis')
    file_name = ref_sheet_folder+'/session_information2025_monster_allFibers_wFiberLoc'
    sheet_names = ['TSR','TSL','VS']

    masterdf = pd.DataFrame([], columns=['Animal','Session','Time', 'ZScore', 'Region' ,'Event', 'Trial', 'Outcome', 'Monster'])

    for combo in list(itertools.product(animal_list, session_list)):
        animal, session_name = combo[0], combo[1]

        if 'IG' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        elif 'EI' in animal:
            samp_rate, numTrials, numROI = 20, 30, 3
            GCaMP_folder = 'Isobel_Eshaan/Raw/2025_VSTS_Data'
        else:
            samp_rate, numTrials, numROI = 12, 10, 3
            GCaMP_folder = 'Isobel_Eshaan/2024_VSTS_Data'
        # fiber locations
        fiber_location = []
        for sheeti in sheet_names:
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            fiber_location.append(sheet.loc[sheet['animal name']==animal].iloc[:, 1].values[0])
        # session folder
        animalfolder = os.path.join(Folder_Root, GCaMP_folder, animal)
        os.chdir(animalfolder)
        foldername = [d for d in os.listdir('.') if d==session_name][0]
        os.chdir(foldername)
        # load events
        files = glob.glob(f"{animal}_{foldername}*")
        filename = [f for f in files if '.' not in f][0]
        ev, abs_ts = read_monster_file(filename, animal, session_name)
        os.chdir('events')
        os.chdir('.')

        T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs = pad_session_events(session_name, ev, abs_ts)
        session_sessiontime = getSessionTime(T_door_padded, T_door_padded_abs, T_enter_padded, T_enter_padded_abs, T_reward_padded, T_reward_padded_abs, T_exit_padded, T_exit_padded_abs, T_monster_padded, T_monster_padded_abs)

        # photometry
        photometry = [None]*len(sheet_names)
        for i, sheeti in enumerate(sheet_names):
            os.chdir(ref_sheet_folder)
            sheet = pd.read_excel(f'{file_name}.xlsx', sheet_name=sheeti)
            cable_n = sheet.loc[sheet['animal name']==animal][session_name].values[0].astype(int)
            os.chdir(animalfolder)
            os.chdir(foldername)
            if cable_n>0:
                phot_t, sess_phot = sync_FP(animal, foldername, cable_n, samp_rate, session_sessiontime, ev, numTrials, numROI)
                z = process_trace(samp_rate, cable_n, animal, foldername, {'photometry_t': phot_t,'session_photometry': sess_phot})

                photometry[i] = {
                    'recording_site': sheeti,
                    'fiber_location': fiber_location[i],
                    'GCaMP_zscore': z,
                    'session_photometry_frame': sess_phot,
                    'photometry_time': phot_t
                }
            else:
                photometry[i] = {}

        frames = window*samp_rate
        target_frames  = window*20
        fulldf = getFullTraceDF(animal_list=[animal])
        fulldf = fulldf[fulldf['Session']==session_name]
        for recording_site in photometry: #go through each fiber 
            if len(recording_site) == 0 :
                continue
            region =  recording_site['recording_site']
            zscore = recording_site['GCaMP_zscore']

            region =  recording_site['recording_site']
            zscore = recording_site['GCaMP_zscore']

            #get the residual photometry trace, removing reward, door, monster, etc.
            sitedf = fulldf[fulldf['Site']==region]
            design, info = build_design_matrix(sitedf, n_bases=n_bases, t_win=t_win, event_names=event_names)
            evs = info["event_names"]; K = len(info["basis_names"])
            kernel_terms = [f"{ev}_b{k}" for ev in evs for k in range(1, K+1)]
            kernel_sum   = " + ".join(kernel_terms)
            # fixed-effects only (no random effects; no Session term)
            formula_sub = f"Z ~ ({kernel_sum})"
            fit_sub = fit_lmer(formula_sub, design)  # auto-dispatches to lm() here
            zscore = fit_sub['resid']# try and calculate residuals manually

            time = recording_site['photometry_time']
            eventdf = pd.DataFrame(recording_site['session_photometry_frame'],
                        columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance'])
            eventdf['Trial'] = np.arange(1,len(eventdf)+1)     
            for trial, events in eventdf.groupby('Trial'): #go though each trial
                fp_reward = 1 if not pd.isna(events.iloc[0]["Reward Delivered"]) else 0
                fp_monster = 1 if not pd.isna(events.iloc[0]["Monster Charge"]) else 0

                for event in events.columns[:-1]: #go through each event 
                    tempdf = pd.DataFrame([], columns=['Animal','Session','Time', 'ZScore', 'Region','Event', 'Trial', 'Outcome', 'Monster'])
                    frame  = events[event].to_numpy()[0]
                    if np.isnan(frame):
                        continue
                    frame = int(frame)
                    
                    if samp_rate == 12:
                        interpolator = interp1d(np.linspace(-2,2,(2*frames)+1), zscore[frame-frames:frame+frames+1], kind='linear')
                        tempdf['ZScore'] = interpolator(np.linspace(-2,2,(2*target_frames)+1))
                    else:
                        tempdf['ZScore'] = zscore[frame-frames:frame+frames+1]
                        
                    tempdf['Time']  = np.linspace(-2,2,(2*target_frames)+1).round(2)
                    tempdf['Animal'], tempdf['Session'],tempdf['Region'], tempdf['Event'],tempdf['Trial'], tempdf['Outcome'], tempdf['Monster'] = animal, session_name, region, event, trial, fp_reward, fp_monster

                    #add extracted events and traces to master df for all animals all trial types 
                    if masterdf.empty:
                        masterdf = tempdf
                    else:
                        masterdf = pd.concat([masterdf,tempdf]) 
        # pd.DataFrame(recording_site['session_photometry_frame'],
        #                 columns = ['Door Open', 'Arena Entrance', 'Monster Charge', 'Reward Delivered', 'Shelter Entrance']).to_csv('Events_PhotometryFrames.csv')                
    #pivotmdf = masterdf.pivot_table(index=['Animal', 'Session', 'Trial','Event','Time'],columns='Region', values='ZScore').reset_index()

    return masterdf#, pivotmdf

def circular_shift_perm_test(
    df,
    event_cols=("DoorOpen","ArenaEntrance","RewardDelivered","ShelterEntrance"),
    group_cols=("Animal","Session"),
    time_col="Time",
    signal_col="Z",
    post_window=(0.0, 1.0),
    min_shift_sec=2.1,
    n_perm=2000,
    random_state=123
):
    rng = np.random.default_rng(random_state)

    need_cols = list(group_cols) + [time_col, signal_col] + list(event_cols)
    df = df.loc[:, [c for c in need_cols if c in df.columns]].copy()

    results = []
    for (gvals), gdf in df.groupby(list(group_cols), sort=False, observed=True):
        gdf = gdf.sort_values(time_col).reset_index(drop=True)

        t = gdf[time_col].to_numpy()
        z = gdf[signal_col].to_numpy()

        if len(t) < 3:
            continue
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0:
            continue
        t0, t1 = float(t[0]), float(t[-1])
        session_len = t1 - t0
        if session_len <= min_shift_sec * 2:
            continue
        pw0, pw1 = post_window

        for ev in event_cols:
            if ev not in gdf.columns:
                continue

            ev_idx = np.flatnonzero(gdf[ev].to_numpy() == 1)
            if ev_idx.size == 0:
                continue

            peaks_obs = []
            for idx in ev_idx:
                t_ev = t[idx]
                mask = (t >= t_ev + pw0) & (t < t_ev + pw1)
                if not np.any(mask):
                    continue
                peaks_obs.append(np.max(z[mask]))

            if len(peaks_obs) == 0:
                continue

            S_obs = float(np.mean(peaks_obs))

            # build null by circularly shifting z
            null_stats = np.empty(n_perm, dtype=float)
            min_shift_steps = max(1, int(np.floor(min_shift_sec / dt)))
            n = len(z)

            lo, hi = min_shift_steps, max(min_shift_steps + 1, n - min_shift_steps)
            if hi <= lo:
                continue

            for b in range(n_perm):
                shift_steps = rng.integers(lo, hi)
                z_perm = np.roll(z, shift_steps)  # circular shift

                # recompute per-event peaks on shifted signal
                peaks_perm = []
                for idx in ev_idx:
                    t_ev = t[idx]
                    mask = (t >= t_ev + pw0) & (t < t_ev + pw1)
                    if not np.any(mask):
                        continue
                    peaks_perm.append(np.max(z_perm[mask]))

                if len(peaks_perm) == 0:
                    null_stats[b] = np.nan
                else:
                    null_stats[b] = float(np.mean(peaks_perm))

            null_stats = null_stats[np.isfinite(null_stats)]
            if null_stats.size == 0:
                continue
            p = (1.0 + np.sum(null_stats >= S_obs)) / (1.0 + null_stats.size)

            effect = S_obs - float(np.median(null_stats))

            row = {
                **{k: v for k, v in zip(group_cols, (gvals if isinstance(gvals, tuple) else (gvals,)))},
                "EventType": ev,
                "N_events": int(ev_idx.size),
                "dt_sec": dt,
                "Obs_mean_post_peak": S_obs,
                "Null_median": float(np.median(null_stats)),
                "Null_mean": float(np.mean(null_stats)),
                "Null_sd": float(np.std(null_stats, ddof=1)),
                "Effect_obs_minus_nullMedian": effect,
                "p_one_sided": p,
                "N_perm_used": int(null_stats.size),
            }
            results.append(row)

    return pd.DataFrame(results)

def savetraces():
    df = getFullTraceDF()
    df.to_csv(r'D:\Uchida Lab Dropbox\Eshaan Iyer\Isobel_Eshaan\Code\Figure Mockup\FullTraceDF.csv')

    df = getTrialDF()
    df.to_csv(r'D:\Uchida Lab Dropbox\Eshaan Iyer\Isobel_Eshaan\Code\Figure Mockup\TrialDF.csv')
    getEventLockedDF()
    df.to_csv(r'D:\Uchida Lab Dropbox\Eshaan Iyer\Isobel_Eshaan\Code\Figure Mockup\EventLockedDF.csv')

    df = getResidualTrialDF(n_bases=20,t_win=(0,2))
    df.to_csv(r'D:\Uchida Lab Dropbox\Eshaan Iyer\Isobel_Eshaan\Code\Figure Mockup\ResidualTrialDF.csv')
    getResidualEventLockedDF(n_bases=20,t_win=(0,2))
    df.to_csv(r'D:\Uchida Lab Dropbox\Eshaan Iyer\Isobel_Eshaan\Code\Figure Mockup\ResidualEventLockedDF.csv')

    return None