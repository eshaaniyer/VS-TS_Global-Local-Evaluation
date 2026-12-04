import numpy as np
import pandas as pd
from scipy.signal import convolve

import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import pandas2ri, numpy2ri
from rpy2.robjects import Formula

# Load required R packages (assumes you've installed them in R)
base = importr('base')
utils = importr('utils')
lme4 = importr('lme4')
emmeans = importr('emmeans')
stats = importr('stats')
performance = importr('performance')  # for r2()

def _r_scalar(x):
    """
    Safely convert a length-1 R vector to a Python float.
    """
    try:
        return float(x[0])
    except Exception:
        return float(x)

def _py_to_r_df(df: pd.DataFrame):
    with localconverter(ro.default_converter + pandas2ri.converter):
        return ro.conversion.py2rpy(df)

def _r_to_py_df(r_obj):
    with localconverter(ro.default_converter + pandas2ri.converter):
        return ro.conversion.rpy2py(r_obj)

def fit_lmer(formula: str, df: pd.DataFrame, REML: bool = True):
    """
    lme4::lmer if '|' in formula, else stats::lm.
    Returns: model, fixef (coef table), IC, R², singular flag, engine,
             and fitted/resid aligned to df.index.
    """
    df_index = df.index
    conv = ro.default_converter + pandas2ri.converter + numpy2ri.converter

    # --- Convert inputs; stamp rownames for alignment later ---
    with localconverter(conv):
        r_df = ro.conversion.py2rpy(df)
    r_df.rownames = ro.StrVector(df_index.astype(str).tolist())
    r_formula = Formula(formula)

    # --- Fit (keep as R object) ---
    if "|" in formula:
        model = lme4.lmer(r_formula, data=r_df, REML=REML)
        engine = "lmer"
    else:
        model = stats.lm(r_formula, data=r_df)
        engine = "lm"

    # --- Coef table via coef(summary(model)) (no rx2) ---
    summ     = base.summary(model)
    coef_mat = stats.coef(summ)                # R matrix
    coef_dfR = base.as_data_frame(coef_mat)    # R data.frame
    with localconverter(conv):
        fixef = ro.conversion.rpy2py(coef_dfR).reset_index().rename(columns={
            'index': 'Effect',
            'Estimate': 'estimate',
            'Std. Error': 'std_error',
            't value': 't',  # glmer may have 'z value'; add mapping if needed
        })

    # --- IC and R² ---
    ic = {
        "AIC":    _r_scalar(stats.AIC(model)),
        "BIC":    _r_scalar(stats.BIC(model)),
        "logLik": _r_scalar(stats.logLik(model)),
        "REML":   REML if engine == "lmer" else None
    }
    r2_obj   = performance.r2(model)
    r2_names = list(r2_obj.names)
    r2_get   = (lambda name: _r_scalar(r2_obj.rx2(name)) if name in r2_names else None)
    if engine == "lmer":
        r2 = {"R2_marginal": r2_get("R2_marginal"),
              "R2_conditional": r2_get("R2_conditional")}
        singular = bool(lme4.isSingular(model, tol=1e-4)[0])
    else:
        r2 = {"R2": r2_get("R2"), "R2_adjusted": r2_get("R2_adjusted"),
              "R2_marginal": r2_get("R2"), "R2_conditional": r2_get("R2")}
        singular = False

    # --- Simple, safe residuals & fitted ---
    # NOTE: order matches the model frame rows. We set rownames=original index,
    # so these vectors come back *named*, allowing exact reindexing.
    with localconverter(conv):
        resid_r  = stats.residuals(model)
        fitted_r = stats.fitted(model)
        resid    = ro.conversion.rpy2py(resid_r)
        fitted   = ro.conversion.rpy2py(fitted_r)

    # # Ensure pandas Series and align to original df.index
    # if not isinstance(resid, pd.Series):
    #     resid = pd.Series(np.asarray(resid), index=pd.Index(list(resid_r.names), name=df_index.name))
    # if not isinstance(fitted, pd.Series):
    #     fitted = pd.Series(np.asarray(fitted), index=pd.Index(list(fitted_r.names), name=df_index.name))

    # resid  = resid.reindex(df_index)   # rows omitted by R become NaN
    # fitted = fitted.reindex(df_index)

    return {
        "model": model,
        "fixef": fixef,
        "ic": ic,
        "r2": r2,
        "singular": singular,
        "engine": engine,
        "fitted": fitted,
        "resid": resid,
    }

def compare_models_ic(*fits):
    """
    Compare multiple lmer fits by AIC/BIC and marginal/conditional R².
    Pass the dicts returned by `fit_lmer`.
    """
    # Build an R list of models
    mods = ro.ListVector({f"m{i+1}": f['model'] for i, f in enumerate(fits)})

    # AIC/BIC
    aic_vals = list(map(float, list(ro.r('AIC')(mods))))
    bic_vals = list(map(float, list(ro.r('BIC')(mods))))

    # R² (performance::r2)
    r2_list = [performance.r2(f['model']) for f in fits]
    r2_marg = [float(r2.rx2('R2_marginal')) for r2 in r2_list]
    r2_cond = [float(r2.rx2('R2_conditional')) for r2 in r2_list]

    return pd.DataFrame({
        'model': [f"m{i+1}" for i in range(len(fits))],
        'AIC': aic_vals,
        'BIC': bic_vals,
        'R2_marginal': r2_marg,
        'R2_conditional': r2_cond
    }).sort_values('AIC').reset_index(drop=True)

def _specs_formula(factors):
    """Build emmeans specs formula like '~ Session * TaskPhase'. Empty -> '~ 1'."""
    if not factors:
        return ro.Formula("~ 1")
    return ro.Formula("~ " + " * ".join(factors))

def _emtrends_table(model, var_name: str, factors, delta_var=1.0, rg_limit=10000):
    """
    If factors == []: return coef & SE for var_name directly from summary(model).
    Else: call emmeans::emtrends with a safe reference grid (nuisance + regrid).
    Output: DataFrame with factor columns (if any) + ['estimate','SE'].
    """
    # ---- Case A: no by-factors → read coefficient directly (no ref_grid) ----
    if not factors:
        summ = base.summary(model)
        coef_mat = summ.rx2("coefficients")              # R matrix
        coef_df  = _r_to_py_df(base.as_data_frame(coef_mat))
        # rownames are the term names
        rown = list(base.rownames(coef_mat))
        coef_df.index = rown
        if var_name not in coef_df.index:
            # term dropped/aliased/not present in this subset
            return pd.DataFrame({"estimate": [], "SE": []})
        return pd.DataFrame({
            "estimate": [float(coef_df.loc[var_name, "Estimate"])],
            "SE":       [float(coef_df.loc[var_name, "Std. Error"])]
        })

    # ---- Case B: with by-factors → use emtrends safely -----------------------
    # Build specs "~ f1 * f2"
    specs = ro.Formula("~ " + " * ".join(factors))

    # Identify nuisance factors in the model frame (categoricals not in 'factors')
    mf = base.model_frame(model)
    mf_names   = list(mf.names)
    is_factor  = [bool(ro.r("is.factor")(mf.rx2(nm))[0]) for nm in mf_names]
    factor_cols = [nm for nm, flg in zip(mf_names, is_factor) if flg]
    nuisance_cols = [nm for nm in factor_cols if nm not in factors]

    # Keep the grid from exploding
    emmeans.emm_options(rg_limit=rg_limit)

    var_vec  = ro.StrVector([var_name])
    nuisance = ro.StrVector(nuisance_cols) if nuisance_cols else ro.NULL

    # NB: some emmeans versions use argument name 'delta' (not 'delta.var')
    res = emmeans.emtrends(
        model,
        specs=specs,
        var=var_vec,
        delta=delta_var,          # use 'delta' here for compatibility
        nuisance=nuisance
    )
    res = emmeans.regrid(res, component="trend")

    df = _r_to_py_df(base.as_data_frame(res))

    # Find estimate column robustly
    cand = [c for c in df.columns if c.lower() in ("estimate","trend","emmean")]
    if not cand:
        skip = {"SE","df","lower.CL","upper.CL"}
        cand = [c for c in df.columns
                if c not in skip and np.issubdtype(np.asarray(df[c]).dtype, np.number)]
    if not cand:
        raise RuntimeError("Could not find estimate column in emtrends result.")
    est_col = cand[0]

    keep = [*factors, est_col, "SE"]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy().rename(columns={est_col: "estimate"})
    return out

def reconstruct_kernels_emm_by(
    fit_dict,
    meta,
    events,
    K=None,                      # optional; will be ignored in favor of B.shape[1]
    by_factors=None,             # e.g., ["Session","Region"] or []
    factor_levels=None,          # e.g., {"Session": ["Reward3","Monster_1"], "Region": ["TS","VS"]}
    use_animal=None,             # pick a specific animal grid; None -> first available
):
    """
    Reconstruct event kernels (mean ± SEM over time) from emmeans 'trends' (per-basis betas).
    Robust to dropped/aliased basis terms.

    Parameters
    ----------
    fit_dict : dict
        Output of fit_lmer / fit_lm helpers, must contain 'model' (R lmer/lm object).
    meta : dict
        From build_design_matrix_minimal; must contain meta["per_animal"][animal]["B"] and ["t_basis"].
    events : list[str]
        Event names (prefixes) used in the design, e.g. ["DoorOpen", ...].
    K : int | None
        Ignored; we use K_eff = B.shape[1] from the selected basis grid.
    by_factors : list[str] | None
        Factors to split by inside emmeans (can be empty list or None).
    factor_levels : dict | None
        Optional mapping {factor: ordered_levels} to enforce output category order.
    use_animal : str | None
        Which animal's basis grid to use (time axis). If None, use the first in meta.

    Returns
    -------
    kernels_df : pd.DataFrame
        Columns: ["event","t","kernel","kernel_sem", *by_factors]
    B_used : np.ndarray
        The basis matrix (T x K_eff) used for reconstruction.
    t_used : np.ndarray
        The time vector (T,) corresponding to B_used.
    """
    model = fit_dict["model"]
    by_factors = by_factors or []

    # 1) pick a basis grid (time axis) to reconstruct on
    if use_animal is None:
        any_animal = next(iter(meta["per_animal"].keys()))
    else:
        any_animal = use_animal
    B_used = meta["per_animal"][any_animal]["B"]          # (T x K_eff)
    t_used = meta["per_animal"][any_animal]["t_basis"]    # (T,)
    K_eff  = B_used.shape[1]

    out_frames = []

    # 2) Loop over events and collect per-basis betas via emtrends/coefs
    for ev in events:
        beta_rows = []
        for k in range(1, K_eff + 1):
            var_name = f"{ev}_b{k}"
            tab = _emtrends_table(model, var_name, by_factors)  # must return columns: estimate, SE, and any factors
            if tab is None or tab.empty:
                continue
            tab = tab.copy()
            tab["k"]      = k
            tab["beta_k"] = tab["estimate"].astype(float)
            tab["se_k"]   = tab["SE"].astype(float)
            beta_rows.append(tab)

        # If no betas at all for this event, return zeros on this grid
        if not beta_rows:
            base_row = {"event": ev, "t": t_used, "kernel": np.zeros_like(t_used, dtype=float),
                        "kernel_sem": np.zeros_like(t_used, dtype=float)}
            if by_factors:
                for bf in by_factors:
                    base_row[bf] = pd.NA
            out_frames.append(pd.DataFrame(base_row))
            continue

        betas = pd.concat(beta_rows, ignore_index=True)

        # 3) Reconstruct per factor combination (or a single overall if no factors)
        rows = []
        if by_factors:
            groups = betas.groupby(by_factors, sort=False, dropna=False)
            iter_groups = groups
        else:
            # single group: no by-factors
            iter_groups = [((), betas)]

        for keys, g in iter_groups:
            g = g.sort_values("k")
            # full-length vectors (fill dropped ks with zeros)
            beta_full = np.zeros(K_eff, dtype=float)
            var_full  = np.zeros(K_eff, dtype=float)

            k_idx = g["k"].astype(int).to_numpy() - 1  # zero-based
            beta_full[k_idx] = g["beta_k"].to_numpy(float)
            var_full[k_idx]  = (g["se_k"].to_numpy(float))**2

            kernel_mean = B_used @ beta_full                         # (T,)
            kernel_sem  = np.sqrt((B_used**2) @ var_full)            # (T,)

            row_dict = {
                "event": ev,
                "t": t_used,
                "kernel": kernel_mean,
                "kernel_sem": kernel_sem
            }
            if by_factors:
                key_vals = keys if isinstance(keys, tuple) else (keys,)
                for name, val in zip(by_factors, key_vals):
                    row_dict[name] = val

            rows.append(pd.DataFrame(row_dict))

        out_frames.append(pd.concat(rows, ignore_index=True))

    kernels_df = pd.concat(out_frames, ignore_index=True)

    # 4) Optional: enforce factor level order
    if factor_levels:
        for fac, levels in factor_levels.items():
            if fac in kernels_df.columns:
                kernels_df[fac] = pd.Categorical(kernels_df[fac], categories=list(levels), ordered=True)

    return kernels_df, B_used, t_used

def raised_cosine_bases(fs, t_start=-1.0, t_end=2.0, n_bases=4):
    """Return time grid t (s) and matrix B (L x K) of raised-cosine bases on a uniform grid at fs."""
    L = int(round((t_end - t_start) * fs)) + 1
    t = np.arange(L) / fs + t_start
    centers = np.linspace(t_start, t_end, n_bases)
    width = ((t_end - t_start) / (n_bases - 1) if n_bases > 1 else (t_end - t_start)) * 1.1
    cols = []
    for c in centers:
        x = np.clip((t - c) * (np.pi / width), -np.pi, np.pi)
        b = 0.5 * (np.cos(x) + 1.0)
        b[(t < c - width) | (t > c + width)] = 0.0
        cols.append(b)
    B = np.column_stack(cols)  # shape (L, K)
    return t, B

def parabolic_taper(t, t_start, t_end):
    """Downward-opening parabola over [t_start, t_end], scaled to [0,1]."""
    mid = 0.5 * (t_start + t_end)
    half = 0.5 * (t_end - t_start)
    w = 1.0 - ((t - mid) / half) ** 2
    w[w < 0] = 0.0
    w /= (w.max() if w.max() > 0 else 1.0)
    return w

def l2_normalize_columns(M, eps=1e-12):
    nrm = np.sqrt((M ** 2).sum(axis=0, keepdims=True))
    return M / np.maximum(nrm, eps)

def convolve_same(x, k):
    """Linear convolution with center-crop to keep length equal to x."""
    y = convolve(x, k, mode="full")
    start = (len(y) - len(x)) // 2
    return y[start:start + len(x)]

def convolve_with_anchor(x, k, anchor) -> np.ndarray:
    """
    Linear convolution where k[anchor] is aligned to each impulse sample x[t].
    - x:      1D input (impulse train)
    - k:      1D kernel (your basis column)
    - anchor: integer index in k that corresponds to t = 0
              (e.g., for a causal kernel on [0, T], anchor = 0;
               for a symmetric window [-1, 2], anchor is the index where t==0)
    Returns y with len(y) == len(x).
    """
    if not (0 <= anchor < len(k)):
        raise ValueError(f"anchor must be in [0, {len(k)-1}], got {anchor}")
    y_full = convolve(x, k, mode="full")  # length = len(x) + len(k) - 1
    start = anchor
    end = anchor + len(x)
    return y_full[start:end]

def estimate_fs_from_time(time_s):
    """Estimate sampling rate from median inter-sample interval (robust to outliers)."""
    dt = np.median(np.diff(time_s))
    return 1.0 / dt

def build_design_matrix(
    df,
    event_names=('DoorOpen', 'ArenaEntrance', 'MonsterCharge', 'RewardDelivered', 'ShelterEntrance'),
    time_col="Time",
    animal_col="Animal",
    session_col="Session",
    y_col="Z",
    session_baseline="Reward3",
    t_win=(-2.0, 2.0),
    n_bases=40,
):
    """
    Returns:
      design_min : DataFrame with ONLY [y, Animal, Session, <event>_b1..bK ...]
      meta       : dict with per-animal bases (B, t_basis) and labels
    Notes:
      - event columns in `df` must be 0/1 impulses with the SAME sampling grid as `y`.
      - Sampling rate must be in Hz (samples per second).
    """
    # Sort and copy
    design = df.copy().sort_values([animal_col, time_col]).reset_index(drop=True)

    # Ensure categorical Session with chosen baseline first
    design[session_col] = design[session_col].astype("category")
    if session_baseline in list(design[session_col].cat.categories):
        design[session_col] = design[session_col].cat.reorder_categories(
            [session_baseline] + [c for c in design[session_col].cat.categories if c != session_baseline],
            ordered=True
        )

    # Basis col names
    basis_names = [f"b{k+1}" for k in range(n_bases)]

    # Pre-allocate ONLY basis columns we need (float32 to save RAM) this solution is currently slow
    # for ev in event_names:
    #     for bn in basis_names:
    #         design[f"{ev}_b{basis_names.index(bn)+1}"] = np.float32(0.0)

    K = len(basis_names)
    cols = [f"{ev}_b{i}" for ev in event_names for i in range(1, K+1)]
    # Optional: if prior code modified `design` heavily, defragment once
    design = design.copy()
    # Build one dense block of zeros and concat once
    newdf = pd.DataFrame(
        np.zeros((len(design), len(cols)), dtype=np.float32),
        index=design.index,
        columns=cols,
    )
    design = pd.concat([design, newdf], axis=1, copy=False)

    meta = {
        "per_animal": {},
        "event_names": list(event_names),
        "basis_names": basis_names,
        "session_levels": list(design[session_col].cat.categories),
        "baseline": session_baseline
    }

    # ---- per-animal convolution with correct fs ----
    for animal, idx in design.groupby(animal_col).indices.items():
        sl = slice(idx[0], idx[-1] + 1)

        # Decide fs (Hz). If you already know it, put it in fs_per_animal; else use name-based rule below.
        if 'IG' in str(animal):
            fs = 20.0
        elif 'EI' in str(animal):
            fs = 20.0
        else:
            fs = 12.0

        # Build bases for this animal's fs (helpers expected: raised_cosine_bases, parabolic_taper, l2_normalize_columns)
        tB, B = raised_cosine_bases(fs, t_start=t_win[0], t_end=t_win[1], n_bases=n_bases)
        B = l2_normalize_columns(B * parabolic_taper(tB, *t_win)[:, None]).astype(np.float32)

        #center convolution
        anchor = int(np.argmin(np.abs(tB - 0.0)))
        for ev in event_names:
            # Event column is the exact name (with spaces) in df
            imp = pd.to_numeric(design.loc[sl, ev], errors="coerce").fillna(0).to_numpy(np.float32)
            for k in range(n_bases):
                design.loc[sl, f"{ev}_b{k+1}"] = convolve_with_anchor(imp, B[:, k], anchor).astype(np.float32)

        # # Convolve each event impulse with each basis (helpers expected: convolve_same)
        # for ev in event_names:
        #     # Event column is the exact name (with spaces) in df
        #     imp = pd.to_numeric(design.loc[sl, ev], errors="coerce").fillna(0).to_numpy(np.float32)
        #     for k in range(n_bases):
        #         design.loc[sl, f"{ev}_b{k+1}"] = convolve_same(imp, B[:, k]).astype(np.float32)

        # Store per-animal basis info for later reconstruction
        meta["per_animal"][animal] = {"fs": fs, "t_basis": tB, "B": B}

    # Keep ONLY the minimal columns
    keep = [y_col, animal_col, session_col, 'Site', 'Region'] + [f"{ev}_b{k+1}" for ev in event_names for k in range(n_bases)]
    design_min = design[keep].copy()

    # Final hygiene
    float64_cols = design_min.select_dtypes(include="float64").columns
    if len(float64_cols):
        design_min[float64_cols] = design_min[float64_cols].astype("float32")
    design_min[animal_col] = design_min[animal_col].astype("category")
    design_min[session_col] = design_min[session_col].astype("category")

    return design_min, meta