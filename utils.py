import pandas as pd
import numpy as np
import lets_plot as lp
from pathlib import Path
from tqdm import tqdm
from scipy.stats import norm
from scipy.optimize import brentq, least_squares, differential_evolution
from scipy.interpolate import CubicSpline

class Settings:
    def __init__(self):
        self.verbose = True
        self.sabr_alpha_range = (1e-2, 1.00)
        self.sabr_beta = 0.99
        self.sabr_rho_range = (-0.99, 0.99)
        self.sabr_nu_range = (1e-2, 100)
        self.brentq_range = (1e-4, 2.0)
        self.data_dir = Path("data")
        self.timings = pd.DataFrame.from_records([
            ["Pre-Liberation Day", pd.Timestamp("2025-04-01 12:00")],
            ["Nations Begin To React", pd.Timestamp("2025-04-04 12:00")],
            ["Shock Settles", pd.Timestamp("2025-04-10 12:00")],
        ], columns=["event", "datetime"])
        assert self.data_dir.exists()
        tqdm.pandas()
        lp.LetsPlot.setup_html()

settings = Settings()


def vprint(*args, **kwargs):
    if settings.verbose:
        print(*args, **kwargs)


def resample_file(df, resample_freq="15min"):

    df = df.copy()
    vprint(f"Start: {df.shape} ->", end=" ")

    df_resampled = df.resample(resample_freq, label="right").last()
    vprint(f"Resampled: {df_resampled.shape} ->", end=" ")

    df_resampled_without_na = df_resampled.dropna(how="all")
    vprint(f"Dropped: {df_resampled_without_na.shape}")

    return df_resampled_without_na


def melt_file(df):

    df = df.copy()
    vprint(f"Start: {df.shape} ->", end=" ")

    df_long = df.melt(var_name="K", value_name="price", ignore_index=False)
    df_long["K"] = df_long["K"].astype(float)
    vprint(f"Melted: {df_long.shape}")
    
    return df_long


def append_option_info(df, expiry, opt_type, r):

    df = df.copy()
    vprint(f"Start: {df.shape} ->", end=" ")

    df["expiry"] = pd.to_datetime(expiry)
    df["type"] = opt_type
    df["r"] = r
    vprint(f"Appended: {df.shape}")
    
    return df


def BlackScholesVanilla(S, K, T, r, sigma, opt_type):

    if opt_type not in ("call", "put"):
        raise ValueError(f"Invalid opt_type: {opt_type}")

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if opt_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def BS_delta(S, K, T, r, sigma, opt_type):

    if opt_type not in ("call", "put"):
        raise ValueError(f"Invalid opt_type: {opt_type}")

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    if opt_type == "call":
        return norm.cdf(d1)
    else:
        return -norm.cdf(-d1)


def calc_implied_vol(price_mkt, S, K, T, r, opt_type):

    if any([price_mkt <= 0, T <= 0, S <= 0, K <= 0]):
        return np.nan

    def f(sigma):
        return BlackScholesVanilla(S, K, T, r, sigma, opt_type) - price_mkt

    # search volatility between 0.01% and 200%, return NaN if no root found
    try:
        return brentq(f, *settings.brentq_range)
    except ValueError:
        return np.nan


def get_sabr_sigma(F, K, T, alpha, beta, rho, nu):

    if np.abs(F - K) < 1e-12:
        numer1 = (((1 - beta)**2)/24)*alpha*alpha/(F**(2 - 2*beta))
        numer2 = 0.25*rho*beta*nu*alpha/(F**(1 - beta))
        numer3 = ((2 - 3*rho*rho)/24)*nu*nu
        atm_vol = alpha*(1 + (numer1 + numer2 + numer3)*T)/(F**(1-beta))
        sabr_sigma = atm_vol
    else:
        z = (nu/alpha)*((F*K)**(0.5*(1-beta)))*np.log(F/K)
        zhi = np.log((((1 - 2*rho*z + z*z)**0.5) + z - rho)/(1 - rho))
        numer1 = (((1 - beta)**2)/24)*((alpha*alpha)/((F*K)**(1 - beta)))
        numer2 = 0.25*rho*beta*nu*alpha/((F*K)**((1 - beta)/2))
        numer3 = ((2 - 3*rho*rho)/24)*nu*nu
        numer = alpha*(1 + (numer1 + numer2 + numer3)*T)*z
        denom1 = ((1 - beta)**2/24)*(np.log(F/K))**2
        denom2 = (((1 - beta)**4)/1920)*((np.log(F/K))**4)
        denom = ((F*K)**((1 - beta)/2))*(1 + denom1 + denom2)*zhi
        sabr_sigma = numer/denom

    return sabr_sigma


def sabr_error(x, strikes, F, T, actual_vols, weights=None, scalar=False):

    if weights is None:
        weights = np.ones(len(strikes))

    fitted_vols = strikes.apply(
        lambda strike: get_sabr_sigma(F, strike, T, x[0], settings.sabr_beta, x[1], x[2])
    )
    weighted_err = (weights * (actual_vols - fitted_vols)**2)

    if scalar:
        weighted_err = weighted_err.sum()

    return weighted_err


def sabr_error_weights(df_iv):

    df_sabr = df_iv.copy().dropna()
    
    S = df_sabr["S"].unique()[0]
    F = df_sabr["F"].unique()[0]
    T = df_sabr["T"].unique()[0]

    d1 = (np.log(F / df_sabr["K"]) + (0.5 * df_sabr["IV"]**2) * T) / (df_sabr["IV"] * np.sqrt(T)) 
    vega = S * np.sqrt(T) * norm.pdf(d1)
    n_puts = (df_sabr["type"] == "put").sum()
    n_calls = (df_sabr["type"] == "call").sum()
    norm_factor = np.where(df_sabr["type"] == "call", 1/n_calls, 1/n_puts)
    weights = vega * norm_factor

    return weights


def calibrate_sabr_de(df_iv, weights=None):

    df_sabr = df_iv.copy().dropna()

    if len(dtcounts := df_sabr["datetime"].unique()) != 1:
        raise ValueError(f"Invalid count ({dtcounts}) of unique datetimes. Expected 1.")
    if len(expcounts := df_sabr["expiry"].unique()) != 1:
        raise ValueError(f"Invalid count ({expcounts}) of unique expiries. Expected 1.")
    
    F = df_sabr["F"].unique()[0]
    T = df_sabr["T"].unique()[0]

    res_de = differential_evolution(
        func = sabr_error,
        bounds = [settings.sabr_alpha_range, settings.sabr_rho_range, settings.sabr_nu_range],
        args = (df_sabr["K"], F, T, df_sabr["IV"], weights, True),
        tol = 0.001,
    )

    results = dict(zip(["alpha", "rho", "nu"], res_de.x))
    return results


def calibrate_sabr_ls(df_iv, initial_guess, weights=None):

    df_sabr = df_iv.copy().dropna()
    x0 = [initial_guess["alpha"], initial_guess["rho"], initial_guess["nu"]]

    if len(dtcounts := df_sabr["datetime"].unique()) != 1:
        raise ValueError(f"Invalid count ({dtcounts}) of unique datetimes. Expected 1.")
    if len(expcounts := df_sabr["expiry"].unique()) != 1:
        raise ValueError(f"Invalid count ({expcounts}) of unique expiries. Expected 1.")
    
    F = df_sabr["F"].unique()[0]
    T = df_sabr["T"].unique()[0]

    res_ls = least_squares(
        fun = lambda x: sabr_error(x, df_sabr["K"], F, T, df_sabr["IV"], weights),
        x0 = x0,
        bounds = list(zip(settings.sabr_alpha_range, settings.sabr_rho_range, settings.sabr_nu_range)),
        )
    
    results = dict(zip(["alpha", "rho", "nu"], res_ls.x))
    return results
    

def append_sabr_results(df_iv, alpha, rho, nu):

    df_sabr = df_iv.copy().dropna()

    F = df_sabr["F"].unique()[0]
    T = df_sabr["T"].unique()[0]
    
    df_sabr["alpha"] = alpha
    df_sabr["beta"] = settings.sabr_beta
    df_sabr["rho"] = rho
    df_sabr["nu"] = nu
    df_sabr["vol_SABR"] = df_sabr.apply(
        lambda r: get_sabr_sigma(F, r["K"], T, alpha, settings.sabr_beta, rho, nu),
        axis="columns"
        )

    return df_sabr


def get_rn_pdf(df, vol_col="vol_SABR"):

    df_rn = df.copy()

    if len(dtcounts := df_rn["datetime"].unique()) != 1:
        raise ValueError(f"Invalid count ({dtcounts}) of unique datetimes. Expected 1.")
    if len(expcounts := df_rn["expiry"].unique()) != 1:
        raise ValueError(f"Invalid count ({expcounts}) of unique expiries. Expected 1.")
    if vol_col not in df.columns:
        raise ValueError(f"Invalid columns for vol: {vol_col}.")
    
    S = df_rn["S"].unique()[0]
    r = df_rn["r"].unique()[0]
    T = df_rn["T"].unique()[0]

    call_prices = df.apply(
        lambda row: BlackScholesVanilla(S, row["K"], T, r, row[vol_col], "call"),
        axis="columns",
    )

    # Breeden-Litzenberger + Cubic Spline Interpolation
    cs = CubicSpline(df_rn["K"], call_prices)
    d2C_dK2 = cs.derivative(2)(df_rn["K"])
    bl_pdf = np.exp(r * T) * d2C_dK2
    pdf_clipped = np.clip(bl_pdf, 0, None)
    pdf_norm = pdf_clipped / np.trapezoid(pdf_clipped, df_rn["K"].values)
    df_rn["pdf"] = pdf_norm

    return df_rn


def get_replication_error(df, replication_freq="15min"):

    df_option = df.copy()

    if len(kcounts := df["K"].unique()) != 1:
        raise ValueError(f"Invalid count ({kcounts}) of unique strikes. Expected 1.")
    if len(expcounts := df["expiry"].unique()) != 1:
        raise ValueError(f"Invalid count ({expcounts}) of unique expiries. Expected 1.")

    df_option = (df_option
                 .set_index("datetime")
                 .resample(replication_freq, label="right").last()
                 .dropna()
                 .reset_index()
    )
    df_option["delta"] = df_option.apply(
        lambda r: BS_delta(r["S"], r["K"], r["r"], r["T"], r["vol_SABR"], "call"),
        axis="columns"
        )

    df_option["error"] = df_option["delta"] * df_option["S"].diff() - df_option["price"].diff()
    df_option["pct_error"] = df_option["error"] / df_option["price"]
    
    return df_option