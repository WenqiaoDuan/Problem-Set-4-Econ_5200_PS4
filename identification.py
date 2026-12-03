"""Instrumental-variables helpers that never report a second stage alone (ECON 5200 Lab 12).

The design rule: every 2SLS estimate comes back with its first-stage F beside it,
because an IV estimate read without its first stage cannot be interpreted.
"""
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS


def first_stage(df: pd.DataFrame, endog: str, instruments: list[str],
                controls: list[str] | None = None) -> dict:
    """The first-stage coefficients on the instruments, their joint F, and n."""
    controls = controls or []
    fit = sm.OLS(df[endog], sm.add_constant(df[instruments + controls])).fit()
    hypotheses = [f"{z} = 0" for z in instruments]    # every instrument's coefficient is zero
    test = fit.f_test(hypotheses)
    return {"coef": fit.params[instruments], "F": float(test.fvalue), "n": int(fit.nobs)}


def iv_estimate(df: pd.DataFrame, outcome: str, endog: str, instruments: list[str],
                controls: list[str] | None = None) -> pd.Series:
    """2SLS, with robust standard errors, and the first-stage F attached."""
    controls = controls or []
    fit = IV2SLS(df[outcome], sm.add_constant(df[controls]), df[endog], df[instruments]).fit()
    return pd.Series({"estimate": fit.params[endog],
                      "std_err": fit.std_errors[endog],
                      "first_stage_F": first_stage(df, endog, instruments, controls)["F"],
                      "n": fit.nobs})


def exclusion_sensitivity(df: pd.DataFrame, outcome: str, endog: str, instrument: str,
                          gammas, controls: list[str] | None = None) -> pd.DataFrame:
    """The 2SLS estimate if the instrument had a direct effect gamma on the outcome.

    Subtracting gamma * instrument from the outcome removes that direct path: Conley,
    Hansen and Rossi's (2012) "plausibly exogenous" idea, one gamma at a time.
    """
    rows = []
    for gamma in gammas:
        adjusted = df.copy()
        adjusted[outcome] = df[outcome] - gamma * df[instrument]
        estimate = iv_estimate(adjusted, outcome, endog, [instrument], controls)["estimate"]
        rows.append({"gamma": gamma, "estimate": estimate})
    return pd.DataFrame(rows)





import numpy as np
import statsmodels.formula.api as smf
from rdrobust import rdrobust


def adjust_effect(df: pd.DataFrame, outcome: str,
                  treatment: str, covariates: list[str]) -> dict:
    """Estimate the effect using adjusted OLS."""
    fit = smf.ols(
        f"{outcome} ~ " + " + ".join([treatment] + covariates),
        data=df
    ).fit()

    return {"estimate": fit.params[treatment],
            "se": fit.bse[treatment],
            "n": int(fit.nobs)}


def iv_effect(df: pd.DataFrame, outcome: str,
              treatment: str, instrument: str,
              covariates: list[str]) -> dict:
    """Estimate the complier LATE using Lab 12."""
    result = iv_estimate(
        df, outcome, treatment, [instrument], covariates
    )

    return {"estimate": result["estimate"],
            "se": result["std_err"],
            "n": int(result["n"])}


def rd_effect(df: pd.DataFrame, outcome: str,
              treatment: str, running: str,
              cutoff: float = 0,
              bandwidth: float | None = None) -> dict:
    """Estimate the LATE at the cutoff using fuzzy RD."""
    fit = rdrobust(
        y=df[outcome],
        x=df[running],
        c=cutoff,
        fuzzy=df[treatment],
        h=bandwidth,
        p=1
    )

    return {"estimate": fit.coef.loc["Conventional", "Coeff"],
            "se": fit.se.loc["Conventional"].iloc[0],
            "n": int(sum(fit.N_h))}


def recovers(result: dict, truth: float, k: int = 4) -> bool:
    """Check whether the estimate is within k standard errors of truth."""
    return abs(result["estimate"] - truth) <= k * result["se"]


def run_tests() -> None:
    """Test each estimator where its assumptions hold."""

    rng = np.random.default_rng(12)
    n = 10000

    # OLS test

    x = rng.normal(0, 1, n)
    d = (x + rng.normal(0, 1, n) > 0).astype(int)
    y = 3 + x + 1.2*d + rng.normal(0, 1, n)

    df = pd.DataFrame({"x": x, "d": d, "y": y})

    ols = adjust_effect(df, "y", "d", ["x"])
    true_ate = 1.2

    assert recovers(ols, true_ate)
    print(f"OLS: {ols['estimate']:.3f} | True ATE: {true_ate:.3f}")


    # IV test

    u = rng.normal(0, 1, n)
    z = rng.integers(0, 2, n)
    pull = u + rng.normal(0, 1, n)
    d = (pull + z > 0).astype(int)

    effect = 0.7 + 0.2*u
    y = 3 + u + effect*d + rng.normal(0, 1, n)

    compliers = (pull <= 0) & (pull + 1 > 0)
    true_late = effect[compliers].mean()

    df = pd.DataFrame({"z": z, "d": d, "y": y})

    iv = iv_effect(df, "y", "d", "z", [])

    assert recovers(iv, true_late)
    print(f"IV: {iv['estimate']:.3f} | True LATE: {true_late:.3f}")


    # Fuzzy RD test

    x = rng.uniform(-1, 1, n)
    u = rng.normal(0, 1, n)
    eligible = (x >= 0).astype(int)
    pull = u + rng.normal(0, 1, n)
    d = (pull + eligible > 0).astype(int)

    effect = 1.5 + 0.2*u + 0.3*x
    y = 3 + x + u + effect*d + rng.normal(0, 1, n)

    compliers = (pull <= 0) & (pull + 1 > 0)
    true_rd = (1.5 + 0.2*u[compliers]).mean()

    df = pd.DataFrame({"x": x, "d": d, "y": y})

    rd = rd_effect(df, "y", "d", "x", 0)

    assert recovers(rd, true_rd)
    print(f"RD: {rd['estimate']:.3f} | True RD LATE: {true_rd:.3f}")

    print("All assertions passed.")

