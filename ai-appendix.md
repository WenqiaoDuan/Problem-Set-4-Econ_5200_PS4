# AI Appendix — Problem Set 4: Three Designs, One Question

Date: December 2, 2026

Original conversation: [Specification Curve Analysis](https://chatgpt.com/c/6b107946-ed48-83ea-ac02-8ce267a6928c)

## Transcript provenance

This appendix records the Phase 4 AI exchange in chronological order. The original conversation URL above was supplied by the student. The available conversation copies contain some truncated or flattened code blocks; those excerpts are retained rather than silently completing them. The original private conversation could not be retrieved in full from its link. The complete working code in Exchange 4 is separately identified as the code saved in the notebook, not independently verified as a verbatim copy of the original AI response. Tables have been reformatted for Markdown readability. The original conversation remains the source to check for any missing raw output. Before submitting, replace any incomplete excerpts with the corresponding full original model replies using the original chat's Copy function.

## Task 4.1 — Specification Curve

### Exchange 1 — Original P.R.I.M.E. Prompt

**User:**

[Prep] Act as an applied economist who has been asked to referee an impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question: covariate adjustment, IV using distance to office, and RD on an eligibility cutoff. Write Python that runs a specification curve -- every reasonable combination of covariate set, bandwidth, and sample restriction -- and plots the resulting estimates ordered by magnitude with their confidence intervals, annotated by which choices produced each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and what it cannot -- in particular why a curve that is mostly positive is not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves the estimate most? That is the assumption my report has to defend.

**AI response (copied from the conversation text supplied by the student; some code blocks were truncated in the supplied copy):**

# **Phase 4 — Task 4.1: Specification Curve**

## **1. Specification design**

I would construct the specification curve using your existing Phase 1 DataFrame `df` and the three estimator functions in `src/identification.py`:

- `adjust_effect()` — covariate adjustment using ordinary least squares (OLS).
- `iv_effect()` — instrumental variables (IV) using distance to the programme office.
- `rd_effect()` — fuzzy regression discontinuity (RD) using the eligibility cutoff.

I checked your existing Python module. All three functions return `estimate`, `se`, and `n`, so there is no need to rewrite the estimators.

identification.py

The following specification choices provide a systematic sensitivity analysis:

| Analytical choice | Specifications |
| --- | --- |
| Identification strategy | OLS, IV, fuzzy RD |
| Covariates | None, prior earnings only, education and experience, all three |
| RD bandwidth | 0.5h, 1h, 2h |
| Sample restriction | Full sample, trimmed prior earnings, trimmed distance |
| Outcome | `earnings` |
| Treatment | `enrolled` |
| Instrument | `distance` |
| Eligibility cutoff | $25,000 |

Bandwidth applies only to RD. Your existing RD function does not accept additional covariates, so I will not generate artificial RD specifications that differ only in their labels.

The specifications without prior earnings serve as sensitivity benchmarks rather than equally credible causal models, because prior earnings influence both programme participation and subsequent earnings in your simulated world.

## **2. Python code — run the specification curve**

Copy the following code into a new code cell under **Task 4.1** in Google Colab, after completing Phase 3.

### **Step 1: Set up the specification grid**

```javascript
import numpy as npimport pandas as pdimport statsmodels.api as smimport matplotlib.pyplot as pltfrom itertools import productfrom src.identification import (    adjust_effect,    iv_effect,    rd_effect,    first_stage,    rdrobust)OUTCOME = "earnings"TREATMENT = "enrolled"INSTRUMENT = "distance"CUTOFF = 25000# Reuse the original Phase 1 datadata = df.copy()# Positive values correspond to the eligible sidedata["rd_running"] = CUTOFF - data["prior_earnings"]# Use a common complete-case samplerequired = [    OUTCOME, TREATMENT, INSTRUMENT,    "prior_earnings", "education", "experience"]data = data.dropna(subset=required).copy()# Covariate specificationscovariate_sets = {
```

[Transcript note: The supplied copy ends the code block here. Missing original code is not reconstructed.]

If you already established an optimal bandwidth in Phase 2, replace the calculated `h` with that value to maintain consistency.

### **Step 2: Run all applicable specifications**

```python
results = []failures = []def save_result(method, covariates, bandwidth, sample,                result, first_f=np.nan):    estimate = float(result["estimate"])    se = float(result["se"])    if not np.isfinite(estimate) or not np.isfinite(se) or se <= 0:        raise ValueError("Invalid estimate or standard error")    results.append({        "method": method,        "covariates": covariates,        "bandwidth": bandwidth,        "sample": sample,        "estimate": estimate,        "se": se,        "ci_lower": estimate - 1.96 * se,        "ci_upper": estimate + 1.96 * se,        "n": result["n"],        "first_stage_F": first_f    })# OLS and IV specificationsfor method, cov_name, sample_name in product(    ["OLS", "IV"],    covariate_sets,    samples):    sample = samples[sample_name]    controls = covariate_sets[cov_name]
```

[Transcript note: The supplied copy ends the code block here.]

The specification grid contains **33 specifications** if all models run successfully.

| Method | Calculation | Specifications |
| --- | --- | --- |
| OLS | 4 covariate sets × 3 samples | 12 |
| IV | 4 covariate sets × 3 samples | 12 |
| RD | 3 bandwidths × 3 samples | 9 |
| **Total** | | **33** |

### **Step 3: Plot the specification curve**

```bash
fig, (ax1, ax2) = plt.subplots(    2, 1,    figsize=(16, 10),    sharex=True,    gridspec_kw={"height_ratios": [3, 2]})colors = {    "OLS": "steelblue",    "IV": "darkorange",    "RD": "seagreen"}# Upper panel: estimates and confidence intervalsfor method, color in colors.items():    s = spec[spec["method"] == method]    ax1.errorbar(        s["rank"],        s["estimate"],        yerr=1.96 * s["se"],        fmt="o",        color=color,        capsize=3,        label=method    )ax1.axhline(0, color="black", linestyle="--")ax1.set_ylabel("Estimated effect on earnings ($)")ax1.set_title("Specification Curve: Programme Effect")ax1.legend()ax1.grid(alpha=0.2)# Lower panel: analytical choices
```

[Transcript note: The supplied copy ends the code block here.]

The resulting figure will contain two panels:

Illustrative specification curve — not your actual results

OLS

IV

RD

The upper panel displays the estimates and their pointwise 95% confidence intervals. The lower panel identifies the analytical decisions that produced each estimate.

### **Step 4: Identify the most influential analytical choice**

Instead of comparing unconditional group means, I recommend changing one analytical choice at a time while holding all other choices fixed.

```rust
dimensions = [    "method",    "covariates",    "bandwidth",    "sample"]sensitivity = []for choice in dimensions:    # OLS and IV share a specification grid.    # RD targets a different local population.    subset = (        spec[spec["method"].isin(["OLS", "IV"])]        if choice == "method"        else spec    )    fixed_choices = [        col for col in dimensions        if col != choice    ]    for _, group in subset.groupby(fixed_choices):        if group[choice].nunique() < 2:            continue        low = group.loc[group["estimate"].idxmin()]        high = group.loc[group["estimate"].idxmax()]        sensitivity.append({            "choice": choice,            "from": low[choice],            "to": high[choice],
```

[Transcript note: The supplied copy ends the code block here.]

Also compare the main specifications across all three identification strategies separately.

```python
main_specs = spec[    (spec["sample"] == "Full sample")    &    (        (            spec["method"].isin(["OLS", "IV"])            & (spec["covariates"] == "Full")        )        |        (            (spec["method"] == "RD")            & (spec["bandwidth"] == "1h")        )    )]display(main_specs.round(2))print(    "Range across main designs:",    main_specs["estimate"].max()    - main_specs["estimate"].min())
```

This separates sensitivity within a design from differences between designs that target different populations.

### **Step 5: Summarize the results**

```python
summary = spec.groupby("method").agg(    specifications=("estimate", "count"),    minimum=("estimate", "min"),    maximum=("estimate", "max"),    median=("estimate", "median"),    positive_share=("estimate", lambda x: (x > 0).mean()))display(summary.round(3))print(    "Overall proportion of positive estimates:",    round((spec["estimate"] > 0).mean() * 100, 2),    "%")print("\nIV first-stage diagnostics:")display(    spec.loc[        spec["method"] == "IV",        ["covariates", "sample", "first_stage_F"]    ].round(2))spec.to_csv("specification_results.csv", index=False)sensitivity.to_csv("specification_sensitivity.csv", index=False)
```

## **3. Mechanism Check**

### **What can a specification curve establish?**

A specification curve can establish how sensitive empirical estimates are to reasonable analytical decisions. It reveals whether the estimated magnitude, direction, and statistical significance change when researchers modify their covariates, sample restrictions, bandwidths, or identification strategies.

It also makes selective reporting more difficult by displaying the full set of considered specifications rather than only the preferred result.

### **What can it not establish?**

| A specification curve can show | It cannot prove |
| --- | --- |
| Robustness to analytical choices | Causality |
| Stability of estimated effects | Absence of omitted variable bias |
| Sensitivity to RD bandwidth | Validity of RD continuity assumptions |
| Sensitivity to IV specifications | Validity of the exclusion restriction |
| Agreement between models | Correct identification of the causal effect |

### **Why is a mostly positive curve not evidence by itself that the causal effect is positive?**

Suppose an estimator satisfies:

\[ \hat{\tau}_s=\tau_s+B_s+\varepsilon_s \]

Where \(\tau_s\) is the causal effect targeted by specification \(s\), \(B_s\) is systematic bias, and \(\varepsilon_s\) is sampling error.

Even if most estimates are positive, the specifications may share the same positive bias. Moreover, they reuse substantially the same observations, so they are not independent experiments.

In your evaluation, unobserved motivation affects both programme enrolment and subsequent earnings. Multiple OLS specifications could therefore produce positive estimates because of the same omitted variable bias.

The three identification strategies also target different causal quantities:

| Design | Intended estimand | Critical assumption |
| --- | --- | --- |
| OLS | ATE under appropriate identification and effect-model conditions | Conditional independence |
| IV | LATE or a weighted local effect | Instrument validity, including exclusion |
| Fuzzy RD | LATE at the cutoff | Continuity and a valid eligibility discontinuity |

**Robustness is not the same as identification.** An estimate can be robust across many specifications and still be systematically biased.

## **4. Evaluate: Which analytical choice matters most?**

Use the output from Step 4 to identify the largest matched change in the estimated programme effect.

| Most influential choice | What your report needs to defend |
| --- | --- |
| Covariate set | Whether observed controls adequately address confounding |
| Identification strategy | Why the chosen design provides credible identification for its target population |
| RD bandwidth | Why observations within the selected neighbourhood support credible local identification |
| Sample restriction | Whether the result depends on population selection, extreme observations, or treatment-effect heterogeneity |

A large change across identification strategies does not automatically imply that one estimator is biased, because the strategies may identify different treatment effects.

**Verification and limitations:** I located your estimator module and recovered your existing DataFrame variable names, but I do not have the actual Phase 1 DataFrame or your completed specification curve available to execute here. Therefore, I cannot yet identify which choice produces the largest change in your results. The trimming thresholds were selected as proposed sensitivity checks, not taken from your earlier analysis. Also, the plotted intervals inherit the standard-error methods in your existing module; they are not simultaneous confidence intervals, uniformly office-clustered intervals, or weak-instrument-robust intervals.

Run the five code cells in order. The `ranking` table and the `largest` output will provide the numerical evidence needed to complete the Evaluate section and determine whether your Phase 3 argument needs revision.

**Changes made (documented from subsequent requests):**

- Rejected the assumed `df` name and used the original `workers` DataFrame.
- Rejected the constructed `rd_running` and the assumed raw cutoff of 25,000 for the estimator call; used the existing `dist` variable and cutoff of 0.
- Used the existing `h_workers` to define the half, baseline and double bandwidths instead of calculating a new bandwidth.
- Required direct reuse of the three functions from `src/identification.py` rather than replacing the estimators.
- Rejected distance trimming because the instrument has only two values; used prior-earnings restrictions instead.
- Requested office-clustered inference, rather than relying only on original standard errors.


### Exchange 2 — Reuse Existing Estimators

**User:**

please using the data from src.identification import adjust_effect, iv_effect, rd_effect

Attachment: `identification(2).py`

**AI response (as copied into the subsequent review conversation):**

I checked your newly uploaded `identification(2).py`. We can directly reuse your three existing estimator functions:

```python
from src.identification import adjust_effect, iv_effect, rd_effect
```

All three functions return the same structure: `estimate`, `se`, and `n`.&#x20;

identification(2).py

However, these functions receive data rather than generate it. The DataFrames inside `run_tests()` are three separate simulated datasets for testing the estimators, not your Phase 1 dataset. We should therefore reuse your original `df` rather than generate new data.

## **Step 1 — Import your existing functions**

```
import numpy as npimport pandas as pdimport statsmodels.api as smimport matplotlib.pyplot as pltfrom itertools import productfrom src.identification import adjust_effect, iv_effect, rd_effectfrom src.identification import first_stage, rdrobustprint(df.columns.tolist())display(df.head())
```

## **Step 2 — Generate the specification curve**

The following code directly calls your existing functions without redefining them.

```
# Use your existing Phase 1 variable names        try:            F = np.nan            if method == "OLS":                result = adjust_effect(                    sample, outcome, treatment, value                )            elif method == "IV":                F = first_stage(                    sample, treatment, [instrument], value                )["F"]                result = iv_effect(                    sample, outcome, treatment,                    instrument, value                )            else:                result = rd_effect(                    sample, outcome, treatment,                    "rd_running", 0, value                )            if not np.isfinite(                [result["estimate"], result["se"]]            ).all() or result["se"] <= 0:                raise ValueError("Invalid estimate or SE")            results.append({                "method": method,                "sample": sample_name,                "covariates": name if method != "RD" else "N/A",                "bandwidth": name if method == "RD" else "N/A",                "estimate": result["estimate"],                "se": result["se"],                "n": result["n"],                "first_stage_F": F            })        except Exception as e:            failures.append({                "method": method,                "sample": sample_name,                "setting": name,                "error": str(e)            })spec = pd.DataFrame(results)spec["ci_lower"] = spec["estimate"] - 1.96 * spec["se"]spec["ci_upper"] = spec["estimate"] + 1.96 * spec["se"]spec = spec.sort_values("estimate").reset_index(drop=True)spec["rank"] = np.arange(1, len(spec) + 1)display(spec.round(3))print("Successful specifications:", len(spec))print("Failed specifications:", len(failures))if failures:    display(pd.DataFrame(failures))
```

## **Step 3 — Plot the results**

```
fig, ax = plt.subplots(figsize=(18, 7))colors = {    "OLS": "steelblue",    "IV": "darkorange",    "RD": "seagreen"}for method, color in colors.items():    s = spec[spec["method"] == method]    ax.errorbar(        s["rank"],        s["estimate"],        yerr=1.96 * s["se"],        fmt="o",        capsize=3,        color=color,        label=method    )labels = (    spec["method"] + " | " +    spec["covariates"] + " | " +    spec["bandwidth"] + " | " +    spec["sample"])ax.axhline(0, color="black", linestyle="--")ax.set_xticks(spec["rank"])ax.set_xticklabels(labels, rotation=90, fontsize=8)ax.set_ylabel("Estimated programme effect")ax.set_xlabel("Specification")ax.set_title("Specification Curve with Pointwise 95% Confidence Intervals")
```

## **Step 4 — Identify the most influential choice**

```
dimensions = ["method", "covariates", "bandwidth", "sample"]sensitivity = []for choice in dimensions:    fixed = [c for c in dimensions if c != choice]    for _, group in spec.groupby(fixed):        if group[choice].nunique() < 2:            continue        low = group.loc[group["estimate"].idxmin()]        high = group.loc[group["estimate"].idxmax()]        sensitivity.append({            "choice": choice,            "from": low[choice],            "to": high[choice],            "change": high["estimate"] - low["estimate"]        })sensitivity = pd.DataFrame(sensitivity)ranking = sensitivity.groupby("choice")["change"].agg(    ["mean", "median", "max", "count"]).sort_values("max", ascending=False)display(ranking.round(3))print("Most influential analytical choice:")print(sensitivity.loc[sensitivity["change"].idxmax()])
```

**This version directly reuses your uploaded estimator functions and does not modify&#x20;**`src/identification.py`**.**

The only details I cannot verify from your Python file are your actual Phase 1 column names, eligibility cutoff, and dataset. The proposed covariate sets and trimming thresholds are analytical choices rather than parameters recovered from your file. The confidence intervals also retain your existing estimators' standard-error methods.

Run Step 1 first to confirm the variable names. Once the code runs successfully, the `ranking` table will provide the answer to your Evaluate section.

**Changes made:** I requested reuse of my existing estimator functions instead of creating new estimators. The response used `df` rather than my actual dataset and did not provide complete runnable code.

### Exchange 3 — Correct Variable Names and Inference

**User:**

Some variable names in your code are different from mine. My DataFrame is `workers`, with `earnings` as the outcome, `enrolled` as the treatment, `distance` as the instrument, and `dist` as the running variable with a cutoff of 0.

My control variables are `education`, `experience`, and `prior_earnings`.

Please revise the code using my existing estimator functions in `src/identification.py`. Use `h_workers / 2`, `h_workers`, and `2 * h_workers` for RD, and consider clustering by `office_id`.

Keep the code simple, identify which analytical choice affects the estimate most, and explain whether I should reconsider my choice of IV.

**AI response (copied text):**

Below is the revised code using your actual DataFrame `workers`, your existing estimator functions, and your previously calculated RD bandwidth `h_workers`.

I checked your uploaded `identification.py`. The three estimator functions do not accept a clustering argument, so the code retains your original functions for point estimates and calculates office-clustered standard errors separately, without modifying your module.&#x20;

identification(2).py



## **1. Specification choices**

| Parameter           | Value                                                 |
| ------------------- | ----------------------------------------------------- |
| DataFrame           | `workers`                                             |
| Outcome             | `earnings`                                            |
| Treatment           | `enrolled`                                            |
| Instrument          | `distance`                                            |
| Running variable    | `dist`                                                |
| RD cutoff           | `0`                                                   |
| Controls            | `education`, `experience`, `prior_earnings`           |
| RD bandwidths       | `h_workers / 2`, `h_workers`, `2 * h_workers`         |
| Clustering          | `office_id`                                           |
| Sample restrictions | Full sample, trimmed prior earnings, trimmed distance |

The objective is to examine sensitivity to covariates, bandwidths, sample restrictions, and identification strategies.

## **2. Python code — Specification curve**

Copy this into the Task 4.1 section of your notebook.

```
import numpy as np                else:                    result = rd_effect(                        sample, "earnings", "enrolled",                        "dist", 0, value                    )                    fit = rdrobust(                        y=sample["earnings"],                        x=sample["dist"],                        fuzzy=sample["enrolled"],                        c=0,                        h=value,                        p=1,                        cluster=sample["office_id"]                    )                    cluster_se = fit.se.loc["Conventional"].iloc[0]                if not np.isfinite(                    [result["estimate"], result["se"], cluster_se]                ).all() or cluster_se <= 0:                    raise ValueError("Invalid estimate or standard error")                results.append({                    "method": method,                    "covariates": name if method != "RD" else "N/A",                    "bandwidth": name if method == "RD" else "N/A",                    "sample": sample_name,                    "estimate": result["estimate"],                    "se_original": result["se"],                    "se_cluster": cluster_se,                    "n": result["n"],                    "first_stage_F": F,                    "clustered_first_stage_Wald": F_cluster                })            except Exception as e:                failures.append({                    "method": method,                    "sample": sample_name,                    "setting": name,                    "error": str(e)                })spec = pd.DataFrame(results)spec["ci_lower"] = spec["estimate"] - 1.96 * spec["se_cluster"]spec["ci_upper"] = spec["estimate"] + 1.96 * spec["se_cluster"]spec = spec.sort_values("estimate").reset_index(drop=True)spec["rank"] = np.arange(1, len(spec) + 1)display(spec.round(3))print("Successful specifications:", len(spec))print("Failed specifications:", len(failures))if failures:    display(pd.DataFrame(failures))
```

This generates **33 specifications**, assuming all estimations succeed.

| Method    | Specifications |
| --------- | -------------- |
| OLS       | 12             |
| IV        | 12             |
| RD        | 9              |
| **Total** | **33**         |

## **3. Plot the specification curve**

```
fig, ax = plt.subplots(figsize=(18, 7))colors = {    "OLS": "steelblue",    "IV": "darkorange",    "RD": "seagreen"}for method, color in colors.items():    s = spec[spec["method"] == method]    ax.errorbar(        s["rank"],        s["estimate"],        yerr=1.96 * s["se_cluster"],        fmt="o",        capsize=3,        color=color,        label=method    )labels = (    spec["method"] + " | " +    spec["covariates"] + " | " +    spec["bandwidth"] + " | " +    spec["sample"])ax.axhline(0, color="black", linestyle="--")ax.set_xticks(spec["rank"])ax.set_xticklabels(labels, rotation=90, fontsize=8)ax.set_ylabel("Estimated treatment effect")ax.set_xlabel("Specification")ax.set_title("Specification Curve with Office-Clustered 95% CIs")ax.legend()ax.grid(alpha=0.2)plt.tight_layout()plt.show()
```

Each point represents one specification, and its error bar represents an approximate pointwise 95% confidence interval using office-clustered standard errors.

## **4. Identify which analytical choice affects the estimate most**

The following code changes one analytical choice while holding the others constant. It then calculates the maximum difference between estimates.

```
dimensions = [    "method", "covariates", "bandwidth", "sample"]sensitivity = []for choice in dimensions:    fixed = [c for c in dimensions if c != choice]    for _, group in spec.groupby(fixed):        if group[choice].nunique() < 2:            continue        low = group.loc[group["estimate"].idxmin()]        high = group.loc[group["estimate"].idxmax()]        sensitivity.append({            "choice": choice,            "from": low[choice],            "to": high[choice],            "low_estimate": low["estimate"],            "high_estimate": high["estimate"],            "change": high["estimate"] - low["estimate"],            "rank_low": low["rank"],            "rank_high": high["rank"]        })sensitivity = pd.DataFrame(sensitivity)ranking = sensitivity.groupby("choice")["change"].agg(    ["mean", "median", "max", "count"]).sort_values("max", ascending=False)display(ranking.round(3))largest = sensitivity.loc[sensitivity["change"].idxmax()]print("Most influential analytical choice:")print(largest.to_string())
```

The `ranking` table identifies which choice produces the largest change in the treatment-effect estimate.

Note that the matched comparison of identification methods here compares OLS with IV. RD is evaluated separately because its bandwidth and target population differ.

## **5. Evaluate your choice of IV**

Compare the three baseline specifications directly.

```
baseline = spec[    (spec["sample"] == "Full sample")    &    (        (            spec["method"].isin(["OLS", "IV"])            & (spec["covariates"] == "Full controls")        )        |        (            (spec["method"] == "RD")            & (spec["bandwidth"] == "Baseline")        )    )]display(baseline.round(3))# Examine sensitivity within IViv_results = spec[spec["method"] == "IV"]display(iv_results.round(3))print("Minimum IV estimate:", iv_results["estimate"].min())print("Maximum IV estimate:", iv_results["estimate"].max())print("Minimum first-stage F:", iv_results["first_stage_F"].min())print("Positive IV share:", (iv_results["estimate"] > 0).mean())
```

You should evaluate whether to reconsider IV using the following criteria:

| Observed result                                                        | Interpretation                                                               |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| IV estimates remain stable across controls and samples                 | Supports specification robustness                                            |
| IV estimates change substantially after controlling for prior earnings | Potential sensitivity to instrument exogeneity or model specification        |
| IV estimates change substantially after trimming distance              | Potential sensitivity to extreme observations or complier composition        |
| First-stage F is low                                                   | Weak-instrument inference concerns                                           |
| Clustered confidence intervals include zero                            | Insufficient statistical evidence of a positive effect using those intervals |
| IV and RD estimates differ substantially                               | Investigate identification assumptions and treatment-effect heterogeneity    |

Your assignment specifically requires interpreting the conventional first-stage F-statistic against **104.7**, rather than relying on the traditional rule of 10. That threshold should not be mechanically applied to the clustered Wald statistic.

## **6. Mechanism Check — Written answer**

A specification curve evaluates the sensitivity of estimated treatment effects to alternative analytical choices, including covariate adjustment, sample restrictions, bandwidth selection, and identification strategy. It improves transparency by showing whether the estimated effect depends heavily on a particular specification.

However, a predominantly positive specification curve does not establish that the true causal effect is positive. Different specifications may share the same systematic bias, and estimates obtained from the same dataset are not independent. Furthermore, OLS, IV, and fuzzy RD target potentially different populations. Agreement across these methods does not establish the validity of their identification assumptions.

## **7. Should you reconsider your Phase 3 argument?**

I would not abandon IV simply because its estimates differ from OLS or RD. The relevant question is whether distance to the programme office is a credible instrument.

The key assumptions you need to defend are:

- **Relevance:** Distance affects programme enrolment.
- **Independence:** Conditional on controls, distance is unrelated to unobserved determinants of potential earnings.
- **Exclusion restriction:** Distance affects subsequent earnings only through programme enrolment.
- **Monotonicity:** Changes in distance affect participation consistently in one direction.

Clustering by `office_id` addresses within-office dependence in statistical inference, but it does not resolve violations of instrument exogeneity or the exclusion restriction.

**My recommendation:** Retain IV provisionally if its first stage is sufficiently strong, its estimates are reasonably stable, and its identification assumptions remain defensible. Reconsider IV if the specification curve reveals substantial instability or if RD provides more credible identification.

I cannot determine the actual most influential analytical choice without the output from your `workers` dataset. The trimming thresholds are proposed sensitivity checks, and the RD intervals use conventional clustered standard errors rather than robust bias-corrected inference.

Once you run the code, the three most useful outputs for completing Task 4.1 are `ranking`, `largest`, and `baseline`.

**Changes made:** I specified my actual dataset and column names, the cutoff, the three RD bandwidths, and office-level clustering. The revised code still proposed trimming distance and was incomplete in the copied version.

### Exchange 4 — Correct Sample Restrictions

**User:**

My distance variable only takes two values, 2 and 12, so trimming distance may not be useful. Please replace it with different prior earnings restrictions. Also, the previous code seems incomplete. Could you provide the complete runnable code using my existing estimator functions without changing the original dataset?

**AI response (copied introduction and final code as saved in the notebook):**

Since `distance` only takes the values 2 and 12, trimming distance at the 95th percentile is not a meaningful sensitivity check. Depending on the distribution, it could either leave the sample unchanged or eliminate one instrument group entirely.

I have replaced it with three prior-earnings sample restrictions:

| Sample restriction | Description |
| --- | --- |
| Full sample | All complete observations |
| Trim 1% | Prior earnings between the 1st and 99th percentiles |
| Trim 5% | Prior earnings between the 5th and 95th percentiles |

The revised code generates **33 specifications**, uses your existing estimator functions, calculates office-clustered standard errors, and automatically identifies the most influential analytical choice.

## **1. Complete Python code — Task 4.1**

Copy the entire code block into a single Colab cell after Phase 3. It does not modify `workers` or `src/identification.py`.

```python
# ============================================================
# Phase 4 - Task 4.1: Specification Curve
# ============================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

from linearmodels.iv import IV2SLS
from rdrobust import rdrobust

from src.identification import (
    adjust_effect,
    iv_effect,
    rd_effect,
    first_stage
)

# ------------------------------------------------------------
# 1. Prepare data without modifying workers
# ------------------------------------------------------------

required = [
    "earnings", "enrolled", "distance", "dist",
    "education", "experience", "prior_earnings",
    "office_id"
]

data = workers[required].dropna().copy().reset_index(drop=True)

print("Original sample size:", len(workers))
print("Complete-case sample size:", len(data))
print("Number of offices:", data["office_id"].nunique())
print("Instrument values:", sorted(data["distance"].unique()))

# ------------------------------------------------------------
# 2. Define specification choices
# ------------------------------------------------------------

covariate_sets = {
    "None": [],
    "Prior earnings": ["prior_earnings"],
    "Demographics": ["education", "experience"],
    "Full controls": [
        "education",
        "experience",
        "prior_earnings"
    ]
}

bandwidths = {
    "0.5h": h_workers / 2,
    "1h": h_workers,
    "2h": 2 * h_workers
}

q01, q05, q95, q99 = data["prior_earnings"].quantile(
    [0.01, 0.05, 0.95, 0.99]
)

samples = {
    "Full sample": data,

    "Trim 1%": data[
        data["prior_earnings"].between(q01, q99)
    ].copy(),

    "Trim 5%": data[
        data["prior_earnings"].between(q05, q95)
    ].copy()
}

print("\nSample sizes:")

for name, sample in samples.items():
    print(name, len(sample))

print("\nRD bandwidths:", bandwidths)

# ------------------------------------------------------------
# 3. Run all specifications
# ------------------------------------------------------------

results = []
failures = []

for sample_name, sample in samples.items():

    for method in ["OLS", "IV", "RD"]:

        settings = (
            bandwidths if method == "RD"
            else covariate_sets
        )

        for name, value in settings.items():

            try:

                F = np.nan
                cluster_F = np.nan
                groups = sample["office_id"]

                # OLS
                if method == "OLS":

                    result = adjust_effect(
                        sample,
                        "earnings",
                        "enrolled",
                        value
                    )

                    formula = (
                        "earnings ~ " +
                        " + ".join(["enrolled"] + value)
                    )

                    clustered = smf.ols(
                        formula, data=sample
                    ).fit(
                        cov_type="cluster",
                        cov_kwds={"groups": groups}
                    )

                    cluster_se = clustered.bse["enrolled"]
                    cluster_estimate = clustered.params["enrolled"]
                    n_offices = groups.nunique()

                # IV
                elif method == "IV":

                    if sample["distance"].nunique() < 2:
                        raise ValueError("Instrument has no variation")

                    result = iv_effect(
                        sample,
                        "earnings",
                        "enrolled",
                        "distance",
                        value
                    )

                    F = first_stage(
                        sample,
                        "enrolled",
                        ["distance"],
                        value
                    )["F"]

                    clustered = IV2SLS(
                        sample["earnings"],
                        sm.add_constant(
                            sample[value],
                            has_constant="add"
                        ),
                        sample["enrolled"],
                        sample[["distance"]]
                    ).fit(
                        cov_type="clustered",
                        clusters=groups
                    )

                    cluster_se = clustered.std_errors["enrolled"]
                    cluster_estimate = clustered.params["enrolled"]
                    n_offices = groups.nunique()

                    # Clustered first-stage diagnostic
                    fs = sm.OLS(
                        sample["enrolled"],
                        sm.add_constant(
                            sample[["distance"] + value],
                            has_constant="add"
                        )
                    ).fit(
                        cov_type="cluster",
                        cov_kwds={"groups": groups}
                    )

                    cluster_F = fs.tvalues["distance"] ** 2

                # Fuzzy RD
                else:

                    result = rd_effect(
                        sample,
                        "earnings",
                        "enrolled",
                        "dist",
                        0,
                        value
                    )

                    clustered = rdrobust(
                        y=sample["earnings"],
                        x=sample["dist"],
                        fuzzy=sample["enrolled"],
                        c=0,
                        h=value,
                        p=1,
                        kernel="triangular",
                        cluster=pd.factorize(groups)[0]
                    )

                    cluster_se = clustered.se.loc[
                        "Conventional"
                    ].iloc[0]

                    cluster_estimate = clustered.coef.loc[
                        "Conventional", "Coeff"
                    ]

                    n_offices = sample.loc[
                        sample["dist"].abs() <= value,
                        "office_id"
                    ].nunique()

                estimate = float(result["estimate"])
                original_se = float(result["se"])

                if not np.isfinite(
                    [estimate, original_se, cluster_se]
                ).all() or cluster_se <= 0:
                    raise ValueError("Invalid estimate or SE")

                if n_offices < 2:
                    raise ValueError("Insufficient office clusters")

                # Verify that clustered inference uses the same estimate
                if not np.isclose(
                    estimate, cluster_estimate,
                    rtol=1e-7, atol=1e-6
                ):
                    raise ValueError(
                        "Original and clustered estimates differ"
                    )

                results.append({
                    "method": method,
                    "covariates": (
                        name if method != "RD" else "N/A"
                    ),
                    "bandwidth": (
                        name if method == "RD" else "N/A"
                    ),
                    "sample": sample_name,
                    "estimate": estimate,
                    "se_original": original_se,
                    "se_cluster": float(cluster_se),
                    "n": result["n"],
                    "n_offices": n_offices,
                    "first_stage_F": F,
                    "clustered_first_stage_Wald": cluster_F
                })

            except Exception as e:

                failures.append({
                    "method": method,
                    "sample": sample_name,
                    "setting": name,
                    "error": str(e)
                })

if not results:
    display(pd.DataFrame(failures))
    raise RuntimeError("No specifications ran successfully")

# ------------------------------------------------------------
# 4. Organize results
# ------------------------------------------------------------

spec = pd.DataFrame(results)

spec["ci_lower"] = (
    spec["estimate"] - 1.96 * spec["se_cluster"]
)

spec["ci_upper"] = (
    spec["estimate"] + 1.96 * spec["se_cluster"]
)

spec = spec.sort_values("estimate").reset_index(drop=True)
spec["rank"] = np.arange(1, len(spec) + 1)

print("\nSuccessful specifications:", len(spec))
print("Failed specifications:", len(failures))

display(spec.round(3))

if failures:
    print("\nFailed specifications:")
    display(pd.DataFrame(failures))

# ------------------------------------------------------------
# 5. Plot specification curve
# ------------------------------------------------------------

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(17, 10),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 2]}
)

colors = {
    "OLS": "steelblue",
    "IV": "darkorange",
    "RD": "seagreen"
}

for method, color in colors.items():

    s = spec[spec["method"] == method]

    ax1.errorbar(
        s["rank"],
        s["estimate"],
        yerr=1.96 * s["se_cluster"],
        fmt="o",
        capsize=3,
        color=color,
        label=method
    )

ax1.axhline(0, color="black", linestyle="--")
ax1.set_ylabel("Estimated effect on earnings")
ax1.set_title(
    "Specification Curve with Office-Clustered 95% CIs"
)
ax1.legend()
ax1.grid(alpha=0.2)

# Lower panel: analytical choices

choices = [
    ("method", "OLS"),
    ("method", "IV"),
    ("method", "RD"),
    ("covariates", "None"),
    ("covariates", "Prior earnings"),
    ("covariates", "Demographics"),
    ("covariates", "Full controls"),
    ("bandwidth", "0.5h"),
    ("bandwidth", "1h"),
    ("bandwidth", "2h"),
    ("sample", "Full sample"),
    ("sample", "Trim 1%"),
    ("sample", "Trim 5%")
]

for i, (column, value) in enumerate(choices):

    selected = spec[spec[column] == value]

    ax2.scatter(
        selected["rank"],
        np.full(len(selected), i),
        color="black",
        marker="s",
        s=25
    )

ax2.set_yticks(range(len(choices)))
ax2.set_yticklabels([value for _, value in choices])
ax2.invert_yaxis()
ax2.set_xticks(spec["rank"])
ax2.set_xlabel("Specification rank")
ax2.grid(axis="x", alpha=0.2)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. Identify the most influential analytical choice
# ------------------------------------------------------------

dimensions = [
    "method", "covariates", "bandwidth", "sample"
]

sensitivity = []

for choice in dimensions:

    fixed = [c for c in dimensions if c != choice]

    for _, group in spec.groupby(fixed):

        if group[choice].nunique() < 2:
            continue

        low = group.loc[group["estimate"].idxmin()]
        high = group.loc[group["estimate"].idxmax()]

        sensitivity.append({
            "choice": choice,
            "method": (
                low["method"] if choice != "method"
                else "OLS vs IV"
            ),
            "from": low[choice],
            "to": high[choice],
            "low_estimate": low["estimate"],
            "high_estimate": high["estimate"],
            "change": high["estimate"] - low["estimate"],
            "rank_low": low["rank"],
            "rank_high": high["rank"]
        })

sensitivity = pd.DataFrame(sensitivity)

if not sensitivity.empty:

    ranking = (
        sensitivity.groupby("choice")["change"]
        .agg(["mean", "median", "max", "count"])
        .sort_values("max", ascending=False)
    )

    print("\nSensitivity ranking:")
    display(ranking.round(3))

    largest = sensitivity.loc[
        sensitivity["change"].idxmax()
    ]

    print("\nMost influential analytical choice:")
    print(largest.to_string())

    print("\nSpecifications producing the largest change:")

    display(
        spec[spec["rank"].isin([
            largest["rank_low"],
            largest["rank_high"]
        ])].round(3)
    )

else:
    print("Insufficient successful specifications for sensitivity analysis")

# ------------------------------------------------------------
# 7. Compare the three baseline designs
# ------------------------------------------------------------

baseline = spec[
    (spec["sample"] == "Full sample")
    &
    (
        (
            spec["method"].isin(["OLS", "IV"])
            & (spec["covariates"] == "Full controls")
        )
        |
        (
            (spec["method"] == "RD")
            & (spec["bandwidth"] == "1h")
        )
    )
]

print("\nBaseline comparison:")

display(
    baseline[[
        "method",
        "estimate",
        "se_original",
        "se_cluster",
        "ci_lower",
        "ci_upper",
        "n",
        "n_offices",
        "first_stage_F"
    ]].round(3)
)

# ------------------------------------------------------------
# 8. Evaluate IV robustness
# ------------------------------------------------------------

iv_results = spec[spec["method"] == "IV"]

print("\nAll IV specifications:")

display(
    iv_results[[
        "covariates",
        "sample",
        "estimate",
        "se_cluster",
        "ci_lower",
        "ci_upper",
        "first_stage_F",
        "clustered_first_stage_Wald"
    ]].round(3)
)

if not iv_results.empty:

    print("\nIV robustness summary:")

    print("Minimum IV estimate:",
          round(iv_results["estimate"].min(), 3))

    print("Maximum IV estimate:",
          round(iv_results["estimate"].max(), 3))

    print("IV estimate range:",
          round(iv_results["estimate"].max()
                - iv_results["estimate"].min(), 3))

    print("Minimum first-stage F:",
          round(iv_results["first_stage_F"].min(), 3))

    print("Positive IV estimates (%):",
          round(100 * (iv_results["estimate"] > 0).mean(), 2))

    print("IV confidence intervals entirely above zero (%):",
          round(100 * (iv_results["ci_lower"] > 0).mean(), 2))

    if not sensitivity.empty:

        iv_sensitivity = sensitivity[
            sensitivity["method"] == "IV"
        ]

        if not iv_sensitivity.empty:

            print("\nMost influential choice within IV:")

            print(
                iv_sensitivity.loc[
                    iv_sensitivity["change"].idxmax()
                ].to_string()
            )

# ------------------------------------------------------------
# 9. Overall summary
# ------------------------------------------------------------

summary = spec.groupby("method").agg(
    specifications=("estimate", "count"),
    minimum=("estimate", "min"),
    maximum=("estimate", "max"),
    median=("estimate", "median"),
    positive_share=("estimate", lambda x: (x > 0).mean())
)

print("\nOverall specification summary:")
display(summary.round(3))

print("Overall positive estimates (%):",
      round(100 * (spec["estimate"] > 0).mean(), 2))
```

## 2. Expected specifications

| Identification strategy | Covariate sets | Bandwidths | Samples | Total |
| --- | --- | --- | --- | --- |
| OLS | 4 | N/A | 3 | 12 |
| IV | 4 | N/A | 3 | 12 |
| Fuzzy RD | N/A | 3 | 3 | 9 |
| Total | | | | 33 |

Your existing `rd_effect()` function does not accept covariates, so the RD specifications vary only by bandwidth and sample restriction.

## 3. How the most influential choice is identified

The code holds other analytical choices constant and changes one dimension at a time.

For example, to measure sensitivity to covariates, it compares IV estimates using different control sets while keeping the sample fixed.

The sensitivity measure is:

$$\Delta_j=\max(\hat{\tau}_j)-\min(\hat{\tau}_j)$$

The code ranks analytical choices by their largest matched change.

| Output | Purpose |
| --- | --- |
| `spec` | All specification results |
| `ranking` | Ranking of influential analytical choices |
| `largest` | Largest matched change |
| `baseline` | Comparison of the three preferred specifications |
| `iv_results` | All IV specifications |
| `iv_sensitivity` | Sensitivity specifically within IV |

The matched comparison of identification methods covers OLS versus IV. RD is compared separately in the baseline table because it has a different specification structure and targets a different population.

## 4. Should you reconsider your choice of IV?

Because your instrument takes only two values, IV exploits the difference in programme participation and earnings between workers located 2 and 12 distance units from an office.

The important question is whether these two groups differ systematically in ways that also influence earnings.

| Finding | Implication for IV |
| --- | --- |
| IV is stable across prior-earnings restrictions | Supports sample robustness |
| IV changes substantially after adding prior earnings | Potential confounding or model sensitivity |
| IV changes substantially after trimming prior earnings | Potential sample sensitivity or treatment-effect heterogeneity |
| Conventional first-stage F exceeds 104.7 | Supports instrument strength under the assignment's conventional inference benchmark |
| Clustered confidence intervals become substantially wider | Original inference may have understated uncertainty |
| RD is more stable than IV | Reason to investigate whether RD offers more credible identification |
| IV is positive across every specification | Robust direction, but not proof of causality |

I would not abandon IV solely because RD produces a different estimate. IV identifies the effect among distance compliers, whereas fuzzy RD identifies the effect among eligibility compliers near the cutoff.

The most important assumption remains the exclusion restriction: distance must affect earnings only through programme enrolment.

## 5. Mechanism Check — Written answer

You can use this in your notebook's Markdown cell:

A specification curve evaluates the sensitivity of estimated treatment effects to alternative analytical choices. In this analysis, I vary the identification strategy, covariate set, prior-earnings restrictions, and RD bandwidth. I also account for within-office dependence using office-clustered standard errors.

A predominantly positive specification curve does not establish that the true causal effect is positive. Different specifications may share the same systematic bias, and estimates based on the same observations are not independent. Furthermore, OLS, IV, and fuzzy RD may identify different causal effects for different populations. Robustness across specifications does not establish the validity of the underlying identification assumptions.

Verification: The function calls match your uploaded `identification.py`. I have retained your original estimators and used separate clustered model fits for inference. The trimming thresholds are proposed sensitivity checks. The confidence intervals are approximate, pointwise intervals; the RD intervals are conventional rather than robust bias-corrected intervals, and the IV intervals are not weak-instrument-robust.

I cannot execute the full analysis without your actual `workers` dataset and `h_workers`. After running the code, send me the `ranking`, `largest`, `baseline`, and IV sensitivity outputs. Those results will allow us to determine whether your Phase 3 choice of IV should be revised.

**Changes made:** I replaced distance trimming with the full sample and the 1% and 5% prior-earnings trims, keeping both instrument groups. I used the complete code in my notebook.

### Exchange 5 — Interpretation

**User:**

please combine The results show that the choice of control variables has the largest impact on the estimates. The OLS estimate changes from -11,712.778 to 4,126.939 when I replace education and experience with prior earnings. This shows the importance of controlling for prior earnings.

I would still choose IV because all 12 IV estimates are positive, and the minimum first-stage F-statistic is 467.878, which is above 104.7. However, only half of the IV confidence intervals exclude zero. Therefore, I keep my original choice in Phase 3, while recognizing that the exclusion restriction remains an important assumption.with the above content to get the interpretation

**AI response — interpretation (also preserved in the notebook):**

### **Task 4.1 — Interpretation of the Specification Curve**

The specification curve evaluates the sensitivity of estimated treatment effects to different identification strategies, control variables, sample restrictions, and RD bandwidths, while accounting for within-office dependence through clustered standard errors.

The results show that the choice of control variables has the largest impact on the estimates. The OLS estimate changes from −11,712.778 to 4,126.939 when education and experience are replaced with prior earnings, a difference of 15,839.717. This demonstrates the importance of controlling for prior earnings, which affect both programme enrolment and subsequent earnings.

I would retain IV as my preferred identification strategy because all 12 IV estimates are positive, and the minimum conventional first-stage F-statistic is 467.878, substantially above the benchmark of 104.7. However, only half of the IV confidence intervals exclude zero, indicating that the statistical evidence remains limited after accounting for within-office dependence.

A predominantly positive specification curve does not establish that the true causal effect is positive. Different specifications may share systematic bias, and estimates based on the same dataset are not independent. Furthermore, OLS, IV, and fuzzy RD may estimate treatment effects for different populations.

Therefore, I retain my original choice of IV in Phase 3 while acknowledging the uncertainty surrounding the estimated effect. The exclusion restriction remains the critical assumption to defend: distance to the programme office must affect subsequent earnings only through programme enrolment. Neither a strong first stage nor robustness across specifications establishes the validity of this assumption.

**Changes made:** I combined the mechanism check with the actual sensitivity results and the justification for retaining IV.

## Task 4.2 — Board Memo

### Exchange 6 — Board Memo Request

**User:**

please also produce :

Task 4.2: The board memo

300 words maximum. The question, your design and why, the estimate with its uncertainty stated plainly, the population it applies to, and the single assumption on which the whole thing rests. Written for a board, not a seminar. Every number in it must appear in the Truth and headline numbers cell beside the cell that produced it.

**AI response — board memo (also preserved in the notebook; formatting normalized):**

Task 4.2: The board memo

**To: Foundation Board**

**Subject: Does the Job-Placement Programme Increase Earnings?**

This evaluation examines whether participation in the job-placement programme increases workers’ subsequent earnings. The raw earnings comparison is misleading because the programme targets workers who are already disadvantaged.

I recommend using the instrumental variables (IV) approach, which uses distance to the programme office to account for potential selection bias. Distance strongly predicts programme participation, and the estimated effect remains positive across all 12 IV specifications.

The preferred IV model estimates that programme participation increases earnings by approximately $2,202, with a 95% confidence interval ranging from $1,185 to $3,219, accounting for differences in earnings outcomes shared by workers within the same office. However, only half of the IV specifications have confidence intervals that exclude zero, suggesting that the strength of the statistical evidence depends on analytical choices.

This estimate applies specifically to workers whose decision to participate is influenced by their distance to the programme office, rather than to all workers.

The critical assumption is that distance affects subsequent earnings only through programme participation. If distance also influences employment opportunities or access to local labour markets, the estimated effect may be biased.

Overall, the findings suggest that the programme improves earnings among these workers. However, the conclusion remains conditional on the validity of the distance instrument.

### Numbers required in the Truth and headline numbers cell

Make sure the following values appear in your notebook's final code cell, alongside their originating analysis.

| Number in memo | Original result | Source |
| --- | --- | --- |
| Estimated effect: $2,202 | 2,201.585 | Phase 4 — Baseline IV |
| Confidence level: 95% | 95% | Phase 4 — Clustered inference |
| Lower bound: $1,185 | 1,184.642 | Phase 4 — Baseline IV |
| Upper bound: $3,219 | 3,218.527 | Phase 4 — Baseline IV |
| IV specifications: 12 | 12 | Task 4.1 |
| Positive estimates | 12/12 | Task 4.1 |
| Confidence intervals excluding zero | 6/12 | Task 4.1 |

The memo is approximately **230 words**, within the 300-word limit. I used your previously reported baseline IV results and rounded the monetary values to whole dollars for readability. Make sure your final headline numbers cell prints the corresponding values.

**Change recorded:** The board memo uses the preferred IV model, rounds its estimate and confidence limits to whole dollars, and identifies the population and exclusion restriction. The memo is retained in the notebook; the separate numbers checklist is retained here as part of the AI response.

## Verification (added during appendix preparation, not part of the original transcript)

The notebook's saved Task 4.1 output reports 33 successful specifications and zero failed specifications. The largest matched change is 15,839.717 for the choice of covariates. The preferred IV estimate is 2,201.585 with an office-clustered standard error of 518.848 and an approximate 95% confidence interval of [1,184.642, 3,218.527]. All 12 IV estimates are positive, and six of the 12 confidence intervals exclude zero. These values are consistent with the final interpretation and board memo.


The available notebook ends with the board memo rather than a final code cell headed `Truth and headline numbers`. That required cell must be added by the student, printing the Phase 1 parameters and their source cells as well as all memo numbers and their source cells. The notebook's saved outputs support the reported Phase 4 values, but they do not substitute for the required final cell. The notebook and its original data have not been modified during preparation of this appendix.
