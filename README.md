# Problem Set 4: Three Designs, One Question

## Objective

I examine whether a job-placement programme increases workers' subsequent earnings and compare three causal identification strategies using simulated data with known treatment effects.

## Methodology

- I simulated 10,000 workers across 100 programme offices, incorporating unobserved motivation, programme targeting, distance to the office, an eligibility cutoff, and shared office-level earnings shocks.
- I estimated the programme effect using ordinary least squares (OLS), instrumental variables (IV) with distance as the instrument, and fuzzy regression discontinuity (RD) at the eligibility cutoff.
- I examined omitted variable bias, first-stage instrument strength, sensitivity to RD bandwidth, and the continuity of the running variable density and covariates at the cutoff.
- I checked residuals and influential observations and compared standard errors before and after clustering by office.
- I implemented and tested the three estimators in `src/identification.py` and used AI in Phase 4 to develop a specification curve across alternative control variables, sample restrictions, and RD bandwidths.

## Key Findings

- The naive earnings gap was −$10,874.015, despite a positive true average treatment effect of $1,860.982, because the programme targeted lower-earning workers.
- Adjusted OLS estimated an effect of $2,943.390. After including motivation, which is normally unobserved, the estimate decreased to $1,898.820.
- The IV estimate was $2,201.585, compared with the true local average treatment effect of $1,912.367. The first-stage F-statistic was 886.860. The office-clustered 95% confidence interval was [$1,184.642, $3,218.527].
- Fuzzy RD estimated an effect of $6,004.641, compared with the true effect at the cutoff of $1,926.975. The estimate was sensitive to bandwidth selection and had a wide confidence interval.
- All 33 specifications ran successfully. The choice of control variables had the largest impact on the estimates: the OLS estimate changed from −$11,712.778 to $4,126.939 when education and experience were replaced with prior earnings.
- All 12 IV estimates were positive, but only half of their confidence intervals excluded zero. I retained IV as my preferred design because distance strongly predicted participation. The estimate applies to workers whose participation changes with distance, and its causal interpretation depends on distance affecting earnings only through programme participation, along with the other IV assumptions.
