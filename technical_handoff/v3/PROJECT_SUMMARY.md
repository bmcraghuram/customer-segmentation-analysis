# Phase 3 actual findings

Final selections were committed in c3dd522 before final outcomes. 1714 V1/V2 evidence files remain byte-identical to 254f354. V1 remains deployed. Online Retail II and Hillstrom are separate studies with no customer/value join.

Retail: 1,067,371 original lines; 776,840 eligible positive product lines. September 2011 final cohort 2,768 customers. The frozen hybrid_soft spending model MAE is GBP 622.119; historical baseline GBP 586.492. Relative MAE reduction -6.07%, so the model worsened this criterion. No final-based reselection. The primary 5% improvement hypothesis is not_supported. Forecasts refer to 90-day gross positive purchases; not net return-adjusted revenue, margin, CLV or lifetime spending.

Hillstrom primary mens-email versus no-email final N=8,456: estimated randomized AIPW visit ATE 0.0774, 95% clustered interval [0.0633, 0.0924]. At a 20% contact budget, selected uplift versus response-ranking incremental-visit difference 0.0034, interval [-0.0042, 0.0116]. This does not establish the prespecified .005 gain. The overall randomized effect is not evidence that personalized uplift ranking beats response ranking. Women's email is a distinct secondary contrast. No individual causal effects or actual profit are identified.

Official EconML causal forests executed, along with S/T/X/R/DR learners. Official BG/NBD boundary predictions failed numerical validity under the fixed penalty; invalid results were excluded rather than changing penalties or cohorts. Gamma-Gamma's initial q<=1 additionally invalidated a finite population mean. Failures and development software corrections remain documented. Causal artifacts/predictions are retained locally with published checksums, not redistributed under an invented license.
