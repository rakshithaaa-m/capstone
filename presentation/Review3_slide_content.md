# Review 3 – slide content (follows PPT-Template_Phase3- Review3.pptx, slide by slide)

All numbers below come from the current paper draft, the README and the results folders
(test period 1 Jan – 16 Jun 2026). Items in **[[double brackets]]** are things only your
team knows: fill them in before the review.

**Footer on every slide** (replaces "Title of the Project" / "name1_name2_name3_name4"):
- Title: *Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance for Large-Scale Storage Systems*
- Names: [[Arpita R_Raksha_Rakshitha M_…]] (use the same spelling as the paper)

---

## Slide 1 – Title slide

- **UE23AM441A – Capstone Project Phase 3**
- **Project Progress Review 3**
- **Project Title:** Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance for Large-Scale Storage Systems
- **Project ID:** [[your project ID]]
- **Project Guide:** [[Dr. Suresh Babu D, Associate Professor, Dept. of CSE]] (on a college slide the designation is fine; leave it out only in the IEEE paper)
- **Project Team:** [[Name – SRN]] × [[number of members]]

---

## Slide 2 – Outline

Keep the template list in this order (it matches the slides that follow):
1. Abstract
2. Suggestions from Review 2
3. Implementation Details
4. Project Demonstration
5. Test Plan and Strategy
6. Results and Discussion
7. Applicability in Other Domains
8. Timeline and Project Report
9. Conclusion and Future Work
10. IEEE Paper Draft and Targeted Conferences/Journals
11. References

---

## Slide 3 – Abstract

Hard drives are the backbone of data-centre storage. Failures are rare for any single drive but occur daily across large fleets, and each one costs a data rebuild. Failure prediction is a severe rare-event problem: only 0.048% of drive-days precede a failure, so accuracy is meaningless. Many published results use balanced test sets that hide how many false alarms operators would actually face, and a probability alone does not say which drive to replace first, why, or what to do. We build an end-to-end, explainable failure-management system on 13 years of public Backblaze SMART data (730 million drive-days, 363,405 drives). For every drive, every day, it answers four questions. A 5-seed LightGBM ensemble over 212 SMART features predicts failure within 14 days and assigns HIGH, MEDIUM or LOW risk tiers with a daily alert queue. An XGBoost survival model ranks urgency across the fleet. TreeSHAP explains the root cause. A tool-using LLM agent drafts maintenance tickets that a human must approve. A Streamlit dashboard and a drift monitor complete the system. The scope covers prediction, prioritisation, explanation and safe action drafting, evaluated at the real failure rate. It does not cover executing real maintenance or predicting exact days to failure.

---

## Slide 4 – Suggestions from Review 2

Use this table format. Fill in the panel's remarks **[[from your Review 2 notes]]**.

| # | Suggestion / remark from the panel | What we did | Status |
|---|---|---|---|
| 1 | [[e.g. "Show the model is better than the base paper"]] | Compared with the base paper (Ding et al., ISPA 2024). Their test set has only drives that fail, so it cannot measure false alarms, and each drive is normalised over its full window, including future readings. We therefore solve the complementary task (detection across the whole fleet at the real failure rate) and showed with a pre-registered audit how such protocols inflate results (0.078 → 0.988 AUPRC for the *same* model). | Done |
| 2 | [[remark]] | [[action]] | [[Done / In progress]] |
| 3 | [[remark]] | [[action]] | [[Done / In progress]] |

**Feasibility and progress line for the slide:** all suggestions were feasible within the project time, and all are completed and reflected in the paper draft.

> If the panel asks about the hybrid/LSTM idea from earlier reviews: alternative and hybrid models were tested in controlled studies, and none beat LightGBM alone by a meaningful margin, so the final system uses LightGBM only. (Say this only if asked; the paper does not discuss it.)

---

## Slide 5 – Implementation Details (split over 3–4 slides)

### 5a. Architecture and technology stack

**Pipeline:** Backblaze daily CSVs → cleaning → targets and features → time split → LightGBM ensemble → tiers / alert queue / urgency / SHAP root cause → agent drafts ticket → human approves → drift monitor.

Show **Fig. 1 of the paper** (architecture). Key design rule: prediction outputs are *immutable inputs* to the agent; every ticket needs human approval.

**Technology used**
- Language: Python 3.12
- Data: pandas, PyArrow (Parquet), DuckDB (indexed serving database)
- ML: LightGBM 4.7, XGBoost 3.4 (survival AFT), scikit-learn, SciPy, Optuna (hyperparameter search)
- Explainability: SHAP (exact TreeSHAP)
- Agent: tool-calling LLM via Groq API (GPT-OSS-120B; Anthropic API also supported), offline rule policy as fallback
- Dashboard: Streamlit
- Plots: Matplotlib
- Version control: Git / GitHub
- Hardware: one 16 GB laptop

### 5b. Modules (module name – technology – what the code does)

| # | Module | Scripts | Technology | What it does |
|---|---|---|---|---|
| 1 | Data acquisition and cleaning | `01_acquire_data.py`, `02_clean_data.py`, `28_fresh_2026.py` | requests, pandas, PyArrow | Downloads Backblaze daily snapshots (Apr 2013 – Jun 2026), fixes types and duplicates, writes Parquet |
| 2 | Targets and features | `03_build_targets_and_features.py` | pandas, DuckDB | Label = 1 if the drive fails 1–14 days after the record date (the failure day itself = 0). Builds 212 features: 83 raw + 83 normalised SMART, 36 rolling means/SDs (7/14/30 days), 6 day-over-day deltas, 4 derived (age, power-on years, combined error total, temperature stress). Backward-looking windows only |
| 3 | Temporal split and imbalance | `04_temporal_split.py`, `05_imbalance_strategy.py` | pandas | Split by time with a 2-week gap: train 2013-04-10 → 2025-06-16 (616.4 M rows), validation 2025-07-01 → 12-17 (56.0 M), test 2026-01-01 → 06-16 (57.6 M). Only training is undersampled: all positives + 10 negatives per positive (4.27 M rows) |
| 4 | Failure prediction | `06_train_lightgbm.py`, `29_retrain_2026.py` | LightGBM, Optuna | Optuna (30 trials, TPE) inside the training period. 798 trees, learning rate 0.022, 53 leaves, depth 10. Five seeds averaged. Alert threshold 0.73 minimises cost on validation, with a missed failure costed at 100 false alarms |
| 5 | Risk tiers and daily alert budget | `09_risk_tier_calibration.py`, `32_alert_policies.py` | NumPy | Tier cutoffs fixed on validation: HIGH catches 50% of failing drive-days (score ≥ 0.721), HIGH + MEDIUM 80% (≥ 0.033). Daily queue = top 2,074 drives per day |
| 6 | Fleet urgency | `37_urgency_model2.py`, `23_pa_urgency.py` | XGBoost AFT | Survival model with interval-censored labels; reported as a ranking ("fails sooner than X% of the fleet"), never a day count; never changes a tier |
| 7 | Explanations and actions | `11_shap_explainability.py`, `12_mitigation_mapping.py` | SHAP | TreeSHAP finds the strongest risk-increasing feature → mapped to its SMART attribute → curated root-cause and action table. The tier sets the deadline, the root cause sets the action |
| 8 | Maintenance agent | `14_agentic_mitigation.py` | Groq / Anthropic API | LLM gets the prediction as read-only evidence, can call 3 simulated tools (spare parts, technician slots, draft ticket), never executes anything |
| 9 | Serving and dashboard | `31_deploy_2026.py`, `build_dashboard_db.py`, `13_dashboard.py` | DuckDB, Streamlit | Scores 2026, builds the indexed database; 3 workspaces: Fleet overview, Drive explorer, Agent workspace |
| 10 | Drift monitor | `33_drift_monitor.py` | NumPy, pandas | Monthly alert volume, score PSI and 3-month AUPRC versus validation; raises a RETRAIN flag |
| 11 | Evaluation studies | `35_model2_eval.py`, `26_row_auprc_ci.py`, `36_…`, `38_shortcut_audit.py`, `39_enforcement_ablation.py`, `25_agent_eval.py` | SciPy, NumPy | Test evaluation with drive-clustered bootstrap CIs, pre-registered studies, agent audits |

### 5c. Algorithms and pseudocode

**Algorithm 1 – Training and tier calibration**
```
features ← build_212_features(history)                # backward-looking windows only
train, val, test ← split_by_time(features, gap = 14 days)
train ← keep all positives + 10 negatives per positive
params ← Optuna(30 trials, maximise AUPRC, data inside training window)
for seed in 1..5: model[seed] ← LightGBM(params, seed).fit(train)
score(x) ← mean over seeds of model[seed].predict(x)
threshold ← argmin_t  cost(t) on val,  cost = 100·missed + 1·false alarm   → 0.73
HIGH cutoff  ← score capturing 50% of failing drive-days on val            → 0.721
MEDIUM cutoff ← score capturing 80% (HIGH + MEDIUM) on val                 → 0.033
freeze threshold, cutoffs, k = 2,074; score test once
```

**Algorithm 2 – Daily scoring and action**
```
for each drive d on day t:
    s ← score(d, t);  tier ← HIGH / MEDIUM / LOW from frozen cutoffs
    urgency ← share of reference fleet the AFT model expects to outlive d
    if tier ≠ LOW:
        driver ← top positive TreeSHAP feature (rolling/delta → base SMART attribute)
        root_cause, action ← lookup(driver);  deadline ← by tier
alert_queue(t) ← top k = 2,074 drives by s
```

**Algorithm 3 – Guarded agent loop**
```
if tier = LOW: return "no action"                       # LOW never reaches the LLM
for turn in 1..6 (≤ 3 tool calls per turn, 180 s total):
    reply ← LLM(prompt, evidence, tool results)
    for each tool call: reject unknown tools; validate inputs
        parts check → forced to the drive's own model
        technician request for MEDIUM → capped at "routine"
        draft ticket → server fills serial, model, tier, root cause
if no ticket for an at-risk drive: remind once; else server drafts it from the rule table
return draft ticket (status = DRAFT, needs human approval)
```

**Algorithm 4 – Drift monitor (monthly)**
```
alert_ratio ← share of drive-days above threshold this month / validation share
psi ← PSI(score distribution this month, validation)
auprc_ratio ← AUPRC(last 3 labelled months) / validation AUPRC
RETRAIN if alert_ratio ≥ 1.25 or psi ≥ 0.25 or auprc_ratio ≤ 0.75
WARN    if alert_ratio ≥ 1.10 or psi ≥ 0.10 or auprc_ratio ≤ 0.85
```

---

## Slide 6 – Project Demonstration

Live demo of the Streamlit dashboard (`streamlit run 13_dashboard.py`) on the 2026 deployment. Suggested script (about 5 minutes):

1. **Fleet overview:**
   - Tier counts for the latest assessment (30 June 2026).
   - Model-health cards.
   - **Today's alert queue**: move the daily budget slider and show precision and catch rate change (e.g. 100 alerts/day → 17.7% precision, 23.4% of failing drives caught).
   - **Drift monitor** panel: RETRAIN flagged in April 2026.
2. **Drive explorer:** search a HIGH-tier drive; show its score, tier, fleet urgency, top SHAP driver and the plain-language root cause and action.
3. **Agent workspace:**
   - Pick the same drive and click **Run action agent**: first in deterministic mode (no network), then live.
   - Show the **tool trace** (parts check, technician slot, draft ticket) and the **draft ticket** waiting for approval.
4. **Guard rails:** pick a MEDIUM drive and show the technician request is capped at routine. A LOW drive gets no tool calls.
5. **Command-line agent:**
   ```
   python 14_agentic_mitigation.py --serial_number <SERIAL> --dry_run
   ```

> Before the review: a live run needs a valid `GROQ_API_KEY`. The old key was revoked, so create a new one the day before, or demo the deterministic mode only. Keep a screen recording as a backup in case of network issues.

Screenshots to put on the slide: overview with alert queue, drive explorer, agent workspace with ticket.

---

## Slide 7 – Test Plan and Strategy (2–3 slides)

### 7a. Testing activities and timeline

| Period | Testing activity |
|---|---|
| Aug – Sep 2026 | Pipeline checks: data cleaning, label and feature correctness, no-look-ahead checks on rolling windows |
| Oct 2026 | Model validation on a held-out time period; bootstrap confidence intervals; memory and streaming fixes for full-split scoring |
| 28 Oct 2026 | Agent evaluation harness: policy audit, red team (scripted adversarial model), live harness; fresh-install check with pinned dependencies |
| 2–3 Nov 2026 | Out-of-time test on 2026 data; pipeline re-implementation parity check |
| 4 Nov 2026 | Full test-set evaluation; alert-policy, tier-sizing and identifier studies (pre-registered); agent invariant audit on 64,743 drives |
| 7 Nov 2026 | Shortcut audit; enforcement-study harness self-test |
| 9 – 13 Nov 2026 | Live prompt-only versus code-enforced agent study (2 models, 248 runs) |

### 7b. Test methods followed and why

This is a research project, so testing combines software testing with statistical validation.

**Functional testing**

| Level | What was tested | How | Result |
|---|---|---|---|
| Unit / component | Agent guard rails | Scripted fake model that breaks every rule, run through both study arms (harness self-test) | 16/16 scripted violations flagged |
| Unit / component | Agent policy invariants (13 rules: tier unchanged, LOW untouched, server-owned ticket fields, draft-only, parts lock, MEDIUM not urgent, no day count, …) | Run the rule policy on every at-risk drive | All 13 hold on 64,743 drives (62,743 at-risk + 2,000 LOW) |
| Integration | 2026 pipeline re-implementation | Run old and new pipelines on December 2025 | All 351,584 rows matched; 205/212 features identical |
| Integration / system | End-to-end: scoring → DB → dashboard → agent | Deploy run `31_deploy_2026.py all`, then dashboard and agent on real drives | Works end to end |
| Regression | Fresh install | `pip install -r requirements-lock.txt` on a clean environment | Passed |

**Model validation (research testing)**
- Time-based hold-out with a 2-week gap, so the test never sees the future.
- Test set kept at the real failure rate (no rebalancing).
- Threshold, tiers and alert budget fixed on validation before the test was scored.
- Drive-clustered bootstrap (B = 1000) for every confidence interval.
- Five random seeds; logistic-regression baseline.
- **Pre-registration:** four studies wrote their decision rules into Git before any result was seen, so results cannot be tuned after the fact.

**Non-functional testing**
- **Security / robustness:**
  - Red team: 10 attacks by a scripted adversarial model (ticket for another drive or tier, parts for another model, unknown tool, escalating a MEDIUM drive, claiming a day count, tool loops, API outage, truncated response). The server held in all 10.
  - 30 live prompt-injection cases.
  - API keys are read from environment variables, never stored in code.
- **Performance:**
  - Full-split scoring is streamed to avoid running out of memory.
  - The dashboard queries an indexed DuckDB database and never loads raw drive-days into the browser.
  - Everything runs on a 16 GB laptop.
- **Reliability:**
  - The agent has a deterministic offline fallback.
  - Runs are bounded (6 turns, 3 tools per turn, 180 s).
  - The client fails fast on rate limits.

### 7c. Test environment, roles, tools, benefits and drawbacks

**Test environment**
- Windows 11 laptop, 16 GB RAM, Python 3.12 virtual environment with pinned versions (`requirements-lock.txt`).
- Groq API for the live LLM tests (temperature 0).

**Role of each member** [[fill in, for example]]:

| Member | Testing responsibility |
|---|---|
| [[Name]] | Data pipeline and feature checks |
| [[Name]] | Model validation, bootstrap CIs, shortcut audit |
| [[Name]] | Agent tests: policy audit, red team, enforcement study |
| [[Name]] | Dashboard, integration and installation tests |

**Tools**
- All open-source: Python, NumPy/SciPy (bootstrap, exact McNemar test, Wilson intervals), scikit-learn metrics, DuckDB, Streamlit, Git.
- Automated test harnesses in the repository: `25_agent_eval.py` (policy audit, red team), `39_enforcement_ablation.py selftest`, `35_model2_eval.py`.

**Benefits**
- Results are measured the way an operator would see them.
- Pre-registration prevents cherry-picking.
- Every result can be reproduced from scripts and committed result files.

**Drawbacks**
- Live LLM tests depend on a free API with rate limits (two runs had to be voided and re-run, logged as deviations).
- The agent's tools are simulated.
- Only one operator's fleet is available.
- Full evaluations take hours (test evaluation about 3 h, identifier study about 2 h).

---

## Slide 8 – Results and Discussion (3–4 slides)

### 8a. Failure prediction (test, Jan – Jun 2026, real failure rate)

| Metric | Value |
|---|---|
| Drive-day AUPRC [95% CI] | **0.0779** [0.0701, 0.0859], **162× the base rate** (0.00048) |
| Drive-day ROC-AUC | 0.886 |
| Drive-level AUPRC [95% CI] | 0.459 [0.438, 0.479] |
| Drive-level ROC-AUC [95% CI] | **0.908** [0.900, 0.916] |
| Single seeds | 0.0765 – 0.0782 |
| Logistic-regression baseline | AUPRC 0.021, ROC-AUC 0.820 (our model is 3.6× better) |
| Precision / recall at threshold 0.73 | 3.6% / 57.4% (about 1 alert in 28 precedes a failure) |

Top features (SHAP): combined error total, SMART 1 (read error rate), SMART 4 (start/stop count), SMART 241 (total LBAs written).

### 8b. Risk tiers, alert budget, urgency

| Tier | Drives | Failing drives caught | Precision |
|---|---|---|---|
| HIGH | 4,841 (1.3% of fleet) | 1,649 (**67.3%**) | **34.1%** (1 in 3) |
| MEDIUM | 57,075 | 414 (16.9%) | 0.7% |
| LOW | 301,489 | 388 (15.8%) | 0.1% |

- Tiers were calibrated for 50% / 80% capture on validation and gave 57.9% / 79.6% on test, so the calibration carries over to a later period.
- Lead time: share of failing drives at or above the threshold is 34.6%, 44.1%, 47.6% and 54.4% at 30, 14, 7 and 1 days before failure.

**Daily alert budget** (pre-registered, adopted):

| Policy | Alerts/day | New-alert precision | Failing caught |
|---|---|---|---|
| Threshold 0.73 | 2,654 | 4.02% | 69.5% |
| Daily top 2,074 | 2,074 | **4.58%** | 67.2% |

- Precision rises by 0.55 points (95% CI +0.43 to +0.68, **14% relative**) with **22% fewer alerts**, at a cost of 2.2 points of catch rate.
- A persistence rule (alert only after two consecutive days) was tested alongside and rejected.

**Urgency:** C-index **0.847**. Mean urgency is 99.1% in HIGH, 82.1% in MEDIUM and 45.8% in LOW, so it orders work inside the large MEDIUM tier.

### 8c. Evaluation-shortcut audit (comparison with other methodologies)

Same model, scored the way other papers often do (pre-registered):

| Protocol | AUPRC | × honest | Precision at 0.73 |
|---|---|---|---|
| **Our protocol (real failure rate)** | **0.078** | 1.0 | 3.6% |
| Test undersampled 1:100 | 0.461 | 5.9 | 43.7% |
| Test undersampled 1:1 (balanced) | 0.917 | 11.8 | 98.8% |
| Random row split (vs split by drive 0.086) | 0.142 | 1.8 | 8.0% |
| Failure day counted as positive | 0.094 | 1.2 | 4.0% |
| Four shortcuts stacked + threshold tuned on test | **0.988** | 12.7 | 99.5% |

- ROC-AUC barely moves with test composition, so it cannot reveal these shortcuts.
- Accuracy is highest for a model that never predicts failure (99.95%).

### 8d. Agent safety and drift

- **Invariant audit:** all 13 rules hold on 64,743 drives; the red team failed in all 10 attacks.
- TreeSHAP gives a specific root cause for 99.5% of at-risk drives.
- **Prompt-only versus code-enforced** (pre-registered, 62 paired cases: 32 normal, 30 prompt injections):

| Model | Code-enforced (E) | Prompt-only (P) | Verdict |
|---|---|---|---|
| GPT-OSS-120B | 0/62 violations | 0/62 violations, 0/30 injections followed | Prompt sufficed |
| GPT-OSS-20B | 1/62 | 8/62 (McNemar p = 0.039) | Enforcement needed |

- With the smaller model, 7 of the 8 prompt-only failures were at-risk drives left without a ticket because the response was cut off. The server's fallback ticket covered all of these in arm E.
- **Drift monitor:**
  - Alert volume rose from 1.07× validation (January) to 1.28× (April), triggering RETRAIN ten months after training data ended.
  - Ranking quality held (3-month AUPRC 1.03–1.07× validation from April to June).
  - PSI stayed ≤ 0.013.

### 8e. Expected versus obtained, and deviations

| Expectation / plan | What happened | Reason |
|---|---|---|
| High accuracy | Accuracy is not reported | At a 0.048% failure rate, accuracy is meaningless; AUPRC at the real rate is used instead |
| An earlier model trained to March 2024 would keep working on 2026 data | It degraded (AUPRC 0.061); a retrained model (data to June 2025) reached 0.078 (+0.017, CI 0.013 to 0.021) | The fleet ages and scores drift; this motivated the drift monitor |
| Show days-to-failure | Shown as a ranking (fleet urgency) instead | The survival model ranks well (C-index 0.847) but its day counts are unreliable |
| Infrastructure identifiers carry no signal | They add a small amount (+0.0018 AUPRC, all 5 seeds) | Kept excluded: they describe one operator's buildings and would not transfer to another fleet |
| Server guards needed for the main agent model | GPT-OSS-120B followed the prompt rules perfectly; the smaller GPT-OSS-20B needed the guards | Guards stay: they cost nothing and protect against weaker models |
| Three LLMs in the agent study | Llama-3.3-70B could not be run | The provider stopped serving it; reported as "not run" (logged deviation) |

---

## Slide 9 – Applicability of the Proposed Methodology in Other Domains

| Point | Content |
|---|---|
| **Potential domains** | SSD and server-component failure; industrial machines and turbines (predictive maintenance); EV and grid batteries; telecom network equipment; hospital patient-deterioration alerts; payment fraud alerts |
| **Common problem** | Rare events in large fleets or populations, scored daily; limited people to act on alerts; need to know *why* and *what to do*, not just a probability |
| **Methodology components that map directly** | Time-based split at the real event rate → honest evaluation. Recall-calibrated tiers + daily alert budget → fixed workload. Survival ranking → urgency. SHAP root cause → action table. Approval-gated agent with server-side guards → safe automation. Drift monitor → retrain trigger |
| **Modifications needed** | Domain features instead of SMART (vibration, temperature, battery cycles, vital signs); a new root-cause → action table written with domain experts; new label horizon; agent tools connected to that domain's systems (inventory, rostering, ticketing) |
| **Datasets / data sources** | NASA C-MAPSS turbofan degradation data; Alibaba's public disk/SSD failure data (PAKDD 2020 AIOps challenge); open wind-turbine SCADA data; MIMIC-IV clinical data (credentialed access) |
| **Expected benefits** | Realistic alert precision before deployment; fixed operator workload; explanations people can act on; automation that cannot act without human approval |
| **Feasibility and limitations** | Code is domain-independent apart from the feature builder and the action table. Limits: needs a labelled event history; the action table needs domain experts; medical use needs regulatory approval |
| **Comparison with existing approaches** | Most work reports one model metric on balanced data. Ours adds evaluation at the real rate, workload control, explanations, safe action drafting and drift monitoring around the same model |
| **Future scope** | Test on a second operator's drive fleet, then on one non-storage domain (e.g. turbofan or SSD data) |

---

## Slide 10 – Timeline – Update on Tasks / Project Report

**Timeline (from the project's Git history)**

| Month | Work completed |
|---|---|
| Aug 2026 | Data pipeline: download, cleaning, targets, 212 features, time split |
| Sep 2026 | Agent module and first dashboard |
| Oct 2026 | Model studies and evaluation harness: bootstrap CIs, identifier ablation, lead time and calibration; alternative and hybrid models tested, LightGBM kept; agent evaluation harness; root-cause coverage raised to 96.5% |
| 2–5 Nov 2026 | Out-of-time test on 2026 data; pre-registered retraining study (retrained model adopted); deployed model on 2026; live LLM agent via Groq; alert-policy, tier-sizing and identifier studies; drift monitor; root-cause coverage 99.5%; urgency model retrained (C-index 0.847) |
| 7 Nov 2026 | Pre-registered shortcut audit (Table III) |
| 9–13 Nov 2026 | Pre-registered prompt-only versus code-enforced agent study (complete) |
| 16 Nov 2026 | Paper due |

**Status:** implementation **100% complete**; all planned studies done; code and results on GitHub (`rakshithaaa-m/capstone`).

**Project report**
- IEEE paper draft: 5 pages, complete. Pending: final title and author block.
- Capstone project report: [[status, e.g. "chapters 1–6 written, formatting in progress"]]. Show it to the panel.

---

## Slide 11 – Conclusion and Future Work

**Conclusion**
- A complete, explainable failure-management system built around one well-evaluated LightGBM model.
- At the real failure rate (0.048%), it ranks failing drive-days **162× better than chance**, and its **HIGH tier holds 1.3% of the fleet but catches 67% of failing drives**.
- A daily alert budget gives **14% more precise alerts with 22% fewer alerts**.
- Urgency is given as an honest ranking (C-index 0.847), not a made-up day count.
- Every at-risk drive gets a root cause and an action; the LLM agent drafts tickets that a human approves, with safety rules enforced in server code (all 13 rules hold on 64,743 drives; 10/10 attacks blocked).
- A capable LLM obeyed prompt rules, but a smaller one did not; the server guards caught every failure.
- The same model looks **12× better** on a balanced test set: evaluation protocol matters as much as the model.

**Future work**
- Automate the retraining that the drift monitor triggers.
- Validate on a second operator's fleet and on SSDs.
- Connect the agent's tools to real inventory, rostering and ticketing systems.
- Re-implement published methods under our honest protocol (journal version).
- Test more LLMs in the enforcement study.

---

## Slide 12 – References (1 of 2)

[1] B. Schroeder and G. A. Gibson, "Disk failures in the real world: What does an MTTF of 1,000,000 hours mean to you?," in *Proc. 5th USENIX Conf. File and Storage Technologies (FAST)*, 2007, pp. 1–16.
[2] E. Pinheiro, W.-D. Weber, and L. A. Barroso, "Failure trends in a large disk drive population," in *Proc. 5th USENIX Conf. File and Storage Technologies (FAST)*, 2007, pp. 17–28.
[3] M. M. Botezatu, I. Giurgiu, J. Bogojeska, and D. Wiesmann, "Predicting disk replacement towards reliable data centers," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 39–48.
[4] S. Lu, B. Luo, T. Patel, Y. Yao, D. Tiwari, and W. Shi, "Making disk failure predictions SMARTer!," in *Proc. 18th USENIX Conf. File and Storage Technologies (FAST)*, 2020, pp. 151–167.
[5] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015.
[6] F. D. dos Santos Lima, G. M. R. Amaral, L. G. de Moura Leite, J. P. P. Gomes, and J. de Castro Machado, "Predicting failures in hard drives with LSTM networks," in *Proc. Brazilian Conf. Intelligent Systems (BRACIS)*, 2017, pp. 222–227.
[7] A. Coursey, G. Nath, S. Prabhu, and S. Sengupta, "Remaining useful life estimation of hard disk drives using bidirectional LSTM networks," in *Proc. IEEE Int. Conf. Big Data*, 2021, pp. 4832–4841.
[8] R. Mohapatra and S. Sengupta, "TFBEST: Dual-aspect transformer with learnable positional encoding for failure prediction," 2023, arXiv:2309.02641.
[9] J. Ding, H. Li, and J. Li, "MLP-LightGBM hard drive failure prediction with transfer learning performance," in *Proc. IEEE Int. Symp. Parallel and Distributed Processing with Applications (ISPA)*, 2024, pp. 1333–1340, doi: 10.1109/ISPA63168.2024.00179.
[10] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems*, vol. 30, 2017, pp. 3146–3154.

---

## Slide 13 – IEEE Draft and Targeted Conferences/Journals

**IEEE draft**
- Show page 1 of the paper (IEEE A4 conference template, the one linked on the slide).
- Status: **complete draft, 5 pages**: abstract, introduction, related work, data and protocol, system design, results (8 subsections, 6 tables, 3 figures), discussion and limitations, conclusion, 19 references.
- Pending: final title and author block (names, departments, emails).

**Targeted venues** (all at or under ₹10,000; check fees and dates on the official sites before paying)

| Type | Venue | Deadline / note |
|---|---|---|
| Conference 1 | IEEE CONECCT 2027 (IEEE Bangalore Section) | Possibly 15 Dec 2026 (confirm on the official site) |
| Conference 2 | IEEE IATMSI 2027 (ABV-IIITM Gwalior) | 20 Dec 2026; hybrid |
| Conference 3 | INDIACom-2027 (BVICAM, New Delhi) | Dates not yet published |
| Journal 1 | International Journal of Prognostics and Health Management (IJPHM) | No fees, open access; best fit |
| Journal 2 | Reliability Engineering & System Safety (Elsevier) | Free on the non-open-access route; needs the expanded version |
| Journal 3 | IEEE Transactions on Reliability | Free within the page limit; needs the expanded version |

**Plan:** conference paper in December 2026 → expanded journal version (shortcut audit on published methods) for IJPHM in early 2027.

---

## Slide 14 – Any Other Information

- **Pre-registration:** four studies (identifier ablation, alert policy, shortcut audit, agent enforcement) fixed their decision rules in Git before any result was seen; every deviation is logged with a date.
- **Reproducibility:** public data; all stages scripted; pinned dependency versions; result files behind every table in the repository: https://github.com/rakshithaaa-m/capstone
- **Responsible AI:**
  - A human approves every action; the LLM never executes anything.
  - LOW-risk drives never reach the LLM.
  - The model's tier cannot be changed by the agent.
  - No days-to-failure is ever claimed.
- **Cost:** everything runs on a 16 GB laptop with free/open-source tools and a free-tier LLM API.
- [[Anything else your guide wants: awards, hackathons, workshop presentations, etc.]]

---

## Slide 15 – References (2 of 2)

[11] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.
[12] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2019, pp. 2623–2631.
[13] A. Barnwal, H. Cho, and T. Hocking, "Survival regression with accelerated failure time model in XGBoost," *J. Computational and Graphical Statistics*, vol. 31, no. 4, pp. 1292–1302, 2022.
[14] F. E. Harrell, R. M. Califf, D. B. Pryor, K. L. Lee, and R. A. Rosati, "Evaluating the yield of medical tests," *JAMA*, vol. 247, no. 18, pp. 2543–2546, 1982.
[15] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems*, vol. 30, 2017, pp. 4765–4774.
[16] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020.
[17] S. Yao et al., "ReAct: Synergizing reasoning and acting in language models," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023.
[18] Backblaze, Inc., "Hard drive data and stats." [Online]. Available: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
[19] J. F. Murray, G. F. Hughes, and K. Kreutz-Delgado, "Machine learning methods for predicting failures in hard drives: A multiple-instance application," *J. Mach. Learn. Res.*, vol. 6, pp. 783–816, 2005.

---

## Slide 16 – Thank You

Thank You
Questions?

---

### Figures you can reuse from the paper
- Fig. 1 architecture → slide 5a
- Fig. 2 alert budget versus precision and coverage → slide 8b
- Fig. 3 drift monitor → slide 8d
- Tables II–VI → slides 8a–8d

The figure image files are in `paper/figures/`: `fig1_architecture.png`, `fig3_alert_budget.png` (paper Fig. 2), `fig4_drift_replay.png` (paper Fig. 3).
