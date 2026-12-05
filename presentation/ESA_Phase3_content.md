# ESA Phase 3 — slide and poster content

**Numbers marked † may change.** The improvement study (re-tuned model C2) is being tested on 2026 tonight.
If it is confirmed, those numbers will be updated everywhere before 7 December. Everything else is final.

---

## SLIDE 1 — Title
- **UE23AM441A – Capstone Project Phase – 3 · Semester VII · End Semester Assessment**
- **Project Title:** Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance for Large-Scale Storage Systems
- **Project ID:** PW25_____ *(fill in)*
- **Project Guide:** Dr. Suresh Babu D, Associate Professor, Dept. of CSE (AI&ML)
- **Project Team:** Arpita R (PES1UG23AM067), Raksha (PES1UG23AM229), Rakshitha M (PES1UG23AM231), Sangeetha B A (PES1UG23CS513)

Footer on every slide: *Explainable Hard-Drive Failure Prediction…* · *Arpita_Raksha_Rakshitha_Sangeetha*

---

## SLIDE 2 — Outline
Abstract · Modules and Implementation Details · Project Demonstration · Results and Discussion · Depth of Understanding · Applicability in Other Domains · Research Frontiers · Documentation · References

---

## SLIDE 3 — Abstract
- **Problem:** Large data centres run hundreds of thousands of hard drives. On any one day a failure is rare (about 1 in 2,000 drive-days), but across the fleet failures happen every day. Unexpected failures cause data loss, emergency rebuilds and downtime. SMART monitoring is reactive, and published prediction results are often measured on rebalanced test data, which hides how many alerts operators would really get.
- **Scope:** An end-to-end failure-management system on 13 years of Backblaze SMART data (730 million drive-days, 4 vendors): prediction → risk tiers → urgency → explanation → a guarded AI agent that drafts maintenance tickets → drift monitoring.
- **Objective:** Warn 1–14 days before a failure, tell operators *why* and *what to do*, keep a human in control, and evaluate honestly at the real failure rate.
- **Approach:**
  - A 5-seed LightGBM ensemble on 212 SMART features, with a strict time split (train 2013–mid 2025, validate late 2025, test 2026).
  - An XGBoost survival model for urgency.
  - TreeSHAP root causes mapped to actions.
  - An LLM agent (GPT-OSS-120B) behind server-side guards.
  - A label-free drift monitor.
- **Context:** Unlike the base paper (Ding et al., ISPA 2024: one drive model, failing drives only), we test on the whole 2026 fleet: 363,405 drives at the real failure rate.

---

## SLIDE 4 — Modules and Implementation Details
| # | Module | Technology | What the code does | Algorithm |
|---|---|---|---|---|
| 1 | Data ingestion and cleaning | Python, DuckDB, PyArrow | Downloads the Backblaze daily CSVs (2013–2026), removes duplicates, forward-fills gaps per drive, and streams in batches on a 16 GB laptop | – |
| 2 | Feature engineering and labels | pandas | 212 features: 83 raw + 83 normalised SMART, 36 rolling (7/14/30-day mean and SD of 6 key attributes), 6 day-over-day deltas, 4 derived. Label y = 1 if the drive fails in 1–14 days. Missing values filled with training-set medians | Algorithm 1 (steps 1–4) |
| 3 | Failure predictor | LightGBM, Optuna | Time split with 14-day gaps; 1:10 undersampling in training only; Optuna-tuned; 5 seeds averaged | Algorithm 1 |
| 4 | Risk tiers and alert policy | NumPy | Cost-based alert threshold 0.73 (100 × missed failures + 1 × false alarms); HIGH ≥ 0.721, MEDIUM ≥ 0.033, calibrated on validation; daily top-k budget (k = 2,074) | Algorithm 2 |
| 5 | Urgency ranking | XGBoost AFT | Survival model on days-to-failure; drives that never failed are treated as censored; outputs a fleet-urgency rank | – |
| 6 | Explainability and mitigation | SHAP (TreeSHAP) | Takes the strongest risk-increasing feature and maps it to a cause and an action (e.g. reallocated sectors → media wear → replace within 7 days) | Algorithm 2 (step 5) |
| 7 | Maintenance agent | Groq API, GPT-OSS-120B | Tools: spare parts, technician, draft ticket. Server-side guards: schema check, locked drive, MEDIUM capped at routine, at most 6 turns / 3 tool calls / 180 s. Ticket is always DRAFT and needs human approval | Algorithm 3 |
| 8 | Drift monitor | Python | Monthly alert-volume ratio, PSI and 3-month AUPRC; WARN or RETRAIN flag | Algorithm 4 |
| 9 | Dashboard | Streamlit, DuckDB | Fleet overview, drive explorer, agent workspace | – |

*(Reuse the four algorithm slides from Review 3 as backup slides after this one.)*

---

## SLIDE 5 — Project Demonstration (dashboard, live)
1. **Dataset creation:** show the Backblaze daily CSV (one row per drive per day) → the cleaned and feature-built data (212 columns) → the 1:10 training sample.
2. **Fleet overview:** tier counts, model health cards, the drift monitor (RETRAIN flagged April 2026), and today's alert queue.
3. **Drive explorer:** drive ZTM094RF → HIGH tier, risk score, urgency, top SHAP driver, root cause and recommended action.
4. **Agent workspace:** Simulation mode → Run action agent → draft ticket (DRAFT status) + tool trace → "operator approval required".
5. **Integration:** one flow from SMART data → prediction → explanation → agent ticket → human approval.

*Backup: the 2–3 minute video and the screenshots in presentation/dashboard_screens/.*

---

## SLIDE 6 — Results and Discussion
**All results are on unseen 2026 data:** January–June, 57.6 M drive-days, 363,405 drives, 2,451 failing, at the real failure rate.

| Component | Metric | Result |
|---|---|---|
| Failure prediction | Drive-day AUPRC [95% CI] | 0.078 [0.070, 0.086]†, **162× better than chance**† |
| | Drive-level ROC-AUC | 0.908† |
| | vs logistic regression | 0.078 vs 0.021 (3.6× better)† |
| Risk tiers | HIGH tier | 1.3% of fleet, catches **67% of failing drives**, 1 in 3 precision† |
| | HIGH + MEDIUM | catches 84% of failing drives† |
| Daily alert budget | top 2,074 drives/day vs fixed threshold | +14% precision, 22% fewer alerts† |
| Urgency | C-index | 0.847 |
| Explainability | at-risk drives with a specific root cause | 99.5%† |
| Agent safety | invariants / attacks | 13/13 on 64,743 drives; 10/10 attacks blocked |
| | prompt-only vs code-enforced (GPT-OSS-20B) | 8/62 vs 1/62 rule breaks (p = 0.039) |
| Unseen drives (5-fold drive holdout) | AUPRC unseen vs seen | 0.074 vs 0.077; ROC-AUC 0.918 vs 0.916 |

**Comparison with existing work:**
- The base paper evaluates one drive model and only failing drives.
- The same model of ours scores **0.917 on a balanced test set** and **0.988 with stacked shortcuts**. That is an inflation of up to **12.7×**, so published numbers are not comparable with real-rate results.

**Interpretation:** the predictor finds two-thirds of failures in 1.3% of the fleet. That is a practical daily work list.

**Limitations:**
- About 16% of failing drives give no SMART warning.
- The data comes from one operator.
- The test period is 6 months.
- Agent tools are simulated.
- Scores are rankings, not calibrated probabilities.

**Implications:** honest real-rate evaluation should be standard practice, and agent safety must be enforced in code.

*Graphs to include: drift chart, tier/lead-time chart, shortcut-inflation chart, SHAP top features (all in the report).*

---

## SLIDE 7 — Depth of Understanding
**Ablation studies:**
| Study | What we changed | Finding |
|---|---|---|
| Evaluation shortcuts | balanced test, stacked shortcuts | AUPRC inflated 11.8× and 12.7× |
| Infrastructure identifiers | added pod/vault/slot IDs | +0.0018 AUPRC, but not portable across fleets, so excluded |
| Seed ensemble | 1 seed vs 5 | +0.0008, more stable tiers |
| Agent enforcement | rules in prompt only vs in code | 120B: 0/62 vs 0/62; 20B: 8/62 vs 1/62 |
| Drive holdout | removed 20% of drives from training | AUPRC 0.074 vs 0.077: generalises to unseen drives |
| Improvement study† | row bagging, re-tuning, recency weights, 1:5 / 1:20 ratios | re-tuning best on validation (+0.0087), being confirmed on 2026 |

**Technical justification:**
- **LightGBM:** fast on 616 M rows, handles missing SMART values, works with TreeSHAP. Beats logistic regression by 3.6×.
- **Time split:** prevents future leakage. **14-day gaps** mean no label window crosses two splits.
- **AUPRC, not accuracy:** a model that always says "healthy" is 99.95% accurate.
- **Survival model:** most drives never fail (censored), and AFT handles that.
- **Server guards:** proven necessary by the enforcement study.

**Critical analysis:** Optuna chose a low learning rate (0.022) with many trees to avoid overfitting rare failures. Row subsampling was configured but inactive (subsample_freq = 0); we found and fixed this in the improvement study†. RETRAIN in April 2026 came from alert volume, not lost accuracy.

---

## SLIDE 8 — Applicability of Proposed Methodology in Other Domains
- **Potential domains:**
  - SSD and server-component health (memory, PSUs);
  - aircraft engines;
  - wind turbines;
  - EV batteries;
  - network and telecom equipment;
  - industrial machines.
- **Common problem:** rare failures inside noisy sensor time series, with operators needing a short, explained work list.
- **Mapping:**
  - SMART → sensor telemetry;
  - 14-day label → failure-within-horizon;
  - tiers / budget → maintenance queue;
  - SHAP → root cause;
  - agent → work orders;
  - drift monitor → model health.
- **Modifications needed:**
  - domain features (vibration, temperature, cycles);
  - a horizon matched to the domain's lead time;
  - a new mitigation table;
  - agent tools connected to that domain's inventory and ticketing systems.
- **Datasets:**
  - NASA C-MAPSS (turbofan engines);
  - Alibaba SSD failure data;
  - Microsoft Azure predictive-maintenance data;
  - public wind-turbine SCADA datasets.
- **Benefits:** less downtime, planned replacements, explainable decisions, human-approved actions.
- **Feasibility and limitations:** feasible wherever there is periodic telemetry and failure labels. It needs enough failure examples, and labels may be noisy.
- **Compared with existing approaches:** most prior work stops at a classifier or remaining-life model. Ours adds explanation, a safe agent and drift monitoring, with honest evaluation.
- **Future scope:** multi-domain transfer learning and federated training across operators.

---

## SLIDE 9 — Research Frontiers
**Conclusion:**
- Honest whole-fleet evaluation: 162× better than chance; HIGH catches 67% of failing drives in 1.3% of the fleet†.
- It generalises to unseen drives.
- Every at-risk drive gets a cause and an action.
- The agent is safe by design, with guards in code and a human approving every ticket.

**Future work:**
- Automatic retraining triggered by the drift monitor.
- SSDs and a second operator's fleet.
- Connecting the agent to real inventory, staffing and ticketing systems.
- Testing more LLMs and more injection types.

**Next steps to take the prototype further:**
- A live SMART collector (smartctl) and a daily scheduler (Airflow).
- An on-premises LLM, for data privacy.
- Role-based access and an audit log.
- A pilot on a real rack, with technician feedback flowing back into labels.

---

## SLIDE 10 — Documentation
- **Project report:** finalised, 59 pages; guide approval ✅/⏳; plagiarism 10%, AI 0%.
- **Research paper:** IEEE two-column format, 6 pages, ready for submission.
- **Target conferences:** IEEE CONECCT, IEEE IATMSI, INDIACom. **Target journals:** International Journal of Prognostics and Health Management (IJPHM), Reliability Engineering & System Safety (Elsevier), IEEE Transactions on Reliability. Submitted: *not yet* / *list if submitted*.
- **Video (2–3 min):** play here.
- **A3 poster:** show here.
- **Code:** github.com/rakshithaaa-m/capstone

---

## SLIDE 11 — References (IEEE style, first 8)
1. J. Ding, H. Li, and J. Li, "MLP-LightGBM hard drive failure prediction with transfer learning performance," in *Proc. IEEE ISPA*, 2024, pp. 1333–1340.
2. B. Schroeder and G. A. Gibson, "Disk failures in the real world: What does an MTTF of 1,000,000 hours mean to you?," in *Proc. USENIX FAST*, 2007.
3. E. Pinheiro, W.-D. Weber, and L. A. Barroso, "Failure trends in a large disk drive population," in *Proc. USENIX FAST*, 2007.
4. R. Mohapatra, A. Coursey, and S. Sengupta, "Large-scale end-of-life prediction of hard disks in distributed datacenters," in *Proc. IEEE SMARTCOMP*, 2023, pp. 261–266.
5. G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems*, vol. 30, 2017, pp. 3146–3154.
6. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, 2016, pp. 785–794.
7. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems*, vol. 30, 2017, pp. 4765–4774.
8. Backblaze, Inc., "Hard drive data and stats." [Online]. Available: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

*(Copy the rest from the report's reference list if the slide has room.)*

---

## SLIDE 12 — Thank You

---

# A3 POSTER (template sections)

**Header:** Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance for Large-Scale Storage Systems · Dept. of CSE (AI&ML), PES University, RR Campus, Bengaluru – 560085
*(Fix the template typos: "SYSTEM ARCHITECTUREE" → ARCHITECTURE, "CONCLSUSION" → CONCLUSION.)*

**PROBLEM STATEMENT**
- Data centres run hundreds of thousands of drives. Failures are rare per drive but daily across the fleet, causing data loss and emergency rebuilds.
- Existing predictors are often tested on balanced data and stop at a probability. We build and honestly evaluate a complete system: prediction → explanation → safe action.

**OBJECTIVES**
- Predict drive failure 1–14 days ahead on real fleet data.
- Turn scores into HIGH/MEDIUM/LOW tiers and a fixed daily alert queue.
- Explain each alert with a root cause and an action.
- Draft maintenance tickets with an AI agent under code-enforced guards and human approval.
- Detect model ageing without waiting for labels.

**SYSTEM ARCHITECTURE** — use presentation/system_architecture.png.
- Flow: Backblaze SMART CSVs → cleaning and 212 features → LightGBM ensemble → tiers / budget + XGBoost urgency → TreeSHAP + mitigation table → guarded LLM agent → draft ticket → human approval; drift monitor → retrain flag.

**KEY FEATURES**
- Honest evaluation at the real failure rate; shortcut inflation measured (up to 12.7×).
- 3 risk tiers + daily alert budget.
- Root cause for 99.5% of at-risk drives.
- Agent that can only draft, never act, with server-side guards.
- Label-free drift monitor.
- Generalises to drives never seen in training.

**PROPOSED METHODOLOGY**
- Time split with 14-day gaps.
- 1:10 undersampling, training only.
- Optuna-tuned LightGBM, 5 seeds.
- Cost-based threshold; recall-calibrated tiers.
- XGBoost AFT urgency.
- TreeSHAP → mitigation table.
- GPT-OSS-120B agent via Groq with schema and policy guards.
- PSI / alert-volume drift monitor.
- Tools: Python, LightGBM, XGBoost, SHAP, DuckDB, Streamlit.

**RESULTS AND DISCUSSION**
- The Slide 6 table, shortened to 6 rows.
- One graph: the drift chart or the tier-capture chart.
- One dashboard screenshot.

**CONCLUSION AND FUTURE WORK**
- **Conclusion:** 162× better than chance†; 67% of failing drives in 1.3% of the fleet†; safe agent (13/13 rules held, 10/10 attacks blocked).
- **Future work:** auto-retraining, SSDs and other fleets, real ticketing integration.
- **Applications:** cloud storage, enterprise data centres, any sensor-based predictive maintenance.

**Authors:** team photos and names + guide photo, Dr. Suresh Babu D.

---

# 2–3 minute demo video script
| Time | Visual | Voice-over |
|---|---|---|
| 0:00–0:20 | Title + architecture | "Hard drives fail every day in large data centres. Our system predicts failures 14 days ahead, explains them, and drafts maintenance safely." |
| 0:20–0:50 | Fleet overview | "This is the 2026 fleet: 363,000 drives. Only 1.3% are HIGH, yet they hold two-thirds of failures. The drift monitor flagged retraining in April." |
| 0:50–1:30 | Drive explorer, ZTM094RF | "This drive is HIGH risk. SHAP shows why, and the mitigation table recommends replacing it within 7 days." |
| 1:30–2:20 | Agent workspace → Run | "The agent checks spare parts and technicians and drafts a ticket. Every tool call is checked by the server. The ticket stays a draft until a human approves it." |
| 2:20–2:45 | Results table | "Tested honestly at the real failure rate: 162 times better than chance, and just as good on drives it has never seen." |

---

# Individual contribution (each member fills in their own)
For each member: modules owned · what they built · one result they can explain · one question they can answer in depth.
