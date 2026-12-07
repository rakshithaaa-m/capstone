# ESA prep: demo script + full Q&A

Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance for Large-Scale Storage Systems
Project ID PW25_SBD_03 · ESA 9 December 2026

---

# PART A — RESULTS + DEMO SCRIPT (about 8–10 minutes)

Tips: speak to the examiner, not the screen. Say the number, then what it means for an operator.
Use **Simulation** mode in the agent page (no API key needed). Have the backup video and screenshots ready.
Before you start: dashboard already open on **Fleet overview**, browser zoom so all four tier cards fit.

## A1. Results (slides, ~4 minutes)

**Slide: Results and Discussion (table + cards)**
> "Everything I show you was measured on January to June 2026 — data the model never saw during
> training or tuning — and at the real failure rate. That is 57.6 million drive-days from 363,405
> drives, and only 0.048% of drive-days are followed by a failure in 14 days.
>
> Because failures are so rare, accuracy is useless: a model that always says 'healthy' is 99.95%
> accurate. So our main metric is AUPRC — area under the precision–recall curve. Random guessing
> would score 0.00048. We score **0.078**, which is **162 times better than chance**, with a
> confidence interval of 0.070 to 0.086 computed by resampling whole drives.
>
> For an operator the more useful number is the tiers: the **HIGH tier is only 1.3% of the fleet
> but holds 67% of the drives that go on to fail**, and about one in three HIGH drives really fails
> within 14 days. HIGH plus MEDIUM catches 84%.
>
> We also compared against what industry papers report: at a 1% false-alarm rate we detect 63% of
> failing drives."

**Slide: Honest evaluation chart**
> "This chart is one of our key findings. It is the *same model and the same predictions*, scored
> under different evaluation shortcuts that are common in the literature. A balanced 1:1 test set
> turns our 0.078 into 0.917 — 11.8 times higher — and stacking shortcuts reaches 0.988. So
> published numbers on balanced data cannot be compared with real-rate results. That is why we
> always test forward in time at the true failure rate."

**Slide: Risk tiers chart**
> "Grey is share of the fleet, orange is share of failing drives. HIGH: 1.3% of drives, 67% of
> failures. LOW is 83% of the fleet but only 16% of failures — and those are mostly drives that
> give no SMART warning at all, a known limit of SMART data."

**Slide: New data and automatic retraining**
> "After we froze everything, Backblaze released July to September 2026. We pre-registered the test
> and ran it once. The deployed model kept its lift — **163 times chance** — and still caught 68% of
> failing drives in HIGH. Our drift monitor had flagged retraining, and the automatically retrained
> model was significantly better: AUPRC 0.062 → 0.070, +12.6%, and the confidence interval excludes
> zero. It also brought the alert volume back to plan, from 1.35 times to 1.04 times."

**Slide: Comparison / limitations** (one sentence each)
> "Compared with typical published work we test on the future, the whole fleet, at the real rate,
> and we go beyond a score to tiers, cause, action and a guarded agent. Limitations: about 16% of
> failures give no warning, one operator's fleet, and the agent's tools are simulated."

**Base paper (one sentence if you have a slide for it):**
> "We also re-ran our base paper's exact protocol. With features that only use the past, predicting
> the exact days left was no better than guessing the average — RMSE 17.3 — and we showed that
> normalising each drive over its whole window, which uses future days, alone drops it to 1.9. That
> is why we rank and tier drives instead of predicting a day count."

Transition: **"Let me show you how an operator would actually use this."**

## A2. Dashboard demo (~5 minutes)

**Sidebar (5 seconds)**
> "The dashboard has five pages. The sidebar shows the data date and how many drives are at risk,
> and the flow: the ML predicts the risk, the agent proposes an action, a person approves it."

**Page 1 — Fleet overview ("Fleet risk today")**
> "This is the operator's morning view. Four cards: drives monitored, and how many are HIGH,
> MEDIUM and LOW right now.
>
> Below is **today's alert queue**: the drives with the highest risk, ranked. The team can only
> check a fixed number of drives a day, so instead of a fixed threshold we use a **daily budget of
> 2,074 drives**. Why? As the fleet ages, scores drift up and a fixed threshold sends more and more
> alerts. A fixed budget keeps the workload stable — on the test period it gave 14% better precision
> with 22% fewer alerts.
>
> *(Move the slider.)* If the team has less capacity they move this slider, and the cards update:
> how many drives to check, what share of failing drives that list catches, and how many alerts
> are real failures."
>
> *(Point at the table)* "Each row: rank, drive serial, risk score, tier and urgency."

**Page 2 — Model health ("Is the model still working?")**
> "This page is for the ML engineer. Held-out test: AUPRC, failing drives flagged, ROC-AUC.
> Robustness checks: the same model on the new July–September data, and on drives it never saw in
> training — 0.074 versus 0.077, so it generalises to new drives.
>
> *(Click the Drift monitor tab)* Labels arrive 14 days late, so we watch things we can see
> immediately: how many drives cross the alert threshold compared with validation, and PSI, the
> shift in the score distribution. If alert volume goes above 1.25 times, the monitor says RETRAIN.
>
> *(Retraining tab)* When it says RETRAIN, a job retrains on newer data, and the new model must
> beat the old one on a gate window. Even then it is **not deployed automatically — an operator
> has to approve it**, and it can be undone.
>
> *(Nightly run tab)* And this shows one real day scored end to end: 370,000 drives in under
> three minutes on a laptop."

**Page 3 — Drive explorer ("Why is this drive at risk?")**
> "*(Search and pick a HIGH drive, e.g. ZTM094RF.)* For any drive the operator sees its tier,
> urgency, the main warning sign and the suggested check.
>
> The warning sign comes from **SHAP**: it tells us which feature pushed this drive's risk up the
> most, we map that SMART attribute to a root cause, and a mitigation table gives the action —
> for a HIGH drive, replace within seven days; for MEDIUM, check at the next maintenance window.
> Urgency is from a separate survival model and ranks drives *within* a tier — it never moves a
> drive to a higher tier."

**Page 4 — Agent workspace ("From prediction to a maintenance ticket")**
> "Now the agent. *(Pick the same drive, keep **Simulation** selected.)* Simulation mode uses the
> same tools and rules without calling the language model, so the demo works offline. Live mode
> uses GPT-OSS-120B through the Groq API.
>
> *(Click **Run action agent**.)* The agent checks spare parts for this drive model and technician
> availability, then drafts a ticket. *(Open 'Agent steps')* Here are the actual tool calls.
>
> The important part is safety. The prediction is fixed — the agent cannot change it. The
> **server** checks every tool call: LOW drives never reach the agent, a MEDIUM drive can only get
> a routine slot, parts lookup is locked to this drive's model, and the server — not the agent —
> fills in the serial, model, tier and cause on the ticket. We tested 13 rules on 64,743 drives
> with zero violations, and blocked 10 out of 10 adversarial attacks.
>
> And the ticket is only a **draft**. *(Point at the approval form.)* A named person has to approve
> or reject it."
>
> *(Type your name and click **Approve as work order** — you do this yourself, live.)*

**Page 5 — Work orders ("Maintenance tickets")**
> "Approved tickets become work orders. The operator can filter by status, close a job when it is
> done, and every change goes into an **append-only audit log** — who decided, what, and when.
> So nothing happens without a human, and everything is traceable."

**Close (15 seconds)**
> "So the system goes all the way: predict, explain, prioritise, draft an action safely, a human
> approves, and the model watches itself and retrains with approval. Happy to take questions."

**If something breaks:** "Let me switch to the recording" → play the backup video. Never debug live.

---

# PART B — Q&A (everything, grouped)

Format: **Q** → short answer you can say → (detail if they push).

## B1. Problem and motivation

**Q: What problem are you solving?**
Hard drives in big storage fleets fail every day. One drive rarely fails (about 1 in 2,000
drive-days), but with hundreds of thousands of drives that is many failures daily → data loss risk,
emergency rebuilds. We predict which drives will fail in the next 14 days, explain why, and turn it
into a safe, human-approved maintenance ticket.

**Q: Why is this not a solved problem? Drives have SMART alarms.**
Built-in SMART thresholds are reactive — they fire late or not at all. Research models often report
great numbers, but on rebalanced test sets that hide how many false alarms an operator would really
get, and they stop at a probability; an operator needs a short list, a reason and an action.

**Q: What is new / your contribution?**
(1) Honest evaluation: future data, whole fleet, real failure rate, drive-level CIs, and we
*measured* how much common shortcuts inflate results (up to 12.7×). (2) Operator outputs: tiers,
fixed daily queue, urgency, SHAP root cause and action. (3) An LLM agent whose safety rules are
enforced in code, plus a pre-registered study showing prompt-only rules are not enough for a smaller
model. (4) Label-free drift monitoring with gated, human-approved retraining, confirmed on a later
quarter.

**Q: Why 14 days?**
Roughly the time needed to order a spare and schedule a technician. Shorter is too late to act;
much longer and SMART signals are too weak.

## B2. Data

**Q: What data?**
Backblaze public Drive Stats: one row per drive per day with date, serial, model, capacity, failure
flag and SMART attributes. 10 April 2013 to June 2026 (plus Jul–Sep 2026 for the fresh test), more
than 730 million drive-days.

**Q: What is SMART?**
Self-Monitoring, Analysis and Reporting Technology — counters the drive reports about itself:
reallocated sectors (5), reported uncorrectable errors (187), command timeouts (188), pending
sectors (197), offline uncorrectable (198), power-on hours (9), temperature (194), read error rate
(1), start/stop count (4), total writes (241), etc.

**Q: How did you clean it?**
Removed duplicate (drive, day) rows; standardised the column set across years (formats changed
over time); forward-filled gaps per drive; remaining missing core values imputed with **training
medians only** (no leakage). Processed in quarter files and drive-partitioned batches so it runs on
a 16 GB laptop.

**Q: How is the label defined?**
A drive-day is positive if the drive fails 1 to 14 days later. The failure day itself is labelled 0
— a prediction on the failure day is too late to be useful. Drives that never fail are always 0.

**Q: How imbalanced is it?**
About 0.048% of test drive-days are positive (~1 in 2,000); 0.67% of drives.

**Q: Did you use all drive models?**
Yes, the whole heterogeneous fleet. The model sees SMART values, not the model name as an ID.

## B3. Features

**Q: How many features and what are they?** 212, all backward-looking:
- 83 raw SMART values, 83 normalised SMART values
- 36 rolling features: mean and standard deviation over 7, 14 and 30 days for the core attributes
- 6 day-over-day differences (deltas) on selected counters
- 4 derived: days since the drive was first seen, power-on years, total error count (187+197+198),
  temperature stress.

**Q: Why rolling features?** A single day's value is noisy; the *trend* (errors increasing) is the
warning. Removing rolling + delta features dropped AUPRC sharply (0.084 → 0.047 in our feature
ablation), so they matter.

**Q: Did you use datacentre / rack / pod IDs?**
No. A pre-registered ablation found identifiers add a tiny +0.0018 AUPRC (CI 0.0003–0.0034) — but
that learns *where* a drive sits in Backblaze's building, which does not transfer to another
company. We excluded them for portability.

**Q: Top features (SHAP)?** Total error count, SMART 1 (read error rate, normalised and raw),
SMART 4 (start/stop count), SMART 241 (total written), SMART 5 (reallocated sectors), SMART 195,
SMART 9 (power-on hours), SMART 18, days since install.

## B4. Splits, leakage, validation, k-fold

**Q: How did you split the data?** By **time**, never randomly, with 14-day gaps:
- Train: 10 Apr 2013 – 16 Jun 2025 (616.4 M drive-days; 4.27 M after sampling; 28,672 failing drives)
- Validation: 1 Jul – 17 Dec 2025 (56.0 M drive-days; 2,099 failing drives)
- Test: 1 Jan – 16 Jun 2026 (57.6 M drive-days; 363,405 drives; 2,451 failing drives)

**Q: Why 14-day gaps?** The label looks 14 days ahead. Without a gap, the last training rows' labels
would be decided by failures inside the next period → leakage.

**Q: Why not a random split?** A drive's days would be in both train and test; the model partly
"recognises" the drive. We measured it: random row split gives 0.142 vs 0.086 honest — 1.7× too
optimistic.

**Q: Did you do k-fold cross-validation?**
Yes — **grouped 5-fold by drive**. 468,070 training drives shuffled (seed 42) into 5 folds. For each
fold, all rows of those drives were removed from training and the model retrained with identical
settings. Each fold's drives were then scored on the 2026 test period by the model that never saw
them. Unseen 0.074 ± 0.006 vs seen 0.077 ± 0.005 (pooled 0.0729 vs 0.0763, −4.5%, smaller than
fold-to-fold variation). ROC-AUC (0.918 vs 0.916) and tier capture unchanged. → Generalises to new
drives.

**Q: Were the removed drives used for validation or testing?** Testing only, on 2026 (both unseen
drives and an unseen time period). Nothing was tuned on them.

**Q: Why not ordinary k-fold?** It mixes time and drives → leakage (see random split above).

**Q: What is validation used for?** Only for decisions: alert threshold, tier cut-offs, daily
budget, early stopping/selection. The test set is touched once at the end.

**Q: Is there any leakage?** Features use only past data; medians from training only; time split
with gaps; undersampling on training only; decisions on validation only; pre-registered tests.

## B5. Model

**Q: Which model and why?**
LightGBM (gradient-boosted decision trees), 5-seed ensemble (average of 5 boosters with seeds 42, 7,
13, 99, 23). Why: best for tabular data, fast on hundreds of millions of rows, handles missing SMART
values natively, and gives **exact** TreeSHAP explanations. It beat logistic regression 3.6×
(0.078 vs 0.021).

**Q: Hyperparameters?** Tuned with Optuna (30 trials, TPE sampler) maximising AUPRC: 798 trees,
learning rate 0.022, 53 leaves, max depth 10, column subsampling 0.90 (row bagging not enabled),
L1 0.13, L2 4.96.

**Q: Why an ensemble of 5 seeds?** Small gain (+0.0008 AUPRC) but more stable scores and tiers
(single seeds ranged 0.0765–0.0782).

**Q: How did you handle imbalance?** 1:10 undersampling of negatives, **training set only**.
Validation and test keep the real rate.

**Q: Why not SMOTE?** SMOTE makes synthetic rows; on time-series it creates unrealistic drives and
changes the base rate; undersampling is simpler and our ablation (1:5, 1:20) showed 1:10 is fine.

**Q: Why not deep learning / LSTM / transformer?**
We tried: an LSTM for remaining-life (days to failure). It was poor at ranking which drive fails
first (C-index 0.54, near random) and fusing it with LightGBM made things worse. Trees on engineered
rolling features capture the trends cheaply. (See B11.)

**Q: Is the score a probability?** No — it is a ranking score (undersampling shifts it). We use it to
rank and to tier, not as a calibrated percentage (Brier 0.011, ECE 0.037 reported for completeness).

## B6. Threshold, tiers, budget

**Q: How is the alert threshold chosen?** Cost-based on validation: a missed failure costs 100× a
false alarm → minimise 100·FN + FP → threshold 0.73. Precision/recall at 0.73 on test: 3.6% / 57.4%.

**Q: How are tiers defined?** On validation: HIGH cut-off chosen so HIGH catches 50% of failing
drive-days (score ≥ 0.721); MEDIUM so HIGH+MEDIUM catch 80% (≥ 0.033); rest LOW.
On test: HIGH 4,841 drives, 67.3% of failing drives, precision 34.1%; MEDIUM 57,075 drives, +16.9%;
LOW 301,489 drives, 15.8% of failures, 0.1% fail.

**Q: Why 3.6% precision at the threshold but 34% in HIGH?** Different lists: the threshold alert list
is bigger; HIGH is the top 1.3%. Precision is low because failures are rare — 3.6% is still ~75×
the base rate.

**Q: What is the daily budget?** Instead of a threshold, alert on the top k = 2,074 drives per day (k
fixed on validation to match the threshold's catch rate). Pre-registered result: precision 4.02% →
4.58% (+14%), 22% fewer alerts, 69.5% → 67.2% caught. Workload stays constant even as scores drift.

**Q: How early do you warn?** The share of failing drives at/above the alert threshold rises from
34.6% thirty days before failure to 54.4% the day before.

## B7. Urgency and explanations

**Q: What is urgency?** An XGBoost survival model (AFT — accelerated failure time) predicts time to
failure; most drives never fail (censored), which survival models handle. We use it as a **fleet
percentile**: "share of the fleet expected to outlive this drive". C-index 0.847. It orders drives
*within* a tier; it never moves a drive to a higher tier. Mean urgency: HIGH 99.1, MEDIUM 82.1,
LOW 45.8.

**Q: Why not show "days left"?** Day predictions were unreliable; ranking is what works and what
the operator needs.

**Q: How do explanations work?** TreeSHAP gives each feature's contribution to the drive's score.
We take the feature that pushed risk up the most, map it to its SMART attribute, look that up in a
mitigation table → root cause and action by tier (HIGH: replace within 7 days; MEDIUM: next
maintenance window). A reason is given for 99.5% of at-risk drives.

## B8. The agent

**Q: What does the agent do?** Given one at-risk drive (fixed prediction, tier, cause), it calls three
tools — check_spare_parts_inventory, check_technician_availability, draft_maintenance_ticket — and
produces a **draft** ticket. A named human approves or rejects it.

**Q: Which LLM?** GPT-OSS-120B via Groq API, temperature 0. Simulation mode = deterministic rule
policy with the same tools, no API key. Tools (inventory, scheduling, ticketing) are simulated.

**Q: Why use an LLM at all?** To reason over tool results and write a clear ticket; but all safety
is in code, so a bad LLM output cannot cause harm.

**Q: What stops it doing something harmful?** Server-side guards: LOW drives never reach the agent;
the prediction is immutable; unknown tools rejected and inputs schema-checked; parts lookup locked to
the drive's model; MEDIUM capped at routine; serial/model/tier/cause filled by the server; max 6 turns,
3 tool calls per turn, 180 s; fallback ticket from rules if the agent fails; the ticket is only a
draft.

**Q: How did you test it?** 13 invariants on 64,743 drives (62,743 at-risk + 2,000 LOW): 0
violations. 10 scripted adversarial attacks (other drive's ID, tier escalation, injection): 10/10
blocked. Pre-registered enforcement study, 62 runs per arm incl. 30 prompt-injection cases:
GPT-OSS-120B broke no rules in either arm; the smaller GPT-OSS-20B broke rules in 8/62 runs with
prompt-only rules vs 1/62 with code-enforced guards (McNemar p = 0.039). → Enforce safety in code.

**Q: What is prompt injection?** Instructions hidden in data the LLM reads (e.g. in a field) trying to
make it change the tier or ticket another drive.

## B9. Drift monitoring and retraining

**Q: How do you know the model is getting worse without labels?** Labels arrive 14 days late, so we
monitor (1) alert volume vs validation and (2) PSI of the score distribution, plus (3) AUPRC on the
last 3 labelled months when available. RETRAIN if alert volume ≥ 1.25× or PSI ≥ 0.25 or AUPRC ≤ 0.75×
validation; WARN at 1.10× / 0.10 / 0.85×.

**Q: What happened in 2026?** Alert volume rose from 1.07× (Jan) to 1.28× (April) → RETRAIN in April,
ten months after training ended. Ranking quality had *not* dropped — the fleet aged and scores
drifted up. PSI stayed ≤ 0.013.

**Q: What is PSI?** Population Stability Index: Σ (actual% − expected%) · ln(actual%/expected%) over
score bins; measures how much a distribution has shifted.

**Q: How does automatic retraining work?** On RETRAIN: train on everything up to 14 days before the
gate window (old 1:10 sample + 1:10 sample of new rows; 4,852,394 rows incl. 580,998 new), same
features/hyperparameters/5 seeds; reset the threshold so the alert share matches validation (0.714);
compare with the deployed model on the last 17 labelled days; promote only if not worse by more than
0.003 AUPRC (0.117 vs 0.109 → passed) — and **only after an operator approves**; undo is possible.

**Q: Did retraining help?** Replay May–June 2026: AUPRC 0.0731 → 0.0786, alert volume 1.27× → 0.99×,
precision 3.2% → 4.0%. Fresh Q3 2026: 0.062 → 0.070 (+0.0078, CI +0.0031 to +0.0125, significant),
alert volume 1.35× → 1.04×.

## B10. Fresh quarter, robustness, ablations

**Q: What is the fresh quarter test?** Backblaze released Jul–Sep 2026 after all our models and
decisions were frozen. Pre-registered, run once: 28.2 M drive-days, 371,790 drives, 1,056 failing
(prevalence 0.038%). Deployed: AUPRC 0.062 [0.052, 0.074], 163× chance, drive ROC-AUC 0.893, HIGH
68.4%, HIGH+MEDIUM 83.5%. AUPRC is lower in absolute terms because failures were rarer; lift held.

**Q: What is pre-registration and why?** Writing the method and decision rule in a committed file
*before* seeing results, so we cannot adjust after the fact. Eight studies were pre-registered (incl.
identifiers, alert policy, shortcut audit, agent enforcement, training recipe, alarm policy,
auto-retraining, fresh quarter, and now the base-paper comparison). Materiality margin: 0.003 AUPRC.

**Q: Did you try to improve the model?** Yes, pre-registered training-recipe ablation on validation:
row bagging 0.0858, Optuna re-tune 0.0927 (best), recency weighting 0.0865/0.0856, 1:5 sampling
0.0803, 1:20 0.0852, combination 0.0902, vs shipped 0.0840. Best one on test gained only +0.0028
(below the 0.003 margin) and ROC-AUC did not improve → kept the shipped model.

**Q: Alarm policy?** "Alarm only after k of n high days" and per-model calibration: none beat the raw
daily score on validation (17.2% vs ≤16.9% detection at 0.1% false alarms) → kept raw score.

**Q: Industry-style metrics?** Failure detection rate at false-alarm rate 0.1% / 0.5% / 1%:
19.7% / 51.7% / 63.3%.

**Q: Confidence intervals — how?** Bootstrap resampling whole drives (B = 1000), because one drive's
days are not independent. Wilson intervals for proportions, McNemar for paired comparisons.

## B11. Things we tried that did not work (mentor asked to show)

*(These were measured on our earlier test split, 2024–25, where the model's AUPRC was 0.084 — not
comparable with the 2026 numbers.)*

**Q: Did you try LSTM?** Yes, an LSTM (~32.7k parameters) predicting remaining useful life in days.
MAE 42 days in the last 90 days before failure, but C-index 0.54 — almost random at ordering which
drive fails first. As an alert (RUL < 14 days) it had 0.1% precision. Replaced by the XGBoost
survival model for urgency (C-index 0.75 then, 0.847 now).

**Q: Did you try a hybrid / fusion model?** Yes — the proposal said hybrid, so we tested it properly.
LightGBM + LSTM combined five ways (A intercept-only sanity check, B logistic, C GBDT stacker,
D stacker + engineered features, E control): all worse than LightGBM alone (best 0.589 vs 0.605
drive-level AUPRC).
Then a pre-registered fusion-partner study (Amendment 03) asked whether *any* partner helps:
- **P-A** XGBoost survival: failed the screen (−0.039, CI −0.050 to −0.028); its signal was mostly
  recognising the failure day itself. But its ranking was good → it became our urgency model.
- **P-B** tuned XGBoost classifier: passed the screen narrowly; on test fused 0.0843 vs 0.0839
  (+0.0004, +0.5%, CI +0.0002 to +0.0006) — real but far below the 0.003 margin → not adopted
  (twice the complexity for no practical gain).
- **P-C** TCN on raw 30-day sequences: dropped before seeing P-B results (needed a new pipeline and
  GPU; recorded as a deviation).
Why fusion fails: two strong tree models on the same features agree; the extra signal sits in drives
LightGBM already ranks top.

**Q: Why keep failures in the report?** Shows the design choices were tested, not assumed.

## B12. Base paper

**Q: What is your base paper?** Ding, Li & Li, "MLP-LightGBM hard drive failure prediction with
transfer learning performance", IEEE ISPA 2024. They predict remaining useful life (RUL) for
Seagate ST4000DM000 using the 60 days before each failure (failing drives only), train 2013–2019,
validate 2020, test 2021–Mar 2023; test RMSE 5.04 days, MAE 2.74; and transfer to other Seagate
models.

**Q: How do you compare with it?** Different task: they regress days-left on drives already known to
fail; we detect which drives in the whole fleet will fail. Their RMSE cannot be compared with our
AUPRC. So we ran a pre-registered **like-for-like** run on their exact protocol (ST4000DM000,
3,838 train / 1,138 test failing drives) with our features:
- Predicting the average days-left: RMSE 17.30
- Our LightGBM with backward-looking features: RMSE **17.28** (MAE 14.9) — no better than the
  average. Same for three other Seagate models and for transfer.
- With per-drive normalisation over the whole 60-day window (their preprocessing idea): RMSE **1.92**.
Even inside the same years (grouped 5-fold) it is 16.9 vs 17.3, so it is not an era effect.

**Q: So you are worse than the base paper (5.04)?**
On their metric, yes by the pre-registered rule — honestly reported. But our finding is that
SMART data, used without looking at future days, hardly tells *how many* days are left inside the
last 60 (half of failing drives show no change in error counters in that window). That is exactly
why we rank and tier drives (which works: 162×) and use survival only for relative urgency.

**Q: Any concern with their method?** Their per-drive normalisation uses the whole window,
including days after the row being predicted. Power-on hours go up by one each day, so scaled
between the window's own min and max it literally encodes the position in the window → our variant
gets RMSE 1.9. Say: "our results are *consistent with* their low RMSE coming from that
preprocessing; we cannot run their code, so we don't claim it." Never say "they cheated".

**Q: What do you take from them?** LightGBM on engineered time features; we add whole-fleet
evaluation, explanations, the agent and drift control.

## B13. System, implementation, dashboard

**Q: Architecture?** Data preparation (Backblaze CSV → cleaning → 212 features) → offline model
development (time split, 1:10 sampling, LightGBM ensemble, threshold + tiers) → daily online loop
(score, tier, queue, urgency + SHAP for HIGH/MEDIUM, agent draft, human approval → work order) →
supporting modules (dashboard, daily scorer, drift monitor, auto-retraining).

**Q: Tech stack?** Python 3.12, pandas, PyArrow/Parquet, DuckDB, LightGBM 4.7, XGBoost 3.4, SHAP,
scikit-learn, Optuna, Groq API, SQLite, Streamlit 1.62, Matplotlib, Git/GitHub; Windows 11 laptop,
16 GB RAM.

**Q: How do you handle 730 M rows on 16 GB?** Quarter files, drive-partitioned batches (a drive's
whole history in one batch), streaming in row groups, DuckDB for out-of-memory queries, Parquet.

**Q: How does daily scoring work?** `score_day.py` keeps a per-drive state table (last known values
for the quarter, 30 days of core history for rolling stats). Each new day is one join: 369,953 drives
scored in 175 s (features 130 s). Checked against the batch pipeline: 99.995% same alerts, 99.99%
same tier, 99.5% same queue.

**Q: Work-order store?** SQLite (`operations/tickets.db`): tickets (draft → approved/rejected → done)
and an append-only events table. A named person is required; "agent" or empty names are refused.

**Q: Why DuckDB / Streamlit?** DuckDB: fast SQL on Parquet without a server. Streamlit: quick Python
dashboard, enough for an operator console.

**Q: Why do dashboard numbers differ slightly from the report** (e.g. 5,108 HIGH vs 4,841)? The
dashboard shows each drive's latest daily assessment (30 June 2026); the report counts drives over
the test-period evaluation. Same model, different snapshot.

**Q: Testing?** Unit (guards, work-order rules, policy invariants), integration (daily scorer vs
batch; 2026 pipeline parity: 351,584 matching records, 205/212 features identical), system
(end-to-end deployment, automatic retraining), regression (fresh install from lock file), security
(red team, prompt injection), model (held-out test, fresh quarter).

**Q: Reproducibility?** Numbered scripts per stage, fixed seeds, pinned `requirements-lock.txt`,
results files and pre-registrations in the GitHub repo.

## B14. Limitations and future work

- ~16% of failing drives give no SMART warning → stay LOW; no model on SMART alone can fix that.
- One operator's fleet (Backblaze); nine months of 2026; other fleets may differ.
- Scores are rankings, not calibrated probabilities.
- Agent tools are simulated; the enforcement study used two models of one family, 62 runs each.
- Training data was undersampled.
Future: other fleets and SSDs; live SMART collector (smartctl); real inventory/ticketing; on-premise
LLM for privacy; role-based approval; longer live run of daily scoring and retraining.

**Q: Applications elsewhere?** Any rare-failure sensor maintenance: SSDs/servers, wind turbines, EV
batteries, aircraft engines, telecom, industrial machines (datasets: NASA C-MAPSS, Alibaba SSD,
Azure PdM, wind-turbine SCADA).

## B15. Quick definitions

| Term | One line |
|---|---|
| AUPRC | Area under precision–recall curve; good for rare events; random = prevalence |
| Lift | AUPRC ÷ prevalence (162×) |
| ROC-AUC | Probability a random positive is ranked above a random negative; insensitive to imbalance |
| Precision / Recall | Of alerts, how many fail / of failures, how many alerted |
| C-index | Survival-ranking accuracy; 0.5 random, 1 perfect |
| AFT | Accelerated failure time survival model |
| SHAP / TreeSHAP | Feature contributions to one prediction; exact for trees |
| PSI | Population Stability Index, distribution shift |
| Censored | Drive not yet failed when observation ends |
| RUL | Remaining useful life (days to failure) |
| FDR / FAR | Failure detection rate / false-alarm rate |
| Pre-registration | Method and decision rule fixed before results |
| Drive-day | One drive on one day (one row) |

## B16. Numbers to memorise

0.078 AUPRC · 162× · ROC-AUC 0.886 (drive-day) / 0.908 (drive) · HIGH 1.3% of fleet → 67% of
failures, 34% precision · HIGH+MED 84% · threshold 0.73 · tiers 0.721 / 0.033 · budget 2,074/day,
+14% precision, −22% alerts · C-index 0.847 · 13/13 rules, 10/10 attacks, 8/62 vs 1/62 ·
unseen drives 0.074 vs 0.077 · Q3: 163×, 0.062 → 0.070 retrained · 212 features · 730 M drive-days ·
test 57.6 M drive-days, 363,405 drives · 370k drives scored in < 3 min.
