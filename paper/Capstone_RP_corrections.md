# Corrections for Capstone_RP (checked against the latest results, 17 Nov 2026)

Legend: 🔴 = wrong fact or meaning (must fix) · 🟡 = new result missing · ⚪ = wording, typo or format

---

## Title and authors

| # | Your text | Change to | Why |
|---|---|---|---|
| ⚪1 | "…for Large-Scale Storage System" | "…for Large-Scale Storage **Systems**" | Plural; the study covers a whole fleet |
| ⚪2 | "Department of CSE(AIML)" | "Dept. of CSE (AI & ML)" (space before the bracket; same format for everyone) | Consistency |
| ⚪3 | "Raksha" | Full name, e.g. "Raksha Nayaka" | Use the full published name |
| ⚪4 | Gmail addresses | Official PES emails where possible | Conferences prefer institutional emails |
| ⚪5 | "XXX-X-XXXX-XXXX-X/XX/$XX.00 ©20XX IEEE" | Leave as is | The conference supplies this line after acceptance |

## Abstract

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴6 | "Failure after 14 days is predicted" | "Failure **within** the next 14 days is predicted" | "After" says the opposite of what the model does |
| 🔴7 | "at a true positive rate of 0.048 percent" | "at the real failure rate of 0.048 percent" | A true positive rate is recall, a different metric |
| 🔴8 | "a daily alert budget that is adjustable improves the accuracy of new alerts by 14 percent, while using a threshold that is constant results in 22 percent fewer alerts" | "a fixed daily alert budget raises the **precision** of new alerts by 14 percent over a fixed threshold **while issuing** 22 percent fewer alerts" | Reversed: the *budget* gives fewer alerts, not the threshold; and it's precision, not accuracy |
| 🔴9 | "validated in 64,743 trials" | "verified on 64,743 **drives**" | They are drives, not trials |
| 🔴10 | "and a tool for creating maintenance tickets is used, but these need approval from a human" | "and a tool-using language-model agent drafts maintenance tickets that a human must approve" | The agent, which is the key part, is missing |
| 🔴🟡11 | "In a pre-registered matched study, an open-weight model was provided, and in 62 cases, it did not break any of the rules, prompt injections are a total of thirty." | "In a pre-registered paired study with the same rules given only in the prompt, a large open-weight model broke none of them in 62 cases, 30 of them prompt injections, while a smaller one broke them in 8 of 62 runs against 1 with the guards." | Missing what was tested ("only in the prompt") and the new GPT-OSS-20B result; "matched" should be "paired" |
| ⚪12 | "Our system combines end-to-end failure management, leveraging…" | "We present an end-to-end failure-management system built on…" | Meaning unclear |
| ⚪13 | "prediction results, often published, are based on rebalanced test data, which fails to reveal" | "published prediction results are often reported on rebalanced test data, which hides" | Grammar |
| ⚪14 | "212 SMART-derived characteristics" | "212 SMART-derived features" | Standard term |
| ⚪15 | "data(730", "0.078(162" | "data (730", "0.078 (162" | Missing spaces |
| ⚪16 | "Risk tiers recalibrated for recall purposes" | "Recall-calibrated risk tiers" | They were calibrated once, not recalibrated |
| ⚪17 | "TreeSHAP attributions are aligned with underlying causes" | "TreeSHAP attributions are mapped to root causes and actions" | Meaning |
| ⚪18 | "a flawed day count" | "an unreliable day count" | Tone |
| ⚪19 | Keywords | "hard disk drive failure prediction, SMART, gradient boosting, class imbalance, explainability, concept drift, predictive maintenance, large language model agents" | Standard keyword phrasing |

## I. Introduction

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴20 | "only 0.048 percent of the total observations were classified as positive" | "only 0.048 percent of drive-days are followed by a failure within 14 days" | "Classified" means the model predicted it; this is the true label rate |
| ⚪21 | "Predictive maintenance, which scores every day" | "…which scores every drive every day" | A word is missing |
| ⚪22 | Contribution 1: "seven common evaluation methods" | "seven common evaluation shortcuts"; add "a balanced test set 11.8-fold" | Correct term; the most important number is missing |
| 🟡23 | Contribution 3 (the whole bullet) | "An approval-gated maintenance agent whose safety rules are enforced by the server and verified exhaustively and adversarially, and a pre-registered paired study of prompt-only against code-enforced rules: with the rules stated only in its prompt, GPT-OSS-120B broke none of eight rules in 62 cases, 30 of them injections, but GPT-OSS-20B broke them in 8 of 62, against 1 with the guards." | Old result; the bullet's order was also scrambled (result before what was built) |
| ⚪24 | Contribution 4: "unsupervised drift monitor" | "label-free drift monitor" | "Unsupervised" means something else in ML |

## II. Related Work

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴25 | "although many incidents go unnoticed" | "but that many failures occur without warning" | Failures are noticed; they give no SMART warning beforehand |
| 🔴26 | "Seagate ST400DM000" | "Seagate **ST4000DM000**" | Model number typo |
| 🔴27 | "do not compare the error figures when necessary" | "do not compare error figures directly" | Changes the meaning |
| ⚪28 | "forecasted disk renewal" | "predicted disk replacement" | Meaning |
| ⚪29 | "hard drives,Using the 60 days prior to each failure, and reporting a test RMSE within five days, two aspects…" | "…ST4000DM000 drives, using the 60 days before each failure, and report a test RMSE near five days. Two aspects of this protocol differ from ours." | Run-on sentence; "within" changes the meaning |
| ⚪30 | "Initially, its test set" | "First, its test set" | "Initially" means "at first in time" |
| ⚪31 | "enhanced with Optuna [12]" | "tuned with Optuna [12]" | Optuna tunes hyperparameters |
| ⚪32 | "survival model [13] the evaluation used the concordance index [14];" | "survival model [13] evaluated with the concordance index [14];" | Grammar |

## III. Data and Evaluation Protocol

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴33 | "36 rolling averages over 7, 30 and 21 days, and standard deviations" | "36 rolling means and standard deviations over 7, 14 and 30 days" | The windows are 7, **14** and 30 days, not 21 |
| 🔴34 | "Six consecutive daily variations" | "six day-over-day deltas" | Meaning |
| 🔴35 | "driving age" | "drive age" | Typo |
| 🔴36 | "All windows appear in reverse direction only" | "All windows look backwards only" | Means they use only past data |
| 🔴37 | "Four studies, including the infrastructure-identifier ablation study and the alert-policy study,their decision rules were fixed by the audit shortcut and the agent enforcement study, before any results were observed" | "Four studies (the infrastructure-identifier ablation, the alert-policy study, the shortcut audit and the agent enforcement study) fixed their decision rules in a committed pre-registration before any result was seen" | Says the audit fixed the rules for the others, which is wrong |
| ⚪38 | "the objective is 1" | "the label is 1" | "Objective" is the wrong term |
| ⚪39 | "only advance warning is given" | "so only advance warning is rewarded" | Meaning |
| ⚪40 | "by December 2025, when both could operate" | "on December 2025, where both can run" | "By" changes the meaning |
| ⚪41 | "Drive-level AUPRC scores evaluate the latest record of each drive against its failure history" | "…against whether it ever fails within the horizon" | Meaning |
| ⚪42 | "One drive's rows, independence does not hold" | "Rows of one drive are not independent" | Grammar |
| ⚪43 | "(vaults, pod, …)" | "(vault, pod, …)" | Typo |
| ⚪44 | Table I: "Validatio / n" breaks | Widen the first column | Format |

## Section numbering

| # | Problem | Fix |
|---|---|---|
| 🔴45 | "III. SYSTEM DESIGN" repeats III | System Design = **IV**, Results = **V**, Discussion = **VI**, Conclusion = **VII** (Section III-C refers to "Section V-F", which only works with this numbering) |

## IV. System Design

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴46 | "a learning rate of **0.22**" | "a learning rate of **0.022**" | Wrong by ten times |
| 🔴47 | "Not raw scores, but tiers, are used to assess operators" | "Operators work from tiers, not raw scores" | Tiers don't assess operators |
| 🔴48 | "a medium-sized drive is scheduled for maintenance" | "a MEDIUM drive is planned for the next maintenance window" | MEDIUM is the risk tier, not drive size |
| 🔴49 | "an unrelated drive cannot be marked as urgent" | "a non-HIGH drive cannot be scheduled as urgent" | Wrong rule |
| 🔴50 | "a ticket issuance" | "a ticket draft" | The agent never issues; it only drafts (key safety point) |
| 🔴51 | "The server, along with the prompt, upholds" | "The server, not only the prompt, enforces" | Opposite emphasis |
| 🔴52 | "The fleet urgency is the percentage of a benchmark fleet that the model forecasts will surpass the lifecycle duration" | "Fleet urgency is the share of a reference fleet that the model expects to outlive the drive" | Meaning lost |
| 🔴53 | "Tier work is ordered to remain within a tier according to urgency orders, without moving to a higher tier." | "Urgency orders work within a tier and never moves a drive to a higher tier." | Garbled |
| 🔴54 | "The no-network fallback and evaluation reference are components of a deterministic rule policy" | "A deterministic rule policy with the same tools is the no-network fallback and the evaluation reference" | Reversed |
| ⚪55 | "This project distinguishes prediction, whose fixed outcomes are generated, from action, which requires approval by an operator(Fig. 1)" | "The system separates prediction, which produces immutable model outputs, from action, which an operator approves (Fig. 1)." | Meaning |
| ⚪56 | Fig. 1 caption | "System architecture. Prediction outputs are immutable inputs to the agent; every ticket requires human approval." | Meaning |
| ⚪57 | "aligning data through March 2024 and boosting AUPRC" | "fitting on data to March 2024 and maximising AUPRC" | Meaning |
| ⚪58 | "penalties of 0.13 and 4.96" | "L1 and L2 penalties of 0.13 and 4.96" | Says which penalty is which |
| ⚪59 | "with a missed failure of 100 false alarms" | "with a missed failure costed at 100 false alarms" | Meaning |
| ⚪60 | "An accelerated-failure-time model [13] using XGBoost [13]" | "An XGBoost accelerated-failure-time model [13]" | Duplicate citation |
| ⚪61 | "optimized on a full-validation drive sample" | "tuned on a whole-drive sample of validation" | Meaning |
| ⚪62 | "Failures occurring on or after the last day of a split" | "Failures after a split's last day" | "On" is wrong |
| ⚪63 | "the strongest risk-increasing root cause and actions is identified in a curated table" | "The strongest risk-increasing feature, with rolling and delta variants mapped to their base attribute, is looked up in a curated table of root causes and actions." | Grammar |
| ⚪64 | "as if it were irrevocable evidence" | "as immutable evidence" | Meaning |
| ⚪65 | "limited by tool steps, time, and duration" | "bounded in tools, turns and time" | "Time" and "duration" repeat |

## V. Results

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴66 | "On average, one alert day precedes a failure when the threshold is reached." | "At the alert threshold, about one alerted drive-day in 28 precedes a failure." | Wrong number |
| 🔴67 | "the normalized read error rate, and the raw SMART 1 (start/stop count) as well as the raw SMART 4 (read error rate)" | "normalised and raw SMART 1 (read error rate), raw SMART 4 (start/stop count)" | SMART 1 and 4 are swapped |
| 🔴68 | "1:10 student to teacher ratio" | "1:10 class ratio" | Wrong: it is the ratio of failing to healthy rows |
| 🔴69 | "The split by drive increases the AUPRC from 0.086… to 0.142" | "Against the split by drive, the random row split raises AUPRC from 0.086 [0.073, 0.101] to 0.142 [0.131, 0.157]" | Reversed |
| 🔴70 | "ROC-AUC increases, but the AUPRC drops by 2 percent due to changes in identifiers" | "…while raising ROC-AUC, and the identifiers change AUPRC by only 2 percent" | Wrong meaning |
| 🔴71 | "with only one in every 28 being true" | "so an operator would expect almost every alert to be real, when in deployment only about one in 28 is" | Meaning |
| 🔴72 | "54,4 percent" | "54.4 percent" | Typo |
| 🔴73 | "15.8% of falling SSDs" | "15.8 percent of failing drives" | These are hard drives, not SSDs |
| 🔴74 | "k set to 2.074" | "k = 2,074" | Decimal point instead of comma |
| 🔴75 | "the accuracy of new alerts" | "the precision of new alerts" | Different metric |
| 🔴76 | "along with 22 fewer alerts" | "with 22 percent fewer alerts" | Missing "percent" |
| 🔴77 | "for a catch rate increase of 2.2 points" | "at a cost of 2.2 points of catch rate" | It is a decrease (69.5% → 67.2%) |
| 🔴78 | "Limited funds mean a shift from broad coverage to fine precision" | "Smaller budgets trade coverage for precision" | "Budget" means alert budget, not money |
| 🔴79 | "at 100 alerts each day, 7 percent of flagged drive-days" | "**17.7** percent" | Wrong number (it is "about one in six") |
| 🔴80 | "For each of the 2,522 recordings with a failure observed on the first 2026 test drives (363,404 total drives)" | "On each test drive's first 2026 observation (363,404 drives, **2,552** with a recorded failure)" | 2,522 is a typo; meaning |
| 🔴81 | "thus preferring the larger MEDIUM tier over duplicating it" | "so it orders the large MEDIUM tier rather than repeating it" | Meaning |
| 🔴82 | "the winning version among the five seeds adheres to the pre-registered rules" | "and the version with identifiers wins in all five seeds. By the pre-registered rules this is a reversal: the identifiers carry a small amount of signal." | Lost the result |
| 🟡83 | "One server mechanism, kept in both arms, still mattered: 13 of 48… GPT-OSS-20B secondary result." (highlighted) | Replace the highlight with: "With the smaller GPT-OSS-20B the guards mattered: arm P broke a rule in 8 of 62 runs, arm E in 1 (McNemar p = 0.039). Seven were at-risk drives left without a ticket by a truncated response, which arm E's fallback ticket covered; the other, in each arm, was the day-count injection, a free-text rule code cannot block." | New result |
| ⚪84 | "applying each to the honest protocol" | "each alone" | Meaning |
| ⚪85 | "Five re-evaluate the test predictions" | "Five re-score the same test predictions" | Meaning |
| ⚪86 | "Counting the failure-day row as a success adds 2,410 roes" | "…as a positive adds 2,410 conspicuous rows" | Typo and wrong term |
| ⚪87 | "Not every shortcut increases accuracy" | "Not every shortcut inflates AUPRC" | Wrong metric |
| ⚪88 | "Increasing the threshold on the test set" | "Tuning the threshold on the test set" | Meaning |
| ⚪89 | "of its drivers fails" | "of its drives fails" | Typo |
| ⚪90 | "precision gain exceeds zero" | "precision gain has a 95% CI above zero" | The rule is about the confidence interval |
| ⚪91 | "Alongside the pre-registration of a persistence rule…, it was worse" | "A persistence rule… was pre-registered alongside it and was worse on both metrics." | Grammar |
| ⚪92 | "faltering drives" | "failing drives" | Wrong word |
| ⚪93 | Table III header "AUPR C", "× hones t" | Widen the columns | Format |

## VI. Discussion and Limitations

| # | Your text | Change to | Why |
|---|---|---|---|
| 🟡94 | "Explicit prompt rules were enough for a capable model; we keep the server guards because they cost nothing when it complies and bound what a weaker or compromised model could do." | "Prompt rules were enough for the larger model but not the smaller; the server guards cost nothing when the model complies and caught each ticket it failed to file." | New result |
| 🟡95 | "The agent study covers one main model and 62 cases" | "The agent study covers two models of one family and 62 cases each" | New result |

## VII. Conclusion and back matter

| # | Your text | Change to | Why |
|---|---|---|---|
| 🔴96 | "DiskGuard demonstrates that…" | "This work shows that…" | The system name is no longer in the title or anywhere else |
| 🔴97 | "Using data from another operator's fleet, future work will focus on automating the retraining triggered by the drift monitor and validating the system." | "Future work includes automating the retraining that the drift monitor triggers and validating the system on a second operator's fleet." | Two separate items were merged |
| 🔴98 | "Blackblaze" (Data availability and ref. [18]) | "Backblaze" | Name typo |
| 🔴99 | "https://github.com/rakshitha-m/" | "https://github.com/rakshithaaa-m/capstone" | Wrong link |

## References

| # | Ref. | Fix |
|---|---|---|
| ⚪100 | [2], [6], [7], [9], [11], [12], [17] | "proc." → "Proc." |
| ⚪101 | [4] | "B. Luo. T. Patel" → "B. Luo, T. Patel"; "W. Shi. “Making" → "W. Shi, “Making" |
| 🔴102 | [5] | "imbalance datasheets" → "imbalanced datasets" |
| ⚪103 | [11] | "abd" → "and" |
| ⚪104 | [13] | "modal" → "model"; "J Computational" → "J. Computational" |
| 🔴105 | [15] | "Lunderberg" → "Lundberg" |
| 🔴106 | [16] | "A. M. Lundberg" → "S. M. Lundberg"; "pp. 56-57" → "pp. 56–67" |
| 🔴107 | [18] | "Blackblaze" → "Backblaze"; "Sats" → "stats"; URL "https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data" (currently "blackblaze" and cut off) |
| ⚪108 | End of page | Delete the stray "::" |

**Totals: 108 items: 50 🔴 must fix (one of them also adds the new result), 5 🟡 new results, 54 ⚪ wording, typo or format.**
