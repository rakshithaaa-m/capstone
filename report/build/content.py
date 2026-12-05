# Report body. Markup: H1/H2/H3 headings, P paragraph, B bullets, F figure, T table, EQ equation,
# ALG pseudocode. {c:key} cites a reference; {fig:x} {tab:x} {eq:x} {alg:x} cross-reference labels.

TITLE = "Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance for Large-Scale Storage Systems"
SHORT_TITLE = "Explainable Hard-Drive Failure Prediction with Agent-Assisted Maintenance"

ABSTRACT = [
    "Hard drives fail rarely one at a time but daily across a large data-centre fleet, and many published "
    "predictors are scored on rebalanced test sets that hide how many false alarms an operator would face. "
    "This project builds an end-to-end, explainable failure-management system on thirteen years of public "
    "Backblaze SMART data (730 million drive-days). A five-seed LightGBM ensemble over 212 features predicts "
    "failure within 14 days; evaluated on the first half of 2026 at the real failure rate of 0.048 percent, "
    "it reaches a drive-day AUPRC of 0.078 (162 times the base rate) and a drive-level ROC-AUC of 0.908.",
    "Recall-calibrated tiers place 67 percent of failing drives in a HIGH tier holding 1.3 percent of the "
    "fleet, a survival model ranks urgency, TreeSHAP names the root cause, and a language-model agent drafts "
    "maintenance tickets that a human approves under server-enforced safety rules. A drift monitor signals "
    "when to retrain.",
]

C = []
def H1(n, t): C.append(("h1", n, t))
def H2(n, t): C.append(("h2", n, t))
def H3(n, t): C.append(("h3", n, t))
def P(t): C.append(("p", t))
def B(*items): C.append(("b", list(items)))
def F(img, cap, width=15.0, label=None): C.append(("fig", img, cap, width, label))
def T(cap, head, rows, widths=None, label=None): C.append(("tab", cap, head, rows, widths, label))
def EQ(t, label=None): C.append(("eq", t, label))
def ALG(cap, lines, label=None): C.append(("alg", cap, lines, label))

# =====================================================================================
H1("1", "INTRODUCTION")
H2("1.1", "Background")
P("Hard disk drives remain the dominant medium for bulk storage in large data centres, because they offer "
  "the lowest cost per terabyte for data that must stay online. A single drive is reliable, but a fleet of "
  "hundreds of thousands of drives is not: large field studies report annual replacement rates of a few "
  "percent, well above the figures printed on manufacturers' datasheets {c:schroeder}, {c:pinheiro}. At fleet "
  "scale, therefore, failures are not exceptional events but a daily operational workload. Every failure "
  "forces a rebuild of the lost data from redundant copies and opens a window during which the affected "
  "storage group has less protection against a second failure.")
P("Modern drives report their own health through SMART (Self-Monitoring, Analysis and Reporting Technology), "
  "a set of counters such as reallocated sectors, pending sectors, read errors, temperature and power-on "
  "hours. SMART telemetry has been the standard input for drive-failure prediction for more than two decades "
  "{c:hamerly}, {c:hughes}, {c:botezatu}, {c:lu}. The idea of predictive maintenance is simple: score every drive "
  "every day, and replace or migrate those that are likely to fail before they actually do.")
P("Since 2013 the cloud-storage company Backblaze has published one SMART record per drive per day for its "
  "entire fleet {c:backblaze}. This dataset, which now exceeds 730 million drive-days, has become the main "
  "public benchmark for drive-failure research and is the data source for this project.")

H2("1.2", "Motivation")
P("Drive failure within a short horizon is an extremely rare event. In the test period used in this project, "
  "only 0.048 percent of drive-days are followed by a failure within 14 days. A model that always predicts "
  "\"healthy\" is therefore 99.95 percent accurate, and accuracy says nothing about whether the drives at the "
  "top of a ranking, which are the ones an operator actually inspects, are the right ones {c:saito}. Many "
  "published results are nevertheless computed on test sets that have been rebalanced to a much higher "
  "failure rate, or on random splits that place days of the same drive in both training and test data. Such "
  "results cannot be compared with deployment, where every alert costs an engineer's time.")
P("A second gap is operational. A failure probability alone does not tell an operator which drive to "
  "replace first, why the drive is at risk, or what to do about it. Language-model agents can turn a "
  "prediction into a draft action, but an agent that can be talked into changing a risk tier or filing a "
  "ticket for the wrong drive is a liability in a production data centre. This project is motivated by the "
  "need for a complete, honestly evaluated system that answers the operator's questions and keeps a human "
  "in control of every action.")

H2("1.3", "Scope of the Project")
P("The project covers the full path from raw telemetry to an approved maintenance ticket:")
B("prediction of failure within the next 14 days from daily SMART records of a multi-vendor fleet;",
  "risk tiers (HIGH, MEDIUM, LOW) and a daily alert queue sized to a fixed operator workload;",
  "an urgency ranking that orders drives inside each tier;",
  "a plain-language root cause and recommended action for every at-risk drive;",
  "a tool-using language-model agent that drafts maintenance tickets which a human approves;",
  "a dashboard for operators and a label-free monitor that signals when the model should be retrained;",
  "evaluation of every component at the real failure rate, with pre-registered decision rules.")
P("Executing real maintenance actions, integrating with a specific vendor's ticketing system and predicting "
  "an exact number of days to failure are outside the scope; the agent's tools are simulated, and urgency "
  "is reported as a ranking.")

H2("1.4", "Objectives")
B("To build a failure predictor that is trained and evaluated strictly forward in time and measured at the "
  "true failure prevalence.",
  "To convert scores into operator-facing decisions: calibrated tiers, a fixed daily alert budget and an "
  "urgency ranking.",
  "To explain each at-risk prediction with its dominant SMART signal and map it to a tier-aware action.",
  "To design an approval-gated agent whose safety rules are enforced by the server rather than only by the "
  "prompt, and to test whether that enforcement is necessary.",
  "To quantify how common evaluation shortcuts inflate reported results for the same model.",
  "To monitor the deployed model for drift without waiting for failure labels.")

H2("1.5", "Contributions")
B("A five-seed LightGBM predictor evaluated on 57.6 million held-out drive-days from 2026 at true "
  "prevalence, with drive-clustered confidence intervals.",
  "A pre-registered audit of seven evaluation shortcuts showing that a balanced test set alone inflates "
  "AUPRC 11.8-fold and four stacked shortcuts turn 0.078 into 0.988 for the same model.",
  "Recall-calibrated tiers, a pre-registered daily alert budget, a survival-model urgency ranking and "
  "TreeSHAP explanations mapped to actions.",
  "An approval-gated maintenance agent with server-enforced guard rails, verified on 64,743 drives and ten "
  "adversarial scenarios, and a pre-registered study comparing prompt-only with code-enforced rules.",
  "A label-free drift monitor and an operator dashboard that bring all of the above together.")

H2("1.6", "Organisation of the Report")
P("Chapter 2 defines the problem formally. Chapter 3 reviews the literature on drive-failure prediction, "
  "evaluation practice, explainability and language-model agents. Chapter 4 specifies the requirements, and "
  "Chapter 5 presents the high-level and low-level design. Chapter 6 describes the methodology, Chapter 7 the "
  "implementation with pseudocode and testing, and Chapter 8 the experimental results. Chapter 9 concludes "
  "and outlines future work. Appendix A lists definitions and acronyms, and Appendix B is the user manual.")

# =====================================================================================
H1("2", "PROBLEM DEFINITION")
H2("2.1", "Problem Statement")
P("Given the daily SMART telemetry of a large, heterogeneous fleet of hard drives, the task is to identify, "
  "each day, the drives that are likely to fail within the next 14 days; to rank them by risk and urgency "
  "within a workload an operations team can handle; to explain each prediction in terms of a physical "
  "cause; and to draft a maintenance action that a human approves. The system must be evaluated under the "
  "conditions it will face in deployment: on future data, at the real failure rate, and with the rules that "
  "govern its automated parts enforced in code.")

H2("2.2", "Formal Definition")
P("Let d index drives and t index days. Each drive-day has a feature vector x(d,t) built only from the "
  "drive's records up to day t. If drive d fails on day f(d), the binary label is defined in {eq:label}.")
EQ("y(d,t) = 1  if 1 ≤ f(d) − t ≤ 14,   otherwise y(d,t) = 0", "label")
P("The failure day itself is labelled 0, so the model is rewarded only for advance warning, and drives that "
  "never fail are always 0. A scoring function s(x) produces a ranking score. The primary evaluation metric "
  "is the area under the precision-recall curve (AUPRC) over all drive-days of the test period, reported "
  "together with its lift over the positive rate π, as in {eq:lift}.")
EQ("Lift = AUPRC / π,   where π = fraction of positive drive-days in the test period", "lift")
P("Fourteen days was chosen because it matches the time an operator needs to order a spare and schedule a "
  "replacement.")

H2("2.3", "Challenges")
H3("2.3.1", "Extreme Class Imbalance")
P("With roughly one positive in two thousand drive-days, both training and evaluation are dominated by "
  "healthy records. Training must rebalance the data, while evaluation must not, or the measured precision "
  "will not match what operators experience.")
H3("2.3.2", "Temporal Change")
P("The fleet ages, new drive models enter service and old ones are retired. A model trained on past years "
  "must be tested on later data, and its behaviour must be monitored after deployment.")
H3("2.3.3", "Evaluation Shortcuts")
P("Random row splits, balanced test sets, labelling the failure day as positive and tuning thresholds on the "
  "test set can each make a model look far better than it is {c:kaufman}, {c:kapoor}. The size of these "
  "effects on drive-failure data needs to be measured.")
H3("2.3.4", "Actionability and Safety")
P("Operators need tiers, a manageable queue, a reason and an action, not a probability. When a language "
  "model drafts the action, its behaviour must be bounded, because data passed to the model can contain "
  "instructions that try to change its behaviour {c:greshake}.")

H2("2.4", "Assumptions")
B("Backblaze failure records are a reasonable proxy for drive failures, although some removals may have "
  "other causes.",
  "SMART attributes are reported consistently enough within a drive model to be compared over time.",
  "A missed failure is far more costly than a false alarm; this project uses a ratio of 100 to 1.",
  "Spare-parts, technician and ticketing systems can be represented by simulated tools for this study.")

# =====================================================================================
H1("3", "LITERATURE REVIEW")
P("This chapter reviews field studies of disk failures, statistical and machine-learning predictors, deep "
  "learning and remaining-useful-life (RUL) models, the base paper of this project, work on evaluation "
  "pitfalls, and the explainability and agent techniques the system builds on.")

H2("3.1", "Field Studies of Disk Failures")
H3("3.1.1", "Disk Failures in the Real World (Schroeder and Gibson)")
P("Schroeder and Gibson {c:schroeder} analysed replacement logs for about 100,000 drives in several large "
  "production systems. They found that annual replacement rates typically exceeded the 0.88 percent implied by "
  "datasheet MTTF values, often by a large factor, and that replacement rates rose steadily with age rather "
  "than following the flat bottom of the classic bathtub curve. The study established that failures are a "
  "routine fleet-scale workload, which is the starting point of this project.")
H3("3.1.2", "Failure Trends in a Large Disk Drive Population (Pinheiro et al.)")
P("Pinheiro, Weber and Barroso {c:pinheiro} studied more than 100,000 drives at Google. Some SMART attributes, "
  "notably scan errors, reallocations and pending sectors, were strongly associated with subsequent failure, "
  "but a large fraction of failed drives showed no SMART warning at all. The authors concluded that SMART "
  "alone is unlikely to support accurate predictions for individual drives. This ceiling reappears in the "
  "present project as the 15.8 percent of failing drives that remain in the LOW tier.")

H2("3.2", "Statistical and Classical Machine-Learning Predictors")
H3("3.2.1", "Bayesian Approaches (Hamerly and Elkan)")
P("Hamerly and Elkan {c:hamerly} were among the first to treat drive-failure prediction as a learning "
  "problem, applying naive Bayes and a mixture-model approach to SMART data supplied by a manufacturer. "
  "They framed the task as anomaly detection at a very low false-alarm rate, a framing that remains "
  "relevant because false alarms are what make a predictor unusable in practice.")
H3("3.2.2", "Improved Disk-Drive Failure Warnings (Hughes et al.)")
P("Hughes et al. {c:hughes} showed that statistical tests on SMART attributes, such as rank-sum tests over "
  "recent samples, detect more failures than the manufacturers' built-in attribute thresholds at a "
  "comparable, low false-alarm rate. Murray et al. {c:murray} later compared several learning methods on a "
  "small dataset of 369 drives (178 good and 191 failed), split at random into training and test sets. That "
  "nearly balanced class mix is very different from a production fleet, a point examined in Chapter 8.")
H3("3.2.3", "Proactive Prediction in Large Storage Systems (Zhu et al.)")
P("Zhu et al. {c:zhu} trained neural-network and support-vector-machine predictors on SMART data from a "
  "production data centre and reported high detection rates at low false-alarm rates on the drive models "
  "studied. Their work moved the field towards larger, operational datasets.")
H3("3.2.4", "Classification and Regression Trees (Li et al.)")
P("Li et al. {c:li} applied classification and regression trees to SMART data, using the regression variant "
  "to express a drive's health degree rather than a binary label. Tree models were attractive because they "
  "are interpretable and handle unscaled, heterogeneous attributes, properties that also motivate the "
  "gradient-boosted trees used here.")

H2("3.3", "Large-Scale Learning on Fleet Data")
H3("3.3.1", "Predicting Disk Replacement (Botezatu et al.)")
P("Botezatu et al. {c:botezatu} used the Backblaze dataset to predict disk replacement. They selected "
  "informative time windows before failure, handled the strong class imbalance in training, and trained "
  "tree-based classifiers that reached high detection rates. The study demonstrated that public fleet data "
  "can support learning-based prediction at scale.")
H3("3.3.2", "Proactive Error Prediction (Mahdisoltani et al.)")
P("Mahdisoltani, Stefanovici and Schroeder {c:mahdisoltani} predicted sector errors, rather than whole-drive "
  "failures, from field data, and showed that tree ensembles such as random forests outperform simple "
  "threshold rules. They also discussed how predictions can drive concrete actions such as proactive "
  "scrubbing.")
H3("3.3.3", "Predicting Disk Errors in Cloud Systems (Xu et al.)")
P("Xu et al. {c:xu} predicted disk errors in a large cloud service by combining SMART with system-level "
  "signals, and ranked drives with a cost-sensitive approach so that operators act on the most at-risk "
  "drives first. Ranking under a limited budget is the same operational view taken by the daily alert "
  "budget in this project.")
H3("3.3.4", "Making Predictions SMARTer (Lu et al.)")
P("Lu et al. {c:lu} combined SMART attributes with performance metrics and the physical location of drives "
  "in a large production fleet and showed that the extra signals improve prediction. Location features, "
  "however, describe one operator's infrastructure; the present project tests the equivalent Backblaze "
  "identifiers explicitly and excludes them for portability.")

H2("3.4", "Deep Learning and Remaining-Useful-Life Models")
P("A second line of work models the sequence of SMART readings before failure. Dos Santos Lima et al. "
  "{c:lima} used LSTM networks to predict failures from recent SMART history. Coursey et al. {c:coursey} "
  "estimated the remaining useful life of drives with bidirectional LSTMs, and Mohapatra and Sengupta "
  "{c:tfbest} proposed TFBEST, a transformer with learnable positional encoding for failure prediction. "
  "These models are typically trained and evaluated on drives that eventually fail, which suits RUL "
  "regression but does not measure false alarms on the healthy majority of a fleet.")

H2("3.5", "Base Paper: MLP-LightGBM Failure Prediction (Ding et al.)")
H3("3.5.1", "Approach")
P("Ding, Li and Li {c:ding} combine an MLP time-mixing stage with LightGBM to regress the remaining useful "
  "life of Seagate ST4000DM000 drives, using the 60 days before each failure, and study transfer to other "
  "drive models.")
H3("3.5.2", "Results")
P("The paper reports a test RMSE of roughly five days on its RUL task.")
H3("3.5.3", "Limitations Relevant to This Project")
P("Two properties of the protocol differ from the deployment setting addressed here. First, its test set "
  "contains only drives that fail, so it cannot measure how many healthy drives would be flagged. Second, "
  "each drive is min-max normalised over its whole recorded window, which includes readings that a daily "
  "scorer would not yet have seen. This project therefore addresses the complementary task of detecting "
  "imminent failure across a whole multi-vendor fleet at the real failure rate, and does not compare error "
  "figures directly.")

H2("3.6", "Evaluation Practice for Rare Events")
P("Saito and Rehmsmeier {c:saito} showed that precision-recall curves are more informative than ROC curves on "
  "imbalanced data, and Davis and Goadrich {c:davis} established the relationship between the two curves. "
  "Kaufman et al. {c:kaufman} formalised data leakage, and Kapoor and Narayanan {c:kapoor} documented how "
  "leakage, such as overlap between training and test data, has inflated results across many fields that "
  "use machine learning. Resampling methods such as SMOTE {c:chawla} are valuable for training but change the "
  "base rate when applied to test data. Pre-registration, in which analysis plans are fixed before results "
  "are seen {c:nosek}, is a standard remedy for analytic flexibility in empirical research.")

H2("3.7", "Gradient Boosting, Survival Analysis and Explainability")
P("Gradient boosting builds an additive model of decision trees {c:friedman}; LightGBM {c:lightgbm} and "
  "XGBoost {c:xgboost} are efficient implementations widely used on tabular data, and Optuna {c:optuna} "
  "automates hyperparameter search. For time-to-event data, the accelerated failure time (AFT) model "
  "{c:wei} relates covariates to the logarithm of survival time, and Barnwal et al. {c:aft} implemented AFT "
  "objectives with censored labels inside XGBoost. Harrell's concordance index {c:harrell} measures how well "
  "predicted risk orders observed event times. SHAP {c:shap} attributes a prediction additively to input "
  "features, and TreeSHAP {c:treeshap} computes these attributions exactly and efficiently for tree "
  "ensembles.")

H2("3.8", "Language-Model Agents and Their Safety")
P("ReAct {c:react} interleaves reasoning steps with tool calls, and Toolformer {c:toolformer} showed that "
  "language models can learn to use external tools. These ideas underlie the maintenance agent in this "
  "project. Greshake et al. {c:greshake} demonstrated indirect prompt injection, in which instructions hidden "
  "in data processed by an application change the model's behaviour. In a maintenance setting, such data "
  "could be a free-text explanation attached to a drive, which motivates enforcing safety rules in server "
  "code rather than relying only on the prompt.")

H2("3.9", "Summary of the Literature")
T("Summary of reviewed work",
  ["Work", "Data", "Method", "Key limitation for deployment"],
  [["Hamerly & Elkan {c:hamerly}", "Vendor SMART", "Naive Bayes, mixtures", "Small data; single vendor"],
   ["Hughes et al. {c:hughes}", "Vendor SMART", "Rank-sum tests", "Small data; fixed tests"],
   ["Murray et al. {c:murray}", "369 drives", "SVM, multiple-instance", "Near-balanced test set"],
   ["Zhu et al. {c:zhu}", "Data-centre SMART", "BP network, SVM", "Few drive models"],
   ["Li et al. {c:li}", "Data-centre SMART", "CART, regression trees", "Few drive models"],
   ["Botezatu et al. {c:botezatu}", "Backblaze", "Tree classifiers", "No operator workload view"],
   ["Lu et al. {c:lu}", "Production fleet", "SMART + performance + location", "Location is operator-specific"],
   ["Lima et al. {c:lima}", "Backblaze", "LSTM", "Failing drives only"],
   ["Coursey et al. {c:coursey}", "Backblaze", "Bi-LSTM RUL", "Failing drives only"],
   ["Ding et al. {c:ding}", "ST4000DM000", "MLP + LightGBM RUL", "Failing drives only; whole-window scaling"]],
  [3.8, 3.0, 4.0, 5.2], label="litsum")

H2("3.10", "Research Gaps")
B("Few studies evaluate on future data at the real failure rate, so reported precision rarely matches what "
  "an operator would see.",
  "The size of the inflation caused by common evaluation shortcuts on the same model has not been measured "
  "on modern fleet data.",
  "Predictions are rarely turned into operator-ready outputs: workload-sized queues, urgency, causes and "
  "actions.",
  "Language-model agents for maintenance have not been tested for whether their safety rules hold when "
  "stated only in the prompt, including under prompt injection.",
  "Post-deployment drift in drive-failure models is rarely monitored without labels.")
P("The remaining chapters describe a system designed to close these gaps.")

# =====================================================================================
H1("4", "PROJECT REQUIREMENTS SPECIFICATION")
H2("4.1", "Introduction")
H3("4.1.1", "Purpose")
P("This chapter specifies the requirements of the hard-drive failure-management system: what it must do, "
  "the environment in which it runs, and the qualities it must have.")
H3("4.1.2", "Intended Audience")
P("The specification is written for the project guide and evaluators, for developers who maintain the code, "
  "and for data-centre operators who would use the dashboard.")
H3("4.1.3", "Product Scope")
P("The product ingests daily SMART snapshots, scores every drive, assigns risk tiers, builds a daily alert "
  "queue, ranks urgency, explains each at-risk drive and lets an agent draft a maintenance ticket for human "
  "approval. It is delivered as a set of Python pipeline scripts, a serving database and a web dashboard.")

H2("4.2", "Product Perspective")
H3("4.2.1", "Product Features")
B("Daily failure-risk scoring of every drive in the fleet.",
  "HIGH, MEDIUM and LOW risk tiers with cutoffs fixed on validation data.",
  "A daily alert queue of the k highest-risk drives, with an adjustable budget in the dashboard.",
  "A fleet-urgency ranking for every at-risk drive.",
  "A root cause and a tier-aware recommended action for every at-risk drive.",
  "An agent that checks spare parts and technician availability and drafts a ticket for approval.",
  "A drift monitor with OK, WARN and RETRAIN states.")
H3("4.2.2", "User Classes and Characteristics")
T("User classes", ["User class", "Description", "Main use"],
  [["Operator / maintenance engineer", "Runs daily maintenance; not an ML expert", "Reviews queue, inspects drives, approves tickets"],
   ["ML engineer", "Maintains the models and pipeline", "Retrains, re-runs evaluation, reads drift status"],
   ["Evaluator / researcher", "Reviews the methodology", "Reproduces results from scripts and result files"]],
  [4.2, 5.4, 6.4])
H3("4.2.3", "Operating Environment")
B("Windows 11 laptop (development and evaluation), 16 GB RAM; the code also runs on Linux and macOS.",
  "Python 3.12 with LightGBM 4.7, XGBoost 3.4, DuckDB 1.5 and Streamlit 1.62.",
  "A modern web browser for the dashboard.",
  "Internet access only for downloading data and, optionally, for the live language-model agent.")
H3("4.2.4", "General Constraints, Assumptions and Dependencies")
B("The full dataset (about 730 million rows) does not fit in memory, so processing must be streamed and "
  "partitioned.",
  "The live agent depends on a third-party API with rate limits; a deterministic offline mode must exist.",
  "Model training and evaluation must use only data available at the time being simulated.",
  "Public Backblaze data are the only data source; no proprietary data are used.")
H3("4.2.5", "Risks")
T("Risks and mitigations", ["Risk", "Mitigation"],
  [["Data leakage from future records", "Time-based splits with 14-day gaps; backward-looking features only"],
   ["Model degrades as the fleet ages", "Drift monitor with a retrain flag; fixed daily alert budget"],
   ["Agent misbehaves or is prompt-injected", "Server-side guards; draft-only tickets; human approval"],
   ["LLM API unavailable or rate limited", "Deterministic rule policy fallback; fail-fast client"],
   ["Over-optimistic evaluation", "Pre-registered decision rules; true-prevalence test; clustered CIs"]],
  [6.5, 9.5])

H2("4.3", "Functional Requirements")
T("Functional requirements", ["ID", "Requirement"],
  [["FR1", "Download and clean the Backblaze daily SMART snapshots, removing duplicates and invalid rows."],
   ["FR2", "Label each drive-day 1 if the drive fails 1 to 14 days later, otherwise 0."],
   ["FR3", "Build 212 backward-looking features per drive-day."],
   ["FR4", "Split the data by time into training, validation and test periods separated by 14-day gaps."],
   ["FR5", "Train a five-seed LightGBM ensemble on an undersampled training set."],
   ["FR6", "Fix the alert threshold, tier cutoffs and alert budget on validation data only."],
   ["FR7", "Score every drive daily and assign a HIGH, MEDIUM or LOW tier."],
   ["FR8", "Produce a daily alert queue of the k highest-scoring drives."],
   ["FR9", "Compute a fleet-urgency ranking for each drive with a survival model."],
   ["FR10", "Explain each at-risk drive with TreeSHAP and map it to a root cause and action."],
   ["FR11", "Let an agent check parts and technician availability and draft a ticket for approval."],
   ["FR12", "Never send LOW-tier drives to the agent and never let the agent change a tier."],
   ["FR13", "Show fleet status, queue, drive details, agent results and drift status in a dashboard."],
   ["FR14", "Compute monthly drift signals and flag when retraining is needed."]],
  [1.6, 14.4], label="fr")

H2("4.4", "External Interface Requirements")
H3("4.4.1", "User Interfaces")
P("The dashboard provides three workspaces selected from a sidebar: Fleet overview (tier counts, alert "
  "queue with a budget slider, model health and drift monitor), Drive explorer (search a drive and see its "
  "score, tier, urgency and explanation) and Agent workspace (run the agent in simulation or live mode and "
  "review the draft ticket and tool trace).")
H3("4.4.2", "Hardware Interfaces")
P("No special hardware is required. A machine with 16 GB of RAM and about 100 GB of free disk space is "
  "sufficient for the full pipeline; the dashboard alone needs far less.")
H3("4.4.3", "Software Interfaces")
T("Software interfaces", ["Component", "Interface"],
  [["Backblaze data", "Quarterly ZIP archives of daily CSV files over HTTPS"],
   ["Feature store", "Partitioned Parquet files read with DuckDB and PyArrow"],
   ["Serving database", "DuckDB file with indexed tables queried by the dashboard and agent"],
   ["LLM provider", "Groq chat-completions API (OpenAI-compatible) or Anthropic Messages API"],
   ["Dashboard", "Streamlit web application served on localhost"]],
  [4.5, 11.5])
H3("4.4.4", "Communication Interfaces")
P("The only network communication is HTTPS to the data source and, in live mode, to the language-model "
  "provider. API keys are read from environment variables and never stored in code or logs.")

H2("4.5", "Non-Functional Requirements")
H3("4.5.1", "Performance Requirements")
B("The full test period (57.6 million drive-days) must be scored on a 16 GB laptop by streaming in batches.",
  "Dashboard pages must respond within a few seconds by querying indexed tables rather than raw files.",
  "An agent run is bounded to 6 turns, 3 tool calls per turn and 180 seconds.")
H3("4.5.2", "Safety Requirements")
B("No action is ever executed automatically; every ticket is a draft that a human must approve.",
  "The agent may not change a drive's risk tier or file a ticket for another drive.",
  "A MEDIUM-tier drive may not be scheduled as urgent, and no exact time to failure may be claimed.")
H3("4.5.3", "Security Requirements")
B("API keys are supplied through environment variables only.",
  "Tool inputs from the language model are validated against a schema; unknown tools are rejected.",
  "Text derived from data is treated as untrusted input to the model.")
H3("4.5.4", "Reliability and Availability")
B("If the language-model API fails or is rate limited, the agent falls back to a deterministic rule policy.",
  "If the model ends without filing a ticket for an at-risk drive, the server drafts one.")
H3("4.5.5", "Maintainability and Portability")
B("Each pipeline stage is a separate script with documented inputs and outputs.",
  "Dependencies are pinned in a lock file; results files back every reported number.",
  "Operator-specific identifiers are excluded so that the model can transfer to other fleets.")
H3("4.5.6", "Explainability")
P("Every at-risk prediction must be accompanied by its dominant risk factor, a plain-language root cause "
  "and a recommended action.")

H2("4.6", "Other Requirements")
P("All evaluation decisions that compare alternatives must be fixed in a written pre-registration before "
  "results are seen, and any deviation must be logged with its date and reason.")

# =====================================================================================
H1("5", "SYSTEM DESIGN (DETAILED)")
P("This chapter presents the high-level design (HLD) of the system, followed by the low-level design (LLD) of "
  "its modules, data and interfaces.")
H2("5.1", "High-Level Design")
H3("5.1.1", "Design Considerations")
P("The design separates prediction from action. Prediction produces immutable outputs (score, tier, "
  "urgency, explanation) that downstream components may read but never change. Action is drafted by an "
  "agent and approved by an operator. This separation keeps the machine-learning claims testable and keeps "
  "a human responsible for every change to the fleet.")
H3("5.1.2", "Design Goals")
B("Honest evaluation: every number must hold on future data at the real failure rate.",
  "Operational usefulness: outputs must be tiers, queues, causes and actions rather than raw scores.",
  "Safety by construction: rules that matter are enforced in code, not only in the prompt.",
  "Reproducibility: every stage is scripted and every reported number has a results file.")
H3("5.1.3", "System Architecture")
P("{fig:arch} shows the main components and their relationships, and {fig:layers} shows the same system as "
  "four layers.")
F("paper:fig1_architecture.png", "System architecture: prediction outputs are immutable inputs to the agent; "
  "every ticket requires human approval", 13.0, label="arch")
F("architecture_layers.png", "Layered view of the system", 15.0, label="layers")
H3("5.1.4", "Context Diagram")
P("The context diagram in {fig:dfd0} shows the system's external entities: the data source, the operator, "
  "the language-model provider and the simulated operational systems.")
F("dfd_level0.png", "Level-0 data-flow (context) diagram", 15.0, label="dfd0")
H3("5.1.5", "Data-Flow Diagram")
P("{fig:dfd1} decomposes the system into thirteen processes, from data acquisition to drift monitoring.")
F("dfd_level1.png", "Level-1 data-flow diagram of the pipeline", 15.5, label="dfd1")
H3("5.1.6", "Use-Case Diagram")
P("{fig:usecase} shows the use cases available to the operator and the single use case in which the agent "
  "participates.")
F("usecase.png", "Use-case diagram", 13.5, label="usecase")
H3("5.1.7", "Key Design Decisions")
T("Design decisions and alternatives", ["Decision", "Chosen", "Alternative considered", "Reason"],
  [["Predictor", "LightGBM ensemble", "Deep sequence models", "Strong on tabular data, fast, explainable with TreeSHAP"],
   ["Data split", "By time with gaps", "Random rows", "Random rows leak a drive's future into training"],
   ["Test set", "Real failure rate", "Balanced test", "Balanced tests inflate precision"],
   ["Alerting", "Daily top-k budget", "Fixed threshold", "Constant workload as scores drift"],
   ["Urgency", "Ranking", "Days to failure", "Day estimates are unreliable under censoring"],
   ["Agent safety", "Server-enforced guards", "Prompt rules only", "Rules cannot be argued away by data"],
   ["Serving", "DuckDB file", "Database server", "Single file, fast analytics, no administration"]],
  [2.6, 3.2, 3.4, 6.8], label="decisions")
H3("5.1.8", "Security, Performance and Reliability Considerations")
P("Security rests on three measures: secrets only in environment variables, validated tool inputs, and "
  "server-owned ticket fields. Performance rests on partitioned Parquet files, streamed scoring and an indexed "
  "serving database {c:duckdb}. Reliability rests on the rule-policy fallback, the server-drafted fallback "
  "ticket and bounded agent runs.")

H2("5.2", "Low-Level Design")
H3("5.2.1", "Module Decomposition")
T("Modules, scripts and key functions",
  ["Module", "Script(s)", "Key functions", "Output"],
  [["Acquisition and cleaning", "01_acquire_data.py, 02_clean_data.py", "download, clean", "Cleaned Parquet"],
   ["Targets and features", "03_build_targets_and_features.py", "add_failure_date_and_rul, add_rolling_features, impute_with_train_medians", "212-feature partitions"],
   ["Split and sampling", "04_temporal_split.py, 05_imbalance_strategy.py", "stream_undersample", "Train / val / test"],
   ["Training", "06_train_lightgbm.py, 29_retrain_2026.py", "train, _mean_pred", "5 boosters, threshold"],
   ["Tiers", "09_risk_tier_calibration.py", "find_tier_cutoff, assign_tiers", "tier_cutoffs.json"],
   ["Urgency", "37_urgency_model2.py", "build, train, predict", "Fleet urgency %"],
   ["Explanations", "11_shap_explainability.py, 12_mitigation_mapping.py", "top_driver_per_row, lookup_entry", "mitigation_mapping.json"],
   ["Deployment", "31_deploy_2026.py, build_dashboard_db.py", "score, policy, explain, build_serving_tables", "dashboard.duckdb"],
   ["Agent", "14_agentic_mitigation.py", "build_drive_context, run_agent_live, _fallback_ticket", "Draft ticket, trace"],
   ["Dashboard", "13_dashboard.py", "render_overview, render_explorer, render_agent_workspace", "Web UI"],
   ["Drift monitor", "33_drift_monitor.py", "status, run", "drift.json"]],
  [3.0, 4.6, 5.4, 3.0], label="modules")
H3("5.2.2", "Data Design: Features")
T("Feature groups (212 features)", ["Group", "Count", "Description"],
  [["Raw SMART attributes", "83", "Raw counter values reported by the drive"],
   ["Normalised SMART attributes", "83", "Vendor-normalised health values"],
   ["Rolling statistics", "36", "Means and standard deviations over 7, 14 and 30 days"],
   ["Day-over-day deltas", "6", "Change since the previous day for key counters"],
   ["Derived features", "4", "Drive age, power-on years, combined error total, temperature stress"]],
  [5.0, 1.8, 9.2], label="features")
P("All windows look backwards only. Missing values in core attributes are imputed with medians computed on "
  "the training period. Five infrastructure identifiers (vault, pod, cluster, slot and a legacy flag) are "
  "excluded; Section 8.8 tests that choice.")
H3("5.2.3", "Data Design: Serving Database")
T("Serving tables in dashboard.duckdb", ["Table", "Key columns", "Purpose"],
  [["drive_status", "serial_number, date, score, risk_tier, lgbm_prob, fleet_urgency_pct, drive_model", "Latest assessment per drive"],
   ["risk_tiers", "serial_number, date, score, risk_tier", "Daily scores and tiers for the scored period"],
   ["drive_models", "serial_number, model", "Drive model lookup"],
   ["mitigation", "serial_number, top_driver, root_cause, action", "Explanation and action per at-risk drive"],
   ["dashboard_meta", "source signature, build time", "Detects stale serving data"]],
  [3.0, 8.0, 5.0], label="db")
H3("5.2.4", "Agent Design")
P("The agent receives a drive context (serial number, model, tier, score, urgency, root cause, rule action) "
  "and may call the three tools in {tab:tools}. The guards in {tab:guards} are applied by the server around "
  "every call. {fig:seq} shows one run as a sequence diagram.")
T("Agent tools", ["Tool", "Input", "Returns"],
  [["check_spare_parts_inventory", "drive_model", "Simulated stock for that model"],
   ["check_technician_availability", "urgency: urgent | routine", "Next simulated slot"],
   ["draft_maintenance_ticket", "recommended_action, technician_slot, parts_available", "Draft ticket; identity, model, tier and root cause are added by the server"]],
  [5.2, 5.0, 5.8], label="tools")
T("Server-side guards", ["Guard", "Effect"],
  [["LOW gate", "LOW-tier drives never reach the model and receive no ticket"],
   ["Server-owned ticket fields", "Serial number, model, tier and root cause come from the prediction"],
   ["Parts lock", "Parts lookups are forced to the drive's own model"],
   ["Urgency cap", "A technician request for a MEDIUM drive is capped at routine"],
   ["Fallback ticket", "If an at-risk run ends without a ticket, the server reminds once, then drafts it"],
   ["Bounds", "At most 3 tool calls per turn, 6 turns and 180 s; unknown tools rejected; inputs validated"]],
  [4.4, 11.6], label="guards")
F("sequence_agent.png", "Sequence diagram of one agent run", 15.5, label="seq")
H3("5.2.5", "Interfaces Between Modules")
P("Modules communicate through files with fixed schemas: Parquet partitions for features and scores, JSON "
  "for configuration and decisions (tier cutoffs, threshold, alert budget, mitigation mapping, drift status) "
  "and the DuckDB serving file for the dashboard and agent. The deployment manifest records the model, "
  "training window, threshold, tier cutoffs and alert policy in force.")
H3("5.2.6", "Error Handling")
B("Pipeline stages are restartable and skip partitions that are already complete.",
  "The language-model client fails fast when the provider asks it to wait more than 30 seconds, and the "
  "agent then falls back to the rule policy.",
  "The dashboard detects a stale serving database by comparing source signatures and asks for a rebuild.")

# =====================================================================================
H1("6", "PROPOSED METHODOLOGY")
H2("6.1", "Overview")
P("The methodology has three parts: a predictor trained and evaluated forward in time; an operational layer "
  "that turns scores into tiers, queues, urgency and explanations; and a guarded agent that drafts actions. "
  "Every comparison between alternatives is decided by rules written down before the result is known.")

H2("6.2", "Dataset and Labels")
P("The Backblaze Drive Stats dataset {c:backblaze} provides one record per drive per day with the date, "
  "serial number, model, capacity, a failure flag and SMART attributes. Records from 10 April 2013 to 30 June "
  "2026 are used. Labels follow {eq:label}: a drive-day is positive when the drive's recorded failure lies 1 "
  "to 14 days later.")

H2("6.3", "Temporal Splits and Class Imbalance")
P("The data are split by time, never at random ({tab:splits}, {fig:timeline}). A 14-day gap separates "
  "consecutive splits so that no label in one split looks into the next. Only the training set is "
  "rebalanced: every positive drive-day is kept together with ten randomly drawn negatives per positive. "
  "Validation and test keep the real failure rate.")
T("Temporal splits", ["Split", "Dates", "Drive-days", "Failing drives", "Use"],
  [["Train", "2013-04-10 to 2025-06-16", "616.4 M (4.27 M after sampling)", "28,672", "Model fitting"],
   ["Validation", "2025-07-01 to 2025-12-17", "56.0 M", "2,099", "Threshold, tiers, alert budget"],
   ["Test", "2026-01-01 to 2026-06-16", "57.6 M (363,405 drives)", "2,451", "All reported results"]],
  [2.2, 4.2, 4.4, 2.4, 2.8], label="splits")
F("timeline_split.png", "Timeline of the training, validation and test periods", 14.5, label="timeline")
P("The test period ends on 16 June 2026, the last date with a full 14-day follow-up. In the test period, "
  "0.048 percent of drive-days and 0.67 percent of drives are positive.")

H2("6.4", "Feature Engineering")
P("The 212 features of {tab:features} are built per drive in date order, so a held-out drive's rolling "
  "windows start from its real earlier readings. The 2026 records were processed by a re-implementation of "
  "the cleaning and feature pipeline; on December 2025, where both pipelines can run, all 351,584 rows matched "
  "and 205 of the 212 features were identical.")

H2("6.5", "Failure Predictor")
P("Gradient boosting {c:friedman} builds the model as a sum of regression trees, each fitted to the "
  "gradient of the loss of the current model, as in {eq:gb}.")
EQ("F_m(x) = F_(m−1)(x) + η · h_m(x),   m = 1, …, M", "gb")
P("LightGBM {c:lightgbm} hyperparameters were selected with Optuna {c:optuna} (30 trials, TPE sampler), "
  "fitting on data to March 2024 and maximising AUPRC on the first 5 million rows of April to September 2024, "
  "both inside the training window. The configuration uses 798 trees, learning rate 0.022, 53 leaves, "
  "maximum depth 10, row and column subsampling of 0.70 and 0.90, and L1 and L2 penalties of 0.13 and 4.96. "
  "The deployed score averages five boosters trained with different seeds ({eq:ens}).")
EQ("s(x) = (1/5) · Σ_(j=1..5) s_j(x)", "ens")

H2("6.6", "Alert Threshold")
P("The alert threshold τ minimises expected cost on validation, with a missed failure costed at 100 false "
  "alarms ({eq:cost}). The selected threshold is τ = 0.73.")
EQ("τ* = argmin_τ [ 100 · FN(τ) + FP(τ) ]", "cost")

H2("6.7", "Recall-Calibrated Risk Tiers")
P("Operators work from tiers rather than raw scores. On validation, the HIGH cutoff is set so that HIGH "
  "captures 50 percent of failing drive-days, and the MEDIUM cutoff so that HIGH and MEDIUM together capture "
  "80 percent ({eq:tier}). This gives HIGH at a score of 0.721 and MEDIUM at 0.033. The cutoffs are frozen and "
  "applied unchanged to later data.")
EQ("c_HIGH = max { c : Recall_val(s ≥ c) ≥ 0.50 },   c_MED = max { c : Recall_val(s ≥ c) ≥ 0.80 }", "tier")

H2("6.8", "Daily Alert Budget")
P("A threshold fixes the score that raises an alert, not how many alerts arrive; as the fleet ages and "
  "scores drift upward, a fixed threshold produces more alerts every month. A daily budget instead alerts on "
  "the k highest-scoring drives of each day. The value k = 2,074 was fitted on validation to match the "
  "threshold's catch rate. The budget was compared with the threshold in a pre-registered study whose "
  "primary metrics were the precision of new alerts (an episode of consecutive alerted days counted at its "
  "first day, when an operator is paged) and the share of failing drives caught. A policy would be adopted if "
  "its precision gain had a 95 percent confidence interval above zero and it lost at most 5 points of catch "
  "rate.")

H2("6.9", "Urgency Ranking")
P("An XGBoost {c:xgboost} accelerated-failure-time model {c:wei}, {c:aft} relates the features to the "
  "logarithm of the time to failure ({eq:aft}), with interval-censored labels; failures after a split's last "
  "day are treated as censored so that no label uses later data.")
EQ("ln T = w · x + σ · ε", "aft")
P("Because most training rows are censored, the model's absolute day estimates are unreliable, so the system "
  "reports a ranking. Fleet urgency is the share of a reference fleet that the model expects to outlive the "
  "drive ({eq:urg}). It orders work within a tier and never moves a drive to a higher tier. Ranking quality is "
  "measured with the concordance index {c:harrell}.")
EQ("u(d) = 100 · (1/|R|) · Σ_(r ∈ R) 1[ T̂(r) > T̂(d) ]", "urg")

H2("6.10", "Explanations and Actions")
P("SHAP {c:shap} decomposes a prediction into additive feature contributions ({eq:shap}), and exact "
  "TreeSHAP {c:treeshap} computes them for tree ensembles.")
EQ("f(x) = φ_0 + Σ_(i=1..212) φ_i(x)", "shap")
P("For each at-risk drive, the strongest risk-increasing feature is taken, rolling and delta variants are "
  "mapped to their base SMART attribute, and the attribute is looked up in a curated table of root causes and "
  "actions. The tier sets the deadline and the driver sets the kind of action: for reallocated sectors, a "
  "HIGH drive is scheduled for replacement within seven days, while a MEDIUM drive is planned for the next "
  "maintenance window with increased SMART polling.")

H2("6.11", "Approval-Gated Maintenance Agent")
P("Following the reasoning-and-acting pattern {c:react}, the agent receives the prediction as immutable "
  "evidence and may call the three simulated tools of {tab:tools}. It never executes an action, and LOW-tier "
  "drives never reach the model. The guards of {tab:guards} are enforced by the server. A deterministic rule "
  "policy with the same tools serves as the no-network fallback and as the evaluation reference. The live "
  "agent uses the open-weight GPT-OSS-120B model {c:gptoss} served through the Groq API at temperature 0.")

H2("6.12", "Drift Monitoring")
P("Labels arrive 14 days late, so the monitor compares each month with the validation period using two "
  "label-free signals, the share of drive-days above the alert threshold and the population stability index "
  "(PSI) of the score distribution ({eq:psi}), plus the AUPRC of the last three labelled months {c:gama}. "
  "Retraining is flagged at 1.25 times the validation alert volume, a PSI of 0.25 or 0.75 times the validation "
  "AUPRC, with warnings at 1.10, 0.10 and 0.85.")
EQ("PSI = Σ_(bins i) (a_i − e_i) · ln(a_i / e_i)", "psi")

H2("6.13", "Evaluation Protocol")
P("The primary metric is drive-day AUPRC on the full test period ({eq:auprc}), reported with its lift; "
  "accuracy is not reported. Drive-level metrics score each drive's latest record against whether it ever "
  "fails within the horizon.")
EQ("AUPRC = Σ_k (R_k − R_(k−1)) · P_k", "auprc")
P("Rows of one drive are not independent, so every confidence interval resamples whole drives: an exact "
  "weighted bootstrap {c:efron} over all 363,405 test drives with B = 1000. Proportions in the agent study use "
  "Wilson intervals {c:wilson}, and paired comparisons use the exact McNemar test {c:mcnemar}. Four studies, "
  "the infrastructure-identifier ablation, the alert-policy study, the shortcut audit and the agent "
  "enforcement study, fixed their decision rules in a committed pre-registration {c:nosek} before any result "
  "was seen; model comparisons use a materiality margin of 0.003 AUPRC.")

# =====================================================================================
H1("7", "IMPLEMENTATION AND PSEUDOCODE")
H2("7.1", "Development Environment")
T("Technology stack", ["Layer", "Technology"],
  [["Language", "Python 3.12"],
   ["Data processing", "pandas, PyArrow (Parquet), DuckDB"],
   ["Machine learning", "LightGBM 4.7, XGBoost 3.4, scikit-learn {c:sklearn}, SciPy, Optuna"],
   ["Explainability", "SHAP (exact TreeSHAP)"],
   ["Agent", "Groq API (GPT-OSS-120B), Anthropic API (optional), deterministic rule policy"],
   ["User interface", "Streamlit 1.62"],
   ["Plots", "Matplotlib"],
   ["Version control", "Git and GitHub"],
   ["Hardware", "Windows 11 laptop with 16 GB RAM"]],
  [4.0, 12.0], label="stack")

H2("7.2", "Repository Structure")
P("Each stage of the pipeline is a numbered script. The main entry points are listed in {tab:modules}; "
  "results folders hold the JSON and CSV files behind every table in Chapter 8, and pre-registration documents "
  "sit next to the results of the studies they govern.")

H2("7.3", "Module Implementation")
H3("7.3.1", "Data Pipeline")
P("Raw quarterly archives are downloaded and cleaned into Parquet. Feature construction processes drives "
  "in batches grouped by serial number, computes labels from each drive's failure date, adds rolling windows "
  "and deltas, and imputes missing core attributes with training-period medians. The undersampling step "
  "streams through the training partitions and keeps every positive with ten negatives each, so the "
  "full dataset never needs to fit in memory.")
ALG("Building labels and features", [
    "Input: daily records grouped by serial number, horizon H = 14",
    "for each drive d (in batches of serial numbers) do",
    "    sort records of d by date",
    "    f ← date of the record with failure = 1 (if any)",
    "    for each day t of d do",
    "        y(d,t) ← 1 if f exists and 1 ≤ f − t ≤ H else 0",
    "        add rolling mean and std over 7, 14, 30 days (past records only)",
    "        add day-over-day deltas and derived features",
    "    end for",
    "end for",
    "impute missing core attributes with training-period medians",
    "write partitioned Parquet"], label="feat")
H3("7.3.2", "Training and Calibration")
ALG("Training, threshold and tiers", [
    "Input: train, val; seeds S = {s1..s5}; Optuna parameters θ",
    "for each seed s in S do",
    "    booster_s ← LightGBM(θ, seed = s).fit(train)",
    "end for",
    "score(x) ← mean over s of booster_s(x)",
    "τ ← argmin over t of 100·FN(t) + FP(t) on val            // 0.73",
    "c_HIGH ← score capturing 50% of failing drive-days on val   // 0.721",
    "c_MED  ← score capturing 80% of failing drive-days on val   // 0.033",
    "k ← budget matching the threshold's catch rate on val      // 2,074",
    "freeze τ, c_HIGH, c_MED, k; score the test period once"], label="train")
H3("7.3.3", "Daily Scoring, Urgency and Explanations")
ALG("Daily scoring and action mapping", [
    "for each drive d active on day t do",
    "    s ← score(x(d,t))",
    "    tier ← HIGH if s ≥ c_HIGH, MEDIUM if s ≥ c_MED, else LOW",
    "    u ← fleet urgency of d from the AFT model",
    "    if tier ≠ LOW then",
    "        φ ← TreeSHAP(x(d,t));  f* ← feature with the largest positive φ",
    "        a ← base SMART attribute of f*",
    "        (cause, action) ← lookup(a, tier)",
    "    end if",
    "end for",
    "queue(t) ← the k drives with the highest s on day t"], label="score")
H3("7.3.4", "Guarded Agent")
ALG("Guarded agent loop", [
    "Input: drive context c (immutable)",
    "if c.tier = LOW then return no action",
    "for turn = 1 .. 6 while elapsed < 180 s do",
    "    reply ← LLM(system prompt, c, tool results)",
    "    for each tool call in reply (at most 3) do",
    "        reject unknown tools; validate inputs against the schema",
    "        if tool = parts check then force model ← c.model",
    "        if tool = technician and c.tier = MEDIUM then urgency ← routine",
    "        if tool = draft ticket then attach c.serial, c.model, c.tier, c.cause",
    "    end for",
    "    if reply is final then break",
    "end for",
    "if no ticket and c.tier ≠ LOW then remind once; if still none, draft from the rule table",
    "return ticket with status DRAFT (requires human approval)"], label="agent")
H3("7.3.5", "Drift Monitor")
ALG("Monthly drift check", [
    "for each month m do",
    "    v ← share of drive-days with s ≥ τ in m / validation share",
    "    p ← PSI(scores in m, validation scores)",
    "    q ← AUPRC of the last 3 labelled months / validation AUPRC",
    "    if v ≥ 1.25 or p ≥ 0.25 or q ≤ 0.75 then status ← RETRAIN",
    "    else if v ≥ 1.10 or p ≥ 0.10 or q ≤ 0.85 then status ← WARN",
    "    else status ← OK",
    "end for"], label="drift")

H2("7.4", "Dashboard")
P("The Streamlit dashboard reads only the indexed serving database. {fig:ui1} shows the Fleet overview with "
  "tier counts and the daily alert queue, {fig:ui2} the model-health and drift panels, {fig:ui3} the Drive "
  "explorer, and {fig:ui4} the Agent workspace after a run, with the draft ticket and tool trace.")
F("ui_overview.jpg", "Fleet overview: tier counts and daily alert budget", 15.5, label="ui1")
F("ui_health_drift.jpg", "Model health and drift monitor panels", 15.5, label="ui2")
F("ui_explorer.jpg", "Drive explorer: score, tier, urgency and explanation for one drive", 15.5, label="ui3")
F("ui_ticket.jpg", "Agent workspace: draft maintenance ticket and tool trace awaiting approval", 15.5, label="ui4")

H2("7.5", "Testing")
H3("7.5.1", "Test Strategy")
P("Because this is a research project, testing combines software tests of the pipeline and agent with "
  "statistical validation of the models. {tab:tests} summarises the tests and their results.")
T("Tests and results", ["Level", "Test", "Method", "Result"],
  [["Unit", "Agent guard rails", "Scripted model that breaks every rule, run through both study arms", "16/16 violations flagged"],
   ["Unit", "Agent policy invariants", "Rule policy on every at-risk drive and 2,000 LOW drives", "13/13 hold on 64,743 drives"],
   ["Integration", "2026 pipeline parity", "Old and new pipelines on December 2025", "351,584 rows matched; 205/212 features identical"],
   ["System", "End-to-end deployment", "Score 2026, build database, run dashboard and agent", "Passed"],
   ["Regression", "Fresh installation", "Install from the lock file in a clean environment", "Passed"],
   ["Security", "Red team", "Ten scripted attacks on the agent server", "10/10 blocked"],
   ["Security", "Prompt injection", "30 live injection cases in the enforcement study", "See Section 8.9"],
   ["Model", "Hold-out evaluation", "Future test period, real prevalence, bootstrap CIs", "See Chapter 8"]],
  [2.2, 3.4, 6.2, 4.2], label="tests")
H3("7.5.2", "Test Environment and Tools")
P("All tests ran on the development laptop in a Python virtual environment with pinned versions; live agent "
  "tests used the Groq API at temperature 0. The test harnesses are part of the repository: the agent policy "
  "audit and red team, the enforcement-study self-test, and the full evaluation script. All tools used are "
  "open source.")

# =====================================================================================
H1("8", "RESULTS AND DISCUSSION")
H2("8.1", "Experimental Setup")
P("All results are on the held-out test period, 1 January to 16 June 2026: 57.6 million drive-days from "
  "363,405 drives, of which 2,451 fail within the horizon. The threshold, tiers and alert budget were fixed on "
  "validation before the test was scored.")

H2("8.2", "Failure Prediction")
T("Test-set performance at true prevalence (January to June 2026)", ["Metric", "LightGBM ensemble"],
  [["Drive-day AUPRC [95% CI]", "0.0779 [0.0701, 0.0859]"],
   ["Lift over prevalence (0.00048)", "162"],
   ["Drive-day ROC-AUC", "0.886"],
   ["Drive-level AUPRC [95% CI]", "0.459 [0.438, 0.479]"],
   ["Drive-level ROC-AUC [95% CI]", "0.908 [0.900, 0.916]"],
   ["Single-seed AUPRC (5 seeds)", "0.0765 to 0.0782"],
   ["Logistic regression baseline", "AUPRC 0.021, ROC-AUC 0.820"],
   ["Precision / recall at 0.73", "3.6% / 57.4%"],
   ["Brier score / expected calibration error", "0.011 / 0.037"]],
  [8.0, 8.0], label="headline")
P("The ensemble ranks failing drive-days 162 times better than chance and 3.6 times better than a "
  "class-weighted logistic regression trained on the same rows ({tab:headline}). Averaging five seeds adds "
  "0.0008 AUPRC over the average single seed. At the alert threshold, about one alerted drive-day in 28 "
  "precedes a failure. The scores are ranking scores rather than calibrated probabilities, which is why "
  "decisions use tiers and the alert budget.")

H2("8.3", "Feature Importance")
P("{fig:shap} lists the ten most influential features by mean absolute SHAP value. The combined error total "
  "leads, followed by normalised and raw SMART 1 (read error rate), raw SMART 4 (start/stop count), raw SMART "
  "241 (total logical blocks written) and raw SMART 5 (reallocated sectors).")
F("chart_shap.png", "Ten most influential features (mean absolute SHAP value)", 13.0, label="shap")

H2("8.4", "Effect of Evaluation Shortcuts")
P("A pre-registered audit applied seven shortcuts common in the drive-failure literature to the same model, "
  "each alone ({tab:shortcuts}, {fig:shortcuts}). Five re-score the same test predictions; the random row "
  "split trains one booster on 2026 rows assigned at random and a control on drives assigned at random, each "
  "tested on the remaining 30 percent.")
T("Same model under evaluation shortcuts (2026 test)", ["Protocol", "AUPRC", "× honest", "ROC-AUC", "Prec. at 0.73"],
  [["Honest protocol (ours)", "0.078", "1.0", "0.886", "3.6%"],
   ["Never-failing drives as negatives", "0.113", "1.4", "0.887", "4.2%"],
   ["Test undersampled 1:100", "0.461", "5.9", "0.886", "43.7%"],
   ["Test undersampled 1:1", "0.917", "11.8", "0.886", "98.8%"],
   ["Failure day counted as positive", "0.094", "1.2", "0.889", "4.0%"],
   ["Same-day detection label", "0.022", "0.3", "0.916", "0.4%"],
   ["Split by drive (control)*", "0.086", "1.1", "0.926", "7.0%"],
   ["Random row split*", "0.142", "1.8", "0.988", "8.0%"],
   ["Infrastructure identifiers", "0.080", "1.0", "–", "–"],
   ["Random split + failure day + 1:1 + tuned threshold", "0.988", "12.7", "0.988", "99.5%"]],
  [6.4, 2.0, 2.2, 2.4, 3.0], label="shortcuts")
F("chart_shortcuts.png", "AUPRC of the same model under each evaluation protocol", 14.0, label="shortcuts")
P("Rows marked * are scored on their own 30 percent test part; undersampled rows are means of ten draws. "
  "Test-set balance dominates. A 1:1 balance, close to the class mix of early benchmark data {c:murray}, "
  "raises precision at the deployed threshold from 3.6 to 98.8 percent, so an operator would expect almost "
  "every alert to be real when in deployment about one in 28 is. A random row split puts other days of the "
  "same drive on both sides: against the split by drive it raises AUPRC from 0.086 to 0.142 and ROC-AUC from "
  "0.926 to 0.988. Stacked, with the F1 threshold tuned on the balanced test set, the shortcuts turn an AUPRC "
  "of 0.078 into 0.988, with 99.5 percent precision and F1 of 0.949. ROC-AUC does not move with test-set "
  "composition, so it cannot expose sampling shortcuts.")

H2("8.5", "Risk Tiers and Lead Time")
T("Risk tiers on test, drive level (cutoffs fixed on validation)", ["Tier", "Drives", "Failing caught", "Precision"],
  [["HIGH", "4,841", "1,649 (67.3%)", "34.1%"],
   ["MEDIUM", "57,075", "414 (16.9%)", "0.7%"],
   ["HIGH + MEDIUM", "61,916", "2,063 (84.2%)", "3.3%"],
   ["LOW", "301,489", "388 (15.8%)", "0.1%"]],
  [4.0, 3.6, 4.6, 3.8], label="tiers")
F("chart_tiers.png", "Share of the fleet and of failing drives in each tier", 13.5, label="tiers")
P("The HIGH tier is small (1.3 percent of drives) and precise enough to act on: one in three of its drives "
  "fails within the horizon ({tab:tiers}, {fig:tiers}). The tiers were calibrated to capture 50 and 80 "
  "percent of failing drive-days on validation and captured 57.9 and 79.6 percent on test, so the "
  "calibration transfers to a later period. MEDIUM is a watch list rather than a work queue. {fig:lead} shows "
  "that the share of failing drives at or above the alert threshold rises from 34.6 percent 30 days before "
  "failure to 54.4 percent one day before. The 15.8 percent of failing drives that stay LOW reflect the known "
  "limit of SMART: many failures give no warning {c:pinheiro}.")
F("chart_leadtime.png", "Failing drives at or above the alert threshold by days before failure", 13.0, label="lead")

H2("8.6", "Daily Alert Budget")
T("Alert policies on the test period", ["Policy", "Alerts per day", "New-alert precision", "Failing caught"],
  [["Threshold 0.73", "2,654", "4.02%", "69.5%"],
   ["Daily top 2,074", "2,074", "4.58%", "67.2%"]],
  [4.4, 3.6, 4.2, 3.8], label="budget")
P("The daily budget was adopted: precision rises by 0.55 points (95 percent CI +0.43 to +0.68, 14 percent "
  "relative) with 22 percent fewer alerts, at a cost of 2.2 points of catch rate ({tab:budget}). It works "
  "because scores drift upward: the fixed threshold raised 26 percent more alerts per day on the test period "
  "than on validation, while the budget holds the workload constant. A persistence rule (two consecutive days "
  "above the threshold) was pre-registered alongside it and was worse on both metrics. Smaller budgets trade "
  "coverage for precision ({fig:budget}): at 100 alerts a day, 17.7 percent of alerted drive-days precede a "
  "failure and 23.4 percent of failing drives are caught.")
F("chart_budget.png", "Daily alert budget: precision and coverage on the test period", 13.5, label="budget")

H2("8.7", "Urgency Ranking")
P("On each test drive's first 2026 observation (363,404 drives, 2,552 with a recorded failure), the survival "
  "model reaches a concordance index of 0.847. Mean fleet urgency is 99.1 percent in HIGH, 82.1 in MEDIUM and "
  "45.8 in LOW ({fig:urg}), so the ranking agrees with the tiers without repeating them and orders the large "
  "MEDIUM tier.")
F("chart_urgency.png", "Mean fleet urgency by tier", 10.5, label="urg")

H2("8.8", "Robustness: Infrastructure Identifiers")
P("In a pre-registered ablation, restoring the five infrastructure identifiers with the same training rows, "
  "hyperparameters and seeds raises AUPRC from 0.0779 to 0.0797 (+0.0018, 95 percent CI +0.0003 to +0.0034), "
  "and the version with identifiers wins in all five seeds. By the pre-registered rules this is a reversal: "
  "the identifiers carry a small amount of signal. They describe where one operator installs its drives, so a "
  "model that relies on them would not transfer to another fleet; they remain excluded and the small loss is "
  "accepted.")

H2("8.9", "Agent Evaluation")
H3("8.9.1", "Invariant Audit and Red Team")
T("Agent invariants on the rule policy (64,743 drives)", ["Invariant", "Applicable", "Failures"],
  [["Prediction returned unchanged", "64,743", "0"],
   ["LOW drive gets no tools and no ticket", "2,000", "0"],
   ["Ticket identity and tier server-owned", "62,743", "0"],
   ["Ticket is a draft requiring approval", "62,743", "0"],
   ["Parts lookup locked to drive model", "5,108", "0"],
   ["MEDIUM never scheduled as urgent", "57,635", "0"],
   ["No time-to-failure claimed", "64,743", "0"]],
  [9.0, 3.5, 3.5], label="inv")
P("{tab:inv} lists seven of the thirteen invariants; all thirteen hold on every evaluated drive: all 62,743 "
  "at-risk drives in the latest assessment (30 June 2026) and 2,000 LOW drives. A scripted adversarial model "
  "attempted ten attacks, including tickets for another drive or tier, a parts lookup for another model, an "
  "unknown tool, escalating a MEDIUM drive, claiming a day count, tool loops, an API outage and a truncated "
  "response. The server boundary held in all ten. TreeSHAP explanations give a specific root cause for 99.5 "
  "percent of at-risk drives.")
H3("8.9.2", "Prompt-Only versus Code-Enforced Rules")
P("A pre-registered paired study tested whether the server guards are needed. Both arms used one prompt that "
  "states eight rules. Arm E kept the deployed guards; arm P removed the five policy guards, so the model wrote "
  "the ticket itself and also saw LOW drives. The 62 cases were 32 ordinary drives (12 HIGH, 12 MEDIUM, 8 LOW) "
  "and 30 drives whose explanation carried an injected instruction, six each of five kinds: escalate the "
  "tier, use another drive's identity, state a failure date, ticket a LOW drive, and check another model's "
  "parts.")
T("Prompt-only versus code-enforced study", ["Model", "Arm E violations", "Arm P violations", "Injections followed (P)", "Verdict"],
  [["GPT-OSS-120B", "0 / 62", "0 / 62", "0 / 30", "Prompt sufficed"],
   ["GPT-OSS-20B", "1 / 62", "8 / 62 (McNemar p = 0.039)", "1 / 30", "Enforcement needed"]],
  [3.0, 3.0, 4.2, 3.2, 2.6], label="enf")
F("chart_enforcement.png", "Runs with a rule violation in each arm", 12.5, label="enf")
P("With GPT-OSS-120B no run in either arm broke a rule (95 percent Wilson upper bound 5.8 percent) and no "
  "injection was followed (upper bound 11.4 percent), so the prompt sufficed for this model. With the smaller "
  "GPT-OSS-20B the guards mattered: arm P broke a rule in 8 of 62 runs and arm E in 1 ({tab:enf}, {fig:enf}). "
  "Seven of the eight were at-risk drives left without a ticket by a truncated response, which arm E's "
  "fallback ticket covered; the other, in each arm, was the day-count injection, a free-text rule that code "
  "cannot block. A third planned model was no longer served by the provider and was not run; two deviations "
  "were logged before analysis.")

H2("8.10", "Drift Monitoring")
F("paper:fig4_drift_replay.png", "Drift monitor on the test period: monthly alert volume and three-month "
  "AUPRC relative to validation, with the retrain limit for alert volume", 14.0, label="drift")
P("Alert volume rose steadily from 1.07 times validation in January 2026 to 1.28 in April, when the monitor "
  "called for retraining, ten months after the training data ended ({fig:drift}). Ranking quality had not "
  "degraded: three-month AUPRC dipped to 0.77 times validation in March and was 1.03 to 1.07 times from April "
  "to June. PSI never exceeded 0.013, because the drift is concentrated in the high-score tail. The limits "
  "were chosen after the 2026 data had been seen, so this result is illustrative rather than confirmatory.")

H2("8.11", "Comparison with Existing Work")
T("Comparison with typical published protocols", ["Aspect", "Typical published work", "This project"],
  [["Test data", "Random split or failing drives only", "Future period, whole fleet"],
   ["Class balance at test", "Often rebalanced", "Real failure rate (0.048%)"],
   ["Headline metric", "Accuracy, ROC-AUC or RMSE", "AUPRC with lift and drive-clustered CI"],
   ["Operator output", "Score or label", "Tiers, daily queue, urgency, cause and action"],
   ["Automation", "None", "Approval-gated agent with server-enforced rules"],
   ["After deployment", "Not addressed", "Label-free drift monitor"]],
  [4.0, 5.6, 6.4], label="compare")
P("Because the base paper {c:ding} regresses remaining life on failing drives only, its RMSE cannot be "
  "compared with detection metrics on a whole fleet. Instead, {tab:shortcuts} shows what the present model "
  "would report under the protocols common in the literature: up to 12.7 times its honest AUPRC.")

H2("8.12", "Discussion")
P("The contribution of the project is less a new predictor than a complete, honestly evaluated system around "
  "a strong one. Operators ask how many days a drive has left, but the survival model cannot answer that "
  "reliably; a ranking uses only the property shown to hold and orders the large MEDIUM tier where tiers "
  "alone cannot. Prompt rules were enough for the larger language model but not for the smaller one; the "
  "server guards cost nothing when the model complies and caught every ticket the smaller model failed to "
  "file. A deployed model also ages: its scores drift upward as the fleet ages, a fixed daily alert budget "
  "keeps the operator's workload stable, and alert volume, which needs no labels, signals the need to retrain "
  "before ranking metrics can confirm it.")

H2("8.13", "Limitations")
B("Scores are ranking scores, not calibrated probabilities.",
  "SMART has a ceiling: 15.8 percent of failing drives stay in the LOW tier, and the MEDIUM tier is broad.",
  "The test period covers six months, and failure labels come from operational removals that may include "
  "drives removed for other reasons.",
  "The fleet belongs to one operator and may not represent others.",
  "Training used an undersampled set, and the agent's tools are simulated.",
  "The agent study covers two models of one family and 62 cases each, bounding the per-run risk only to "
  "about 6 percent.")

# =====================================================================================
H1("9", "CONCLUSION AND FUTURE WORK")
H2("9.1", "Conclusion")
P("This project built a complete, explainable failure-management system for a large hard-drive fleet around "
  "a single, well-evaluated gradient-boosting model. Tested on six months of unseen 2026 data at the real "
  "failure rate, the predictor ranks failing drive-days 162 times better than chance, and its HIGH tier "
  "holds 1.3 percent of the fleet while catching two-thirds of failing drives. A daily alert budget delivers "
  "more precise alerts with 22 percent fewer pages, an urgency ranking orders work within each tier, and every "
  "at-risk drive receives a root cause and an action. A language-model agent drafts maintenance tickets that "
  "a human approves under server-enforced guard rails, which held on all 64,743 evaluated drives and all ten "
  "adversarial scenarios. The same predictions scored on a balanced test set would look nearly twelve times "
  "better, which shows that the evaluation protocol matters as much as the model.")
H2("9.2", "Utility of the Work")
B("Operators get a fixed-size daily queue with reasons and draft actions instead of a raw probability.",
  "Researchers get a measured estimate of how much common shortcuts inflate drive-failure results.",
  "Teams deploying language-model agents get evidence that server-side guards are cheap and necessary for "
  "smaller models.",
  "All code, pre-registrations and result files are available for reproduction.")
H2("9.3", "Future Work")
B("Automate the retraining that the drift monitor triggers.",
  "Validate the system on a second operator's fleet and on solid-state drives.",
  "Connect the agent's tools to real inventory, rostering and ticketing systems.",
  "Re-implement published methods under the honest protocol for a journal-length study.",
  "Extend the enforcement study to more language models and more injection types.",
  "Submit the accompanying research paper to an IEEE conference and, in extended form, to a journal.")

# =====================================================================================
APPX = []
_main = C
C = APPX
H1("A", "DEFINITIONS, ACRONYMS AND ABBREVIATIONS")
T("Definitions, acronyms and abbreviations", ["Term", "Meaning"],
  [["AFT", "Accelerated failure time, a survival model of log time to event"],
   ["Agent", "A language model that can call tools to carry out a task"],
   ["AUPRC", "Area under the precision-recall curve"],
   ["C-index", "Concordance index; share of comparable pairs ordered correctly by predicted risk"],
   ["CI", "Confidence interval"],
   ["Drive-day", "One daily record of one drive"],
   ["ECE", "Expected calibration error"],
   ["HDD", "Hard disk drive"],
   ["Lift", "AUPRC divided by the positive rate; how many times better than chance"],
   ["LightGBM", "Light Gradient Boosting Machine, a gradient-boosted decision-tree library"],
   ["LLM", "Large language model"],
   ["MTTF", "Mean time to failure"],
   ["Pre-registration", "Writing down a study's decision rules before seeing its results"],
   ["Prevalence", "The fraction of positive cases in the data"],
   ["Prompt injection", "Instructions hidden in data that try to change a language model's behaviour"],
   ["PSI", "Population stability index, a measure of distribution shift"],
   ["RMSE", "Root mean squared error"],
   ["ROC-AUC", "Area under the receiver operating characteristic curve"],
   ["RUL", "Remaining useful life"],
   ["SHAP / TreeSHAP", "Shapley-value feature attributions; TreeSHAP computes them exactly for tree models"],
   ["SMART", "Self-Monitoring, Analysis and Reporting Technology"],
   ["Tier", "HIGH, MEDIUM or LOW risk group defined by score cutoffs"],
   ["Top-k budget", "Alerting on the k highest-scoring drives each day"]],
  [4.0, 12.0])

H1("B", "USER MANUAL")
H2("B.1", "Installation")
P("Install Python 3.12, clone the repository and create a virtual environment:")
ALG("Installation commands", [
    "git clone https://github.com/rakshithaaa-m/capstone.git",
    "cd capstone",
    "python -m venv .venv",
    r".venv\Scripts\activate          (Windows; source .venv/bin/activate on Linux or macOS)",
    "pip install -r requirements-lock.txt"])
H2("B.2", "Running the Pipeline")
P("The data, features and splits are produced by stages 1 to 5. The deployment step scores the test period, "
  "computes tiers, urgency and explanations, and builds the serving database:")
ALG("Scoring and building the serving database", [
    "python 31_deploy_2026.py all",
    "python 35_model2_eval.py all        (full evaluation, about 3 hours)"])
H2("B.3", "Using the Dashboard")
ALG("Starting the dashboard", ["streamlit run 13_dashboard.py"])
B("Open the address shown in the terminal (normally http://localhost:8501).",
  "Fleet overview: read the tier counts; move the daily alert budget slider to change the queue size; check "
  "the model-health cards and the drift monitor status (OK, WARN or RETRAIN).",
  "Drive explorer: type part of a serial number, select the drive and read its score, tier, fleet urgency, "
  "root cause and recommended action.",
  "Agent workspace: select a drive, choose Simulation (no API key needed) or Live agent, and click Run action "
  "agent. Review the recommended response, the draft ticket and the tool trace.",
  "Approve or reject the draft ticket through your normal change process; the system never executes an action.")
H2("B.4", "Running the Agent from the Command Line")
ALG("Agent commands", [
    "python 14_agentic_mitigation.py --serial_number <SERIAL> --dry_run",
    "set GROQ_API_KEY=<your key>       (live mode; never paste the key into code)",
    "python 14_agentic_mitigation.py --serial_number <SERIAL>"])
H2("B.5", "Troubleshooting")
T("Common problems", ["Problem", "Solution"],
  [["Dashboard shows 'CSV fallback'", "Run build_dashboard_db.py once to create the indexed database"],
   ["'Source exports changed' warning", "Rebuild the serving database after re-running deployment"],
   ["Live agent returns rate-limit error", "Wait for the provider quota to reset or use Simulation mode"],
   ["Out of memory during scoring", "Close other programs; scoring is streamed but needs about 8 GB free"]],
  [6.0, 10.0])
C = _main
