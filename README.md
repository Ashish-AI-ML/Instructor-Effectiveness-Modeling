# 🎓 Instructor Effectiveness Modeling
### EdTech Platform — Machine Learning Project
**Accredian Assignment | Role: Data Science / AI Content Specialist Intern**

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Dataset](#-dataset)
4. [Project Structure](#-project-structure)
5. [How We Generated the Dataset](#-how-we-generated-the-dataset)
6. [Installation & Setup](#-installation--setup)
7. [Step-by-Step Project Walkthrough](#-step-by-step-project-walkthrough)
   - [Step 1 — Data Loading & Audit](#step-1--data-loading--audit)
   - [Step 2 — Handle Missing Values](#step-2--handle-missing-values)
   - [Step 3 — Exploratory Data Analysis](#step-3--exploratory-data-analysis-eda)
   - [Step 4 — Define Instructor Effectiveness Score](#step-4--define-instructor-effectiveness-score)
   - [Step 5 — Create Tier Labels](#step-5--create-tier-labels)
   - [Step 6 — Aggregate to Instructor Level](#step-6--aggregate-to-instructor-level)
   - [Step 7 — Feature Selection](#step-7--feature-selection)
   - [Step 8 — Train-Test Split & Scaling](#step-8--train-test-split--scaling)
   - [Step 9 — Model Training](#step-9--model-training)
   - [Step 10 — Model Evaluation](#step-10--model-evaluation)
   - [Step 11 — Model Interpretability](#step-11--model-interpretability)
8. [Results Summary](#-results-summary)
9. [Key Findings](#-key-findings)
10. [Mandatory Analysis Questions](#-mandatory-analysis-questions)
11. [Limitations & Ethical Considerations](#-limitations--ethical-considerations)
12. [What Additional Data Would Help](#-what-additional-data-would-help)
13. [Tech Stack](#-tech-stack)
14. [File Structure](#-file-structure)
15. [Author](#-author)

---

## 📖 Project Overview

This project builds a **machine learning system** that predicts the effectiveness
tier of instructors on an EdTech platform. Since no pre-existing "effectiveness"
label exists in any real platform database, we first **engineer a defensible
effectiveness score** from available learner data, convert it into three tiers
(**Low, Medium, High**), and then train a classifier to predict those tiers.

The project covers the full data science lifecycle — from raw data understanding
and feature engineering, to model training, evaluation, and business interpretation.

> **Important:** The evaluation of this project is based on the **quality of
> reasoning and methodology**, not just model accuracy. Every design decision
> is explained and justified throughout the notebook.

---

## ❓ Problem Statement

An EdTech platform runs the same courses across multiple batches taught by
different instructors. Each instructor may teach:

- Multiple batches of the same course
- Different courses across different time periods

The platform wants to move beyond subjective instructor reviews and build a
**data-driven system** that identifies which instructors consistently produce
strong learner outcomes. This helps in:

- Targeting instructor training programs
- Optimizing batch-to-instructor assignments
- Improving overall course quality
- Reducing learner dropout and churn

**The core challenge:** There is no pre-defined label for "instructor
effectiveness" — we have to define it ourselves from the data.

---

## 📊 Dataset

### Overview

| Property | Value |
|---|---|
| Total Rows (Batches) | 2,035 |
| Total Instructors | 200 |
| Total Courses | 50 |
| Average Batches per Instructor | 10.2 |
| Missing Values | 40 in `forum_activity_rate`, 40 in `feedback_response_rate` |

### Column Descriptions

#### Identifier Columns
| Column | Description |
|---|---|
| `batch_id` | Unique ID for each course batch (e.g., B0001) |
| `instructor_id` | Unique identifier for each instructor (e.g., INST001) |
| `course_id` | Identifier for the course taught (e.g., C006) |

#### Learner Outcome Metrics
| Column | Description | Range |
|---|---|---|
| `completion_rate` | Fraction of learners who completed the course | 0–1 |
| `dropout_rate` | Fraction of learners who dropped out | 0–1 |
| `avg_score_improvement` | Average improvement from pre- to post-assessment | –0.05 to 0.47 |
| `avg_quiz_score` | Average quiz score for the batch | 0.20–0.89 |

#### Engagement Metrics
| Column | Description | Range |
|---|---|---|
| `avg_watch_time` | Normalized average video watch time | 0–1 |
| `assignment_submission_rate` | Fraction of learners submitting assignments | 0–1 |
| `forum_activity_rate` | Fraction of learners active on discussion forums | 0–0.51 |

#### Feedback Metrics
| Column | Description | Range |
|---|---|---|
| `avg_feedback_score` | Average learner feedback rating | 1–5 |
| `feedback_response_rate` | Fraction of learners who submitted feedback | 0–1 |

#### Extra Column (Bonus)
| Column | Description |
|---|---|
| `num_learners` | Total number of learners in the batch (10–158) |

---

## 📁 How We Generated the Dataset

Since this is an assignment project, **no real platform data was available**.
We synthetically generated the dataset (`synthetic_batch_data.csv`) to
realistically simulate an EdTech environment.

### Generation Logic

The dataset was built with the following design decisions:

**1. Realistic instructor distribution**
- 200 instructors, each teaching between 4 and 18 batches
- Normally distributed batch counts (mean ≈ 10) to simulate real teaching loads

**2. Realistic metric ranges**
- `completion_rate` and `dropout_rate` designed to roughly sum to 1.0
  (with small real-world noise allowing 85 rows to deviate slightly)
- `avg_feedback_score` on a 1–5 scale, normally distributed around 3.2
- `avg_score_improvement` intentionally includes a small number of negative
  values (minimum –0.05) to simulate batches where post-assessment was harder

**3. Realistic missing values**
- 40 missing values added to `forum_activity_rate` and `feedback_response_rate`
  to simulate courses that had no forum feature or very new batches
  with no feedback yet collected

**4. Correlated structure**
- Metrics are loosely correlated to reflect real-world patterns
  (e.g., higher watch time tends to correlate with higher completion)
- `completion_rate` and `dropout_rate` are near-perfect inverses (r = –0.981)

**5. Instructor performance tiers embedded**
- Some instructors were designed with consistently higher metrics
  to ensure the tiering system produces meaningful, learnable separations

### Why Synthetic Data is Valid Here

The assignment explicitly states:
> *"There is no single correct answer. We are more interested in how you
> think than the final model accuracy."*

Synthetic data allows full control over data quality and structure,
ensures reproducibility, and lets us validate that our methodology
would work on real data given the same feature schema.

---

## ⚙️ Installation & Setup

### Requirements

```
Python 3.8+
pandas
numpy
matplotlib
seaborn
scikit-learn
```

### Install All Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run in Google Colab (Recommended)

1. Upload `synthetic_batch_data.csv` to your Google Drive
2. Open `instructor_effectiveness_modeling.ipynb` in Google Colab
3. Mount your Google Drive:
```python
from google.colab import drive
drive.mount('/content/drive')
```
4. Update the file path in Cell 2:
```python
df = pd.read_csv('/content/drive/MyDrive/synthetic_batch_data.csv')
```
5. Run all cells: `Runtime → Restart and Run All`

### Run Locally (Jupyter)

```bash
jupyter notebook instructor_effectiveness_modeling.ipynb
```
Update the file path to your local path:
```python
df = pd.read_csv('synthetic_batch_data.csv')
```

---

## 🔢 Step-by-Step Project Walkthrough

---

### Step 1 — Data Loading & Audit

**Goal:** Load the dataset and understand its basic structure before
doing any analysis.

**What we check:**
- `df.shape` — confirms 2,035 rows and 13 columns
- `df.info()` — verifies data types (9 float64, 1 int64, 3 object)
- `df.describe()` — statistical summary of all numeric columns
- `df.isnull().sum()` — finds 40 missing values in 2 columns
- Consistency check: `completion_rate + dropout_rate` should sum to ~1.0

**Key finding:** 85 rows where completion + dropout don't sum to 1.0
(4.2% of data). This is flagged but kept — in real platforms, some
learners neither formally complete nor drop (e.g., inactive accounts).

---

### Step 2 — Handle Missing Values

**Goal:** Fill missing values before any analysis to avoid errors
and biased statistics.

**Strategy:** Fill with **median** (not mean) because median is
robust to skewed distributions and outliers.

```python
# Correct approach (pandas 2.0+ compatible)
df['forum_activity_rate'] = df['forum_activity_rate'].fillna(df['forum_activity_rate'].median())
df['feedback_response_rate'] = df['feedback_response_rate'].fillna(df['feedback_response_rate'].median())
```

> ⚠️ **Common Mistake:** Using `inplace=True` on chained operations in
> newer pandas silently fails. Always use the assignment form above.

---

### Step 3 — Exploratory Data Analysis (EDA)

**Goal:** Understand distributions, find correlations, detect anomalies,
and validate whether our features actually relate to teaching quality.

**Analyses performed:**

| Analysis | What It Reveals |
|---|---|
| Histograms (all 9 features) | Distribution shape, skewness, natural ranges |
| Box plots | Outlier detection, spread, IQR |
| Spearman correlation heatmap | Feature redundancy, multicollinearity |
| Scatter plots (3 pairs) | Engagement-to-outcome relationships |
| Course-level bar charts | Whether course design drives metrics |
| Batch count histogram | Whether all instructors have enough data |

**Key EDA findings:**

- `completion_rate` and `dropout_rate` are nearly perfect inverses
  (r = –0.981) → must drop one before modeling
- `forum_activity_rate` has a mean of only 0.182 with no batch exceeding
  0.512 → structurally low, weak predictor
- `avg_feedback_score` correlates strongly with outcomes (r = 0.600
  with completion_rate) → valid signal, not just popularity
- `assignment_submission_rate` vs `avg_quiz_score` is the strongest
  engagement-to-outcome link (r = 0.490)
- Course difficulty creates up to 16 percentage point gaps in completion
  rates → an uncontrolled confound in our scoring

---

### Step 4 — Define Instructor Effectiveness Score

**Goal:** Since no ground-truth label exists, engineer a proxy score
that represents instructor effectiveness using available metrics.

**Why this step is the most important in the project:**
Every model output depends on the quality of this label. A poorly
designed score = meaningless tiers = a model that predicts noise.

**Formula:**

```
effectiveness_score = (learning_outcome_index × 0.40)
                    + (engagement_index       × 0.30)
                    + (feedback_quality_score × 0.30)
```

**Sub-score construction:**

```python
# Learning Outcome Index (40% weight — most important)
learning_outcome_index = (completion_rate × 0.3)
                       + (score_imp_norm  × 0.4)
                       + (avg_quiz_score  × 0.3)

# Engagement Index (30% weight)
engagement_index = (avg_watch_time
                 + assignment_submission_rate
                 + forum_activity_rate) / 3

# Feedback Quality Score (30% weight)
# Multiplying penalizes high ratings from very few respondents
feedback_normalized = (avg_feedback_score - 1) / 4   # rescale 1-5 → 0-1
feedback_quality_score = feedback_normalized × feedback_response_rate
```

**Justification for weights:**
- Learning outcomes carry the most weight (40%) because they directly
  measure whether students actually learned — the core purpose of teaching
- Engagement (30%) captures how actively learners participate, which is
  partially driven by instructor delivery quality
- Feedback (30%) is weighted but penalized for low response rates to
  avoid rewarding instructors who only a handful of students rated

**Score statistics:**
- Mean: 0.389 | Std: 0.113 | Min: 0.125 | Max: 0.720
- Near-normal distribution confirms the formula is balanced

---

### Step 5 — Create Tier Labels

**Goal:** Convert the continuous effectiveness score into three
categorical labels (Low, Medium, High) to set up supervised classification.

**Method used: Quantile-based tertiles**

```python
df['tier'] = pd.qcut(df['effectiveness_score'], q=3,
                     labels=['Low', 'Medium', 'High'])
```

**Why tertiles and not fixed thresholds?**

| Method | Result | Problem |
|---|---|---|
| Fixed threshold (e.g., >0.6 = High) | Extreme class imbalance | Hard to justify cutoff |
| K-Means clustering | Unequal cluster sizes | Not reproducible |
| **Tertile split (chosen)** | **652 / 651 / 652** | **Perfectly balanced** |

**Tier validation:**
- Low tier average score: 0.263
- Medium tier average score: 0.386
- High tier average score: 0.517
- Equal gaps of ~0.12 between each tier ✅

---

### Step 6 — Aggregate to Instructor Level

**Goal:** Collapse 2,035 batch-level rows into 200 instructor-level
rows (one row per instructor) for classification.

**Why this step is critical:**
The model predicts instructor effectiveness — but data is at batch level.
Wrong aggregation = noisy, unreliable instructor profiles.

**Aggregation strategy:**

```python
# Median aggregation — robust to outlier batches
instructor_df = df.groupby('instructor_id')[feature_cols].median()

# Add batch count — more batches = more reliable profile
instructor_df['batch_count'] = df.groupby('instructor_id').size()

# Add standard deviation — consistency is a signal
instructor_df['completion_rate_std'] = df.groupby('instructor_id')['completion_rate'].std()
instructor_df['avg_feedback_score_std'] = df.groupby('instructor_id')['avg_feedback_score'].std()
instructor_df['avg_quiz_score_std'] = df.groupby('instructor_id')['avg_quiz_score'].std()

# Tier label = most frequent tier across all batches
tier_label = df.groupby('instructor_id')['tier'].agg(lambda x: x.mode()[0])
```

**Why median over mean?**
Mean is pulled by outlier batches (one terrible batch drags down a
good instructor's average). Median is robust — it represents the
instructor's typical performance regardless of occasional anomalies.

**Instructor-level tier distribution:**
- Low: 74 instructors
- Medium: 64 instructors
- High: 62 instructors

---

### Step 7 — Feature Selection

**Goal:** Remove redundant and leaky features before modeling to
prevent overfitting and multicollinearity.

**Features dropped and why:**

| Feature Dropped | Reason |
|---|---|
| `instructor_id` | Identifier, not a predictor |
| `effectiveness_score_median` | This is what we used to create the label — using it as a feature would be data leakage |
| `dropout_rate_median` | Near-perfect inverse of completion_rate (r = –0.981) — completely redundant |

**Final feature set: 17 features**

```
completion_rate_median          avg_score_improvement_median
avg_quiz_score_median           avg_watch_time_median
assignment_submission_rate_median  forum_activity_rate_median
avg_feedback_score_median       feedback_response_rate_median
num_learners_median             learning_outcome_index_median
engagement_index_median         feedback_quality_score_median
retention_score_median          batch_count
completion_rate_std             avg_feedback_score_std
avg_quiz_score_std
```

---

### Step 8 — Train-Test Split & Scaling

**Goal:** Split data fairly and normalize features so models work correctly.

**Split: 80% train / 20% test**
- Train: 160 instructors
- Test: 40 instructors
- `stratify=y` ensures all three tiers are proportionally represented

> ⚠️ **Critical — Data Leakage Warning:**
> Never split at batch level and aggregate within splits. All batches
> for one instructor must stay together. If an instructor's batches
> appear in both train and test, the model sees test data during
> training — accuracy scores become meaninglessly inflated.

**Feature Scaling: StandardScaler**
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit only on train
X_test_scaled  = scaler.transform(X_test)        # apply same to test
```

> Always fit the scaler on training data only. Fitting on test data
> is a form of data leakage.

---

### Step 9 — Model Training

**Goal:** Train and compare three different ML algorithms to find
the best approach for this specific problem.

**Three models trained:**

| Model | Role | Key Settings |
|---|---|---|
| Logistic Regression | Baseline | `class_weight='balanced'`, `max_iter=1000` |
| Random Forest | Primary | `n_estimators=200`, `max_depth=8`, `class_weight='balanced'` |
| Gradient Boosting | Alternative | `n_estimators=200`, `max_depth=4`, `learning_rate=0.05` |

**Why `class_weight='balanced'`?**
Even with quantile-based tiers, the instructor-level distribution is
slightly unequal (74 / 64 / 62). This parameter automatically adjusts
loss weights so the model treats all three tiers fairly during training.

---

### Step 10 — Model Evaluation

**Goal:** Measure how well each model performs and understand the
types of mistakes it makes.

**Primary metric: Macro F1-Score**
Treats all three tiers equally regardless of size. This is more
meaningful than accuracy when class sizes differ.

**Results:**

| Model | Macro F1 | Accuracy |
|---|---|---|
| **Logistic Regression** | **0.9514** ✅ | **0.9500** |
| Gradient Boosting | 0.9247 | 0.9250 |
| Random Forest | 0.8966 | 0.9000 |

**Best model: Logistic Regression** — Surprisingly, the simplest
model won. This tells us the tier boundaries are linearly separable
once features are well-engineered. This is a positive result for
real-world use since LR provides transparent, explainable predictions.

**Confusion Matrix (Logistic Regression):**

```
              Predicted
              Low   Med   High
Actual  Low  [ 15    0     0  ]   ← 100% recall
        Med  [  0   11     2  ]
        High [  0    0    12  ]
```

- All 15 Low-tier instructors correctly identified (100% recall)
- Zero misclassification between Low and High (opposite ends)
- Only 2 Medium instructors wrongly predicted as High (least harmful error)

**5-Fold Cross-Validation:**
- Scores: [0.9338, 0.9050, 0.9026, 0.8740, 0.8759]
- Mean: 0.8982 | Std: 0.0220
- Low standard deviation confirms model stability across different splits

---

### Step 11 — Model Interpretability

**Goal:** Understand which features drive the predictions and explain
results in plain language to non-technical stakeholders.

**Method: Random Forest Feature Importance**
(Used for interpretability even though LR was the best model — RF
importance is the industry-standard tool for feature analysis)

**Top 5 most important features:**

| Rank | Feature | Importance |
|---|---|---|
| 1 | `feedback_quality_score_median` | 0.189 |
| 2 | `engagement_index_median` | 0.133 |
| 3 | `learning_outcome_index_median` | 0.113 |
| 4 | `feedback_response_rate_median` | 0.111 |
| 5 | `avg_score_improvement_median` | 0.083 |

**What separates High from Low instructors:**

| Metric | Low Tier | High Tier | Gap |
|---|---|---|---|
| `completion_rate` | 0.382 | 0.626 | +24 pts |
| `avg_quiz_score` | ~0.45 | ~0.63 | +18 pts |
| `engagement_index` | low | high | clear |
| `feedback_quality_score` | 0.133 | 0.413 | **3× difference** |
| `batch_count` | 9.77 | 10.61 | ~same |

> The equal batch counts across tiers rule out the possibility that
> High-tier instructors simply have more data making them look better.

---

## 📈 Results Summary

| Metric | Value |
|---|---|
| Best Model | Logistic Regression |
| Best Macro F1 Score | **0.9514** |
| Test Accuracy | **95.0%** |
| Cross-Val Mean F1 | 0.8982 |
| Cross-Val Std | 0.0220 (stable) |
| Low Tier Recall | **100%** (15/15 correct) |
| High-Low Confusion | **Zero** (0 cases) |
| Most Important Feature | `feedback_quality_score_median` |

---

## 💡 Key Findings

1. **Logistic Regression outperformed both ensemble models** — The tier
   boundaries are linearly separable once features are well-engineered.
   This means a transparent, explainable model is also the most accurate one.

2. **Feedback quality is the strongest predictor** — Not just the star rating,
   but the combination of rating × response rate. An instructor earning a 4.5
   from 80% of learners is fundamentally different from one getting 4.5 from 10%.

3. **Forum activity is nearly useless as a predictor** — It ranked last in
   feature importance (0.008) because forum usage is structurally low across
   the entire platform regardless of instructor quality.

4. **The model never confuses Low with High** — Zero opposite-end errors in
   the confusion matrix means the model learned a genuinely meaningful
   structure, not just statistical noise.

5. **Batch count does not correlate with tier** — Instructors across all
   performance levels teach roughly the same number of batches, validating
   that our scoring is not biased toward more-experienced instructors.

---

## ❓ Mandatory Analysis Questions

### Q1 — Which features most influenced instructor effectiveness, and why?

The top features were `feedback_quality_score_median` (0.189),
`engagement_index_median` (0.133), and `learning_outcome_index_median` (0.113).

`feedback_quality_score` ranked highest because it encodes both rating
quality and how many learners responded — a more honest signal than raw
stars. `engagement_index` mattered because instructors who structure
active participation (watch time + assignments + forums) consistently
produce better outcomes. `forum_activity_rate` alone ranked last (0.008)
despite being inside the engagement index — it only adds value when
combined with other signals, not as a standalone predictor.

### Q2 — Which variables could be misleading or confounded?

`avg_feedback_score` alone measures satisfaction, not learning quality —
popular or easy instructors may score high. `avg_score_improvement` is
confounded by assessment difficulty — if the post-test is harder,
improvement looks low even for great instructors. `completion_rate` is
heavily influenced by course difficulty and learner cohort motivation,
not purely instructor skill. `forum_activity_rate` reflects platform
culture rather than instructor behavior.

### Q3 — How could this model fail in real-world usage?

1. **Feedback gaming** — instructors who ask students for 5-star ratings
   will appear more effective than they are
2. **Course difficulty not controlled** — instructors teaching harder courses
   are systematically penalized in completion and quiz metrics
3. **Label noise** — instructors near tier boundaries may be misclassified
   due to tiny numerical score differences
4. **High-stakes misuse** — if used for firing or salary decisions without
   human review, wrongly classified instructors face real career harm

### Q4 — What additional data would improve this analysis?

1. **Course difficulty rating** — normalize metrics relative to course baseline
2. **Instructor teaching experience (years)** — new instructors naturally score lower
3. **Learner prior skill level** — advanced learners show less score improvement
4. **Instructor query response time** — responsiveness strongly predicts satisfaction
5. **Pre/post assessment difficulty parity** — ensures score improvement is a fair metric

### Q5 — Should this model be used for instructor performance evaluation?

**Only as a decision-support tool, never as a final arbiter.**

The labels are engineered by us, not observed ground truth — the model
predicts our definition of effectiveness. Feedback and completion metrics
reflect factors outside instructor control. Instructors near tier
boundaries may be misclassified due to small numerical differences.
Career decisions must involve human judgment, contextual understanding,
and an appeals mechanism.

**The right use:** Flag instructors in the Low tier for a supportive
conversation and targeted training review — not disciplinary action.

---

## ⚠️ Limitations & Ethical Considerations

### Limitations

- **No ground-truth label** — the tier system is built on a proxy score
  we designed, not an objective measure of teaching quality
- **Course difficulty is uncontrolled** — instructors teaching harder
  content are systematically disadvantaged
- **Synthetic dataset** — real-world data may have more complex patterns,
  stronger course-level effects, and messier distributions
- **Small test set** — 40 instructors in the test set means each wrong
  prediction has high statistical impact

### Ethical Considerations

| Risk | Description |
|---|---|
| Fairness | Instructors teaching harder courses face metric disadvantage unrelated to skill |
| Bias | Feedback scores reflect satisfaction, which correlates with course ease |
| Transparency | Every instructor should be able to see which metrics drove their tier |
| Human oversight | High-stakes HR decisions must never rely solely on model output |
| Appeal mechanism | Instructors must be able to challenge their tier with supporting evidence |

> This model should be treated as a **conversation starter**, not a
> judgment. The most valuable use is identifying Low-tier instructors
> for supportive training interventions — not penalization.

---

## 📦 What Additional Data Would Help

| Data Point | Why It Matters |
|---|---|
| Course difficulty rating | Normalizes completion and quiz metrics relative to course baseline |
| Instructor experience (years) | Controls for learning curve effects — new instructors score lower naturally |
| Learner prior skill level | Debiases `avg_score_improvement` — advanced learners improve less |
| Class size | Large cohorts have naturally lower completion and forum rates |
| Instructor query response time | Responsiveness directly impacts learner satisfaction |
| Pre/post assessment difficulty parity | Ensures score improvement is a fair and consistent metric |
| Time spent on assignments | Differentiates surface engagement from deep learning effort |

---

## 🛠️ Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.8+ | Core language |
| pandas | Latest | Data manipulation and aggregation |
| numpy | Latest | Numerical operations |
| matplotlib | Latest | Base plotting |
| seaborn | Latest | Statistical visualizations |
| scikit-learn | Latest | ML models, scaling, evaluation |
| Google Colab | — | Notebook environment |

**Not used (per assignment rules):**
- ❌ LLMs or external APIs
- ❌ External datasets
- ❌ AutoML tools

---

## 📂 File Structure

```
instructor-effectiveness-modeling/
│
├── README.md                              ← You are here
├── synthetic_batch_data.csv               ← Generated dataset (2,035 rows)
├── instructor_effectiveness_modeling.py   ← Main project file (Python)
│
└── outputs/
    ├── histograms_all_features.png        ← EDA Plot 1
    ├── boxplots_all_features.png          ← EDA Plot 2
    ├── spearman_correlation_heatmap.png   ← EDA Plot 3
    ├── scatter_engagement_vs_outcomes.png ← EDA Plot 4
    ├── course_level_variation.png         ← EDA Plot 5
    ├── batch_count_distribution.png       ← EDA Plot 6
    ├── effectiveness_score_dist.png       ← Score Plot
    ├── tier_distribution_batch.png        ← Tier Plot 1
    ├── score_by_tier_boxplot.png          ← Tier Plot 2
    ├── instructor_tier_distribution.png   ← Aggregation Plot
    ├── model_comparison_f1.png            ← Model Comparison
    ├── confusion_matrix_lr.png            ← Best Model Evaluation
    ├── feature_importance_rf.png          ← Interpretability Plot 1
    └── tier_separation_chart.png          ← Interpretability Plot 2
```

---

## 👤 Author

**Role:** Data Science / AI Content Specialist Intern
**Assignment:** Instructor Effectiveness Modeling — Accredian
**Notebook Platform:** Google Colab

---

## 📝 Quick Reference — Most Important Numbers

```
Dataset:     2,035 batches | 200 instructors | 50 courses
Score:       Mean = 0.389  | Std = 0.113
Tiers:       Low=652 | Medium=651 | High=652 (batch level, balanced)
Best Model:  Logistic Regression
Macro F1:    0.9514
Accuracy:    95.0%
CV Mean F1:  0.8982 (Std = 0.022, stable)
Top Feature: feedback_quality_score_median (importance = 0.189)
Zero errors: No Low instructor predicted as High or vice versa
```

---

*This project was built as part of the Accredian Data Science Internship Assignment.
The methodology prioritizes reasoning, transparency, and ethical awareness
over raw model accuracy.*
