# Fetal Health Risk Screener: Interpretable ML + LLM Decision Support

An interpretable machine learning model that classifies cardiotocography (CTG) exams as **Normal**, **Suspect**, or **Pathological**, deployed as an interactive web app with AI-written clinical summaries. The project is built around a clinical screening goal: catch at-risk pregnancies without burying clinicians in false alarms.

**[Live demo](https://claude.ai/artifact/LYhvg15NCaNyYS3zezQ626)** · [Notebook](fetal_health_logistic_regression.ipynb) · [Web app source](app/index.html)

**Highlights**
- Flags **93.5%** of at-risk exams on held-out data, with a **0.96** ROC AUC
- Model selected for clinical screening: Suspect recall raised from **59% to 85%** without lowering macro F1
- Every prediction is explained, and the main risk drivers match standard CTG guidelines
- LLM-written summaries are checked by automatic guardrails before they're shown

<!-- Add a screenshot of the web app here, for example: ![Web app](figures/app_screenshot.png) -->

![Confusion matrix](figures/confusion_matrix.png)

## Problem

CTG records fetal heart rate (FHR) and uterine contractions. Reading these tracings by eye takes time, and different clinicians often read the same tracing differently. This project tests whether a simple, transparent model can flag exams that need an obstetrician's attention, and whether its reasoning matches clinical knowledge.

## Data

- **2,126 CTG exams**, each with 21 features extracted automatically from the FHR signal (variability, accelerations, decelerations, histogram statistics)
- **Labels** assigned by expert obstetricians: Normal (78%), Suspect (14%), Pathological (8%)
- **Source:** the public *Fetal Health Classification* dataset, which is derived from the UCI Cardiotocography data (Ayres de Campos et al., 2000)

## Approach

1. **Data quality:** removed 13 exact duplicate exams *before* splitting, so the same exam could not appear in both the training and test sets.
2. **EDA:** checked feature patterns against CTG guidelines and found strong multicollinearity among the histogram features.
3. **Leak-free pipeline:** `StandardScaler` → multinomial `LogisticRegression`, wrapped in an sklearn `Pipeline` so scaling is re-fit inside each cross-validation fold.
4. **Model selection for screening:** grid search over regularization strength `C` and `class_weight` with 5-fold stratified CV. Models were selected on **balanced accuracy** (average recall across the three classes) instead of accuracy, because missing an at-risk exam costs more than a false alarm.
5. **Evaluation:** one final evaluation on a stratified 20% held-out test set.
6. **Interpretation:** converted coefficients into odds ratios per standard deviation and explained an individual prediction feature by feature.

## Results (held-out test set, n = 423)

| Metric | Score |
|---|---|
| Accuracy | 0.858 |
| Balanced accuracy | 0.832 |
| Macro F1 | 0.774 |
| Macro ROC AUC (one-vs-rest) | 0.959 |
| **At-risk sensitivity** (Suspect + Pathological flagged) | **93.5%** |
| Normal specificity | 87.0% |
| Pathological exams predicted as Normal | **1 of 35** |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 0.980 | 0.870 | 0.921 |
| Suspect | 0.527 | 0.828 | 0.644 |
| Pathological | 0.718 | 0.800 | 0.757 |

**Key trade-off:** an unweighted model scored about the same macro F1 (0.782 vs. 0.781 in cross-validation) but caught only 59% of Suspect and 67% of Pathological exams. With balanced class weights, those recalls rose to 85% and 86%, at the cost of more Normal exams being flagged for review.

## What drives the predictions

![Top drivers](figures/top_drivers.png)

The strongest drivers of a Pathological prediction match standard CTG interpretation:

| Finding | Odds ratio per +1 SD (Pathological vs. Normal) |
|---|---|
| Abnormal short-term variability | 5.1× |
| Prolonged decelerations | 3.0× |
| % time with abnormal long-term variability | 2.9× |
| Accelerations (reassuring) | 0.36× |

## Web app: Fetal Health Risk Screener

[Open the live demo](https://claude.ai/artifact/LYhvg15NCaNyYS3zezQ626)

The trained model runs directly in the browser. Its scaler and coefficients are exported to `app/model_params.json` and embedded in the page, and the app's probabilities match the Python model's exactly.

- **Live risk estimate:** enter the 21 CTG features and see the estimated class and all three probabilities update as you type.
- **Explained predictions:** the app shows the 7 findings that pushed the estimate toward or away from Normal (standardized value × coefficient).
- **Input safety:** values outside the range seen in training are flagged, with a warning that the estimate is less reliable.
- **Test-set examples:** one-click examples of a typical Normal, Suspect, and Pathological exam, plus a borderline case the model gets wrong.

## AI clinical summary with guardrails

The app can ask an LLM (Claude) to turn the model's output into a short plain-English note for a clinician. Because language models can invent facts, the summary is treated as untrusted until it passes automatic checks:

| Guardrail | How it works |
|---|---|
| Limited input | The LLM receives only the model's output (class, probabilities, top drivers), never free text |
| No invented numbers | Every number in the summary must appear in the model output, or the summary is blocked |
| No clinical advice | The prompt forbids diagnosis and treatment advice, and summaries containing terms like "diagnose", "prescribe", "administer", "C-section" or "induce labor" are blocked |
| Correct result | The headline must state the model's actual estimated class |
| Clinician review | The summary must say the estimate is for clinician review |
| Safe fallback | If any check fails, or the AI is unavailable, a fixed template summary is shown instead |

The app lists the result of each check, so reviewers can see why a summary was accepted or blocked.

## Limitations

- All exams come from a single dataset with no external validation.
- There are no patient IDs, so multiple exams from the same patient could fall on both sides of the split.
- The Suspect labels reflect expert judgment, which varies from clinician to clinician.
- Correlated histogram features make their individual coefficients less stable.
- The AI summary can only rephrase the model's output. It cannot see the CTG tracing itself.

## Next steps

Tune decision thresholds for a target Pathological sensitivity, check probability calibration, apply L1 feature selection, benchmark against gradient boosting, and validate on an external CTG dataset.

## How to run

**Analysis notebook**

```bash
pip install -r requirements.txt
jupyter notebook fetal_health_logistic_regression.ipynb
```

**Web app:** open `app/index.html` in a browser. Everything except the AI summary works offline; the AI summary button appears only in the hosted live demo, and the template summary is shown otherwise.

## Repository structure

```
├── fetal_health_logistic_regression.ipynb   # full analysis with outputs
├── fetal_health.csv                         # dataset
├── app/
│   ├── index.html                           # web app (model, explanations, AI summary)
│   └── model_params.json                    # exported scaler and model coefficients
├── figures/                                 # exported charts
├── requirements.txt
└── README.md
```

## Tools

Python (pandas, NumPy, Scikit-learn, Matplotlib, Seaborn), Jupyter, JavaScript, HTML/CSS, Claude (LLM)

## Author

**Kemi Lea Adejumo**, MS Data Science · [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE) · kemiadejumo20@gmail.com

*For educational purposes only; this is not a medical device.*
