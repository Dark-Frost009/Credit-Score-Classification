# Credit Score Classification

A machine learning pipeline that predicts whether a customer's credit score is Poor, Standard or Good from financial and behavioural data. It is tested on customers the model has never seen.

## Results

Tested on 20,000 monthly records from 2,500 customers who are not in the training data.

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| Baseline: always predict "Standard" | 52.9% | 33.3% | 0.231 |
| Logistic Regression | 62.6% | 59.1% | 0.596 |
| Decision Tree | 69.9% | 68.8% | 0.681 |
| **Random Forest (best in cross-validation)** | **70.2%** | **68.3%** | **0.681** |

- The random forest is 17 percentage points more accurate than the baseline. Its 95% interval is 69.0% to 71.4%.
- The decision tree is almost as good and is easier to explain.
- "Good" is the hardest class. The random forest finds 63% of those records, and 59% of its "Good" predictions are right.

### Correction to the earlier 77.4%

This README used to report 77.4% accuracy. That number was too high. Each customer has 8 monthly records, and the old notebook split them by row, so almost every customer in the test set was also in training. The model could recognise a customer from their other months.

The notebook now splits by customer. Its last section trains the same random forest both ways to show the difference:

| Random Forest | Split by row (leaks) | Split by customer |
|---|---|---|
| Default settings | 77.5% | 69.4% |
| Chosen settings | 74.4% | 70.2% |

The old notebook also calculated medians, outlier limits and selected features from all rows, including the test rows. Those steps are now learned from training data only.

## Data

The [Credit Score Classification dataset](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) on Kaggle: 100,000 records from 12,500 customers, 8 months each. The models use 21 features. All records are kept, and badly formatted or impossible values are treated as missing.

## How it works

1. Fix badly formatted values with fixed rules (for example, `24_` becomes 24).
2. Split by customer: 10,000 for training and 2,500 for testing.
3. Clip outliers, fill gaps, scale numbers and encode categories inside a scikit-learn pipeline, so these steps learn from training data only.
4. Choose settings with 5-fold cross-validation, also split by customer.
5. Compare the models with the baseline on the test customers.

## Setup

```bash
pip install -r requirements.txt
```

Download `train.csv` from the Kaggle page, save it as `credit_score.csv` in the project root, then run the notebook. It takes about 5 minutes on 4 CPU cores. Results can differ slightly between library versions; these came from scikit-learn 1.5.2.

## Limits

- One test split of one public dataset. This is a learning project, not a lending tool.
- `Age` and `Occupation` are used as features. A real credit model would need fairness and legal checks first.

## Possible extensions

- Gradient boosting (LightGBM or XGBoost) for comparison
- Use the length of credit history and loan types, which the models ignore today
- SHAP values to explain individual predictions

## Tech stack

Python · scikit-learn · pandas · NumPy · Seaborn · Matplotlib
