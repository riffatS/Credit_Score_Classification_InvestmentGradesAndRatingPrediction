# Credit Score Classification: Investment Grade & Rating Prediction

Machine learning project that predicts corporate credit quality from financial features. It tackles two related tasks:

1. **Investment Grade (`InvGrd`)**: binary classification (investment grade vs. not).
2. **Credit Rating (`Rating`)**: multi-class classification across rating categories.

## Dataset

- File: `MLF_GP1_CreditScore.csv`
- Features: all columns except the last two
- Targets: `InvGrd` (binary) and `Rating` (categorical)
- Preprocessing: rows with missing values are dropped, features are standardized with `StandardScaler`, and `Rating` is label-encoded.
- Split: 80% train / 20% test (`random_state=42`)

## Models

### Linear models (Investment Grade)
- **Ridge and Lasso regression**, with `alpha` tuned via `GridSearchCV` (5-fold CV). Predictions are rounded to produce class labels.

### Logistic regression (Investment Grade)
- **L2 (Ridge) and L1 (Lasso) regularized logistic regression**
- Top 10 features selected with `SelectKBest` (mutual information)
- Regularization strength `C` tuned with `GridSearchCV`
- A second experiment tunes `C` and `penalty` together on the full standardized feature set
- Reports accuracy, precision, recall and F1, and compares Ridge vs. Lasso by best CV score

### Neural networks (Keras / TensorFlow)
- **Investment grade model**: Dense(64) → Dropout(0.5) → Dense(32) → Dropout(0.5) → Dense(16) → Dense(1, sigmoid); binary cross-entropy, Adam, 2000 epochs
- **Rating model**: Dense(256) → Dense(128) → Dropout(0.2) → Dense(64) (sigmoid activations) → softmax output; categorical cross-entropy, Adam, 1000 epochs
- Predicted rating labels are mapped back to original names with `LabelEncoder.inverse_transform`

## Evaluation Metrics

Accuracy, precision, recall and F1-score (macro or weighted averaging where appropriate).

## Requirements

- Python 3.8+
- pandas, numpy
- scikit-learn
- tensorflow / keras

```bash
pip install pandas numpy scikit-learn tensorflow
```

## Usage

1. Place `MLF_GP1_CreditScore.csv` in the project directory.
2. Run the script or notebook top to bottom:

```bash
python credit_score.py
```

## Project Structure

```
.
├── MLF_GP1_CreditScore.csv   # dataset
├── credit_score.py           # main code (rename to match your file)
└── README.md
```

## Known Issues / Possible Improvements

- Several print statements for **Recall** output the precision value; use `recall` instead.
- Lasso regression metrics call `precision_score` without `average=` and may fail on non-binary rounded outputs; use clipping or a classifier instead.
- `model_rating.predict(X_test)` should use `X_test_rating` to match the rating split.
- Mixed scaled/unscaled data: the later logistic regression grid search fits on the unscaled `X_trains` instead of the scaled `X_train`.
- The NN uses 1000-2000 epochs without early stopping; add `EarlyStopping` to reduce overfitting.
- Duplicate imports can be cleaned up.
- Consider `Ridge`/`Lasso` replaced by `LogisticRegression` for classification, and add a confusion matrix and ROC-AUC.

## Authors

Add your name(s) and course/project info here.

## License

Add a license (e.g. MIT) if sharing publicly.
