# A Shallow CNN–XGBoost Ensemble Improves Genotype-Based Risk Stratification for Hereditary Hearing Loss

This repository contains a fully reproducible pipeline that

1. downloads GEO dataset **GSE185263**,
2. generates training / test splits,
3. trains an XGBoost model,
4. evaluates performance (AUC, accuracy, BAcc, MCC, sensitivity, specificity),
5. produces ROC, confusion-matrix, feature-importance, and SHAP figures in `figures1/`.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/gse185263_xgb.py
```

All figures will be written to **`figures1/`**.

For questions, open an issue or contact the corresponding author: **Emmanuel Pio Pastore** (<emmanuel.pastore17@gmail.com>).
