# Classification for Predicting Loan Profitability

This Machine Learning model project aims to predict profitability based on Lending Club P2P loan data.

The dataset can be sourced from here: <https://www.kaggle.com/datasets/wordsforthewise/lending-club>

The architecture works as follows.

* **Data Preprocessing and Cleaning** is handled through `/DataVisualization.ipynb`
* We used 6 algorithms to experiment with, each are located in `/algorithms/`. They are:
  * `/algorithms/ANN.ipynb`
  * `/algorithms/DecisionTree.ipynb`
  * `/algorithms/GaussianNB.ipynb`
  * `/algorithms/RandomForest.ipynb`
  * `/algorithms/SVM.ipynb`
  * `/algorithms/XGBOOST.ipynb`
* `/algorithms/preprocessing.py` contains centralized directories for dataset splits as well as reusable paramaters and custom functions that all algorithms can conveniently access.

The outputs are saved for visual reference so they can be viewed here on GitHub. However, if you wish to reproduce the results on your own device, you can clone the repo and download the dataset. Once downloaded, ensure the following architecture is correct:

```text
/dataset
└── /archive2
    └── /accepted_2007_to_2018q4
        └── /accepted_2007_to_2018Q4.csv
```

## Results layout (final submission)

* `algorithms/*.ipynb` - all six models trained and tested on the **full 67-feature set** (`dataset/train.csv` / `dataset/test.csv`, built by `DataVisualization.ipynb`). These outputs are Table I of the report.
* `algorithms/top19/*_top19.ipynb` - the same six models on the **19 features selected by XGBoost importance** (Table II of the report). The GaussianNB, DecisionTree and RandomForest top-19 runs are Nicolas's; XGBoost, ANN and SVM are Columbus's.
* Every model uses the same stratified 80/20 train/test split (seed 42), undersampling only inside the training pipeline, an 80/20 validation split for tuning, and three decision thresholds (0.5, class prior 0.1857, validation-tuned F0.5).
* To re-run on the 19-feature set, build `dataset/train_top19.csv` / `dataset/test_top19.csv` (the top-19 columns from `DataVisualization.ipynb` plus `profitable`) and run the notebooks from `algorithms/` with `FEATURE_SET=top19` (read by `algorithms/preprocessing.py`). The default (`full`) uses the 67-feature files.
