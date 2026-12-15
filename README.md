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