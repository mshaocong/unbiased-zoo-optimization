# Unbiased Zoo

A repository for comparing gradient estimators across dimensions for both quadratic and logistic functions.

## Reproducing Experiments

### Option 1: Using Google Colab

1. Upload the `exp_dim_comparison.ipynb` notebook to Google Colab
2. Run all cells in the notebook

The result in the notebook will be slightly different from the result reported in our paper. 

### Option 2: Running Locally

1. Install required packages:

   ```
   pip install -r requirements.txt
   ```
2. Run the experiment script:

   ```
   python exp_dim_comparison.py
   ```

This will reproduce the experiments as exactly described in our paper, comparing various gradient estimators across different dimensions.
