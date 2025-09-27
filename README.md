# [NeurIPS 2025 Spotlight] On the Optimal Construction of Unbiased Gradient Estimators for Zeroth-Order Optimization

This is the source code for our paper [*[NeurIPS 2025 Spotlight] On the Optimal Construction of Unbiased Gradient Estimators for Zeroth-Order Optimization*](https://openreview.net/forum?id=rVT1GK60Nt).

> *Abstract:*  Zeroth-order optimization (ZOO) is an important framework for stochastic optimization when gradients are unavailable or expensive to compute. A potential limitation of existing ZOO methods is the bias inherent in most gradient estimators unless the perturbation stepsize vanishes. In this paper, we overcome this biasedness issue by proposing a novel family of *unbiased* gradient estimators based solely on function evaluations. By reformulating directional derivatives as a telescoping series and sampling from carefully designed distributions, we construct estimators that eliminate bias while maintaining favorable variance. We analyze their theoretical properties, derive optimal scaling distributions and perturbation stepsizes of four specific constructions, and prove that SGD using the proposed estimators achieves optimal complexity for smooth non-convex objectives. Experiments on synthetic tasks and language model fine-tuning confirm the superior accuracy and convergence of our approach compared to standard methods.

## Repeating the Synthetic Experiments

We have included `.\synthetic-experiments` for comparing gradient estimators across dimensions for both quadratic and logistic functions.

### Reproducing Experiments

#### Option 1: Using Google Colab

1. Upload the `exp_dim_comparison.ipynb` notebook to Google Colab
2. Run all cells in the notebook

The result in the notebook will be slightly different from the result reported in our paper.

#### Option 2: Running Locally

1. Install required packages:

   ```
   pip install -r requirements.txt
   ```
2. Run the experiment script:

   ```
   python exp_dim_comparison.py
   ```

This will reproduce the experiments as exactly described in our paper, comparing various gradient estimators across different dimensions.

## Repeating the Language Model Training Experiment

We follow the [ZO-Bench](https://github.com/ZO-Bench/ZO-LLM) to implement the unbiased zeroth-order estimators.  Here, we provide the step-by-step instruction to repeat this experiment:

1. Install the required packages by running the following command:

   ```bash
   pip install -r requirements.txt
   ```
2. Edit `run_perturb.sh` file to include the necessary information.
3. Run the following command to train the model:

   ```bash
   sbatch run_perturb.sh
   ```

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{
ma2025on,
    title={On the Optimal Construction of Unbiased Gradient Estimators for Zeroth-Order Optimization},
    author={Shaocong Ma and Heng Huang},
    booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year={2025},
    url={https://openreview.net/forum?id=rVT1GK60Nt}
}

@inproceedings{
ma2025revisiting,
    title={Revisiting Zeroth-Order Optimization:  Minimum-Variance Two-Point Estimators and  Directionally Aligned Perturbations},
    author={Shaocong Ma and Heng Huang},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=ywFOSIT9ik}
}
```

## Licensing Notice

This repository contains two parts:

* Our Codes: Licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.
* Third-Party Code ([ZO-Bench](https://github.com/ZO-Bench/ZO-LLM)): Located in the `llm-optimization-zoo` folder, licensed under GPLv3. Please refer to the LICENSE file inside that folder for details.
