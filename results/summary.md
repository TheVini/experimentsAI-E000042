Robust accuracy (%) on the first 2000 test images, mean ± SD over 10 seeds; PGD-20 with 3 restarts (worst case per image).

| Arm | Clean (2000) | Test acc. 10k | FGSM 2/255 | PGD 1/255 | PGD 2/255 | PGD 4/255 | PGD 8/255 | PGD-T10 2/255 | Transfer(dense) 2/255 |
|---|---|---|---|---|---|---|---|---|---|
| dense | 89.5 ± 0.4 | 89.89 ± 0.21 | 20.4 ± 1.0 | 31.3 ± 1.6 | 3.1 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 6.4 ± 0.9 | 3.1 ± 0.5 |
| dense_tern | 88.8 ± 0.3 | 89.17 ± 0.12 | 18.1 ± 1.3 | 28.4 ± 1.7 | 2.7 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 6.5 ± 0.6 | 61.8 ± 1.0 |
| wht | 88.7 ± 0.6 | 89.11 ± 0.17 | 17.6 ± 1.0 | 28.2 ± 1.5 | 2.5 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 6.8 ± 0.9 | 62.5 ± 0.9 |
| wht_tern | 88.1 ± 0.4 | 88.38 ± 0.14 | 15.5 ± 0.8 | 25.7 ± 1.0 | 2.1 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 5.8 ± 0.8 | 62.3 ± 1.6 |

Confirmatory (primary metric PGD 2/255 robust accuracy; Welch; Holm over 2; TOST margin ±2.0 pp)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| wht_vs_dense | -0.55 | [-1.07, -0.03] | -1.00 | 0.0381 | 0.0381 | 0.0000 | yes |
| wht_tern_vs_dense_tern | -0.62 | [-1.01, -0.23] | -1.48 | 0.0039 | 0.0078 | 0.0000 | yes |

Gradient-masking check: mean of (transfer accuracy - white-box PGD accuracy) per arm, in pp; a clearly negative value means the transfer attack from the dense model is stronger than the white-box attack (masking suspected).

| Arm | eps 2/255 | eps 4/255 |
|---|---|---|
| dense_tern | +59.0 | +27.1 |
| wht | +60.0 | +28.0 |
| wht_tern | +60.2 | +28.7 |

Exploratory differences (uncorrected), Welch:

| Comparison | metric | Δ (pp) | 95% CI | p (raw) |
|---|---|---|---|---|
| dense_tern_vs_dense | clean | -0.70 | [-1.07, -0.34] | 0.0008 |
| dense_tern_vs_dense | pgd_2 | -0.35 | [-0.77, +0.08] | 0.1055 |
| dense_tern_vs_dense | pgd_4 | +0.00 | [-0.01, +0.01] | 1.0000 |
| dense_tern_vs_dense | fgsm_2 | -2.25 | [-3.32, -1.19] | 0.0003 |
| wht_tern_vs_wht | clean | -0.58 | [-1.06, -0.11] | 0.0182 |
| wht_tern_vs_wht | pgd_2 | -0.42 | [-0.91, +0.08] | 0.0934 |
| wht_tern_vs_wht | pgd_4 | +0.01 | [-0.02, +0.03] | 0.6279 |
| wht_tern_vs_wht | fgsm_2 | -2.13 | [-3.00, -1.27] | 0.0001 |
| wht_tern_vs_dense | clean | -1.45 | [-1.85, -1.04] | 0.0000 |
| wht_tern_vs_dense | pgd_2 | -0.97 | [-1.40, -0.53] | 0.0002 |
| wht_tern_vs_dense | pgd_4 | +0.01 | [-0.01, +0.03] | 0.2900 |
| wht_tern_vs_dense | fgsm_2 | -4.85 | [-5.68, -4.02] | 0.0000 |
| wht_vs_dense_tern | clean | -0.16 | [-0.60, +0.29] | 0.4638 |
| wht_vs_dense_tern | pgd_2 | -0.21 | [-0.69, +0.28] | 0.3845 |
| wht_vs_dense_tern | pgd_4 | +0.01 | [-0.01, +0.02] | 0.5566 |
| wht_vs_dense_tern | fgsm_2 | -0.46 | [-1.54, +0.62] | 0.3841 |
