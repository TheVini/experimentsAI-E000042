# E000042 — Adversarial robustness of Walsh-Hadamard and ternary heads (CIFAR-10)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000042 |
| Techniques | adversarial robustness, PGD, FGSM, gradient-masking checks, Walsh-Hadamard transform, ternary weights, equivalence testing (TOST) |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + The pre-registered masking checks (transfer attack, temperature-scaled PGD, epsilon sweep) show no gradient masking in the ternary or Walsh-Hadamard heads, so their robust accuracy can be read at face value; Clean accuracy stays within 1.5 pp of the dense head (88.1-89.5% against 89.5% on 2 000 images; 88.38-89.89% on the full test set); A clear negative result with 10 seeds and Holm-corrected, TOST-tested comparisons: structure and ternary weights neither help nor hurt PGD robustness at 2/255 by 2.0 pp or more / − No arm is robust at 2/255 (2.1-3.1% PGD accuracy) and all are at 0.0% from 4/255, so the 2.0 pp equivalence margin is nearly trivial near the floor; At 1/255 the Walsh-Hadamard and ternary heads lose 2.6-3.1 pp of PGD accuracy against their dense counterparts (exploratory, uncorrected); One dataset, one small trunk, no adversarial training, L-infinity attacks only; the log-domain head named in the queue was left out |
| Potential benefits | Shows that structured or low-bit heads should not be expected to add adversarial robustness, and gives a masking-checked evaluation template for later efficiency experiments |
| Processing time | 01:27:03 |
| Conclusion | H1 is not supported: on CIFAR-10 the PGD-20 (3 restarts) robust accuracy at epsilon 2/255 of the Walsh-Hadamard head and of the ternary Walsh-Hadamard head is within 2.0 pp of their dense counterparts (-0.55 pp, 95% CI [-1.07, -0.03]; -0.62 pp, [-1.01, -0.23]; both TOST-equivalent within +-2.0 pp), but every arm is near zero (2.1-3.1%), so the equivalence is between collapsed models. At epsilon 1/255 the structured and low-bit heads lose 2.6-3.1 pp (exploratory). The gradient-masking checks found no sign of masking: the transfer attack from the dense model is 59-60 pp weaker than the white-box attack, and the temperature-scaled attack is not stronger. |
| Concluded on | 2026-12-24 |
| Fields that may benefit | adversarial robustness, efficient neural networks |
| Relevance at conclusion | 2.20 |
| Relevance at last commit | 2.20 |
| DOI (Zenodo) | [10.5281/zenodo.25643975](https://doi.org/10.5281/zenodo.25643975) (all versions); v1.0.0: [10.5281/zenodo.25643976](https://doi.org/10.5281/zenodo.25643976) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000042](https://huggingface.co/datasets/Vigomba/experimentsAI-E000042) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-24 · ERS at conclusion: 2.20 · ERS at last commit: 2.20 · Total processing time: 01:27:03 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-24) · Plan pre-registered by commit `d13b95a` (pushed to `origin/exp/E000042` before the first run).

## 1. Intention and hypothesis

Heads with a fixed structure (Walsh-Hadamard transform with learnable diagonals) and low-bit weights are cheaper than dense heads. E000013-r2 showed that they lose little clean accuracy. The question here is whether the structure also changes robustness to small adversarial perturbations of the input, without any adversarial training.

- **Arms (4):** `dense`, `dense_tern` (absmean ternary weights), `wht` (D2 H D1), `wht_tern` (ternary diagonals). Models, configurations and training are those of E000013-r2 (configurations borrowed unchanged); 10 independently trained models per arm.
- **Attacks (L-infinity, pixel space, models in eval mode, fp32):** FGSM; PGD-20 with random start, step 2.5·ε/20 and 3 restarts (an image counts as robust only if it survives every restart); ε ∈ {1, 2, 4, 8}/255; on the first 2 000 test images, the same for every arm and seed.
- **Primary metric:** PGD-20 robust accuracy at ε = 2/255.
- **Confirmatory (Holm over 2, TOST margin ±2.0 pp):** `wht` − `dense`; `wht_tern` − `dense_tern`. The margin is 2.0 pp, wider than the 1.0 pp used for clean accuracy, because robust accuracy has more seed-to-seed variance (set before the run, not from a pilot).
- **H1:** both differ by at least 2.0 pp and are Holm-significant. **H0:** both are equivalent within ±2.0 pp.
- **Gradient-masking safeguards, fixed in advance (checks of Athalye et al.):** (a) PGD on logits/10 (ε 2 and 4/255) to counter softmax saturation; (b) a transfer attack crafted on the dense model of the same seed and evaluated on every arm (ε 2 and 4/255); (c) an ε sweep (robust accuracy must fall monotonically to near zero at 8/255). **Rule:** a difference in robust accuracy is called robustness only if, for that arm, the mean transfer accuracy is not below its white-box PGD accuracy by more than the seed SD (a stronger transfer than white-box attack signals masking); otherwise it is reported as "possible gradient masking".
- **Exploratory (no correction):** ternary against full precision within each family, other ε, FGSM, temperature-scaled attack, robust accuracy relative to clean accuracy.
- **Expectation written before the run:** low-bit networks are reported as somewhat more resilient (the literature below also reports that this is often gradient masking); for the WHT head no prior result was found, so no direction is predicted.
- **Source of the question / literature (two real searches, 2026-12-24):** Gupta and Ajanthan (2003.13511) show that quantized networks suffer gradient masking and fake robustness; Defensive Quantization (1904.08444) reports white-box accuracy above black-box accuracy as a masking sign; a fixed designed first layer was reported to help against FGSM and PGD (2408.11680); no paper was found that evaluates a Walsh-Hadamard head.
- **Reduction logged before the run:** the queue description also names a log-domain head. It is not in E000013-r2 and would need its own tuning; it is left out (allowed reduction: drop arms not needed for the hypothesis) and listed as a limitation.

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train, 10 000 test), standardized, random crop and horizontal flip in training. Attacks are computed in pixel space (the radius is converted to normalized units per channel) and clipped to the valid image range.

### 2.2 Models
Shared conv trunk (64-64-128-128, BatchNorm, ReLU, max-pool; about 0.29M parameters), head of two layers (width 256) with BatchNorm and ReLU, `Linear(256, 10)`. Heads as in E000013-r2 (WHT layers with fixed orthonormal Hadamard matrix and learnable diagonals; ternary = absmean quantizer with straight-through estimator; the input gradient of the ternary models is computed through the quantized forward pass).

### 2.3 Training
AdamW + OneCycle with the arm's configuration from E000013-r2 (`configs/borrowed/`), 30 epochs on the full training set, batch 256, bf16 autocast, seeds 0-9. No tuning stage here; the borrowed configurations were tuned with independent draws and 3 tuning seeds in E000013-r2.

### 2.4 Metrics
Clean test accuracy (10 000 images), and on the 2 000-image subset: clean, FGSM, PGD, temperature-scaled PGD and transfer accuracy.

### 2.5 Statistics
Per arm mean ± SD over 10 seeds. Confirmatory: Welch two-sided on the per-seed robust accuracy, 95% CI, Cohen's d, Holm over 2, TOST ±2.0 pp. Rule fixed in advance: Holm-significant and |Δ| ≥ 2.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.6 Reproduce
```bash
cd experiments/E000042-adversarial-robustness-heads
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-10 (about 170 MB) on first use if `data/` is absent. Trained models are written to `results/models/` and are not committed.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. **Deviation:** the first attack run crashed on the first model with a slicing error in `src/main.py` (a per-image epsilon tensor was sliced twice); the line was fixed (commit in this branch) and the attack stage was rerun from scratch on the same trained models, so no result depends on the failed attempt. 40 models (4 arms × 10 seeds) were trained, then attacked on the first 2 000 test images. Robust accuracy in %, mean ± SD over 10 seeds; PGD-20 with 3 restarts.

### 3.1 Main result

| Arm | Clean (2000) | Test acc. 10k | FGSM 2/255 | PGD 1/255 | PGD 2/255 | PGD 4/255 | PGD 8/255 | PGD-T10 2/255 | Transfer(dense) 2/255 |
|---|---|---|---|---|---|---|---|---|---|
| dense | 89.5 ± 0.4 | 89.89 ± 0.21 | 20.4 ± 1.0 | 31.3 ± 1.6 | 3.1 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 6.4 ± 0.9 | 3.1 ± 0.5 |
| dense_tern | 88.8 ± 0.3 | 89.17 ± 0.12 | 18.1 ± 1.3 | 28.4 ± 1.7 | 2.7 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 6.5 ± 0.6 | 61.8 ± 1.0 |
| wht | 88.7 ± 0.6 | 89.11 ± 0.17 | 17.6 ± 1.0 | 28.2 ± 1.5 | 2.5 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 6.8 ± 0.9 | 62.5 ± 0.9 |
| wht_tern | 88.1 ± 0.4 | 88.38 ± 0.14 | 15.5 ± 0.8 | 25.7 ± 1.0 | 2.1 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 5.8 ± 0.8 | 62.3 ± 1.6 |

Confirmatory (primary metric PGD 2/255; Welch; Holm over 2; TOST margin ±2.0 pp):

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| wht_vs_dense | -0.55 | [-1.07, -0.03] | -1.00 | 0.0381 | 0.0381 | 0.0000 | yes |
| wht_tern_vs_dense_tern | -0.62 | [-1.01, -0.23] | -1.48 | 0.0039 | 0.0078 | 0.0000 | yes |

**Reading by the pre-registered rule:** both differences are below 2.0 pp and both are TOST-equivalent, so H1 (both differ by at least 2.0 pp) is not supported and H0 (both equivalent) is supported. The Holm-significant raw differences (−0.55 and −0.62 pp) are smaller than the margin. Every arm is at 2.1–3.1% robust accuracy at 2/255 and 0.0% from 4/255 on, so the margin of ±2.0 pp is close to the whole range of values the metric takes: the equivalence is real but uninformative about arms that are not robust to begin with.

### 3.2 Gradient-masking check (pre-registered)

| Arm | eps 2/255 | eps 4/255 |
|---|---|---|
| dense_tern | +59.0 | +27.1 |
| wht | +60.0 | +28.0 |
| wht_tern | +60.2 | +28.7 |

Mean of (transfer accuracy minus white-box PGD accuracy), in pp. All values are strongly positive: the transfer attack from the dense model is much weaker than the white-box attack, which is the opposite of the masking sign. The temperature-scaled PGD (logits/10) gives 5.8–6.8% at 2/255, not lower than the plain PGD (2.1–3.1%), and robust accuracy falls monotonically with epsilon to 0.0% at 8/255. The rule fixed in advance therefore passes for every arm: there is no sign of gradient masking, and there is no robustness to attribute to it either.

### 3.3 Exploratory (uncorrected)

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

Uncorrected extras computed from the per-seed files: PGD at 1/255 is 31.3% (dense), 28.4% (ternary dense), 28.2% (Walsh-Hadamard) and 25.7% (ternary Walsh-Hadamard); Welch differences against the dense counterpart are −3.1 pp (CI [−4.6, −1.6]) for Walsh-Hadamard, −2.7 pp ([−4.0, −1.5]) for ternary Walsh-Hadamard against ternary dense and −2.9 pp ([−4.5, −1.4]) for ternary against dense (p < 0.001, not corrected). Clean accuracy on the 2 000 images is 0.7–1.4 pp lower than the dense head; part of the 1/255 gap is that clean gap.

### 3.4 Negative and unexpected findings
- The expectation written before the run (low-bit networks somewhat more resilient) was not borne out: ternary and structured heads are equal or slightly worse.
- No arm has practical robustness: PGD accuracy at 2/255 is 2–3%. Nothing here supports using these heads as a defense.

### 3.4 Threats to validity
- **What the seeds vary.** The 10 seeds vary initialization, mini-batch order and augmentation of independently trained models on one fixed train/test split; the attack random starts are seeded per model. The 2 000 attacked images are the same for all arms, so the subset adds the same sampling noise to every arm; it is not a variance source between arms.
- **Tuning.** No tuning stage: configurations are borrowed from E000013-r2 (12 independent trials per arm, 3 tuning seeds). They were tuned for clean accuracy, not for robustness; there are no tuning seeds and no independent tuning draws of its own.
- **Attack strength.** PGD-20 with 3 restarts is a standard but bounded attack; a stronger attack (AutoAttack, more steps) could lower every arm. Conclusions are about this attack suite. Ternary models use straight-through gradients for the weights only; the input gradient is exact for the quantized forward pass.
- **Gradient masking.** Safeguards are pre-registered (temperature-scaled PGD, transfer attack, epsilon sweep). Passing them lowers, but does not remove, the risk.
- **No adversarial training.** All models are trained normally; at 8/255 robust accuracy is expected near zero for every arm.
- **Margin.** ±2.0 pp was chosen from the expected variance of robust accuracy, not from a pilot; a smaller true difference would be reported as equivalent only if the interval allows it.
- **Multiple comparisons.** Holm over the 2 confirmatory comparisons; the rest is exploratory.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Scope.** One dataset, one small trunk, head-only variants; no log-domain head, no L2 attacks, no larger models.
- **Results-time caveats.** The equivalence at 2/255 is between nearly collapsed models, so it should not be read as evidence that the heads are equally robust in a regime where robustness exists (for example with adversarial training or smaller epsilon). The 1/255 differences are exploratory and uncorrected. Only the first 2 000 test images were attacked; the full-test clean accuracies are in `results/summary.md`.

### 3.5 Findings registered
- **F-119 (null):** Walsh-Hadamard and ternary Walsh-Hadamard heads are within 2.0 pp of their dense counterparts in PGD 2/255 robust accuracy (−0.55 and −0.62 pp, TOST-equivalent), with all arms near 2–3%.
- **F-120 (negative, exploratory):** at 1/255 the low-bit and structured heads are 2.6–3.1 pp less robust than the dense head.
- **F-121 (null):** no gradient masking: transfer attack 59–60 pp weaker than white-box at 2/255.

## 4. Paper draft

**Abstract.** Fixed-structure and low-bit classifier heads are cheaper than dense heads and lose little clean accuracy, but their effect on adversarial robustness was unknown for the Walsh-Hadamard head, and quantized networks are known for gradient masking. We trained 10 CIFAR-10 models per arm (dense, ternary dense, Walsh-Hadamard, ternary Walsh-Hadamard; configurations of E000013-r2) and attacked 2 000 test images with FGSM and PGD-20 with 3 restarts (epsilon 1, 2, 4, 8 / 255), a temperature-scaled PGD and a transfer attack from the dense model. At epsilon 2/255 the Walsh-Hadamard heads were within 2.0 pp of the dense heads (-0.55 and -0.62 pp, TOST-equivalent), but all arms were close to zero robust accuracy (2.1-3.1%). At 1/255 the structured and ternary heads were 2.6-3.1 pp worse (exploratory). No gradient masking was found.

**Discussion.** Structure and low-bit weights did not buy robustness. The small deficits at small epsilon follow the small deficits in clean accuracy, and the pre-registered checks (transfer attack, temperature-scaled PGD, epsilon sweep) find no obfuscated gradients, so the negative result is not an artifact of a weak attack. The main limit is the regime: without adversarial training every model collapses at 2/255, which leaves little room for differences.

**Conclusion.** On CIFAR-10 without adversarial training, a Walsh-Hadamard or ternary head is neither more nor less robust than a dense head by 2.0 pp or more at 2/255, and slightly less robust at 1/255; no masking was found.

## 5. Relevance score

Both dates: 2026-12-24. Hand computation: 0.25·2.0 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.5 = 0.500 + 0.625 + 0.450 + 0.125 + 0.150 + 0.350 = 2.200. ERS = **2.20** (N 2.0, E 2.5, R 3.0, TRL 3 -> T 1.25, A 1.0, C 3.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | Quantized networks are known for gradient masking (Gupta and Ajanthan 2003.13511; Defensive Quantization 1904.08444) and a fixed designed first layer was reported to help (2408.11680); the 2026-12-24 searches (snippet-level) found no evaluation of a Walsh-Hadamard head, so this applies an established attack suite to a new head type: a known question on a new structure. |
| E evidence | 2.5 | 10 seeds per arm, 4 arms, Holm over 2 with TOST within +-2.0 pp: the primary differences (-0.55 and -0.62 pp, d about -1.0 and -1.5) are equivalent and the hypothesis of a 2.0 pp difference is not confirmed; scored 2.5 because all arms sit at 2.1-3.1% robust accuracy, which makes the margin easy to meet, and because it is one dataset, one trunk and the first 2 000 test images. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, borrowed configurations stored in the repository, plan pushed before the first run (commit d13b95a); one-command script; 1.5 h of summed training and attack time on one consumer GPU; the attack stage crashed on a slicing bug in the first attempt and was rerun with the same models after the fix (documented); no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory proof of concept of an attack evaluation on a 0.29M-parameter CIFAR-10 model; the attack code is research code. |
| A applicability | 1.0 | Practical gain: none; it is a negative result that tells practitioners not to expect extra robustness from Walsh-Hadamard or ternary heads (it is slightly worse at 1/255), plus a masking-checked evaluation template. |
| C timeliness | 3.5 | Adversarial robustness and the pitfalls of evaluating it are central topics (the Athalye et al. checklist is still the reference in 2024 papers returned by the searches); structured and low-bit heads are a narrower topic. |

Search queries: "adversarial robustness quantized ternary networks gradient masking PGD"; "Walsh-Hadamard transform layer adversarial robustness structured layer".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-24: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000027 | 2.5 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.5 | 2.78 |
| E000027-r2 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.5 | 2.85 |
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| **E000042 (this)** | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
1. Gupta, Ajanthan. Improved Gradient based Adversarial Attacks for Quantized Networks (arXiv:2003.13511).
2. Lin, Gan, Han. Defensive Quantization: When Efficiency Meets Robustness (arXiv:1904.08444).
3. First line of defense: A robust first layer mitigates adversarial attacks (arXiv:2408.11680).
4. Athalye, Carlini, Wagner. Obfuscated Gradients Give a False Sense of Security (arXiv:1802.00420).
5. E000013-r2 and E000007 (this repository), parents.
