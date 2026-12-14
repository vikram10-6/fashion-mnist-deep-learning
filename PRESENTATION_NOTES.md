# Presentation notes - 10 minutes (Wednesday 9 December 2026)

> Measured numbers appear in blocks filled automatically from `outputs/` (`python -m src.fill_report`).
> **Blocks that say NOT EXECUTED must be filled by running the pipeline before you present - do not quote numbers you have not generated.**
> Focus on *insights*, not code (assignment brief). Suggested timing: 8 slides, ~75 s each.

## Slide 1 - Problem and dataset (≈1 min)
- Task: assign a product photo to one of 10 categories; use case: an online retailer auto-categorising items.
- Fashion-MNIST: 28×28 grayscale, 60k train / 10k test, balanced. We split 54k/6k for development; **test locked until the end**.
- Message: the goal is a *trustworthy workflow*, not the highest number.
- Figure: `eda_sample_images.png`, `eda_class_distribution.png`.
- Say: what the EDA showed (fill from your Task 1 interpretation): footwear/trousers/bags look distinct; Shirt/T-shirt/Pullover/Coat overlap.

<!-- BEGIN:similar_pairs -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:similar_pairs -->

## Slide 2 - Classical baselines (≈1 min)
- Dummy classifiers = floor; Logistic Regression (linear) and Random Forest (non-linear), same inputs and splits.
<!-- BEGIN:baselines -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:baselines -->
- Message: "How far do we get before any neural network?" -> this is the bar the NN has to clear.

## Slide 3 - Sanity checks (≈1.5 min) *(most distinctive slide)*
- Expected initial loss ln(10) = 2.3026 vs observed; gradients finite and non-zero; overfit 8/16 samples; label-shuffle control; preprocessing fitted on train only; test set guarded.
- Figure: `sanity_overfit_small_batch.png`, `sanity_gradient_norms.png`.
<!-- BEGIN:sanity -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:sanity -->
- Message: "A trustworthy experiment is worth more than an impressive metric from an unreliable pipeline." Mention any issue you found and fixed.

## Slide 4 - Development process (≈1.5 min)
- One change at a time; each row = what changed / why / expected / actual. Show `val_accuracy_overlay.png` or `learning_curves_all_experiments.png`.
<!-- BEGIN:experiments -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:experiments -->
- Talk about the 2-3 changes that mattered, and one where the expectation was *wrong* (that is the insight).
<!-- BEGIN:seed_study -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:seed_study -->

## Slide 5 - Final model (≈1 min)
<!-- BEGIN:selection -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:selection -->
- Selected on validation only. Show `learning_curves_final_model.png`: where early stopping triggered, train/val gap.

## Slide 6 - Evaluation and comparison (≈1.5 min)
<!-- BEGIN:model_comparison -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:model_comparison -->
<!-- BEGIN:cost -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:cost -->
<!-- BEGIN:verdict -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:verdict -->
- Figures: `confusion_matrix_nn_test.png`, `misclassified_nn_test.png`, `confusion_pairs_nn_test.png`.
<!-- BEGIN:confusions -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:confusions -->
- Message: gain vs cost; most errors sit in the upper-body garment group (check hypothesis H6 against your confusion table).

## Slide 7 - Deployment considerations (≈1 min)
- Real images: colour, high-res, models wearing items, many angles, hundreds of categories -> Fashion-MNIST score is an upper bound.
- Costs are asymmetric (wrong auto-publish vs. human review). Drift sources: new suppliers/photo style, seasons, taxonomy.
- Monitoring (input/prediction drift, audited sample), retraining triggers, confidence threshold + "unknown" -> human review, rule-based fallback.

## Slide 8 - Key lessons (≈0.5 min)
1. Baselines first - they define whether NN effort is justified.
2. Sanity checks catch pipeline bugs before tuning wastes time.
3. Change one thing at a time; compare against seed noise.
4. Accuracy is not the product: look at per-class errors and deployment risk.
5. (Add your own lesson from the actual results.)

---

## Likely lecturer questions and technically correct answers

**Why is the expected initial loss ln(10)?** An untrained softmax over 10 classes is close to uniform, so the probability of the true class is ≈ 1/10 and cross-entropy = -ln(0.1) = ln 10 ≈ 2.303. A much larger value means oversized initial logits or a scaling bug; a much smaller one suggests leakage of labels into inputs.

**Why might the observed initial loss exceed 2.303 with default initialisation?** Glorot/He weights produce non-zero logits, so the softmax is not exactly uniform; confident-but-random predictions raise the average loss. Initialising the last layer with a small standard deviation brings it very close to ln 10 (we measured both).

**Why overfit 8-16 samples on purpose?** If a network cannot memorise a tiny set with regularisation off, something is broken (labels misaligned, learning rate wrong, frozen layers, bug in loss). It proves *capacity and a functioning optimiser*, not generalisation.

**What does the label-shuffle control show?** Training on randomly permuted labels should give chance-level validation accuracy (~10 %). If it doesn't, information leaks from validation into training or the evaluation code is wrong.

**How do you know gradients flow?** We compute the gradient of the loss w.r.t. every trainable tensor with `GradientTape`: all must be finite and non-zero, and one small SGD step on that batch must lower the loss. Vanishing/exploding gradients would show as tiny/huge norms in `sanity_gradient_norms.png`.

**Why not use the test set to choose the model?** Selecting on test makes the reported score optimistically biased (it becomes a second validation set). Test is locked in code and unlocked once; classical baselines were fixed before as well.

**Why fit the scaler on train only?** Statistics of validation/test data are information about the data you want to treat as unseen; using them is leakage. With a global mean/std on 54k images the numerical effect is tiny, but the habit matters (it would matter for per-feature scalers, PCA, imputation, target encoding).

**Why a scalar mean/std instead of per-pixel standardisation?** Border pixels are nearly always 0 (tiny variance); dividing by their std would amplify noise.

**Why sparse categorical cross-entropy with logits?** It is the negative log-likelihood of a categorical model (a proper scoring rule); folding softmax into the loss (log-sum-exp) is numerically stable; sparse integer labels avoid one-hot encoding.

**Why ReLU and He initialisation?** ReLU doesn't saturate for positive inputs (less vanishing gradient) and is cheap; He initialisation keeps activation variance stable for ReLU layers. Tanh was run as an ablation with Glorot init.

**Why Adam, and how did you choose the learning rate?** Adam adapts per-parameter step sizes and works well untuned; the learning rate is the most sensitive hyper-parameter, so we bracketed it (1e-2, 1e-3, 1e-4) and later added cosine and plateau schedules. Report what happened in your table.

**Dropout vs L2 vs early stopping - what did you observe?** Use your measured generalisation-gap column. All three reduce overfitting differently: dropout (noise/ensemble effect), L2 (weight shrinkage), early stopping (limits effective training time). Say which narrowed the gap and whether it helped validation accuracy.

**Is a 0.2-0.3 pp difference between two models meaningful?** Not necessarily: compare to the seed-to-seed std from the seed study and to the binomial standard error of an accuracy on n samples, SE ≈ sqrt(p(1-p)/n) (≈0.3 pp on 10,000 test images at p≈0.9; ≈0.4 pp on 6,000 validation images). Differences inside that range are ties.

**Was deep learning justified?** Answer from the verdict block against the pre-specified 1 pp rule *and* the cost table. Be explicit that classical models were not tuned, and that a CNN (not required) would likely do better on images; the honest conclusion is conditional on the numbers.

**Why accuracy *and* macro-F1 and a confusion matrix?** Accuracy is one number and fine for balanced classes, but hides which classes fail. Macro-averaged precision/recall/F1 weight classes equally; the confusion matrix shows *which* classes are swapped and in which direction - the actionable information.

**Why are Shirt, T-shirt/top, Pullover and Coat confused?** They share silhouette and differ in cues (collar, buttons, sleeve length, texture) that are lost at 28×28 and further blurred by flattening pixels. Verify with your own confusion table and image examples.

**Is label noise a factor?** Possibly: labels come from catalogue metadata and ambiguous garments can be labelled inconsistently. High-confidence errors that look correct to a human are candidates for label noise; check `misclassified_nn_test.png`.

**Why no k-fold cross-validation?** Time budget (2 h project) and cost; a single stratified 6k validation split plus a seed study was used. A limitation; k-fold would give tighter estimates.

**Why a validation set instead of tuning on training accuracy?** Training accuracy rewards memorisation; validation measures generalisation and is what early stopping and model selection need.

**What does a train > validation gap mean?** Overfitting/variance: the model fits training specifics. Reduce by regularisation, more data/augmentation, simpler model, early stopping.

**Why not a CNN?** The assignment asks for dense networks on flattened pixels. A CNN exploits locality and translation invariance and is the natural next step.

**Is the result reproducible?** Seeds fixed for Python, NumPy and TensorFlow, op determinism enabled, stratified split saved to `outputs/split_indices.npz`, versions in `outputs/environment.json`. Exact bit-reproducibility across different hardware/TF versions is not guaranteed (floating-point kernels, GPU non-determinism).

**What happens in deployment when real images differ?** Performance may drop silently (covariate shift). Mitigate with drift monitoring, audited samples, confidence-based rejection to human review, retraining with real catalogue data, and a fallback to supplier-provided categories.

**Can you trust the softmax confidence?** Not automatically - networks are often over-confident, especially on out-of-distribution inputs. Calibration (temperature scaling) and an "unknown" class or OOD detector are needed before using confidence thresholds in production.
