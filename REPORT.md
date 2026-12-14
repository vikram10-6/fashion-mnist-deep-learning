# Fashion Product Classification with Dense Neural Networks - Project Report

> **How to read this report.** All *measured* numbers live in blocks delimited by
> `<!-- BEGIN:name -->` / `<!-- END:name -->`. They are inserted automatically from the files in `outputs/`
> by `python -m src.fill_report` (called at the end of `python -m src.run_all`); nothing in them is typed by
> hand. A block that still says **NOT EXECUTED** means the experiment has not been run in this copy of the
> repository. Text marked **Hypothesis** was written *before* running and must be compared with the
> measured result; text marked **Interpretation - to complete** needs your reading of the generated
> tables/figures.
>
> **Status of this snapshot:** the code was assembled in an environment without internet access and without
> TensorFlow, so the Fashion-MNIST experiments were **not executed** here. Parts that do not need TensorFlow
> were smoke-tested on synthetic data (see README "Verification status").

Reproduce everything: `pip install -r requirements.txt && python -m src.run_all` (details in README.md).
Seed: 42 everywhere. Data protocol: DATASET.md.

---

## Task 1 - Understanding the data

**Facts about the dataset (from the authors' documentation; verified below at run time).** 10 product classes,
28×28 grayscale, 60,000 train / 10,000 test, documented as perfectly balanced.

**Measured data-quality profile (training split):**

<!-- BEGIN:data_quality -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:data_quality -->

**Class distribution (train / validation after the stratified split):**

<!-- BEGIN:class_counts -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:class_counts -->

Figures: `outputs/figures/eda_class_distribution.png`, `eda_sample_images.png`, `eda_pixel_values.png`,
`eda_mean_images.png`, `eda_class_similarity.png`, `eda_ink_coverage.png`.

**Most similar class pairs (cosine similarity of class-mean images):**

<!-- BEGIN:similar_pairs -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:similar_pairs -->

**Hypotheses to check against the figures.**
- H1.1 Footwear (Sandal, Sneaker, Ankle boot), Trouser and Bag are visually distinctive; upper-body garments
  (T-shirt/top, Pullover, Coat, Shirt) share silhouette and overlap strongly.
- H1.2 Because the set is balanced, accuracy is a reasonable headline metric, but macro-F1 and per-class recall are still
  reported because aggregate accuracy hides class-specific failures.

**Limitations and potential bias (reasoning, independent of results).**
- *Single source / single style:* all images come from one retailer's studio-style catalogue photos.
- *Pre-processing artefacts:* centring, inversion and sharpening make the images cleaner than any real upload.
- *Resolution:* 28×28 removes texture, print, fabric, logos and fine cut details - exactly the cues that
  separate Shirt from T-shirt/top.
- *Taxonomy coarseness:* ten classes; no gender, season, colour or sub-category, and no "other / unknown" class.
  Real products that fit none of the ten classes will still receive one of them.
- *Label noise:* labels derive from catalogue metadata, not independent re-annotation; ambiguous items (Shirt vs
  T-shirt/top vs Pullover) probably contain inconsistent labels. Exact-duplicate counts above show whether
  duplicates with conflicting labels exist.
- *Colour is absent* (grayscale), a feature a retailer would normally use.

**Interpretation - to complete:** state which of H1.1/H1.2 the figures support, and mention anything unexpected in
the data-quality table (e.g. duplicates, always-zero pixel positions, ink-coverage range).

### Preprocessing decisions and justification
| Decision | Justification |
|---|---|
| Divide by 255 | Maps the 0-255 integers to [0, 1]; avoids saturated activations and badly scaled gradients. |
| Flatten 28×28 -> 784 | Required by the assignment (dense networks, no CNN). Discards 2-D spatial structure - a known limitation. |
| Standardise with one scalar mean/std fitted on the **training split only** | Zero-mean/unit-variance inputs speed up optimisation. A *scalar* (not per-pixel) std is used because border pixels are almost always 0, so a per-pixel std would blow up noise. Validation/test are transformed with the training statistics (no leakage). |
| No augmentation, no resizing | Not needed for the MLP baseline; flips/shifts would change class semantics for some classes (e.g. footwear orientation) and were out of scope. |
| Stratified 54k/6k split | Keeps class proportions identical in train and validation, so validation accuracy is an unbiased model-selection signal. |

The same standardised inputs are used by *all* models (classical and neural) for a fair comparison.

---

## Task 2 - Baselines

| Model | Description | Why |
|---|---|---|
| Dummy (most frequent) | Always predicts the majority class | Floor; with balanced classes it is at chance (~10 %). |
| Dummy (stratified random) | Random predictions with class priors | Second floor; shows what "no information" gives for macro metrics. |
| Logistic Regression | Multinomial, L2 (C=1), lbfgs, max 200 iterations | Linear classifier: how far can *linear* decision boundaries go on raw pixels? |
| Random Forest | 100 trees, unlimited depth, `sqrt` features | Non-linear, no scaling needed, strong off-the-shelf baseline; no tuning. |

No classical model was tuned on the test set; hyper-parameters are library defaults except the stated ones, so the
comparison is deliberately "default classical vs. carefully developed NN" and the report should say so honestly
(classical models could also be tuned, e.g. SVM-RBF, gradient boosting).

**Validation results (fitted on the 54k training split, scored on the 6k validation split):**

<!-- BEGIN:baselines -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:baselines -->

**Hypothesis H2.** Published Fashion-MNIST benchmarks (not measured here) suggest roughly mid-80 % accuracy for linear models,
high-80 % for random forests, and about 88-90 % for well-trained MLPs. If this holds, a neural network is
"justified" only by a gain of a few percentage points over Random Forest. We pre-specify the decision rule:
**a NN is considered worthwhile if its test accuracy exceeds the best classical model by >= 1.0 percentage point**
(rule fixed before running; see Task 5).

**Interpretation - to complete:** compare the measured baselines with H2 and say whether the gap between Logistic Regression
and Random Forest (linear vs. non-linear) already suggests that non-linear feature learning matters.

---

## Task 3 - Sanity checks and pipeline verification

| # | Check | What it verifies | Pass criterion |
|---|---|---|---|
| 1 | Preprocessor fitted on train only | No statistics from validation/test leak into scaling | fit size == 54,000 and mean equals train mean |
| 2 | Train/validation overlap | Split is disjoint | 0 shared indices |
| 3 | Test set untouched | Test cannot be used for development | guard still locked, 0 reads |
| 4 | Expected vs observed initial loss | Softmax + cross-entropy wired correctly; no scale bug | observed within 0.25 of ln(10) = 2.3026 |
| 5 | Gradient flow | Every trainable tensor gets a finite, non-zero gradient; one SGD step lowers the loss | all finite & > 0, loss decreases |
| 6 | Overfit 8 and 16 samples (no regularisation) | Model + optimiser can memorise; labels aligned with inputs | train accuracy 100 %, loss < 0.05 |
| 7 | Label-shuffle control | No leakage/bug: random labels must not be learnable | validation accuracy < 15 % |
| 8 | Learns on real data for 3 epochs | Loss falls clearly below ln(10), accuracy >> chance | loss < 0.8·ln(10) and val acc > 30 % |

*Expected initial loss derivation:* an untrained 10-class softmax should output ~uniform probabilities, so
CE = -ln(1/10) = ln(10) = 2.3026. With the default Glorot final layer the logits are not exactly zero, so the
observed value can be somewhat larger; it is therefore also measured with a small-weight final layer
(N(0, 0.01)), for which the observed loss should almost equal ln(10). (Thresholds are heuristics, not theorems.)

**Measured results:**

<!-- BEGIN:sanity -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:sanity -->

Figures: `outputs/figures/sanity_gradient_norms.png`, `sanity_overfit_small_batch.png`.

**Interpretation - to complete:** for every check that is not PASS, describe the issue found, what you changed and re-run. If all
pass, say what each pass rules out (e.g. the overfit test rules out a label/feature misalignment or a dead network).
Note that the overfit test only shows *capacity to memorise*, not generalisation.

---

## Task 4 - Neural network development

**Fixed design choices (with justification).**
- *Input:* 784 standardised features. *Output:* 10 logits; softmax is folded into the loss for numerical stability.
- *Loss:* sparse categorical cross-entropy - the proper scoring rule for single-label multiclass classification
  (maximum-likelihood under a categorical model); integer labels avoid one-hot memory.
- *Activation:* ReLU in hidden layers (non-saturating, cheap, He-normal init); tanh tested as an ablation.
- *Optimiser:* Adam, lr 1e-3, as a robust default requiring little tuning; SGD+momentum tested as ablation.
- *Batch size:* 128 (stable gradient estimates, ~422 updates/epoch).
- *Regularisation:* early stopping on validation loss (patience 6, restore best weights) is always on; dropout, L2
  and BatchNorm are tested one at a time.
- *Learning-rate strategy:* constant 1e-3 first; LR bracket {1e-2, 1e-3, 1e-4}; then cosine decay and
  reduce-on-plateau on the best configuration.
- *Maximum 40 epochs* (compute limit; a stated limitation - slow configurations such as lr 1e-4 may be under-trained).
- *Model selection:* highest **validation** accuracy; ties -> fewer parameters. The test set is not used.
- *Noise estimate:* the selected configuration is re-trained with other seeds (validation only) so that differences
  smaller than the seed-to-seed spread are not over-interpreted.

**Experiment protocol.** Stage 1 changes one factor at a time relative to a named reference (E00 -> E01 -> E02,
then variations of E02, and E10 vs E07). Stage 2 is *adaptive*: the learning-rate schedules are applied to
whichever stage-1 model won on validation. Table columns: *what changed / why* (`change`, `why` in
`src/models.py`), *expected* (hypothesis written before running), *actual outcome* (computed vs. the reference).
Losses in the table are pure cross-entropy; Keras learning curves include the L2 penalty when L2 is used.

<!-- BEGIN:experiments -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:experiments -->

<!-- BEGIN:selection -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:selection -->

**Seed variability of the selected configuration (validation only):**

<!-- BEGIN:seed_study -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:seed_study -->

Learning curves: `outputs/figures/learning_curves_all_experiments.png`, `val_accuracy_overlay.png`,
`learning_curves_final_model.png`.

**Interpretation - to complete** (for each experiment: was the expectation confirmed?):
1. Linear -> 1 hidden layer -> 2 hidden layers: where do the gains stop?
2. Learning-rate bracket: which side failed (divergence/noise vs. slow progress)?
3. Which regulariser narrowed the train/validation gap, and did that improve validation accuracy?
4. Did capacity (E10) help once regularised?
5. Are differences larger than the seed spread above? If not, call them ties.

---

## Task 5 - Evaluation and decision making

The test set was unlocked only after the selection above (`test_audit.json` logs the access).
**Metrics and why:** *accuracy* (balanced classes, one number); *macro precision/recall/F1* (each class counts equally;
exposes weak classes); *confusion matrix* (shows *which* classes are exchanged, which accuracy hides);
*per-class recall* is what a retailer cares about for "how many Shirts end up in the right category".
Log-loss is also available but not used for the decision.

**Test-set comparison (all models fixed before the test set was read):**

<!-- BEGIN:model_comparison -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:model_comparison -->

**Computational cost:**

<!-- BEGIN:cost -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:cost -->

**Decision against the pre-specified rule (>= 1.0 pp test accuracy over the best classical model):**

<!-- BEGIN:verdict -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:verdict -->

**Test-set integrity audit:**

<!-- BEGIN:audit -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:audit -->

Figures: `confusion_matrix_nn_test.png`, `confusion_matrix_best_classical_test.png`, `model_comparison_test.png`.
Complete metric table: `outputs/metrics.csv`, `outputs/model_comparison.csv`.

**Interpretation - to complete:** state the accuracy/F1 gap, whether it exceeds the seed noise, and weigh it against the
cost table (training time, parameters, inference time, model size, engineering effort of the experiment search).
Note that a single test-set number carries sampling uncertainty (for n = 10,000 and accuracy ~0.9 the binomial
standard error is about 0.3 pp), so gaps below ~0.6 pp should not be called real.

---

## Task 6 - Error analysis

**Per-class test metrics of the final model:**

<!-- BEGIN:per_class -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:per_class -->

**Most frequent confusions (true -> predicted):**

<!-- BEGIN:confusions -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:confusions -->

Figures: `misclassified_nn_test.png` (most confident errors first), `confusion_pairs_nn_test.png`
(examples for the four largest confusions).

**Hypothesis H6.** Errors concentrate in the upper-body garment group (Shirt lowest recall; T-shirt/top, Pullover and Coat
exchanged), with footwear mistakes only within the footwear group (Sneaker/Sandal/Ankle boot) and Trouser/Bag near-perfect.

**Interpretation - to complete** (look at the images before writing): (a) which classes are best/worst and whether H6 held;
(b) for the top confusions, whether a human could tell the items apart at 28×28; (c) whether high-confidence errors
look like label noise or genuinely ambiguous items; (d) any surprise; (e) limitations: no spatial inductive bias
(flattened pixels), no colour, no texture, 28×28 resolution, closed 10-class world.

---

## Task 7 - Deployment and risk assessment (reasoning; independent of measured results)

**Consequences of incorrect classification (online retailer).**
| Error type | Consequence |
|---|---|
| Wrong top-level category (e.g. Sandal listed as Bag) | Product invisible in the right navigation/filters -> lost sales; search/recommendation pollution. |
| Within-group confusion (Shirt vs T-shirt/top) | Wrong size charts, wrong filters (e.g. "long sleeves"), higher return rate, customer-trust loss. |
| Systematic errors on one class or supplier | Biased exposure for some brands; hard to notice from aggregate accuracy. |
| Silent high-confidence errors | Not caught by simple confidence-based review queues. |
| Regulatory / safety-relevant mislabelling (e.g. children's garments, flammability labelling) | Compliance risk; such categories must not be auto-published without review. |
Cost is asymmetric: a false auto-publish costs far more than routing an item to a human.

**Fashion-MNIST vs real retailer images.**
| Aspect | Fashion-MNIST | Real catalogue |
|---|---|---|
| Resolution | 28×28 | typically >= 1000 px; details matter |
| Colour | grayscale, inverted | colour, patterns, prints |
| Framing | one centred item, plain background | models wearing items, flat-lays, multiple items, lifestyle shots, shadows, watermarks |
| Viewpoint | mostly front/fixed | many angles, folded/hung/worn |
| Taxonomy | 10 classes | hundreds of categories, sub-categories, attributes, "unknown" |
| Source | single retailer | many suppliers, photographers, cameras |
Consequence: the validation score is an upper bound on real-world quality, not an estimate of it.

**Data drift and its sources.** *Covariate drift* (new suppliers/photo styles, seasonal items, resolution or compression
changes, backgrounds), *label/prior drift* (category mix shifts by season and promotions), *concept drift*
(fashion trends redefine what "Shirt" or "Coat" looks like; taxonomy changes), *upstream pipeline changes* (new
image resizing, colour space), and *adversarial/accidental inputs* (non-product images).

**Monitoring.** Input statistics (pixel-intensity and embedding distributions, PSI/KS tests vs. training data);
prediction distribution per class; mean confidence and entropy; share of low-confidence items; rejection rate;
per-class precision/recall on a continuously labelled audit sample (e.g. 1-2 % random sample reviewed by staff);
downstream proxies (return rate, customer re-categorisation, search-click mismatch); latency and error rates.

**Retraining.** Triggered by drift alarms or audit-accuracy drop, plus a calendar cadence (e.g. per season). Use
human-corrected labels and hard examples; keep a fixed, never-trained-on golden test set; re-run the sanity
checks; shadow-deploy / A-B test against the incumbent; version data, code and model; keep the ability to roll back.

**Fallback and human oversight.** Confidence threshold (and an "unknown" option) routes uncertain items to human
review; high-risk categories always reviewed; rule-based fallback (supplier-provided category) if the model service is
down; operators can override and these corrections feed retraining; periodic audit of per-supplier/per-class errors;
documented ownership and incident process. Before any real deployment: realistic retailer data, a real taxonomy,
a colour/high-resolution model (e.g. CNN/transfer learning), calibrated confidences, cost-sensitive thresholds
and a pilot with human-in-the-loop.

---

## Final reflection

**Was deep learning justified?** The pre-specified rule result is shown in Task 5:

<!-- BEGIN:verdict -->
_NOT EXECUTED - run `python -m src.run_all` to generate this result._
<!-- END:verdict -->

**To complete after the run (answer with reference to your tables):**
- *What contributed most to improvement?* Use the experiments table: compare the size of each Δ (hidden layers, regularisation,
  learning rate, schedule) and say which exceeded seed noise.
- *Most important lesson learned.*
- *What would I investigate next?* Candidates: tune the classical models (SVM-RBF, gradient boosting) for a fair
  contest; calibration and confidence-based rejection; CNNs (explicit spatial structure); data augmentation;
  multi-seed test confidence intervals; k-fold cross-validation; error analysis by label-noise inspection.
- *What is required before deployment?* See Task 7: real-domain data and taxonomy, drift monitoring, human oversight,
  calibrated rejection, governance.

## Limitations of this study (stated up-front)
- Single stratified validation split (not k-fold); seed noise measured only for the selected configuration.
- Hyper-parameter search is small and one-factor-at-a-time, capped at 40 epochs (compute budget).
- Classical models were not tuned; the comparison favours neither side strongly but should not be over-claimed.
- Fashion-MNIST is a benchmark, not a retailer's data (Task 7).
- Time/cost numbers are wall-clock on whatever machine ran the pipeline (see `outputs/environment.json`) and are not
  directly comparable across hardware.
