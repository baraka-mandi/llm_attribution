# LLM Authorship Attribution: Which LLM Wrote This Paragraph?

## 1. Abstract

This project studies **LLM authorship attribution**: given a short paragraph, predict which of **18 large language
models** wrote it. The dataset contains 2,699 paragraphs written in response to 150 shared prompts, so every class
covers the same topics and only *writing style* distinguishes them. Many classes are sibling versions from the same
vendor (five Claude, four Gemini, five GPT, two GLM models), which makes fine-grained attribution hard.

We compare three single models: a character + word **TF-IDF linear classifier**, and two **LoRA-fine-tuned decoder
LLMs** (**Qwen3.5-2B-Base** and **Llama-3.2-3B**) with a custom last-token classification head. We then combine
them into four **probability-averaging ensembles** (E1–E4) with weights tuned on a validation split. All results
come from a leak-free test split grouped by prompt. The whole pipeline runs on Google Colab, with every artifact
persisted to Google Drive.

## 2. Dataset and leak-free split

**File:** `data/train.csv`, with columns `id`, `prompt_id`, `text`, `model` (the label).

| Property | Value |
| --- | --- |
| Rows | 2,699 (no missing values, no duplicate texts) |
| Classes | 18 models, 150 paragraphs each (`claude-fable-5` has 149) |
| Prompts | 150 unique `prompt_id`s; every prompt answered by all 18 models (one prompt by 17) |
| Length | ~115 words on average (min ~36, max ~275) |
| Vendor families | claude (5), gemini (4), glm (2), gpt (5), kimi (1), qwen (1) |

**Classes:** claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5,
gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash, glm-5.3, glm-5.3-flash, gpt-5.5,
gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, kimi-k3, qwen3.8-max.

The vendor family is the label's prefix before the first `-` or digit run (`qwen3.8-max` → `qwen`).

**Split strategy.** The 150 unique `prompt_id`s (not the rows) are shuffled with seed 42 and divided
~70% / 15% / 15% into train / validation / test (105 / 22 / 23 prompts, i.e. 1,889 / 396 / 414 paragraphs).
Every row inherits its prompt's split.

**Why grouping by `prompt_id` matters.** Each prompt was answered by all 18 models, so a random row split would put
paragraphs on the *same topic* in both training and test data. A classifier could then use topic-specific
vocabulary shared between a training paragraph and a test paragraph instead of learning each model's style, which
would inflate test scores. With a grouped split, every test paragraph is about a topic the models never saw during
training, and the notebook asserts that no `prompt_id` appears in more than one split. The split is created once,
saved to `splits/split.csv`, and reused by every model and every later session.

**Usage rules.** The validation split is used only for tuning (C, early stopping, ensemble weights, choosing the
"best" model). The test split is used once, for final numbers.

**No text cleaning.** Texts are never lowercased, stripped of punctuation or stop words, or whitespace-normalized:
formatting, punctuation and markdown are part of the style signal. Even scikit-learn's built-in character analyzer
(which collapses whitespace) is replaced with a raw character n-gram analyzer.

## 3. Method

### 3.1 TF-IDF baseline
- A `FeatureUnion` of **character 1–5-grams** of the raw text and **word 1–2-grams** whose token pattern keeps
  every punctuation mark as its own token (`(?u)\b\w+\b|[^\w\s]`). Both use sublinear TF, `min_df=2` and no
  lowercasing, and both are fitted on the training split only.
- **Logistic regression** (`max_iter=5000`) and a **linear SVM** wrapped in `CalibratedClassifierCV` (calibration
  folds grouped by prompt) are each tuned over C ∈ {1, 3, 10, 30, 100} on validation macro-F1. The better
  classifier is kept.
- The notebook reports the top 10 n-grams per class from the logistic-regression coefficients.

### 3.2 LoRA classifiers (Qwen3.5-2B-Base, Llama-3.2-3B)
One function, `train_lora_classifier`, trains both models with identical settings:

- **Backbone:** the base (non-instruct) checkpoint. Qwen3.5 is natively multimodal with a hybrid Gated DeltaNet /
  gated-attention architecture, so only its text decoder is used. The vision tower and `lm_head` are dropped.
- **Custom head (no `AutoModelForSequenceClassification`):** final-layer hidden state of the **last non-padding
  token** (right padding), dropout 0.1, then `nn.Linear(hidden_size, 18)` in fp32.
- **LoRA:** r = 16, α = 32, dropout 0.05 on every linear projection inside the decoder layers (attention,
  linear attention and MLP). The module names are discovered programmatically because Qwen3.5's linear-attention
  layers use different names than Llama's.
- **Training:** plain PyTorch loop with AdamW (lr 1e-4 for LoRA, 1e-3 for the head, weight decay 0.01), a cosine
  schedule with 10% warmup, batch size 8 × 2 accumulation steps (effective 16), up to 6 epochs, gradient
  checkpointing, bf16 autocast and gradient clipping at 1.0. Early stopping uses patience 2 on validation
  macro-F1, and the best epoch is restored at the end.

### 3.3 Ensembles
Built purely from the saved probability arrays (identical column order from `splits/labels.json`):

| Ensemble | Members |
| --- | --- |
| E1 | TF-IDF + Qwen |
| E2 | TF-IDF + Llama |
| E3 | Qwen + Llama |
| E4 | TF-IDF + Qwen + Llama |

Each ensemble is evaluated with (a) **equal weights** and (b) **tuned weights** found by grid search on validation
macro-F1. The grid has step 0.05 and the weights sum to 1; ties go to higher validation accuracy, then to the weights
closest to equal. The chosen weights are applied unchanged to test. The overall "best ensemble" (used for new
predictions) is chosen on validation. All weights and validation scores are stored in `models/ensemble.json`.

## 4. Google Drive folder structure

```
MyDrive/llm_attribution/            <- PROJECT_ROOT
├── README.md                       this file; its Results section is filled in by the notebook
├── data/                           input data: train.csv (you upload) and optional new_texts.csv (columns id,text)
├── splits/                         split.csv (id, prompt_id, split) and labels.json (fixed alphabetical label order)
├── models/
│   ├── tfidf/                      model.joblib (fitted TF-IDF + classifier pipeline) and config.json
│   ├── qwen/                       adapter/ (LoRA weights), head.pt (classification head), config.json
│   ├── llama/                      adapter/, head.pt, config.json
│   └── ensemble.json               members, equal and tuned weights, val scores, best ensemble
├── checkpoints/                    resumable per-epoch checkpoints: qwen/ and llama/, each with last/ and best/
├── predictions/                    {tfidf,qwen,llama}_{val,test}_probs.npy and final_predictions.csv
├── figures/                        every plot as PNG (150 dpi)
├── results/                        metric tables as CSV (summary, per-class F1, McNemar, ...) and key_findings.md
└── logs/                           env.txt, {qwen,llama}_train_log.csv, tfidf_tuning.csv
```

Each model's `config.json` records the model id, pinned revision, label order, `max_length`, pooling method, LoRA
hyperparameters and target modules, training hyperparameters, precision mode, best epoch, validation metrics and
training time.

## 5. How to run

1. **Choose a runtime.** Runtime → Change runtime type → GPU: **L4** or **A100** (recommended, native bf16).
   On a **T4** (no native bf16), the notebook automatically switches to 4-bit QLoRA with fp16 autocast and prints
   a warning. This mode is slower and its results can differ slightly from a bf16 run.
2. **Get access to Llama.** Open <https://huggingface.co/meta-llama/Llama-3.2-3B> while logged in and accept the
   Llama 3.2 Community License. Access is usually granted within minutes to hours.
3. **Set `HF_TOKEN` in Colab secrets.** Create a *read* token at <https://huggingface.co/settings/tokens>. In Colab,
   click the key icon in the left sidebar, add a secret named `HF_TOKEN`, paste the token, and turn on
   "Notebook access".
4. **Upload the data.** Put `train.csv` in `MyDrive/llm_attribution/data/`. If the folder does not exist yet, run
   Sections 0–1 once: they create the folder tree and stop with upload instructions if the file is missing.
   Copy this README to `MyDrive/llm_attribution/README.md`.
5. **Run all cells in order** (Runtime → Run all). Approximate order and cost:
   Section 0 setup → 1 folders → 2 EDA → 3 split → 4 TF-IDF (minutes, CPU) → 5 Qwen and 6 Llama (the GPU-heavy
   part) → 7 ensembles → 8 evaluation → 9 reload test → 10 README update and Drive unmount.
6. **`FORCE_RETRAIN` flag.** In `CONFIG`, this defaults to `False`. If the final model files and prediction arrays
   already exist on Drive, each section loads them instead of retraining, so re-running the notebook is cheap. Set
   it to `True` to retrain the TF-IDF model and both LLMs from scratch. The split and the label order are never
   re-created once they exist; delete `splits/` to make a new split.
7. **Resuming after a disconnect.** Reconnect (ideally to the same GPU type) and simply run all cells again. At the
   end of every epoch, the trainer saves the LoRA adapter, head, optimizer, LR scheduler, gradient scaler, RNG
   states, epoch number, best validation macro-F1 and early-stopping counter. It writes them to local disk first,
   then copies them to `checkpoints/<model>/last/` on Drive. The training function finds the newest unfinished
   checkpoint and continues from the next epoch automatically. A checkpoint made with different settings (model,
   revision, precision mode or hyperparameters) is not resumed; training restarts instead, with a warning.

## 6. Persistence

| Saved to Drive | Why |
| --- | --- |
| `splits/split.csv`, `splits/labels.json` | the same split and the same probability-column order for every model and session |
| `models/tfidf/model.joblib` | the full fitted TF-IDF + classifier pipeline |
| `models/{qwen,llama}/adapter/` (`save_pretrained`) | the LoRA weights, only a few tens of MB |
| `models/{qwen,llama}/head.pt` | the classification head `state_dict` |
| `models/*/config.json` | everything needed to rebuild a model, including the pinned revision |
| `models/ensemble.json` | the chosen ensemble weights |
| `predictions/*.npy` | probability arrays, so ensembles and evaluation never need a GPU |
| `checkpoints/` | per-epoch resumable training state |

**Base model weights are not saved.** Qwen3.5-2B and Llama-3.2-3B take several GB each and are already hosted on
Hugging Face. Copying them to Drive would waste quota and slow every session. They are re-downloaded instead.

**Revision pinning.** A model repository on Hugging Face can change after you train. The first time each model is
used, the notebook resolves the repository's exact commit hash (`HfApi().model_info(model_id).sha`) and stores it
as `"revision"` in `models/<name>/config.json`. Every later download (tokenizers, training, resumed training and
the reload in Section 9) calls `from_pretrained(model_id, revision=<hash>)`. That loads byte-identical weights,
so the saved LoRA adapters always attach to the base model they were trained on.

## 7. Reloading the trained ensemble and predicting new texts (Section 9)

In a **new** Colab session, run **Section 0** (setup) and **Section 1** (folders and data), then **Section 9**.
Section 9:

1. Rebuilds TF-IDF from `model.joblib`, and each LLM classifier from the base model at its stored revision, plus
   `adapter/` and `head.pt` from Drive.
2. Re-predicts the test split and checks that the probabilities match the saved arrays
   (`np.allclose(atol=1e-3)`) and that test accuracy is identical. It prints a PASS/FAIL table. Reloading on a
   different GPU type or precision mode than training can cause tiny numeric differences.
3. If `data/new_texts.csv` exists (columns `id,text`), it predicts those paragraphs with the best ensemble from
   `ensemble.json`. It then writes `predictions/final_predictions.csv` with columns `id`, `predicted_model`,
   `predicted_family`, `confidence` (the ensemble's top probability) and `top3_models` (three labels joined by `|`).

## 8. Evaluation

**Systems compared on test:** TF-IDF, Qwen, Llama, and E1–E4, each with equal and tuned weights (11 systems).

**Metrics:**
- **Accuracy:** share of paragraphs whose exact model is predicted correctly.
- **Macro-F1:** unweighted mean of the per-class F1 scores.
- **Top-3 accuracy:** the true model is among the three most probable.
- **Vendor-family accuracy:** the predicted model is from the correct vendor.
- **Expected calibration error (ECE):** 15 equal-width bins on top-label confidence.
- **95% bootstrap confidence intervals:** for accuracy and macro-F1, from 1,000 resamples of the test rows. The
  same resamples are used for every system.
- **McNemar's test:** an exact binomial test on discordant pairs, for Qwen vs Llama, TF-IDF vs the best LLM, and
  the best single model vs the best ensemble. "Best" is always chosen on validation.

**Tables** (`results/`): `summary.csv` (sorted by test macro-F1), `per_class_f1.csv`, `mcnemar.csv`,
`error_breakdown.csv`, `accuracy_by_length.csv`, `error_overlap.csv`, `ensemble_sweep_E*.csv`,
`tfidf_top_features.csv`, `eda_style_stats.csv`, `split_class_balance.csv` and `key_findings.md`.

**Figures** (`figures/`):

EDA and baseline:

| File | Shows |
| --- | --- |
| `eda_01_class_counts.png` | paragraphs per model (class balance) |
| `eda_02_word_counts_boxplot.png` | paragraph length per model, sorted by median |
| `eda_03_style_heatmap.png` | z-scored style statistics per model (sentence length, punctuation and markdown rates, type/token ratio) |
| `eda_04_token_lengths.png` | token length histograms under both tokenizers, with the chosen `max_length` |
| `tfidf_01_C_tuning.png` | validation macro-F1 vs C for logistic regression and the calibrated linear SVM |

Evaluation:

| File | Shows |
| --- | --- |
| `eval_01_overall_comparison.png` | test accuracy and macro-F1 per system with 95% CIs and the 1/18 chance line |
| `eval_02_topk_accuracy.png` | top-k accuracy for k = 1..5 |
| `eval_03_per_class_f1_heatmap.png` | per-class F1 for every system, classes grouped by family |
| `eval_04_confusion_matrices.png` | normalized 18×18 confusion matrices for the best single model and best ensemble, with family boundaries |
| `eval_05_family_confusion.png` | 6×6 vendor-family confusion matrix for the best ensemble |
| `eval_06_error_breakdown.png` | correct / wrong but same family / wrong family, per system |
| `eval_07_accuracy_by_length.png` | accuracy by paragraph-length tercile |
| `eval_08_training_curves.png` | train/val loss and val macro-F1 per epoch for Qwen and Llama |
| `eval_09_ensemble_weight_sweep.png` | validation macro-F1 vs weight for E1–E3, and the E4 weight heatmap |
| `eval_10_error_overlap.png` | share of test items each pair of single models both get wrong |
| `eval_11_reliability_diagrams.png` | calibration curves with ECE for the three single models and the best ensemble |

## 9. Results

<!-- RESULTS_START -->
_Run date: 2026-12-01 · GPU: Tesla T4 · precision: qlora4bit-fp16 · test split: 414 paragraphs_

**Best system on test (macro-F1):** E4 TF-IDF+Qwen+Llama (tuned) (macro-F1 0.460, accuracy 0.457).  
**Ensemble chosen on validation (used for new predictions):** E4 (tuned), weights tfidf 0.75, qwen 0.05, llama 0.20.

| System | Accuracy [95% CI] | Macro-F1 [95% CI] | Top-3 acc | Family acc | ECE |
| --- | --- | --- | --- | --- | --- |
| E4 TF-IDF+Qwen+Llama (tuned) | 0.457 [0.408, 0.498] | 0.460 [0.409, 0.496] | 0.739 | 0.751 | 0.184 |
| E4 TF-IDF+Qwen+Llama (equal) | 0.442 [0.394, 0.490] | 0.448 [0.398, 0.488] | 0.763 | 0.739 | 0.092 |
| E2 TF-IDF+Llama (tuned) | 0.440 [0.394, 0.483] | 0.441 [0.392, 0.479] | 0.732 | 0.739 | 0.184 |
| E3 Qwen+Llama (tuned) | 0.435 [0.386, 0.481] | 0.438 [0.389, 0.477] | 0.749 | 0.734 | 0.260 |
| E3 Qwen+Llama (equal) | 0.428 [0.377, 0.476] | 0.433 [0.381, 0.471] | 0.756 | 0.732 | 0.232 |
| E1 TF-IDF+Qwen (tuned) | 0.425 [0.377, 0.473] | 0.430 [0.378, 0.472] | 0.715 | 0.722 | 0.189 |
| E2 TF-IDF+Llama (equal) | 0.415 [0.370, 0.459] | 0.421 [0.373, 0.458] | 0.744 | 0.734 | 0.071 |
| Llama | 0.406 [0.357, 0.452] | 0.411 [0.363, 0.449] | 0.717 | 0.729 | 0.341 |
| E1 TF-IDF+Qwen (equal) | 0.384 [0.336, 0.430] | 0.390 [0.340, 0.428] | 0.725 | 0.703 | 0.140 |
| Qwen | 0.377 [0.329, 0.423] | 0.383 [0.335, 0.424] | 0.732 | 0.708 | 0.442 |
| TF-IDF | 0.365 [0.321, 0.413] | 0.354 [0.309, 0.396] | 0.674 | 0.713 | 0.192 |

#### Key findings (generated from this run's numbers)

- **Best system on test:** E4 TF-IDF+Qwen+Llama (tuned), macro-F1 46.0% (95% CI 40.9%–49.6%), accuracy 45.7% (95% CI 40.8%–49.8%) (chance = 5.6%).
- **Single models:** TF-IDF macro-F1 35.4%, Qwen 38.3%, Llama 41.1%. Qwen vs Llama: McNemar p = 0.338, not significant at 0.05. TF-IDF vs Llama: McNemar p = 0.184, not significant at 0.05.
- **Ensembling (selected on validation):** E4 TF-IDF+Qwen+Llama tuned reaches macro-F1 46.0% vs 41.1% for the best single model (Llama); McNemar p = 0.000324, significant at 0.05.
- **Vendor family is much easier than the exact model:** family accuracy of the best ensemble is 75.1% vs exact-model accuracy 45.7%; 54% of its errors pick a sibling model from the correct vendor. Top-3 accuracy is 73.9%.
- **Hardest classes (best ensemble F1):** claude-fable-5 (0.17), glm-5.3 (0.20), glm-5.3-flash (0.30); **easiest:** claude-opus-5 (0.73), gpt-6-astra (0.73), gemini-3.1-pro-preview (0.68).
- **Error overlap:** the least-overlapping pair of single models is TF-IDF & Llama (both wrong on 44.0% of test items), which is where combining models has the most room to help.
- **Calibration:** lowest ECE is E2 TF-IDF+Llama (equal) (0.071); ECE of TF-IDF / Qwen / Llama = 0.192 / 0.442 / 0.341.
- **Length effect (best ensemble):** accuracy on short / medium / long paragraphs = 39.1% / 45.1% / 53.0%.
- **Caveat:** the test split has only 23 prompts (414 paragraphs), so differences of a few points sit inside the bootstrap intervals.


**Key figures**

- [eval_01_overall_comparison.png](figures/eval_01_overall_comparison.png)
- [eval_03_per_class_f1_heatmap.png](figures/eval_03_per_class_f1_heatmap.png)
- [eval_04_confusion_matrices.png](figures/eval_04_confusion_matrices.png)
- [eval_05_family_confusion.png](figures/eval_05_family_confusion.png)
- [eval_06_error_breakdown.png](figures/eval_06_error_breakdown.png)
- [eval_09_ensemble_weight_sweep.png](figures/eval_09_ensemble_weight_sweep.png)
- [eval_10_error_overlap.png](figures/eval_10_error_overlap.png)
- [eval_11_reliability_diagrams.png](figures/eval_11_reliability_diagrams.png)
<!-- RESULTS_END -->

## 10. Reproducibility, limitations and licenses

### Reproducibility
- **One seed, 42**, for Python, NumPy and PyTorch (CPU and CUDA), the split, LoRA/head initialization, data
  shuffling (re-seeded per epoch, so resumed runs shuffle identically) and the bootstrap.
- **Pinned model revisions** in `models/*/config.json`. A fixed label order in `splits/labels.json`.
- **`logs/env.txt`** records library versions, GPU type, CUDA version and the precision mode.
  `models/*/config.json` also records the GPU and precision mode used for training.
- GPU kernels are not bit-for-bit deterministic, and bf16 and 4-bit runs differ slightly. Expect small
  run-to-run variation in the LLM results.

### Known limitations
- **Small test set:** 23 prompts (414 paragraphs, 23 per class). Confidence intervals are wide, and per-class F1
  rests on very few examples. The bootstrap resamples rows, which ignores the correlation between paragraphs that
  share a prompt, so the true uncertainty is somewhat larger.
- **Sibling models:** several classes are closely related versions from the same vendor. Their outputs can be
  genuinely hard to tell apart from ~115 words, so most errors are expected to fall within a family.
- **Single split:** all numbers come from one train/val/test split. Cross-validation over prompt groups would
  give more stable estimates, at several times the GPU cost.
- **Validation reuse:** C, early stopping, ensemble weights and the choice of "best" system all use the same
  ~400 validation paragraphs, so tuned-weight ensembles may be slightly overfit to validation.
- **Scope:** the models only know these 18 LLMs, these prompts' genre and paragraph-length texts. They will assign
  text from any other model, or from a human, to one of the 18 classes.

### Licenses
- **Qwen3.5-2B-Base:** Apache License 2.0.
- **Llama-3.2-3B:** Llama 3.2 Community License Agreement (accept it on Hugging Face before downloading; "Built
  with Llama" attribution applies to derivatives).
- The LoRA adapters trained here are derivatives of these base models and inherit their license terms.
