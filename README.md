# Predicting r/AmItheAsshole Verdicts: Does Pretraining Help?

CSCI 167 Deep Learning course project.

**Research question:** how much does language-model pretraining help on a subjective, noisy, imbalanced moral-judgment task, and does it help the rare classes (ESH, NAH) more than the common ones?

**Report:** [`aita-verdict-prediction-report.pdf`](aita-verdict-prediction-report.pdf) describes the methods, results and discussion in full.

**Task:** 4-class text classification. Given an r/AmItheAsshole post (title + body), predict its verdict: NTA, YTA, ESH or NAH. Macro-F1 is the primary metric because the classes are heavily imbalanced (75% NTA).

## Files

| File | What it does | Runtime |
|---|---|---|
| `01_data_prep.ipynb` | Loads the dataset, normalizes labels, removes leakage (post edits, verdict acronyms), deduplicates, makes stratified 24k/3k/3k splits, measures post lengths | CPU, ~10 min |
| `02_baselines_and_scratch.ipynb` | Reference points (majority, length-only, TF-IDF + LR); BiLSTM and small Transformer trained from scratch | T4 GPU, ~1 h |
| `03_distilroberta.ipynb` | Fine-tuned DistilRoBERTa; hyperparameter exploration (truncation strategy, loss weighting); extra seeds for the final configuration | T4 GPU, ~2–3 h |
| `04_analysis.ipynb` | All report tables and figures from saved results (no training) | CPU, a few minutes |
| `utils.py` | Shared code: data loading, truncation, training loop, metrics, result saving | — |

## Setup (Google Colab)

1. Put all notebooks and `utils.py` in one Google Drive folder.
2. In the setup cell of each notebook, set `PROJECT_DIR` to that folder's path. To find it: open Colab's file browser, mount Drive, right-click the folder → **Copy path**.
3. For notebooks 02 and 03: **Runtime → Change runtime type → T4 GPU**.
4. Run the notebooks in order: 01 → 02 → 03 → 04. Each notebook installs its own dependencies in its first cell (`datasets`, `transformers`, `scikit-learn`, `pyarrow`; PyTorch is preinstalled on Colab). `requirements.txt` lists the exact versions used.

**Pipeline check:** notebooks 02–04 have a `SMOKE_TEST` flag. Setting it to `True` runs everything on ~400 posts for 1 epoch (a few minutes), writing to separate `*_smoke` folders. Set it back to `False` for the real runs.

**Disconnects:** every training run saves its results as soon as it finishes, and runs with existing results are skipped. After a Colab disconnect, rerun the notebook and it continues where it left off.

## Data

- **Source:** [`OsamaBsher/AITA-Reddit-Dataset`](https://huggingface.co/datasets/OsamaBsher/AITA-Reddit-Dataset) on Hugging Face, revision `585f29b7e35c64269659b1db238642ec47320bcf`. 270,709 posts collected from Reddit via Pushshift (2013 – April 2023). Paper: Bsher & Sabri, [arXiv:2310.18336](https://arxiv.org/abs/2310.18336).
- Downloaded automatically by notebook 01 (no login needed). No license is stated on the dataset card.
- The dataset is fully lowercased and has no timestamps. Its `comment1`/`comment2` columns are top comments **that share the post's verdict** and are never used as model input.

## Outputs

Created in the project folder. `results/` and `figures/` are included in this repository; `data/` and `checkpoints/` are not (the data has no stated license, and checkpoints exceed GitHub's file size limit).

```
data/          splits (.parquet), label_map.json, metadata.json (dataset revision, cleaning stats, versions)
results/       one folder per run: metrics.json (config, history, val/test metrics, environment) + val/test predictions
results/tables CSV tables for the report (notebook 04)
figures/       plots, including per-run learning curves in figures/curves/
checkpoints/   model weights (.pt); DistilRoBERTa weights are saved in fp16 (~165 MB each)
```

### Loading a checkpoint

```python
# From-scratch models (notebook 02): run sections 1–4 of the notebook to define the classes, then
model = build_model("bilstm", 768)                      # or build_model("scratch_tf", 512)
model.load_state_dict(torch.load("checkpoints/bilstm_ht768_s42.pt"))

# DistilRoBERTa (notebook 03): run sections 1–3, then
model = HFClassifier(MODEL_NAME, len(LABELS))
state = torch.load("checkpoints/<run name>.pt")
model.load_state_dict({k: v.float() for k, v in state.items()})
```

## Reproducibility

- Random seed 42 for splits and main runs; seeds 43 and 44 for repeated runs.
- Model selection and every hyperparameter choice use validation macro-F1 only. The test set is used for final evaluation.
- Package versions and GPU type are recorded in `data/metadata.json` and in every run's `metrics.json`.
- GPU training uses mixed precision and cuDNN kernels that are not bit-for-bit deterministic, so reruns can differ slightly. Seed-to-seed variation is reported in notebook 04.
