# AI-Assisted Diabetic Retinopathy Grading from Retinal Fundus Images

Individual master's capstone (CS5998). A deep learning pipeline that grades diabetic retinopathy (DR) from retinal fundus photographs into the five ICDR grades (0 none, 1 mild, 2 moderate, 3 severe, 4 proliferative) and flags referable DR (grade 2 or worse). The repository covers data cleaning, preprocessing, two baselines, an improved model, evaluation with confidence intervals, error analysis with Grad-CAM, and a local demo app.

**Research prototype. Not a medical device and not for clinical use.**

## Results

Held-out test split, 526 images (205 referable, 321 non-referable). The test split was evaluated once, after the final model and protocol were committed (`reports/model_selection.md`, commit `ac55818`). Intervals are percentile bootstrap 95% intervals over test images.

| Model | QWK (95% CI) | Accuracy | Macro-F1 | Referable AUC | Referable sensitivity at fixed cut-off |
|---|---|---|---|---|---|
| Classical: 29 handcrafted features + gradient boosting | 0.795 | 0.759 | 0.546 | n/a | n/a |
| EfficientNet-B0, 256 px, class weights (CNN baseline) | 0.872 (0.834–0.904) | 0.808 | 0.652 | 0.980 | 0.966 (0.940–0.989) |
| **Final: 3-seed ensemble, EfficientNet-B0, 512 px, no class weights** | **0.916 (0.891–0.938)** | 0.852 | 0.696 | 0.986 | 0.927 (0.889–0.960) |
| Comparison: 3-seed ensemble, 512 px, weights^0.5 | 0.927 (0.905–0.947) | 0.857 | 0.716 | 0.985 | 0.956 (0.926–0.982) |

Notes:
- QWK (quadratic weighted kappa) is the primary metric because the grades are ordered.
- The referable-DR cut-off for each model was chosen on the validation split for at least 95% sensitivity, then applied unchanged to test. Cut-offs differ per model, so sensitivities are not directly comparable across rows. For the final model the test sensitivity (92.7%) fell below the 95% target.
- The final model and the weights^0.5 ensemble overlap within their intervals. The final model stays as declared before testing.
- Weak spots: grade 3 recall is 0.27 (7 of 26 test images) and grade 4 recall is 0.63. Most errors are one grade off, and the commonest confusion is mild versus moderate.

Figures are in `dr-capstone/reports/figures/` (class distribution, preprocessing before/after, Grad-CAM examples).

## Data

APTOS 2019 Blindness Detection training set (3,662 labelled fundus images), from the Kaggle competition. The images are not included in this repository; download them from Kaggle under its terms.

- 128 duplicate images and 62 images with conflicting labels were found; 3,504 images were kept after hash-based cleaning.
- Stratified 70/15/15 split, seed 42: train 2,452, validation 526, test 526 (`configs/splits_aptos.csv`).
- External validation on Messidor-2 is planned, not done.

## Repository layout

All project code is in `dr-capstone/`.

```
dr-capstone/
  configs/            baseline and experiment configs, the fixed split
  notebooks/          01_eda.ipynb
  reports/            results tables (csv/json), model_selection.md, figures
  src/data/           split, preprocessing, image cache, dataset, handcrafted features
  src/training/       training loop, experiment runner, classical baseline
  src/evaluation/     metrics, evaluation, seed aggregation, ensembles, test report, Grad-CAM
  src/inference/      shared predictor, weight export, parity check
  app/                FastAPI service and Streamlit dashboard
```

## Method in brief

1. Clean and split: remove duplicates by file hash, drop conflicting-label groups, stratified split.
2. Preprocess: crop the black border, pad to square, resize to 512 px, cache as PNG. A Ben Graham contrast enhancement was implemented and tried with one seed; it was not pursued.
3. Baselines: handcrafted features with gradient boosting, and EfficientNet-B0 (ImageNet-pretrained, timm) at 256 px.
4. Improvements: 512 px input, class-weight study (full, square-root, none), 3 seeds per finalist, probability-averaging ensemble.
5. Selection: rule declared before the seed runs (final-epoch QWK, macro-F1 as tie-breaker, differences inside the seed spread are ties). Validation only.
6. Final evaluation: test split once, with bootstrap intervals, plus error analysis and Grad-CAM.

## Reproducing the work

Training was done on a Colab T4 GPU, with data, checkpoints and run outputs on Google Drive. Paths in the configs point there; edit `data.cache_dir` and `output.dir` for your setup.

```bash
cd dr-capstone
pip install -r requirements.txt && pip install -e .

# 1. split and cache (APTOS csv and images downloaded from Kaggle)
python -m src.data.split --csv <train.csv> --images <train_images> --out configs/splits_aptos.csv
python -m src.data.build_cache --raw <train_images> --out <cache_512> --size 512

# 2. baselines and experiments
python -m src.training.train_classical --cache <cache_512> --out-dir <runs>/classical_hgb
python -m src.training.run_experiments --configs configs/baseline_effnet_b0.yaml --out-dir <runs>
python -m src.training.run_experiments --configs configs/experiments/res512_noweights.yaml configs/experiments/res512_w05.yaml --seeds 42 43 44 --out-dir <runs>

# 3. validation summaries and the ensemble
python -m src.evaluation.aggregate_seeds --runs-dir <runs>
python -m src.evaluation.ensemble_eval --runs-dir <runs> --runs res512_noweights res512_noweights_s43 res512_noweights_s44

# 4. test split (only after the protocol is committed)
python -m src.evaluation.evaluate --run-dir <runs>/res512_noweights --split test --ckpt last   # repeat per run
python -m src.evaluation.test_report --runs-dir <runs> --runs res512_noweights res512_noweights_s43 res512_noweights_s44 --out reports/test_final_ensemble.json
```

Results files, including the exact numbers above, are in `dr-capstone/reports/`.

## Demo app (local)

A FastAPI service returns the grade, class probabilities, the referral flag and a Grad-CAM overlay; a Streamlit page is the client. It runs on CPU.

```bash
cd dr-capstone
pip install -r app/requirements-app.txt     # install a CPU build of PyTorch first
python -m src.inference.export --runs-dir <runs> --runs res512_noweights res512_noweights_s43 res512_noweights_s44 --out export/ensemble.pt
uvicorn app.api:app --port 8000             # terminal 1
streamlit run app/dashboard.py              # terminal 2
```

The model weights are not stored in the repository.

## Limitations

- One training dataset; no external validation yet.
- Few rare-grade test images (26 grade 3, 41 grade 4), so their intervals are wide.
- The screening cut-off rests on about 10 validation misses and fell short of its target on test.
- Grad-CAM also highlights image edges and artefacts; the maps are coarse and qualitative.
- The demo app has only been tried on sample images.
