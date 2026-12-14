# Bio Umbrella

Local, reproducible transcriptomics pipeline for Bio Umbrella. The first use case is liver transplantation: acute rejection, early allograft dysfunction, and graft outcome, combining gene expression with clinical labs (ALT, AST, ALP, bilirubin, INR, creatinine, tacrolimus trough).

**Research use only.** This is not a medical device and must not be used for diagnosis, prognosis, or treatment decisions. A separate project builds the public website. This repository is the offline data engine.

It is aimed at a founder laptop: macOS on Apple Silicon (arm64), Python 3 from Homebrew or conda, no R, and no NVIDIA GPU. PyTorch uses the MPS backend when it is available and otherwise uses the CPU. The website copy runs on Google Cloud Run under `root@kannanindustrials.com`. Cloud Run is a Linux CPU service, so it cannot use the Apple GPU. The laptop path still does.

## Website on GCP

One command, after the [Google Cloud SDK](https://cloud.google.com/sdk) is installed and the project is selected:

```bash
gcloud auth login root@kannanindustrials.com
gcloud config set project YOUR_PROJECT_ID
./deploy/gcp/deploy.sh
```

That builds two images and deploys:

- a public Cloud Run **service** that serves this research demo (metrics, biomarkers, figures)
- two Cloud Run **jobs**, `bioumbrella-liver` and `bioumbrella-smoke`, each with 8 vCPUs and 16 GB of memory, which rerun the real pipeline

Preview the same site on the laptop before deploying:

```bash
python -m bioumbrella.cloudapp
```

Then open `http://127.0.0.1:8080`. The page is research use only. It ships aggregate results from the public GEO cohorts. Expression matrices and sample tables stay in gitignored `data/` and `results/`.

Rerunning a job later:

```bash
gcloud run jobs execute bioumbrella-liver --region us-central1
```

An authenticated `POST /api/jobs` exists for a later website button. It stays closed until `BIOUMBRELLA_RUN_TOKEN` is set on the service, and it only accepts the two checked-in workflows.

### Paid Analyze (Stripe + online ML)

The website also exposes a research-use-only **Analyze** path: Stripe Checkout (£499 one-shot by default), session-gated expression upload, in-process elastic-net analysis, and customer-scoped online score/learn. Without Stripe keys the service runs in **demo mode** (no charge; unlocks a session for local testing).

Optional env vars on the Cloud Run service:

| Variable | Purpose |
| --- | --- |
| `STRIPE_SECRET_KEY` | Stripe secret key (`sk_test_…` first) |
| `STRIPE_WEBHOOK_SECRET` | Webhook signing secret for `/api/billing/webhook` |
| `STRIPE_PRICE_ID` | Optional Price id; otherwise Checkout uses `price_data` at `BIOUMBRELLA_PRICE_GBP` |
| `BIOUMBRELLA_PRICE_GBP` | One-shot amount in GBP (default `499`) |
| `BIOUMBRELLA_PUBLIC_URL` | Canonical site URL for Checkout success/cancel (default `https://bio-umbrella.apps.grok.bot`) |
| `BIOUMBRELLA_GCS_BUCKET` | Optional GCS bucket to mirror uploads/artifacts |

Point Stripe webhooks at `{BIOUMBRELLA_PUBLIC_URL}/api/billing/webhook` for `checkout.session.completed`.

## What you can run

| Command | What it does |
| --- | --- |
| `bioumbrella fetch` | Download GEO series matrices and small supplementary count files into `data/raw/` |
| `bioumbrella preprocess` | Probe-to-gene mapping, log or pydeseq2 VST normalisation, QC, patient-aware ComBat |
| `bioumbrella de` | Differential expression (pydeseq2 for counts, limma-like moderated t plus Welch for arrays) and Hallmark/Reactome GSEA/ORA |
| `bioumbrella train` | Elastic-net logistic regression with stability selection, gradient boosting with SHAP, and a small multimodal PyTorch model. Grouped nested cross-validation by patient |
| `bioumbrella evaluate` | Out-of-fold AUC with a patient-level bootstrap confidence interval, plus optional external validation |
| `bioumbrella report` | One HTML file with QC, volcano, heatmap, ROC, and SHAP figures |
| `bioumbrella run` | All of the above |

`data/` and `results/` are gitignored. Do not commit matrices, clinical tables, credentials, or model outputs.

## Setup

From the repository root (for example `~/Documents/PROgit/BioUmbrella`).

### pip (Homebrew Python on Apple Silicon)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
python -m pip install -e .
```

The default PyPI torch wheel on macOS arm64 includes MPS. On Linux without an NVIDIA GPU, install the CPU wheel instead of the line above:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`inmoose` (ComBat) builds a small extension. On macOS, install the Xcode command-line tools first if the build cannot find a compiler (`xcode-select --install`).

### conda

```bash
conda env create -f environment.yml
conda activate bioumbrella
python -m pip install -e .
```

`conda-forge` pytorch is the MPS build on macOS arm64 and a CPU build on Linux.

Check the device:

```bash
python -c "from bioumbrella.device import describe_device; print(describe_device())"
```

## Run the liver-transplant workflow

This analyses [GSE277334](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE277334), the INTERLIVER microarray cohort (763 liver-transplant biopsies). The endpoint is a rejection-like archetype (TCMR or NKRL) versus no rejection (NR). The Injury archetype is excluded from the models. The public matrix does not include Banff grade, labs, or a patient id, so grouped cross-validation is sample-level and the lab branch has nothing to fit.

```bash
bioumbrella run --config config/liver_transplant.yaml
```

or:

```bash
make liver
```

The HTML report is `results/liver_transplant/report.html`. Metrics are in `results/liver_transplant/evaluation.json`. Ranked genes are in `results/liver_transplant/biomarkers.csv`.

The same steps are in `workflow/Snakefile` if you install Snakemake yourself (`python -m pip install snakemake` then `snakemake -s workflow/Snakefile -c 1`). The Makefile does not need Snakemake.

## Smoke test

[GSE89632](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE89632) is 63 liver biopsies with expression and ALT, AST, ALP, HbA1c, lipids, and BMI in the series matrix. The endpoint is NASH versus simple steatosis. Healthy controls are excluded.

```bash
bioumbrella run --config config/smoke_gse89632.yaml
```

or `make smoke`. Report: `results/smoke_gse89632/report.html`.

## Fetch the public catalog

```bash
bioumbrella fetch --config config/datasets.yaml
```

or `make fetch-catalog`.

Series matrices and supplementary count tables under 80 MB are cached. RAW archives of hundreds of megabytes or more are recorded in `data/raw/fetch_manifest.json` and are not downloaded. In particular the 11 GB methylation archive for GSE262273 is never fetched unless you edit `raw_archive.download`.

Datasets confirmed on the NCBI FTP server on 14 Dec 2026:

| Accession | What it is | Samples | What fetch stores |
| --- | --- | --- | --- |
| GSE277334 | INTERLIVER liver-transplant biopsies. Archetypes NR 415, TCMR 125, Injury 125, NKRL 98 | 763 | Series matrix (expression) |
| GSE200340 | Paediatric liver-transplant whole blood. Public labels are time-point, not rejection yes/no | 185 | Series matrix (metadata only; expression is in a 332 MB RAW.tar) |
| GSE311219 | Liver-tissue small RNA, early allograft dysfunction (EAD 36, NF 60) | 96 | Series matrix plus `GSE311219_tissue_count.csv.gz` |
| GSE311223 | Perfusate small RNA from the same EAD study (EAD 49, NF 112) | 161 | Series matrix plus `GSE311223_perfusate_count.csv.gz` |
| GSE263614 | Liver RNA-seq during normothermic machine perfusion | 206 | Series matrix plus `GSE263614_raw_counts.txt.gz` |
| GSE239775 | Cirrhosis / ACLF whole-blood RNA-seq | 1,177 | Series matrix (metadata; expression is in a 332 MB RAW.tar) |
| GSE122340 | Biliary atresia liver RNA-seq (171 BA, 7 normal) | 178 | Series matrix (metadata; counts are in a 25 MB RAW.tar) |
| GSE262273 | Liver-transplant cfDNA methylation | 130 | Series matrix only. The 11 GB RAW.tar is not downloaded |
| GSE89632 | NAFLD liver biopsies with labs. HC 24, steatosis 20, NASH 19 | 63 | Series matrix (expression and labs) |

GSE311219 defines EAD as day-1 AST greater than 2000 and NF as day-1 AST at or below 2000. GSE277334 labels are molecular archetypes from the series, not histologic Banff grades.

## Add in-house data

1. Copy `templates/sample_metadata.csv` and replace the `EXAMPLE_` rows. The loader drops any `sample_id` that starts with `EXAMPLE`. Columns:

   `sample_id`, `patient_id`, `timepoint`, `tissue`, `banff_grade`, `rejection` (yes/no), `ead` (yes/no), `alt`, `ast`, `alp`, `ggt`, `bilirubin`, `inr`, `creatinine`, `tacrolimus_trough`, `albumin`, `platelets`.

2. Put a counts or TPM matrix next to it, genes as rows and samples as columns, with a gene-id index. Sample ids must match `sample_id`.

3. Copy `config/inhouse.example.yaml` to `config/inhouse.yaml` (that copy can stay untracked) and set `local_matrix` and `local_metadata`. Keep both files under `data/` so git ignores them.

4. Run:

```bash
bioumbrella run --config config/inhouse.yaml
```

Cross-validation groups on `patient_id`. Samples from the same patient stay together, and a patient with both rejection and non-rejection labels is dropped from supervised steps. To score one cohort on a model trained on another, add a second dataset with `role: external`.

Count matrices use pydeseq2 (blind VST for the model matrix, a condition design for differential expression). Microarrays use a log check, a limma-like moderated t-test, and a Welch test. Batch correction is ComBat from inmoose and does not take the outcome as a covariate. It runs only when two datasets in the same config each have at least two samples.

## Tests

```bash
pytest
```

Tests use a synthetic matrix only. They do not download GEO and they do not read patient files.

## Outputs

For a workflow named in the config:

- `expression.npz` — samples by genes, after mapping and normalisation
- `metadata.csv`, `qc.json`, `pca.csv`
- `de.csv`, `pathways_gsea.csv`, `pathways_ora.csv`
- `oof_predictions.csv`, `biomarkers.csv`, `shap.csv`, `evaluation.json`
- `elastic_net.joblib`, `gradient_boosting.joblib`, `multimodal.pt`
- `report.html` and `figures/`

AUC in the report is out of fold. The biomarker table and SHAP plot describe a model refit on the full labeled cohort, which is a discovery ranking rather than a cross-validated importance.

Gene-set files are cached under `data/raw/genesets/` from Enrichr (MSigDB Hallmark 2020 and Reactome 2022) the first time a machine is online. Later runs use the cache.
