# Uniform re-analysis of public 16S rRNA cohorts of autism spectrum disorder

Code, intermediate genus-level tables and results for a re-analysis of four public
ASD case-control 16S rRNA gene cohorts (PRJNA453621, PRJNA644763, PRJNA687773,
PRJNA529598). The manuscript is in preparation.

## Layout

| Path | Content |
|---|---|
| `notebook/paper_figures_tables.ipynb` | Generates every figure and table of the manuscript (executed copy, with outputs) |
| `results/figures`, `results/tables` | Output of that notebook |
| `pipeline/` | Standard amplicon pipeline: download, primer removal, merging, denoising, taxonomy, genus tables, labels, per-cohort tests |
| `analysis_scripts/` | Exploratory scripts written during the analysis; their conclusions are consolidated in the notebook, and some were superseded |
| `motif_pipeline/` | Scripts of the DNABERT-2 motif route |
| `data/work/genus/` | Genus-level count and relative-abundance tables per cohort, and group labels |
| `data/root/`, `data/work/*.csv` | SRA run tables used for age, labels and metadata checks |
| `data/deal/` | Sample-by-motif matrices and motif annotation used for the DNABERT-2 comparison |
| `logs/` | Run logs |
| `envs/` | Conda environments (`asv_env`: cutadapt, vsearch; `dnabert2_env`: Python analysis) |

## Reproducing the figures and tables

The notebook reads three locations from environment variables. From the repository root:

```bash
export ASD_WORK=$PWD/data/work
export ASD_ROOT=$PWD/data/root
export ASD_DEAL=$PWD/data/deal
jupyter lab notebook/paper_figures_tables.ipynb
```

Outputs are written to `data/work/paper_outputs/`. A full run takes roughly 10–20 minutes;
the slowest step (30 rarefaction repeats) is cached after the first run.
Python 3.10 with NumPy, SciPy, pandas and Matplotlib is required.

## Not included

Raw reads (available from SRA under the accessions above), intermediate sequence files,
the SILVA 138.1 and NCBI 16S reference databases, and DNABERT-2 model weights
(`zhihan1996/DNABERT-2-117M`; model code from `jaandoui/DNABERT2-AttentionExtracted`).

## Notes

Scripts contain absolute paths of the cluster on which they were run; adjust them before re-running the pipeline.
