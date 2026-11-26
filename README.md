# Spanish Accent Detection with Self-Supervised Speech Representations

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) [![Model: XLS-R 300M](https://img.shields.io/badge/model-XLS--R_300M-orange)](https://huggingface.co/facebook/wav2vec2-xls-r-300m)

Identifies the **country** (21 classes) and **dialect macrozone** (9 classes) of a Spanish speaker from a short recording, and analyzes **regional accent** (58 classes). It uses frozen embeddings from [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), lightweight classifiers, and a corpus of spontaneous speech built for this project, evaluated with speaker-disjoint cross-validation.

**Live demo:** [tt-accent-detection.vercel.app](https://tt-accent-detection.vercel.app/) · **Inference API:** [Hugging Face Space](https://huggingface.co/spaces/AlejandroHZ/deteccion-acento-api)

<!-- Optional: a 10-15 s GIF of the demo (upload a clip → country, macrozone, confidence) -->
<!-- ![Demo](docs/figures/demo.gif) -->

This repository contains the corpus collection scripts and the experiment notebooks I developed for my undergraduate thesis (Trabajo Terminal) in Computer Systems Engineering at ESCOM-IPN. The inference API and its deployment live in a separate repository.

## Highlights

- **New corpus:** 1,944 speakers, 7,864 clips (42 h) of spontaneous speech from 21 countries, labeled by speaker at three levels.
- **Representation over model complexity:** a linear discriminant on XLS-R middle layers beats MLP, RBF SVM and 21 screened classifiers, and outperforms an MFCC baseline by a wide margin.
- **Accent, not platform:** trained and tested inside a single platform, the model still recognizes 37 accents well above chance, so it does not rely on the recording channel as a shortcut.
- **Deployed system:** calibrated probabilities and an abstention rule. On answered clips it is correct 9 times out of 10.

## Results

Macro F1 at speaker level, computed on the pooled test predictions of the 5 experiments (each of the 1,944 speakers evaluated once). Brackets show 95 % bootstrap intervals over speakers (1,000 resamples).

| Model | Country (21) | Macrozone (9) | Accent (58) |
|---|---|---|---|
| Linear probe | 0.693 [0.663, 0.716] | 0.775 [0.752, 0.797] | 0.404 [0.378, 0.422] |
| **LDA (deployed)** | **0.739** [0.710, 0.763] | **0.808** [0.785, 0.828] | 0.428 [0.403, 0.446] |
| MLP | 0.696 [0.666, 0.721] | 0.776 [0.752, 0.797] | 0.421 [0.394, 0.440] |
| RBF SVM | 0.612 [0.578, 0.638] | 0.700 [0.668, 0.726] | 0.342 [0.316, 0.360] |
| Multitask | 0.744 [0.716, 0.766] | 0.807 [0.785, 0.826] | **0.454** [0.427, 0.472] |
| Chance (1/C) | 0.048 | 0.111 | 0.017 |

### Main findings

- **Accent information peaks in the middle layers of XLS-R.** Linear probes over the 25 layers reach a plateau between layers 9 and 17 and drop in the last ones. Layer 16 is the best for country and accent, and layer 17 for macrozone. Adding the standard deviation to mean pooling improves accent by +0.024 [+0.008, +0.040].
- **The information is linearly organized.** LDA beats the linear probe on the three tasks (country +0.047 [+0.025, +0.068]). The MLP ties with the linear probe, the SVM is worse, and none of 21 classifiers screened with Lazy Predict reaches the tuned LDA.
- **The gain comes from the representation.** An MFCC + prosody baseline built by my teammates, evaluated on the same speakers and folds, reached at most 0.174 (country) and 0.275 (macrozone), against 0.736 and 0.807 for XLS-R + LDA (fold means).
- **Multitask learning matches LDA on country and macrozone and is the best model for accent.** Its learning curve (0.93 train, 0.63 validation) shows the limit is the number of speakers, not model capacity. Following the decision rule registered before the comparison, the deployed model is LDA, which is also better at window level and simpler.
- **Errors follow dialect geography.** 55 % of country errors fall in a country of the same macrozone (for example, Uruguay → Argentina, Honduras → Nicaragua, Puerto Rico → Cuba).
- **There is a gender gap that no classifier removes.** All five models score lower for women on the three tasks (0.02 to 0.07 macro F1). Gender reweighting and an adversarial gender branch had no detectable effect.

<p align="center">
  <img src="docs/figures/layer_probe.png" width="95%" alt="Linear probe macro F1 per XLS-R layer for accent, country and macrozone">
  <br><em>Linear probe per layer (mean ± std over 5 experiments). Dashed line: chance.</em>
</p>

<p align="center">
  <img src="docs/figures/confusion_matrix_country.png" width="60%" alt="Confusion matrix of LDA for country">
  <br><em>LDA confusion matrix for country: errors form blocks between neighboring varieties.</em>
</p>

### Accent or platform?

Several countries come mostly from one platform, so the model could learn the recording channel instead of the accent. To test it, a linear probe was trained and evaluated **inside a single platform** (A) and compared with one trained on **mixed platforms of the same size** (B):

| Platform | Task | A: single platform | B: mixed | B − A |
|---|---|---|---|---|
| YouTube | Accent (37) | 0.455 | 0.446 | −0.009 |
| YouTube | Country (15) | 0.648 | 0.657 | +0.009 |
| TikTok | Macrozone (5) | 0.813 | 0.742 | −0.072 |

Inside YouTube the accent is recognized far above chance (0.027), and mixing platforms gives no advantage. In TikTok, mixing hurts: the platform behaves as a domain shift, not as a shortcut.

## Approach

```mermaid
flowchart LR
    A[Audio clip] --> B[8 s windows<br/>16 kHz mono]
    B --> C[XLS-R 300M<br/>frozen]
    C --> D[Layer 16 / 17<br/>mean + std<br/>2,048 values]
    D --> E[LDA<br/>country · macrozone]
    E --> F[Temperature<br/>calibration]
    F --> G[Average over<br/>windows]
    G --> H{Confidence<br/>threshold}
    H -->|country ≥ 0.59| I[Country + macrozone]
    H -->|macrozone ≥ 0.81| J[Macrozone only]
    H -->|otherwise| K[Undetermined]
```

**Evaluation protocol.**
- No speaker appears in more than one fold. Folds are stratified by accent × gender.
- In experiment *k*, fold *k* is the test set, fold *(k+1) mod 5* the validation set, and the other three the training set.
- Layers, hyperparameters, epochs, temperature and thresholds are selected on validation only.
- Training uses at most 10 windows per speaker, so that speakers with long recordings do not dominate. Class imbalance is handled with class weights (uniform priors in LDA).
- Models are compared with paired bootstraps over speakers. A model replaces the current one only if the interval of the difference is entirely above zero, and each decision rule was registered before running the experiment.

**Traceability.** Each artifact stores its parameters and the SHA-256 of its input in its own metadata, and every notebook checks them before running, from the audio archive to the embeddings and the predictions.

## Deployed system

LDA probabilities were overconfident, so they were calibrated with temperature scaling (T = 2.69 for country, 2.29 for macrozone). An abstention threshold was then chosen on validation to reach 0.90 accuracy on answered clips. Results on the test predictions (7,864 clips):

| Answer | Share of clips | Accuracy |
|---|---|---|
| Country + macrozone | 56.2 % | 0.898 |
| Macrozone only | 8.9 % | 0.899 |
| Undetermined | 34.9 % | — |

The API (FastAPI, Docker, Hugging Face Spaces) processes a 29 s clip in about 5.5 s on 2 vCPUs without a GPU. Code and deployment: [spanish-accent-api](link).

## Repository structure

```
spanish-accent-detection/
├── README.md
├── LICENSE
├── requirements.txt
├── corpus_pipeline/        Collection and labeling scripts (see its README)
├── data/                   Label hierarchy and data documentation; no audio
├── docs/figures/           Figures used in this README
└── notebooks/              Experiments, in execution order
```

## Notebooks

| Notebook | Content |
|---|---|
| `01_eda.ipynb` | Corpus description at the four label levels, class balance, per-speaker contribution, windowing policy simulation and confounders (gender, platform, noise, device). Writes the label hierarchy. |
| `02_windowing.ipynb` | Window index over the audio archive, per-speaker cap for training and signal checks (length, energy, clipping, speech ratio). |
| `03_splits.ipynb` | Five speaker-disjoint folds stratified by accent × gender, with coverage and balance checks. |
| `04_embeddings_extraction.ipynb` | Extraction of the 25 hidden layers of XLS-R 300M with mean and std pooling, fp16 validated against fp32, resumable in chunks. |
| `05_unsupervised_layer_analysis.ipynb` | Silhouette against permutation baselines, hierarchical clustering and macrozone tests per layer, with speaker and gender controls. |
| `06_linear_probing.ipynb` | Linear probes per layer and task, pooling comparison, platform shortcut checks and bootstrap intervals. |
| `07_baseline_classifiers.ipynb` | LDA, RBF SVM and MLP on the selected layers, with paired comparisons and gender gap. |
| `07a_model_export_calibration.ipynb` | Export of the LDA model, temperature calibration and abstention thresholds for the API. |
| `07b_consolidated_metrics.ipynb` | Global and per-class metrics of all classifiers from saved predictions, verified against scikit-learn, and confusion matrices. |
| `07c_clustering.ipynb` | Whether the acoustic organization of accents matches the proposed macrozones, with confounders controlled. |
| `07d_lazyPredict.ipynb` | Screening of 21 classifiers with default settings against the tuned LDA. |
| `08_multitask_learning.ipynb` | Multitask model with a shared projection, layer weighting, gender reweighting and adversarial branch, and final comparison against LDA. |

The notebooks keep their outputs, so every result and figure can be read on GitHub without running them.

## Data

The audio corpus is not published. It contains the voices of real people collected from public online platforms (YouTube, TikTok, Instagram and others), and redistributing those recordings would raise privacy concerns and conflict with the platforms' terms of use. The metadata is not published either, since it includes the source URL of each clip.

What is included:

- the label hierarchy (`data/jerarquia_etiquetas.json`): 58 accents, 21 countries, 9 macrozones;
- the schema of every artifact the notebooks read and write, documented in [`data/README.md`](data/README.md);
- the collection and labeling scripts in [`corpus_pipeline/`](corpus_pipeline/), to build a corpus with the same structure.

Speaker identifiers in the notebooks are anonymous (`COUNTRY_ACCENT_SPKnnn`).

## Running the notebooks

To run the notebooks on your own data:

1. Build a corpus with the scripts in [`corpus_pipeline/`](corpus_pipeline/) or adapt your data to the schema in [`data/README.md`](data/README.md).
2. Install the dependencies with `pip install -r requirements.txt`. The notebooks were run on Google Colab; notebooks 04, 06, 07 and 08 need a GPU (a T4 was used).
3. Set the project root (`DIR_PROYECTO` or `RAIZ`) in the first code cell of each notebook.
4. Run the notebooks in order: each one reads the artifacts written by the previous ones.

## Limitations

- **Platform and country are associated.** Seven countries come from a single platform (for example, Spain only from YouTube and Chile only from TikTok). For them, the effect of the country cannot be separated from that of the platform.
- **Few speakers in some classes.** Panama has 21 speakers and El Salvador 17, and accent-level results have wide intervals.
- **Evaluation covers audio from online platforms.** The results describe recordings similar to the corpus; measuring other conditions, such as phone calls or studio microphones, is a natural next step.
- **Labels come from source selection and human review**, not from speakers' self-reports.
- **The gender gap remains open.** It appears in every classifier trained on these embeddings and was not reduced from the classifier side; more female voices per class are needed.

## Author

**Alejandro Hernández Zamora** · [LinkedIn](https://linkedin.com/in/alejandro-hernandez-zamora) · [GitHub](https://github.com/AlejandroHZ-sys)

All the code in this repository is my own work. It is part of Trabajo Terminal 2026-B003 at the Escuela Superior de Cómputo (ESCOM), Instituto Politécnico Nacional, developed in a team of three: my teammates built the MFCC baseline and the web demo, which are not included here.

Advisors: Dr. Abdiel Reyes Vera and Dr. Omar Velázquez López.

## License

The code is released under the [MIT License](LICENSE). The license does not cover the audio corpus, which is not distributed.