# SmallDoctor · Acoustic mosquito detection on a microcontroller

SmallDoctor is an AIMS Edge ML for Science capstone for Chit 5. It uses HumBugDB to train a binary mosquito detector for a low-power bed-net sensor. The project compares audio features, compact neural networks, and compression techniques to improve recall on unseen recordings while fitting a Cortex-M4/M7-class microcontroller budget.

## Dataset, metrics, and hardware target

- Each input is a 1.92-second audio window sampled at 8 kHz. The full course split has 45,258 training, 8,053 validation, and 5,461 test windows. Test A contains Tanzania field recordings and Test B contains UK lab recordings. [HumBugDB paper](https://arxiv.org/abs/2110.07607) · [Dataset v0.0.1 (CC BY 4.0)](https://zenodo.org/records/4904800)
- The primary benchmark is mosquito recall at the nominal 1% false-alarm point, with the threshold chosen on the split being scored. The notebooks also report PR-AUC (average precision). Where available, results with a threshold fixed on validation show the recall and false-alarm rate achieved when that same threshold is applied to unseen test audio.
- The target allows 16 KiB of INT8 weights, 32 KiB of peak model activations, 100 ms per window at an assumed 50 MMAC/s, and 4 µJ per window. The project also explores a 1 µJ stretch target. Counted latency and energy include the audio frontend. ONNX Runtime and PyTorch QNNPACK timings are host CPU measurements. Packed or simulated low-bit energy values are projections. [MCU target and accounting](targets.md)

## Start here

For a submission review, open the [capstone notebook](04_SmallDoctor_Capstone_Submission.ipynb) first. Its saved tables and plots compare the experiments, and the main cells rebuild the comparison from embedded results without downloading audio. The [report](report/main.pdf) and [ranked results](humbug_experiments_ranked_by_recall.csv) provide the broader project summary and experiment-by-experiment evidence.

## Notebook execution guide

The prefixes give the suggested experiment order. The baseline establishes a reference, `02*` explores log-mel CNNs, and `03*` explores mel-frequency cepstral coefficients (MFCCs). Each experiment notebook sets up its own data and training. Run the cells in each selected notebook from top to bottom in a fresh kernel. The MFCC studies reuse the earlier experiment designs and train their own models.

| Notebook | Purpose | Outputs |
| --- | --- | --- |
| [01 · HumBugDB exploration and log-mel CNN baseline](01_HumBugDB_Exploration_and_LogMel_CNN_Baseline.ipynb) | Inspect audio and recording differences, then train the course log-mel CNN and apply static INT8 post-training quantization (PTQ). | Audio examples, spectra, split-level FP32 and INT8 scores, model profiles, and single-thread ONNX Runtime timings. |
| [02A · Band-limited log-mel CNN and compression](02A_Band_Limited_LogMel_CNN_and_Compression.ipynb) | Add focused log-mel features and signal-to-noise ratio (SNR) mixing. Compare filter pruning, narrow models, distillation, quantization-aware training (QAT), and a smaller FFT. | CNN checkpoint, accuracy and cost tables, and a recall–energy Pareto plot. |
| [02B · DS-CNN and Small DenseNet compression](02B_DS_CNN_and_Small_DenseNet_Compression.ipynb) | Compare wide and compact depthwise-separable CNNs, distillation, and QAT, then evaluate full and structurally pruned Small DenseNet variants. | Checkpoints, INT8 ONNX exports, per-seed and split metrics, cost CSVs, and report figures under `humbug_runs/` by default. |
| [02C · TC-ResNet8 noise mixing and compression](02C_TC_ResNet8_Noise_Mixing_and_Compression.ipynb) | Train a temporal CNN using a tuned log-mel frontend and optional noise mixing. Compare INT8 PTQ, QAT, and channel pruning, and analyze recall by species on Test B. | Model checkpoint, split and species metrics, and cost and runtime comparisons. |
| [02D · Baseline, BC-ResNet, and MobileNetV2 compression](02D_Baseline_BC_ResNet_and_MobileNetV2_Compression.ipynb) | Test INT8, structured pruning, magnitude sparsity, distillation, and mixed 4/8-bit weight QAT against the 1 µJ stretch target. | Checkpoints, a `ladder.json` results cache, and comparison tables and plots for measured recall and estimated energy. |
| [03A · MFCC features and classifier comparison](03A_MFCC_Features_and_Classifier_Comparison.ipynb) | Compare MFCC sequence CNNs with logistic and MLP classifiers on MFCC summaries. Inspect confident mistakes on UK lab recordings. | FP32 and INT8 results, ONNX exports, runtime comparisons, and audio and plots for error analysis. |
| [03B · MFCC flux MLP quantization](03B_MFCC_Flux_MLP_Quantization.ipynb) | Compare INT8 PTQ, uniform and mixed-precision PTQ and QAT, and HGQ2 learned precision for the same flux MLP across three seeds. | INT8 ONNX exports, precision and energy estimates, and paired recall comparisons. |
| [04 · SmallDoctor capstone submission](04_SmallDoctor_Capstone_Submission.ipynb) | Summarize the budget, candidates, compression results, and cost versus measured timing. An optional appendix retrains two INT8 MFCC configurations. | Budget and candidate tables, a recall–energy frontier, and optional INT8 MFCC metrics and timing. |

## Reproducing the results

1. To rebuild only the capstone comparison, open notebook 04 in Jupyter with NumPy, pandas, and Matplotlib installed and leave `RERUN_MFCC = False`.
2. To rerun an experiment, start with its setup cell. In Colab the setup prepares the course checkout and installs notebook-specific packages. For local runs, install the scientific Python and PyTorch dependencies used by the selected notebook, including ONNX and ONNX Runtime for INT8 export, and make the course checkout available to the kernel. Run 01, 02A, 02C, and 02D with the course's `capstone/baselines` directory as the kernel working directory. Set `FASTML_REPO` for 02B or `AIMS_FASTML_ROOT` for the MFCC notebooks and the optional capstone appendix to point to an existing course checkout. The compression ladder uses `torch-pruning`. The MFCC precision sweep uses Brevitas, HGQ2, and JAX. [AIMS course repository](https://github.com/SagarA17/aims-fastml-labs)
3. Allow time, disk space, and RAM for the first full data load. The course loader fetches roughly 1.2 GB of prepared arrays and can rebuild from the larger Zenodo audio archives. The setup cells show how to reuse a cache via `FASTML_DATA` or, where supported, Google Drive. The full training audio alone occupies roughly 1.4 GB in memory before feature extraction. [Dataset loader reference](humbug.py)
4. For the optional INT8 MFCC rerun in 04, set `RERUN_MFCC = True` and follow the appendix setup. Each of the two configurations is trained across three seeds.

## Repository structure

| Path | Contents |
| --- | --- |
| Numbered notebooks in the root | Baseline, model and feature experiments, and capstone submission. |
| [humbug.py](humbug.py), [budget.py](budget.py), [tools.py](tools.py), [targets.md](targets.md) | Reference dataset and feature code, budget profiling, training and ONNX helpers, and target definitions. The notebooks import the course packages through their setup cells. |
| [Ranked results CSV](humbug_experiments_ranked_by_recall.csv), [budget frontier plot](HUMBUG_BUDGET_FRONTIER.png) | Ranked measurements, cost estimates, source references, and the energy–recall plot. |
| [report/](report/) | Capstone report PDF, LaTeX sources, bibliography, and figure generation code. |
| [HUMBUG_PRESENTATION.md](HUMBUG_PRESENTATION.md), [mosquito/](mosquito/) | Project narrative, experiment comparisons, interactive walkthrough, and supporting media. |
