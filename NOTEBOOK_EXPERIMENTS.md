# HumBug mosquito detection notebook experiments

This inventory covers eight notebooks in the checkout, including the baseline duplicate. It uses the code and saved cell outputs. Cell numbers count from the top of each notebook. Results are from the saved runs.

## How to read the results

- The task is supervised binary classification of 1.92-second, 8 kHz audio windows. The full HumBugDB split has 45,258 training, 8,053 validation and 5,461 test windows. Test A is Tanzania field audio (3,765 windows). Test B is UK lab audio from Oxford and London (1,696 windows). Validation shares recording environments with training.
- Unless specified, recall means mosquito recall at the course's nominal 1% false-alarm point. The benchmark sets a threshold using the background scores of the split being evaluated, so pooled, A and B recall use separate thresholds. Some runs also report a strict split-local cap or transfer a single threshold from validation. The latter measures how false alarms shift on unseen recordings. PR-AUC is average precision. Where shown, ± is the spread across seeds as reported by the source.
- Energy is estimated in µJ per audio window. Total MACs include the frontend. The Chit 5 budget uses 16 KiB of model weights, 32 KiB of peak model activations, 100 ms at 50 MMAC/s and 4 µJ per window. Several experiments pursue a stricter 1 µJ goal. ONNX Runtime (ORT) timing is a host CPU check. Packed or simulated low-bit results rely on their notebook's assumptions about storage, compute and traffic.
- PTQ is post-training quantization. QAT is quantization-aware training. The shared static ONNX helper exports a quantize/dequantize (QDQ) graph with per-tensor signed INT8 weights and activations. The NumPy audio frontends are outside those exports. The saved experiments here use the MCU protocol.


## Presentation sequence

### 1. Establish the FP32 reference

Start with the original log-mel CNN and the unseen test sites. The reference reached **85.4% validation recall** and **25.0% pooled test recall** at the nominal 1% false-alarm point. That gap establishes why the comparison needs unseen recordings. The other [FP32 reference evaluations](#fp32-reference-evaluations) show what changes in architecture and audio preprocessing achieved before quantized deployment. For example, the wide DS-CNN reached 72.7% pooled FP32 recall with a different network and focused log-mel frontend. That comparison combines architecture and feature changes.

Use FP32 as the starting accuracy reference for matched comparisons. Chit 5 deployment candidates are evaluated with 8-bit weights and activations. The counted MCU limits are 16 KiB of weights, 32 KiB of peak model activations, 100 ms at 50 MMAC/s including the frontend, and 4 µJ per window. The project also compares candidates against a tighter **1 µJ per window** goal.

### 2. Show what each compression technique changed

| Technique | Comparison to show | What the result supports |
|---|---|---|
| **INT8 post-training quantization (PTQ)** | Original CNN, 25.0% FP32 → 24.3% INT8 pooled recall. Wide DS-CNN, 72.7% FP32 → 72.03% INT8. | For these checkpoints, INT8 weights and activations preserved most of the nominal recall and supplied a deployable precision reference. |
| **Quantization-aware training (QAT)** | Wide DS-CNN, 72.67% after matched fine-tuning and PTQ vs. 72.48% after INT8 QAT, both at 0.696 µJ. The pruned DenseNet pilot reached 78.71% after QAT vs. 72.57% with same-start PTQ. | QAT results depend on the model and training schedule. The wide comparison controls for extra training. The DenseNet pilot includes three extra QAT epochs and uses one seed. |
| **Structured channel pruning** | MobileNetV2 at INT8, full → 60% parameter target. Total MACs fell from 931,056 to 694,930, estimated energy from 2.63 to 1.52 µJ, and pooled recall from 74.3% to 71.3%. | Physically removing channels reduced compute and model storage with ordinary INT8 kernels. |
| **Knowledge distillation** | Compact DS-CNN, supervised INT8 PTQ → distilled INT8 PTQ. Pooled recall rose from 67.29% to 70.79% at the same 0.406 µJ estimate, 1,478 weight bytes, and 589,644 total MACs. | A wider teacher improved nominal recall at the student's existing size. The teacher's cost belongs to training. |
| **Packed weights below 8 bits** | At the same pruned MobileNetV2 shape, the mixed 4/8-bit QAT variant reached 74.0% pooled recall at 0.96 projected µJ. The MAC count remained 694,930. | The energy projection attributes the further reduction to packed weight reads. Recall was evaluated through ORT INT8. The training schedule and quantization settings also changed. |

### 3. Close with the MCU candidates

The current [quantized deployment ranking](#budget-passing-8-bit-and-lower-results-by-pooled-recall) keeps the counted fit, estimated energy and timing evidence visible. Pruned DenseNet with INT8 QAT leads on nominal pooled recall at **78.71% and 0.458 estimated µJ per window** in a single-seed run. For the deployment discussion, show the same model with a threshold carried from validation into test. At that operating point, the same-start PTQ run reached **54.35% recall at 0.159% false alarms**, and QAT reached **51.15% recall at 0.095% false alarms**. The MCU energy figures are counted estimates, and QNNPACK and ORT timings are host checks.

## 1. Baseline log-mel CNN

[humbug_baseline.ipynb](humbug_baseline.ipynb) · Cells 4–14 for data exploration and 17–30 for the trained model.

- **Approach and preprocessing.** Explores waveforms, loudness, energy bands and representative audio before training a compact CNN. Converts PCM to float and uses centered, zero-padded Hann frames, a 2,048-point FFT, 512-sample hop, 128 mel bands and 30 frames. Mel power is converted to dB, clipped to an 80 dB dynamic range and standardized per window. Input is `1 × 128 × 30`.
- **Architecture and training.** Three stride-2, 3 × 3 Conv2d + ReLU stages with channels 8 → 16 → 32, followed by global average pooling and a two-logit linear head. The full run uses 10 epochs, Adam with cosine decay, cross-entropy, batch 128 and learning rate 0.003. It uses the unaugmented splits.
- **Quantization and results.** Static ONNX INT8 PTQ uses 512 randomly sampled training windows. FP32 validation recall / PR-AUC is 0.854 / 0.986 and pooled test is 0.250 / 0.803. INT8 test is **0.243 / 0.802**, with A at **0.205 / 0.792** and B at **0.456 / 0.807**.
- **Cost.** 5,954 model weight bytes, 11,776 peak activation bytes and 1,591,438 total MACs, including 932,430 for log-mel. Estimated energy is 1.358 µJ. Counted latency is 31.83 ms at 50 MMAC/s or 15.91 ms at the 100 MMAC/s assumed in its final report. Host model median / p99 is 88 / 164 µs and the NumPy frontend is 3,152 / 7,388 µs.

## 2. Baseline duplicate

[humbug_baseline (1).ipynb](humbug_baseline%20%281%29.ipynb) · Byte-for-byte copy of the baseline, with identical preprocessing, architecture, training, INT8 calibration and saved results. It represents the same run.

## 3. Band-limited baseline and CNN compression

[humbug_baseline_improved.ipynb](humbug_baseline_improved.ipynb) · Cells 16–26 for the improved CNN and 27–37 for compression.

- **Approach and preprocessing.** Keeps the baseline CNN topology and changes the training signal. Removes waveform DC, applies a 180–3,000 Hz mel filterbank before log compression and standardizes each window. The main frontend uses FFT 1,024, 40 mel bands, hop 512 and 30 frames. Training rolls the features in time and mixes background power spectra into about half the positive examples at −3 to +15 dB SNR.
- **Training and compression.** The saved comparisons use one run per configuration. The standard recipe is 12 epochs of Adam with cosine decay, batch 128 and learning rate 0.003. L1 filter pruning physically retains 75%, 50% or 25% of the convolution channels and fine-tunes for six epochs. The notebook also trains a 4 → 8 → 16 model from scratch, distills both widths from a 16 → 32 → 64 BN CNN teacher (equal hard and soft losses, temperature 3), and retrains the full-width CNN with a 512-point FFT and 32 mel bands.
- **Quantization.** Each configuration is evaluated through static ORT INT8 PTQ using the first 512 training feature windows. The QAT run simulates symmetric 8-bit weights, input and ReLU activations during training with a straight-through estimator, then passes the underlying network through the same PTQ export.

| Configuration | FP32 recall | INT8 recall | INT8 PR-AUC | INT8 A / B recall | Total MACs | µJ |
|---|---:|---:|---:|---:|---:|---:|
| Original baseline (copied result) | 0.250 | 0.243 | 0.802 | 0.205 / 0.456 | 1,591,438 | 1.36 |
| 40-band CNN + SNR mixing | 0.617 | 0.617 | 0.915 | 0.705 / 0.331 | 629,974 | 1.11 |
| Keep 75% of filters | 0.582 | 0.582 | 0.918 | 0.660 / 0.353 | 543,918 | 0.68 |
| Keep 50% of filters | 0.541 | 0.551 | 0.923 | 0.632 / 0.345 | 480,902 | 0.36 |
| Keep 25% of filters | 0.230 | 0.224 | 0.871 | 0.217 / 0.300 | 440,926 | 0.17 |
| Half-width from scratch | 0.593 | 0.597 | 0.919 | 0.694 / 0.366 | 480,902 | 0.36 |
| Full-width distilled | 0.599 | 0.598 | 0.923 | 0.685 / 0.381 | 629,974 | 1.11 |
| Half-width distilled | 0.505 | 0.500 | 0.896 | 0.574 / 0.280 | 480,902 | 0.36 |
| Full-width QAT8 + PTQ export | 0.617 | 0.612 | 0.928 | 0.696 / 0.344 | 629,974 | 1.11 |
| 512 FFT / 32 mel, full width | 0.721 | 0.722 | 0.907 | 0.864 / 0.293 | 362,470 | 1.05 |

The 32-band model leads on pooled and Tanzania recall in this notebook. Half-width training from scratch gives the best pooled recall under 1 µJ and leads the same-width pruned and distilled models.

## 4. Depthwise-separable CNN and Small DenseNet

[humbug_baseline_dnsen_dsc.ipynb](humbug_baseline_dnsen_dsc.ipynb) · Cells 18–31 for the initial baseline rerun, 33–49 for DS-CNN, 50–62 for distillation and QAT, and 63–72 for DenseNet.

- **Preprocessing and controls.** The opening baseline rerun gets 0.180 FP32 and 0.176 INT8 pooled recall. The later three-seed baseline rerun gets 0.268 FP32 and 0.267 INT8. The new models use focused log-mel with FFT 1,024, 48 mel bands from 160–3,200 Hz, hop 512, 30 Hann frames, 80 dB clipping and per-window standardization. This costs 426,420 frontend MACs. The supervised runs use seeds 0–2, 10 epochs, batch 128 and learning rate 0.003.
- **DS-CNN.** One strided 5 × 3 convolution followed by three pairs of depthwise and pointwise convolutions, with BN and ReLU, max pooling and a two-logit linear head. Wide channels are 12 → 20 → 28 → 32 and compact channels are 8 → 12 → 16 → 24. BN is folded for export and static INT8 PTQ uses 512 seed-sampled training windows. FP32 pooled recall is 0.727 wide and 0.674 compact.
- **DS-CNN compression.** The compact student distills from a same-seed wide FP32 teacher for 10 epochs with equal weights on cross-entropy and KL divergence at temperature 3, followed by INT8 PTQ. Wide QAT fine-tunes for three epochs at 0.0003 on fixed INT8 grids taken from the PTQ graph. The notebook checks exported integer convolution and classification kernels and verifies fake-quantized output parity within one output step in the saved runs. The wide fine-tuned PTQ control uses the same starting checkpoint and schedule.
- **DenseNet.** An 8-channel stem feeds two dense blocks of three and two layers, each adding four channels. An average-pool/1 × 1 transition outputs 12 channels and a global average pool feeds the classifier. L2-ranked structured pruning keeps two new channels per layer, slices dependent inputs and fine-tunes for three epochs. Both sizes use static signed INT8 ONNX QOperator export with 512 training calibration windows. The notebook verifies seven integer convolutions and five integer concatenations and counts concatenation traffic.

| INT8 configuration | Pooled recall | PR-AUC | A / B recall | Total MACs | Model weight bytes | µJ |
|---|---:|---:|---:|---:|---:|---:|
| Wide DS-CNN PTQ | 72.03% ± 1.55 | 0.9249 | 84.42% / 35.78% | 747,732 | 2,954 | 0.696 |
| Compact DS-CNN PTQ | 67.29% ± 0.70 | 0.9054 | 78.24% / 35.56% | 589,644 | 1,478 | 0.406 |
| Distilled compact DS-CNN + PTQ | 70.79% ± 0.57 | 0.9143 | 83.91% / 32.46% | 589,644 | 1,478 | 0.406 |
| Wide fine-tuned PTQ | 72.67% ± 1.00 | 0.9253 | 84.25% / 35.34% | 747,732 | 2,954 | 0.696 |
| Wide QAT | 72.48% ± 0.95 | 0.9250 | 84.29% / 34.80% | 747,732 | 2,954 | 0.696 |
| Small DenseNet | 73.16% | 0.9499 | 82.22% / 44.63% | 1,041,052 | 2,746 | 0.777 |
| Pruned DenseNet | 60.51% | 0.9360 | 66.53% / 46.36% | 717,476 | 1,360 | 0.458 |

Distillation adds 3.50 percentage points of nominal pooled recall at the compact model's cost. At the fixed validation cutoff, distilled recall is 50.32% at 0.14% false alarms and compact PTQ gives 53.76% at 0.25%. DenseNet pruning cuts energy by 41% and costs **12.65** points of nominal pooled recall per the saved results table. Its prose reports a different drop of 15.81 points. At the fixed cutoff, full and pruned DenseNet report 43.23% recall at 0.06% false alarms and 46.56% at 0.60%, respectively.

## 5. TC-ResNet8 with noise mixing and channel pruning

[humbug_tcresnet.ipynb](humbug_tcresnet.ipynb) · Cells 3–12 for training and 14–19 for quantization, pruning and timing.

- **Preprocessing.** The saved configuration uses FFT 512, 40 mel bands from 200–4,000 Hz, hop 512, 30 frames and 80 dB clipping with per-window standardization. It mixes raw background waveforms into positives with probability 0.5 and gain 0.2–1.0, then uses circular time shifts, up to ±2 mel-band shifts and SpecAugment time/frequency masks in training. The notebook describes earlier experiment-held-out tuning of the frontend and mixing recipe. Its tuning notes report grouped training-only CV recall / PR-AUC of 0.601 / 0.714 for the selected raw mixing recipe and 0.610 / 0.716 after frontend tuning. The optional grouped three-fold code evaluates the configured recipe, and `RUN_CV` was false in the saved run.
- **Architecture and training.** Treats mel bands as channels in a temporal Conv1d network with a stem and three residual blocks with widths 8 → 12 → 16 → 20, kernel 9 in the blocks and stride-2 downsampling. The head is temporal global average pooling, dropout and a two-logit linear layer. Uses AdamW, OneCycle, class weighting and 0.05 label smoothing. The saved CPU run uses eight epochs, batch 256 and three seeds. FP32 pooled recall is 0.700 ± 0.051. Seed 1 was selected by median **test** recall (0.721 FP32).
- **Quantization and pruning.** The notebook selects 1,024 class-balanced training windows for ORT PTQ and passes them to the shared helper. The repository copy of that helper defaults to consuming the first 512, so the calibration actually consumed depends on the course checkout. The code puts the positive windows first. PyTorch QNNPACK INT8 QAT fuses convolution and BN and fine-tunes the selected run for six epochs. Structured L1 pruning physically retains 75%, 50% or 35% of channels with a four-channel floor, then fine-tunes for eight epochs and evaluates INT8 PTQ.

| Configuration | INT8 recall | PR-AUC | A / B recall | Model weight bytes | µJ |
|---|---:|---:|---:|---:|---:|
| Full PTQ | 0.716 | 0.956 | 0.864 / 0.313 | 14,586 | 2.41 |
| Full QNNPACK QAT | 0.740 | 0.958 | 0.893 / 0.319 | — | — |
| Keep 75%, widths 6/9/12/15 | 0.711 | 0.956 | 0.849 / 0.344 | 8,450 | 1.42 |
| Keep 50%, widths 4/6/8/10 | 0.630 | 0.947 | 0.786 / 0.210 | 3,974 | 0.69 |
| Keep 35%, widths 4/4/6/7 | 0.602 | 0.940 | 0.751 / 0.200 | 2,335 | 0.43 |

Full PTQ costs 325,722 total MACs (202,050 frontend), 6.51 estimated MCU ms and 160 µs host model p99. At the Test B cutoff, saved PTQ detects 66.2%, 88.4% and 96.7% of the three Anopheles groups and 8.9% of Culex. The notebook's closing comparison quotes different TC-ResNet figures. This table uses cells 14–19.

## 6. Baseline CNN, BC-ResNet and MobileNetV2 compression ladder

[humbug_Salim_run.ipynb](humbug_Salim_run.ipynb) · Cells 6–9 for features and models, 10–12 for compression and 14–17 for results.

- **Preprocessing and models.** The baseline keeps the original 128-band, FFT 2,048 log-mel and three strided convolutions. BC-ResNet-1.25 and MobileNetV2 width 1.0 use FFT 1,024, 40 mel bands starting at 150 Hz, hop 512, 30 frames and standardization. BC-ResNet uses broadcast residual blocks with separate depthwise frequency/time operations and sub-spectral normalization. MobileNetV2 uses an 8-channel stem, inverted residual stages with 8/12/16/24 outputs and expansion factors 1/3/3/3, then a 48-channel head, global pooling and two logits.
- **Training.** Three seeds per configuration. The baseline uses 10 epochs of Adam. The other two use eight epochs of AdamW and OneCycle, class-weighted cross-entropy with label smoothing, time and frequency shifts and SpecAugment masking. Optional pitch scaling and noise mixing are disabled by the training preset. The saved ladder uses cached runs.
- **Compression and quantization.** Static signed ONNX INT8 PTQ uses 512 training windows. The ladder adds global 75% magnitude sparsity with masked fine-tuning, or dependency-aware L1 channel pruning in stages targeting 60%, 40% and 25% of initial parameters. Either full-width or channel-pruned models can receive three epochs of per-channel 4-bit weight QAT, with first and last layers at 8 bits. Compression fine-tuning uses the same-seed unpruned teacher (equal hard and soft losses, temperature 2). QAT weights are baked and evaluated via ONNX INT8, with per-channel PTQ on those variants. The cost assumes packed low-bit weights, or one index byte per kept sparse weight with dense MACs.

Each ladder entry shows pooled recall and estimated µJ per window from the saved table.

| Method | Baseline CNN | BC-ResNet-1.25 | MobileNetV2 |
|---|---:|---:|---:|
| INT8 PTQ | 0.339 / 1.36 | 0.706 / 2.59 | 0.743 / 2.63 |
| QAT4 | 0.346 / 0.90 | 0.707 / 1.88 | 0.742 / 1.59 |
| 75% magnitude sparsity | 0.350 / 0.89 | 0.642 / 1.83 | 0.678 / 1.58 |
| Prune 60% target retained | 0.369 / 0.88 | 0.647 / 1.57 | 0.713 / 1.52 |
| Prune 60% target + QAT4 | 0.384 / 0.62 | 0.678 / 1.19 | 0.740 / 0.96 |
| Prune 40% target retained | 0.361 / 0.68 | 0.643 / 1.14 | 0.709 / 1.15 |
| Prune 40% target + QAT4 | 0.345 / 0.50 | 0.678 / 0.89 | 0.730 / 0.75 |
| Prune 25% target retained | 0.138 / 0.46 | 0.590 / 0.68 | 0.620 / 0.67 |
| Prune 25% target + QAT4 | 0.251 / 0.37 | 0.614 / 0.55 | 0.648 / 0.46 |

MobileNetV2 at the 60% target + QAT4 leads under 1 µJ with 0.740 ± 0.020 recall, 0.934 PR-AUC, A/B recall of 0.864/0.402, 4,607 projected weight bytes and about 14 counted MCU ms. The 40% target + QAT4 gives 0.730 ± 0.039 at 0.75 µJ. BC-ResNet at its 40% target + QAT4 reaches 0.678 ± 0.026 pooled and 0.440 UK recall at 0.89 µJ.

## 7. MFCC features and lightweight classifiers

[humbug_mfcc_experiments.ipynb](humbug_mfcc_experiments.ipynb) · Cells 19–30 for features, models, accuracy and timing, and 32–40 for error analysis.

- **Preprocessing.** Uses the baseline's standardized log-mel frontend. Applies an orthonormal DCT-II along the mel axis and keeps 20 coefficients per frame. CNNs receive the full coefficient-by-time matrix. Logistic regression and the MLPs receive 20 flux values, one mean absolute frame-to-frame change per coefficient.
- **Training and quantization.** All six models use 10 epochs of Adam, cosine decay and cross-entropy, batch 128, learning rate 0.003, and seeds 0–2. Static ONNX QDQ INT8 PTQ calibrates every seed and model on the same 512 training windows. Host batch-1 measurements separate features, model and end-to-end latency.

| Model | Architecture | FP32 recall | INT8 recall | INT8 PR-AUC | INT8 A / B recall | µJ |
|---|---|---:|---:|---:|---:|---:|
| Log-mel 2D CNN | Baseline | 0.294 | 0.295 ± 0.061 | 0.819 | 0.225 / 0.453 | 1.358 |
| MFCC 2D CNN | Baseline CNN on 1 × 20 × 30 | 0.202 | 0.201 ± 0.201 | 0.545 | 0.178 / 0.300 | 1.217 |
| MFCC 1D CNN | Three stride-2 temporal convs, widths 8/16/32, global pool and linear head | 0.309 | 0.308 ± 0.077 | 0.702 | 0.330 / 0.289 | 0.641 |
| MFCC flux logistic | 20 → 2 linear classifier | 0.273 | 0.275 ± 0.007 | 0.771 | 0.373 / 0.010 | 0.239 |
| MFCC flux MLP, two layers | 20 → 32 → 2, ReLU hidden layer | 0.348 | 0.346 ± 0.004 | 0.827 | 0.453 / 0.040 | 0.351 |
| MFCC flux MLP, three layers | 20 → 32 → 16 → 2, ReLU hidden layers | 0.340 | 0.340 ± 0.013 | 0.828 | 0.444 / 0.043 | 0.430 |

The two-layer MLP has 738 parameters and 704 model MACs, but 1,011,094 total MAC-equivalents with preprocessing. Its host model median is 3.2 µs versus 26.4 µs for the baseline, with roughly 0.55 ms of frontend time for each. Seed-0 error analysis compares training with Oxford and London using confusion matrices, score and spectrum distributions, and the most confident mistakes. At the validation cutoff, the MLP detects 24 of 186 London positives and 21 of 428 Oxford positives. The baseline detects 178 and 25, respectively. The MLP's pooled UK recall is 7.3% at 2.22% false alarms with that cutoff and 3.9% at the strict UK-local cap.

## 8. Fixed and learned precision for the MFCC flux MLP

[humbug_flux_quantization.ipynb](humbug_flux_quantization.ipynb) · Cells 4–7 for features, precision and training, and 9–10 for results.

- **Controlled design.** Uses the 20 → 32 → 2 MLP and flux from the baseline 2,048 FFT / 128 mel frontend. Each of seeds 0–2 has a 10-epoch FP32 run, a 512-window calibrated ORT INT8 control and a five-epoch FP32 fine-tuning control. Brevitas applies calibrated PTQ and five further QAT epochs at an initial learning rate of 0.001. Widths apply to both weights and inputs of each dense layer, with wider biases.
- **Learned precision.** HGQ2 initializes two Keras QDense layers from the same FP32 model and fine-tunes via JAX for five epochs, applying EBOP penalties of 10⁻⁷ and 3 × 10⁻⁶ to learn bit widths. Its arithmetic and packed-memory costs are projections.

| Precision | Pooled recall, PTQ → QAT where paired | Pooled PR-AUC, PTQ → QAT where paired | Projected µJ |
|---|---:|---:|---:|
| FP32 reference / FP32 fine-tuned | 0.348 / 0.348 | 0.828 / 0.828 | — |
| ONNX static INT8 | 0.346 | 0.827 | 0.351 |
| Uniform 8-bit | 0.341 → 0.340 | 0.826 → 0.827 | 0.356 |
| Uniform 6-bit | 0.330 → 0.333 | 0.811 → 0.818 | 0.325 |
| Uniform 4-bit | 0.071 → 0.105 | 0.683 → 0.686 | 0.297 |
| Mixed 8-bit first / 4-bit second | 0.343 → 0.337 | 0.824 → 0.825 | 0.351 |
| Mixed 4-bit first / 8-bit second | 0.077 → 0.115 | 0.682 → 0.696 | 0.302 |
| HGQ2, β = 10⁻⁷ | 0.343 | 0.826 | 0.346 |
| HGQ2, β = 3 × 10⁻⁶ | 0.337 | 0.825 | 0.342 |

The first dense layer is sensitive to four bits. With the stronger HGQ2 penalty, layers 1 and 2 average 7.36 and 7.62 weight bits and 5.55 and 3.94 input bits, respectively. This cuts classifier bit operations from 45,056 to about 28,038 with a paired pooled recall change of −0.89 ± 0.33 points. The unchanged frontend sets a roughly 0.232 µJ arithmetic floor, and UK recall stays around 4% for the higher-recall variants.

## 9. Consolidated experiment results

The tables cover every model and evaluation variant with a saved benchmark result in the included notebooks. Source numbers refer to the sections above. The exact baseline duplicate and the baseline row copied into the band-limited study share the original baseline's entries. Independent baseline reruns have their own rows. The reference and INT8 flux scores in sections 7 and 8 agree at the reported precision and appear under both notebooks for traceability. Wide and compact DS-CNN PTQ rows carry the more precise test metrics from the compression comparison.

Benchmark recall and PR-AUC use the 0–1 scale. Fixed-cutoff results are percentages. Pooled and site recall use the nominal split-local 1% false-alarm threshold. Strict recall is pooled recall at a strict split-local 1% cap. The fixed-cutoff column shows pooled test recall / false alarms using the threshold chosen on validation. A dash means the comparable value is unavailable in the saved outputs or is inapplicable to that evaluation. Seed spread is shown where available. The DenseNet spread is calculated from the saved per-seed values, and the three-seed baseline rerun's fixed-cutoff values are averages of its printed seed results.

MACs are per window and include feature extraction. For low-bit MLP variants, the MAC column describes the workload and the energy estimate accounts for precision. Model bytes follow each notebook's counting convention, including packed or sparse storage projections where applicable. Energy figures are estimates. CPU timing, per-site PR-AUC, alternate false-alarm rates, and finer-grained site or species diagnostics remain in the source notebooks referenced above.

### FP32 reference evaluations

These 26 rows establish model and checkpoint performance for the compression comparisons. The row labeled FP32 weights after QAT evaluates the trained weights at floating-point precision. The MCU ranking begins with the quantized evaluations in Section 12.

| Source | Model and configuration | Evaluation | Seeds | Val recall | Pooled recall | Pooled PR-AUC | Tanzania recall | UK recall | Strict pooled recall | Fixed cutoff recall / FA | Total MACs | Model weight bytes | Est. µJ/window |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Baseline CNN | FP32 | 1 | 0.854 | 0.250 | 0.803 | — | — | — | — | 1,591,438 | — | — |
| 3 | 32-band baseline, FFT 512 | FP32 | 1 | 0.830 | 0.721 | 0.907 | — | — | — | — | 362,470 | — | — |
| 3 | Baseline, 25% of filters kept | FP32 | 1 | 0.736 | 0.230 | 0.873 | — | — | — | — | 440,926 | — | — |
| 3 | Half-width baseline from scratch | FP32 | 1 | 0.774 | 0.593 | 0.919 | — | — | — | — | 480,902 | — | — |
| 3 | Baseline, 50% of filters kept | FP32 | 1 | 0.815 | 0.541 | 0.921 | — | — | — | — | 480,902 | — | — |
| 3 | Half-width distilled baseline | FP32 | 1 | 0.777 | 0.505 | 0.898 | — | — | — | — | 480,902 | — | — |
| 3 | Baseline, 75% of filters kept | FP32 | 1 | 0.794 | 0.582 | 0.919 | — | — | — | — | 543,918 | — | — |
| 3 | Full-width distilled baseline | FP32 | 1 | 0.794 | 0.599 | 0.924 | — | — | — | — | 629,974 | — | — |
| 3 | 40-band baseline + SNR mixing | FP32 | 1 | 0.790 | 0.617 | 0.916 | — | — | — | — | 629,974 | — | — |
| 3 | 40-band baseline + QAT8 | FP32 weights after QAT | 1 | 0.798 | 0.617 | 0.930 | — | — | — | — | 629,974 | — | — |
| 4 | Opening baseline rerun | FP32 | 1 | 0.845 | 0.180 | 0.771 | — | — | — | — | 1,591,438 | — | — |
| 4 | Three-seed baseline rerun | FP32 | 3 | 0.844 | 0.268 | 0.811 | 0.207 | 0.455 | — | — | 1,591,438 | — | — |
| 4 | Wide DS-CNN | FP32 | 3 | 0.866 | 0.727 | 0.925 | 0.849 | 0.353 | — | — | 747,732 | — | — |
| 4 | Compact DS-CNN | FP32 | 3 | 0.857 | 0.674 | 0.907 | 0.791 | 0.360 | — | — | 589,644 | — | — |
| 5 | TC-ResNet8, seed 0 | FP32 | 1 | 0.575 | 0.748 | 0.957 | 0.897 | 0.360 | — | — | 325,722 | — | — |
| 5 | TC-ResNet8, seed 1 (median test recall) | FP32 | 1 | 0.710 | 0.721 | 0.956 | 0.869 | 0.319 | — | — | 325,722 | — | — |
| 5 | TC-ResNet8, seed 2 | FP32 | 1 | 0.741 | 0.630 | 0.942 | 0.748 | 0.305 | — | — | 325,722 | — | — |
| 5 | TC-ResNet8, three-seed summary | FP32 | 3 | 0.675 | 0.700 ± 0.051 | 0.952 | 0.838 | 0.328 | — | — | 325,722 | — | — |
| 7 | Log-mel 2D CNN | FP32 | 3 | 0.841 | 0.294 ± 0.065 | 0.819 ± 0.017 | 0.229 | 0.455 | 0.292 | — | 1,591,438 | — | — |
| 7 | MFCC 2D CNN | FP32 | 3 | 0.839 | 0.202 ± 0.207 | 0.540 ± 0.225 | 0.181 | 0.300 | 0.202 | — | 1,121,470 | — | — |
| 7 | MFCC 1D CNN | FP32 | 3 | 0.844 | 0.309 ± 0.071 | 0.705 ± 0.074 | 0.332 | 0.288 | 0.308 | — | 1,025,710 | — | — |
| 7 | MFCC flux logistic | FP32 | 3 | 0.156 | 0.273 ± 0.003 | 0.771 ± 0.001 | 0.381 | 0.008 | 0.272 | — | 1,010,430 | — | — |
| 7 | MFCC flux MLP (2 layers) | FP32 | 3 | 0.295 | 0.348 ± 0.009 | 0.828 ± 0.001 | 0.453 | 0.040 | 0.347 | — | 1,011,094 | — | — |
| 7 | MFCC flux MLP (3 layers) | FP32 | 3 | 0.303 | 0.340 ± 0.016 | 0.829 ± 0.001 | 0.447 | 0.041 | 0.337 | — | 1,011,574 | — | — |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | FP32 reference | 3 | 0.295 | 0.348 ± 0.009 | 0.828 ± 0.001 | 0.453 | 0.040 | 0.347 | 42.6% / 2.2% | 1,011,094 | — | — |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | FP32 fine-tuned | 3 | 0.297 | 0.348 ± 0.010 | 0.828 ± 0.001 | 0.452 | 0.040 | 0.345 | 42.7% / 2.2% | 1,011,094 | — | — |

### Quantized evaluations from the original notebooks

These 70 rows include the original INT8, mixed-precision and simulated low-bit notebook runs. The follow-up QAT experiments are recorded in Section 15.

| Source | Model and configuration | Evaluation | Seeds | Val recall | Pooled recall | Pooled PR-AUC | Tanzania recall | UK recall | Strict pooled recall | Fixed cutoff recall / FA | Total MACs | Model weight bytes | Est. µJ/window |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Baseline CNN | INT8 PTQ | 1 | — | 0.243 | 0.802 | 0.205 | 0.456 | — | — | 1,591,438 | 5,954 | 1.358 |
| 3 | 32-band baseline, FFT 512 | INT8 PTQ | 1 | — | 0.722 | 0.907 | 0.864 | 0.293 | — | — | 362,470 | 5,954 | 1.05 |
| 3 | Baseline, 25% of filters kept | INT8 PTQ | 1 | — | 0.224 | 0.871 | 0.217 | 0.300 | — | — | 440,926 | 410 | 0.17 |
| 3 | Half-width baseline from scratch | INT8 PTQ | 1 | — | 0.597 | 0.919 | 0.694 | 0.366 | — | — | 480,902 | 1,538 | 0.36 |
| 3 | Baseline, 50% of filters kept | INT8 PTQ | 1 | — | 0.551 | 0.923 | 0.632 | 0.345 | — | — | 480,902 | 1,538 | 0.36 |
| 3 | Half-width distilled baseline | INT8 PTQ | 1 | — | 0.500 | 0.896 | 0.574 | 0.280 | — | — | 480,902 | 1,538 | 0.36 |
| 3 | Baseline, 75% of filters kept | INT8 PTQ | 1 | — | 0.582 | 0.918 | 0.660 | 0.353 | — | — | 543,918 | 3,386 | 0.68 |
| 3 | Full-width distilled baseline | INT8 PTQ | 1 | — | 0.598 | 0.923 | 0.685 | 0.381 | — | — | 629,974 | 5,954 | 1.11 |
| 3 | 40-band baseline + SNR mixing | INT8 PTQ | 1 | — | 0.617 | 0.915 | 0.705 | 0.331 | — | — | 629,974 | 5,954 | 1.11 |
| 3 | 40-band baseline + QAT8 | INT8 PTQ after QAT | 1 | — | 0.612 | 0.928 | 0.696 | 0.344 | — | — | 629,974 | 5,954 | 1.11 |
| 4 | Opening baseline rerun | INT8 PTQ | 1 | — | 0.176 | 0.770 | 0.129 | 0.454 | — | — | 1,591,438 | 5,954 | 1.358 |
| 4 | Three-seed baseline rerun | INT8 PTQ | 3 | 0.826 | 0.267 ± 0.075 | 0.809 | 0.202 | 0.455 | — | 27.50% / 1.20% | 1,591,438 | 5,954 | 1.358 |
| 4 | Wide DS-CNN | INT8 PTQ | 3 | 0.865 | 0.7203 ± 0.0155 | 0.9249 | 0.8442 | 0.3578 | — | 53.01% / 0.22% | 747,732 | 2,954 | 0.696 |
| 4 | Compact DS-CNN | INT8 PTQ | 3 | 0.856 | 0.6729 ± 0.0070 | 0.9054 | 0.7824 | 0.3556 | — | 53.76% / 0.25% | 589,644 | 1,478 | 0.406 |
| 4 | Distilled compact DS-CNN | INT8 PTQ | 3 | — | 0.7079 ± 0.0057 | 0.9143 | 0.8391 | 0.3246 | — | 50.32% / 0.14% | 589,644 | 1,478 | 0.406 |
| 4 | Fine-tuned wide DS-CNN | INT8 PTQ | 3 | — | 0.7267 ± 0.0100 | 0.9253 | 0.8425 | 0.3534 | — | 53.21% / 0.24% | 747,732 | 2,954 | 0.696 |
| 4 | Wide DS-CNN | Fixed-grid INT8 QAT export | 3 | — | 0.7248 ± 0.0095 | 0.9250 | 0.8429 | 0.3480 | — | 52.96% / 0.24% | 747,732 | 2,954 | 0.696 |
| 4 | Small DenseNet | INT8 QOperator PTQ | 3 | — | 0.7316 ± 0.0278 | 0.9499 | 0.8222 | 0.4463 | — | 43.23% / 0.06% | 1,041,052 | 2,746 | 0.777 |
| 4 | Pruned DenseNet | INT8 QOperator PTQ | 3 | — | 0.6051 ± 0.1141 | 0.9360 | 0.6653 | 0.4636 | — | 46.56% / 0.60% | 717,476 | 1,360 | 0.458 |
| 5 | TC-ResNet8, selected seed 1 | INT8 PTQ | 1 | — | 0.716 | 0.956 | 0.864 | 0.313 | — | — | 325,722 | 14,586 | 2.414 |
| 5 | TC-ResNet8, fine-tuned from seed 1 | QNNPACK INT8 QAT | 1 | — | 0.740 | 0.958 | 0.893 | 0.319 | — | — | 325,722 | — | — |
| 5 | TC-ResNet8, 75% of channels kept | INT8 PTQ | 1 | — | 0.711 | 0.956 | 0.849 | 0.344 | — | — | 277,023 | 8,450 | 1.42 |
| 5 | TC-ResNet8, 50% of channels kept | INT8 PTQ | 1 | — | 0.630 | 0.947 | 0.786 | 0.210 | — | — | 240,178 | 3,974 | 0.69 |
| 5 | TC-ResNet8, 35% of channels kept | INT8 PTQ | 1 | — | 0.602 | 0.940 | 0.751 | 0.200 | — | — | 228,980 | 2,335 | 0.43 |
| 6 | Baseline CNN, Uncompressed | INT8 PTQ | 3 | — | 0.339 ± 0.026 | 0.828 | 0.291 | 0.441 | — | — | 1,591,438 | 5,954 | 1.36 |
| 6 | Baseline CNN, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.346 ± 0.030 | 0.827 | 0.304 | 0.448 | — | — | 1,591,438 | 3,074 | 0.90 |
| 6 | Baseline CNN, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 3 | — | 0.350 ± 0.015 | 0.816 | 0.302 | 0.425 | — | — | 1,591,438 | 3,006 | 0.89 |
| 6 | Baseline CNN, 60% parameter target | INT8 PTQ | 3 | — | 0.369 ± 0.043 | 0.827 | 0.339 | 0.438 | — | — | — | 3,386 | 0.88 |
| 6 | Baseline CNN, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.384 ± 0.040 | 0.837 | 0.356 | 0.437 | — | — | — | 1,766 | 0.62 |
| 6 | Baseline CNN, 40% parameter target | INT8 PTQ | 3 | — | 0.361 ± 0.027 | 0.829 | 0.342 | 0.435 | — | — | — | 2,372 | 0.68 |
| 6 | Baseline CNN, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.345 ± 0.043 | 0.825 | 0.312 | 0.433 | — | — | — | 1,247 | 0.50 |
| 6 | Baseline CNN, 25% parameter target | INT8 PTQ | 3 | — | 0.138 ± 0.027 | 0.719 | 0.098 | 0.419 | — | — | — | 1,218 | 0.46 |
| 6 | Baseline CNN, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.251 ± 0.046 | 0.772 | 0.221 | 0.435 | — | — | — | 651 | 0.37 |
| 6 | BC-ResNet-1.25, Uncompressed | INT8 PTQ | 3 | — | 0.706 ± 0.002 | 0.944 | 0.784 | 0.459 | — | — | ≈1,460,000 | 12,507 | 2.59 |
| 6 | BC-ResNet-1.25, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.707 ± 0.013 | 0.944 | 0.794 | 0.463 | — | — | ≈1,460,000 | 8,055 | 1.88 |
| 6 | BC-ResNet-1.25, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 3 | — | 0.642 ± 0.037 | 0.923 | 0.722 | 0.439 | — | — | ≈1,460,000 | 7,764 | 1.83 |
| 6 | BC-ResNet-1.25, 60% parameter target | INT8 PTQ | 3 | — | 0.647 ± 0.026 | 0.932 | 0.716 | 0.471 | — | — | — | 7,310 | 1.57 |
| 6 | BC-ResNet-1.25, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.678 ± 0.024 | 0.935 | 0.760 | 0.459 | — | — | — | 4,909 | 1.19 |
| 6 | BC-ResNet-1.25, 40% parameter target | INT8 PTQ | 3 | — | 0.643 ± 0.034 | 0.923 | 0.726 | 0.452 | — | — | — | 5,115 | 1.14 |
| 6 | BC-ResNet-1.25, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.678 ± 0.026 | 0.930 | 0.769 | 0.440 | — | — | — | 3,534 | 0.89 |
| 6 | BC-ResNet-1.25, 25% parameter target | INT8 PTQ | 3 | — | 0.590 ± 0.029 | 0.914 | 0.633 | 0.461 | — | — | — | 2,774 | 0.68 |
| 6 | BC-ResNet-1.25, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.614 ± 0.007 | 0.922 | 0.681 | 0.467 | — | — | — | 2,006 | 0.55 |
| 6 | MobileNetV2, Uncompressed | INT8 PTQ | 3 | — | 0.743 ± 0.019 | 0.933 | 0.863 | 0.410 | — | — | ≈930,000 | 14,506 | 2.63 |
| 6 | MobileNetV2, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.742 ± 0.020 | 0.933 | 0.868 | 0.395 | — | — | ≈930,000 | 8,042 | 1.59 |
| 6 | MobileNetV2, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 3 | — | 0.678 ± 0.031 | 0.923 | 0.765 | 0.457 | — | — | ≈930,000 | 7,958 | 1.58 |
| 6 | MobileNetV2, 60% parameter target | INT8 PTQ | 3 | — | 0.713 ± 0.030 | 0.922 | 0.838 | 0.376 | — | — | — | 8,097 | 1.52 |
| 6 | MobileNetV2, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.740 ± 0.020 | 0.934 | 0.864 | 0.402 | — | — | — | 4,607 | 0.96 |
| 6 | MobileNetV2, 40% parameter target | INT8 PTQ | 3 | — | 0.709 ± 0.047 | 0.922 | 0.821 | 0.368 | — | — | — | 5,934 | 1.15 |
| 6 | MobileNetV2, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.730 ± 0.039 | 0.927 | 0.854 | 0.390 | — | — | — | 3,430 | 0.75 |
| 6 | MobileNetV2, 25% parameter target | INT8 PTQ | 3 | — | 0.620 ± 0.060 | 0.910 | 0.678 | 0.442 | — | — | — | 3,215 | 0.67 |
| 6 | MobileNetV2, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 3 | — | 0.648 ± 0.061 | 0.918 | 0.729 | 0.414 | — | — | — | 1,922 | 0.46 |
| 7 | Log-mel 2D CNN | INT8 PTQ | 3 | 0.840 | 0.295 ± 0.061 | 0.819 ± 0.016 | 0.225 | 0.453 | 0.288 | — | 1,591,438 | 5,954 | 1.358 |
| 7 | MFCC 2D CNN | INT8 PTQ | 3 | 0.835 | 0.201 ± 0.201 | 0.545 ± 0.219 | 0.178 | 0.300 | 0.200 | — | 1,121,470 | 5,954 | 1.217 |
| 7 | MFCC 1D CNN | INT8 PTQ | 3 | 0.841 | 0.308 ± 0.077 | 0.702 ± 0.076 | 0.330 | 0.289 | 0.307 | — | 1,025,710 | 2,522 | 0.641 |
| 7 | MFCC flux logistic | INT8 PTQ | 3 | 0.162 | 0.275 ± 0.007 | 0.771 ± 0.001 | 0.373 | 0.010 | 0.272 | — | 1,010,430 | 42 | 0.239 |
| 7 | MFCC flux MLP (2 layers) | INT8 PTQ | 3 | 0.293 | 0.346 ± 0.004 | 0.827 ± 0.001 | 0.453 | 0.040 | 0.344 | — | 1,011,094 | 738 | 0.351 |
| 7 | MFCC flux MLP (3 layers) | INT8 PTQ | 3 | 0.296 | 0.340 ± 0.013 | 0.828 ± 0.001 | 0.444 | 0.043 | 0.336 | — | 1,011,574 | 1,234 | 0.430 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | ONNX static int8 | 3 | 0.293 | 0.346 ± 0.004 | 0.827 ± 0.001 | 0.453 | 0.040 | 0.344 | 42.3% / 2.2% | 1,011,094 | 738 | 0.351 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 8-bit PTQ | 3 | 0.289 | 0.341 ± 0.007 | 0.826 ± 0.001 | 0.442 | 0.041 | 0.340 | 42.1% / 2.2% | 1,011,094 | 772 | 0.356 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 8-bit QAT | 3 | 0.294 | 0.340 ± 0.005 | 0.827 ± 0.001 | 0.441 | 0.041 | 0.340 | 42.2% / 2.2% | 1,011,094 | 772 | 0.356 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 6-bit PTQ | 3 | 0.240 | 0.330 ± 0.004 | 0.811 ± 0.003 | 0.432 | 0.046 | 0.329 | 38.8% / 2.0% | 1,011,094 | 579 | 0.325 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 6-bit QAT | 3 | 0.237 | 0.333 ± 0.002 | 0.818 ± 0.002 | 0.439 | 0.045 | 0.331 | 39.4% / 1.9% | 1,011,094 | 579 | 0.325 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 4-bit PTQ | 3 | 0.072 | 0.071 ± 0.008 | 0.683 ± 0.003 | 0.131 | 0.022 | 0.070 | 2.2% / 0.3% | 1,011,094 | 403 | 0.297 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 4-bit QAT | 3 | 0.083 | 0.105 ± 0.009 | 0.686 ± 0.012 | 0.147 | 0.027 | 0.105 | 5.3% / 0.2% | 1,011,094 | 403 | 0.297 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 8 → 4 bits PTQ | 3 | 0.280 | 0.343 ± 0.008 | 0.824 ± 0.002 | 0.452 | 0.041 | 0.343 | 41.9% / 2.2% | 1,011,094 | 739 | 0.351 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 8 → 4 bits QAT | 3 | 0.284 | 0.337 ± 0.010 | 0.825 ± 0.001 | 0.443 | 0.040 | 0.336 | 41.8% / 2.1% | 1,011,094 | 739 | 0.351 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 4 → 8 bits PTQ | 3 | 0.071 | 0.077 ± 0.013 | 0.682 ± 0.006 | 0.137 | 0.023 | 0.077 | 2.1% / 0.3% | 1,011,094 | 436 | 0.302 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 4 → 8 bits QAT | 3 | 0.082 | 0.115 ± 0.007 | 0.696 ± 0.003 | 0.136 | 0.031 | 0.115 | 6.1% / 0.2% | 1,011,094 | 436 | 0.302 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | HGQ2 β=1e-07 | 3 | 0.301 | 0.343 ± 0.009 | 0.826 ± 0.003 | 0.456 | 0.039 | 0.342 | 42.5% / 2.3% | 1,011,094 | 708 | 0.346 |
| 8 | MFCC flux MLP, FFT 2048 / 128 mel | HGQ2 β=3e-06 | 3 | 0.295 | 0.337 ± 0.005 | 0.825 ± 0.002 | 0.445 | 0.041 | 0.337 | 42.2% / 2.2% | 1,011,094 | 683 | 0.342 |

## 10. Energy–recall Pareto frontiers

This table uses the original notebook evaluations. A configuration is on a frontier when no other included configuration uses equal or less energy and achieves equal or higher recall, with at least one strict improvement. Energy is estimated per window and recall is the saved point estimate at the nominal split-local 1% false-alarm threshold. The recall columns report the saved scores and the frontier column records which objectives each row leads on. The [presentation frontier](HUMBUG_PRESENTATION.md#updated-pareto-frontier) includes the later QAT results.

† Energy assumes effective low-bit arithmetic or packed weight storage, as applicable. Close points are sensitive to score variability and rounding in the saved runs. The two entries for the same static INT8 flux benchmark in sections 7 and 8 share one point in the frontier calculation.

| Configuration | Est. µJ/window | Pooled recall | Tanzania recall | UK recall | On the frontier for | Source section |
|---|---:|---:|---:|---:|---|---:|
| Baseline CNN, 25% of filters kept | 0.17 | 22.4% | 21.7% | 30.0% | Pooled, Tanzania, UK | 3 |
| MFCC flux logistic regression | 0.239 | 27.5% | 37.3% | 1.0% | Pooled, Tanzania | 7 |
| MFCC flux MLP, Uniform 6-bit QAT† | 0.325 | 33.3% | 43.9% | 4.5% | Pooled, Tanzania | 8 |
| MFCC flux MLP, HGQ2 β=3 × 10⁻⁶† | 0.342 | 33.7% | 44.5% | 4.1% | Pooled, Tanzania | 8 |
| MFCC flux MLP, HGQ2 β=10⁻⁷† | 0.346 | 34.3% | 45.6% | 3.9% | Pooled, Tanzania | 8 |
| MFCC flux MLP, static INT8 | 0.351 | 34.6% | 45.3% | 4.0% | Pooled | 7 |
| Half-width baseline CNN, trained from scratch | 0.36 | 59.7% | 69.4% | 36.6% | Pooled, Tanzania, UK | 3 |
| Baseline CNN, 25% parameter target + QAT4† | 0.37 | 25.1% | 22.1% | 43.5% | UK | 6 |
| Distilled compact DS-CNN | 0.406 | 70.79% | 83.91% | 32.46% | Pooled, Tanzania | 4 |
| Pruned DenseNet | 0.458 | 60.51% | 66.53% | 46.36% | UK | 4 |
| BC-ResNet-1.25, 25% parameter target + QAT4† | 0.55 | 61.4% | 68.1% | 46.7% | UK | 6 |
| Wide DS-CNN, fine-tuned PTQ | 0.696 | 72.67% | 84.25% | 35.34% | Pooled | 4 |
| Wide DS-CNN, original PTQ | 0.696 | 72.03% | 84.42% | 35.78% | Tanzania | 4 |
| MobileNetV2, 40% parameter target + QAT4† | 0.75 | 73.0% | 85.4% | 39.0% | Pooled, Tanzania | 6 |
| Small DenseNet | 0.777 | 73.16% | 82.22% | 44.63% | Pooled | 4 |
| MobileNetV2, 60% parameter target + QAT4† | 0.96 | 74.0% | 86.4% | 40.2% | Pooled, Tanzania | 6 |
| BC-ResNet-1.25, 60% parameter target | 1.57 | 64.7% | 71.6% | 47.1% | UK | 6 |
| MobileNetV2, unpruned + QAT4† | 1.59 | 74.2% | 86.8% | 39.5% | Pooled, Tanzania | 6 |
| MobileNetV2, uncompressed INT8 | 2.63 | 74.3% | 86.3% | 41.0% | Pooled | 6 |

### Pooled frontier with a fixed validation cutoff

This frontier uses only configurations with a reported pooled operating point and mean test false alarms at or below 1% after transferring the validation threshold unchanged.

| Configuration | Est. µJ/window | Pooled recall | Pooled false alarms | Source section |
|---|---:|---:|---:|---:|
| MFCC flux MLP, Uniform 4-bit QAT† | 0.297 | 5.3% | 0.2% | 8 |
| MFCC flux MLP, Mixed 4 → 8 bits QAT† | 0.302 | 6.1% | 0.2% | 8 |
| Compact DS-CNN | 0.406 | 53.76% | 0.25% | 4 |

## 11. Experiment grid

A dash means the included notebooks have no saved result for that model, frontend and technique. Each cell describes what was evaluated. Several rows combine related configurations from the same notebook. Structured pruning and distillation appear in the same row when both were tried on that family, even if they were tested as separate experiments. The original baseline duplicate shares its evidence with the baseline. The capstone and 6-bit frontend sweep remain outside this grid.

### Quantization coverage

| Model and frontend | FP32 reference | Static INT8 PTQ | 8-bit QAT | Fixed 6-bit PTQ / QAT | Uniform 4-bit PTQ / QAT | Mixed precision | Learned precision |
|---|---|---|---|---|---|---|---|
| Baseline CNN · original 128-band log-mel | Yes | Yes | — | — | — | 4/8-bit weight QAT, baked and evaluated in ORT INT8 | — |
| Baseline CNN · focused 40-band log-mel + SNR mixing | Full and half width | Full and half width, pruned and distilled variants | Fake-quant training followed by INT8 PTQ export, full width | — | — | — | — |
| Baseline CNN · focused 32-band log-mel, FFT 512 + SNR mixing | Full width | Full width | — | — | — | — | — |
| Wide DS-CNN · focused 48-band log-mel | Yes | Original and matched fine-tuned control | Fixed-grid QAT with INT8 export | — | — | — | — |
| Compact DS-CNN · focused 48-band log-mel | Supervised control | Supervised and distilled | — | — | — | — | — |
| Small DenseNet · focused 48-band log-mel | — | Full and pruned, INT8 QOperator | — | — | — | — | — |
| TC-ResNet8 · focused 40-band log-mel, FFT 512 + waveform mixing | Three seeds | Median test-recall seed and pruned variants | QNNPACK INT8 QAT, full-width model | — | — | — | — |
| BC-ResNet-1.25 · reduced 40-band log-mel | — | Full and pruned | — | — | — | 4/8-bit weight QAT, baked and evaluated in ORT INT8 | — |
| MobileNetV2 · reduced 40-band log-mel | — | Full and pruned | — | — | — | 4/8-bit weight QAT, baked and evaluated in ORT INT8 | — |
| MFCC 2D CNN · 20 × 30 cepstral map | Yes | Yes | — | — | — | — | — |
| MFCC 1D CNN · 20 coefficient channels over time | Yes | Yes | — | — | — | — | — |
| MFCC flux logistic regression · 20 inputs | Yes | Yes | — | — | — | — | — |
| MFCC flux MLP · 20 → 32 → 2 | Yes, including matched extra training | ORT INT8 and Brevitas 8-bit PTQ | Brevitas 8-bit QAT | Both | Both | 8 → 4 and 4 → 8 bits across layers, PTQ and QAT | HGQ2, two EBOP penalties |
| MFCC flux MLP · 20 → 32 → 16 → 2 | Yes | Yes | — | — | — | — | — |

The FP32 column records saved standalone evaluation results. BC-ResNet, MobileNetV2 and DenseNet were trained in FP32 before compression. The ladder and DenseNet saved summaries report their quantized benchmarks.

### Pruning, distillation and controls

| Model and frontend | Structured pruning | Unstructured sparsity | Distillation | Matched control that isolates the technique |
|---|---|---|---|---|
| Baseline CNN · original 128-band log-mel | Targets 60%, 40% and 25% of parameters, with and without QAT4 | 75% global magnitude sparsity | Same-seed teacher used in compression fine-tuning | INT8 pruning vs. pruning + QAT4. The QAT4 arm has three extra distilled epochs. |
| Baseline CNN · focused 40-band log-mel + SNR mixing | Keeps 75%, 50% and 25% of filters | — | Full and half width, trained separately from the pruning runs | Half-width from scratch vs. half-width distilled. A same-width pruned variant also exists and follows a shorter fine-tuning schedule. |
| Baseline CNN · focused 32-band log-mel + SNR mixing | — | — | — | Full-width 40-band vs. 32-band recipe changes FFT size and mel count together. |
| Wide DS-CNN · focused 48-band log-mel | — | — | Teacher for compact student | Same-checkpoint, same-schedule wide INT8 QAT vs. fine-tuned PTQ. |
| Compact DS-CNN · focused 48-band log-mel | — | — | Compact student with wide teacher | Same-width, same-seed supervised PTQ vs. distilled PTQ. |
| Small DenseNet · focused 48-band log-mel | Dense-block growth 4 → 2, followed by fine-tuning | — | — | — |
| TC-ResNet8 · focused 40-band log-mel + waveform mixing | Keeps 75%, 50% and 35% of channels, then PTQ | — | — | — |
| BC-ResNet-1.25 · reduced 40-band log-mel | Targets 60%, 40% and 25% of parameters, with and without QAT4 | 75% global magnitude sparsity | Same-seed teacher used in compression fine-tuning | INT8 pruning vs. pruning + QAT4. The QAT4 arm has three extra distilled epochs. |
| MobileNetV2 · reduced 40-band log-mel | Targets 60%, 40% and 25% of parameters, with and without QAT4 | 75% global magnitude sparsity | Same-seed teacher used in compression fine-tuning | INT8 pruning vs. pruning + QAT4. The QAT4 arm has three extra distilled epochs. |
| MFCC 1D CNN, 2D CNN, flux logistic and three-layer flux MLP | — | — | — | Log-mel vs. MFCC 2D CNN shares the topology and training protocol. Both flux MLP depths share the same features and training protocol. |
| MFCC flux MLP · 20 → 32 → 2 | — | — | — | Fixed-bit PTQ vs. QAT and an FP32 extra-training control. Both HGQ2 settings start from the same FP32 recipe. |

### Which experiments would change the story?

| Priority | Gap to close | Smallest useful comparison | Decision it supports |
|---|---|---|---|
| **1 · Before choosing finalists** | Comparable results at a threshold that transfers to new recordings | Use saved outputs or checkpoints where available for compact DS-CNN PTQ and distilled, Small DenseNet, and MobileNetV2 at the 40% and 60% targets + QAT4. Use the same three seeds where possible and the same validation-negative rule. Transfer one cutoff per run and report pooled, Tanzania and UK recall **and** false alarms. Keep nominal split-local recall as the secondary benchmark. | Establishes whether the ranking survives a common operating protocol. Compact PTQ already leads the distilled variant on fixed-cutoff pooled recall at the same cost, with 53.76% at 0.25% false alarms versus 50.32% at 0.14%. |
| **2 · Before attributing a gain to QAT4** | MobileNetV2 pruning + QAT4 has extra distilled fine-tuning and per-channel PTQ | At the 60% parameter target, fork each of three pruned checkpoints into equal three-epoch distilled fine-tunes. Apply 4/8-bit weight QAT to one arm and export both through the same INT8 backend with the same per-channel quantizer and calibration examples. Compare recall and count packed storage separately. | Establishes how much of the observed 71.3% → 74.0% nominal gain accompanies low-bit QAT after controlling for the extra training and export. If the presentation claims the 0.96 µJ operating point as a hardware result, measure the packed implementation and frontend together on the target. |
| **3 · If the presentation compares MFCC and log-mel** | The existing 2D CNN comparison changes the input height and has wide MFCC seed spread | Compare matched temporal CNNs with 20 input channels, using 20 log-mel channels in one arm and 20 MFCCs from a shared log-mel pipeline in the other. Hold the audio windows, frequency range, optimizer, seeds, augmentation and INT8 calibration IDs fixed. Count the MFCC projection and feature MACs. | Distinguishes a feature-representation effect from downstream architecture and training differences. Keep this as a controlled ablation if the main story focuses on the deployment frontier. |
| **4 · If there is time for one new compression crossover** | The compact DS-CNN has no saved sub-8-bit result | Start from its strongest matched INT8 checkpoint for the chosen operating metric. Compare a 6-bit weight QAT variant with an equal-duration INT8 fine-tune and shared calibration. Declare how packing is counted and report fixed-cutoff recall and false alarms. | Tests whether the strong 0.406 µJ design still benefits from lower weight precision after the feature and model costs have already been reduced. |
| **5 · If a UK-focused claim is central** | The UK front-runners are not ranked on a common transferred cutoff | Add the pruned DenseNet and BC-ResNet at the 60% parameter target to the fixed-cutoff comparison. Report Oxford and London separately where support permits. | Checks whether the estimated 0.458 µJ pruned DenseNet retains its UK trade-off when threshold transfer matters. |

### Presentation focus

| Role | Keep in the presentation | Evidence and scope |
|---|---|---|
| Reference point | Original log-mel CNN | Establishes the dataset, test-site gap, and cost of the original frontend. |
| Main INT8 comparison | Compact DS-CNN with and without distillation, plus Small DenseNet | Compact DS-CNN makes the energy trade-off and threshold choice visible. Small DenseNet adds stronger nominal pooled and UK recall at 0.777 µJ. |
| Packed low-bit candidate | MobileNetV2, 60% target + QAT4, with the matched pruning control | Shows the highest nominal pooled recall under 1 estimated µJ in the included runs. Present the 0.96 µJ figure as a projection and the observed recall gain as a combined fine-tuning and quantization result until the matched comparison is available. |
| Feature and precision exploration | Two-layer MFCC flux MLP and a compact set of its precision results | The uniform 4-bit result reveals first-layer sensitivity. The 6-bit and HGQ2 results show modest savings with similar nominal recall, while UK recall stays near 4%. Learned precision has evidence on this one architecture. |
| Appendix or backup | TC-ResNet8, BC-ResNet, half-width baseline, pruned DenseNet, remaining MFCC models and magnitude sparsity | Bring BC-ResNet and pruned DenseNet forward for a UK-focused story, or the half-width baseline for a very low-energy point. Keep the weaker or variable MFCC classifiers as screened experiments. Their untried techniques remain open questions. |

## 12. MCU budget checks

[humbug_experiments_ranked_by_recall.csv](humbug_experiments_ranked_by_recall.csv) contains 77 budget-passing quantized evaluations in descending pooled test recall order. Every row includes the input shape, parameter count, feature and model MACs, estimated peak model activation memory, model weight bytes, energy and counted MCU latency. Counted latency includes preprocessing. The official comparison uses 50 MMAC/s and includes a separate 100 MMAC/s estimate for comparison with the baseline's report.

The counted limits are 16,384 weight bytes, 32,768 peak model activation bytes, 100 ms at 50 MMAC/s and 4 µJ per window. All 96 rows pass that arithmetic check under the stated profile assumptions. FP32 references carry an INT8 cost estimate for planning. Simulated and packed variants carry their projected costs. The Budget evidence column distinguishes those rows from trained INT8 results. The CSV also flags the separate sub-1 µJ goal.

Peak activation counts apply to the model at batch 1 and use an 8-bit activation basis. The TC-ResNet and residual compression models include the notebook's residual-buffer allowance. DenseNet includes its concatenation buffers. These counts exclude audio frontend working memory and runtime-specific workspace.

The missing pruning-ladder counts were recovered by replaying the notebook's dependency-aware shape pruning on fresh graph instances. The rebuilt profiles gave identical counts across three initializations and matched all 27 published parameter counts and rounded energy estimates. Their original trained exports were unavailable. The CSV therefore keeps host timings on their rebuilt INT8 graphs in a separate column. The static INT8 flux MLP's original trained exports were available and its three-seed pooled mean reproduced to the saved precision. Its new ORT p99 is the median of the three per-seed measurements. Other trained-checkpoint timings come from the source notebooks. CPU p99 excludes preprocessing. Native QNNPACK and simulated quantization lack a trained ORT timing in this inventory.

### Budget-passing 8-bit and lower results by pooled recall

This ranking applies the Chit 5 limits of 16 KiB weights, 32 KiB peak model activations, 100 ms at 50 MMAC/s, and 4 µJ/window. INT8 is the limit for weights and activations. The FP32 references in Section 9 establish the starting points for compression. This ranking excludes 26 FP32 rows and two HGQ2 rows whose saved results give mean bit widths without establishing an 8-bit maximum. All other original rows passed the counted budget. Fixed-width simulations and packed weight variants retain their projected-fit label. Latency on a selected board remains unmeasured.

| Rank | Configuration | Evaluation | Source § | Seeds | Pooled recall | PR-AUC | Input shape | Params | Feature MACs | Model MACs | Total MACs | Peak act. (B) | Weight (B) | MCU ms at 50/100 MMAC/s | Est. µJ/window | Host p99 (µs) | Budget evidence |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Pruned DenseNet | INT8 QAT (QNNPACK) | 15 | 1 | 78.71% | 0.964941 | 1 × 48 × 30 | 1,360 | 426,420 | 291,056 | 717,476 | 10,080 | 1,360 | 14.35 / 7.17 | 0.458 | 494.6 QNNPACK | Fits · INT8 + QNNPACK |
| 2 | 32-band baseline, FFT 512 | INT8 QAT (QNNPACK) | 15 | 1 | 75.03% | 0.931154 | 1 × 32 × 30 | 5,954 | 197,670 | 164,800 | 362,470 | 2,944 | 5,954 | 7.25 / 3.62 | 1.05 | 246.7 QNNPACK | Fits · INT8 + QNNPACK |
| 3 | MobileNetV2, Uncompressed | INT8 PTQ | 6 | 3 | 74.3% | 0.933 | 1 × 40 × 30 | 14,506 | 431,520 | 499,536 | 931,056 | 12,000 | 14,506 | 18.62 / 9.31 | 2.63 | 192.0 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 4 | MobileNetV2, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 74.2% | 0.933 | 1 × 40 × 30 | 14,506 | 431,520 | 499,536 | 931,056 | 12,000 | 8,042 | 18.62 / 9.31 | 1.59 | 301.3 rebuilt ORT | Projected fit |
| 5 | TC-ResNet8, fine-tuned from seed 1 | QNNPACK INT8 QAT | 5 | 1 | 74% | 0.958 | 1 × 40 × 30 | 14,586 | 202,050 | 123,672 | 325,722 | 1,680 | 14,586 | 6.51 / 3.26 | 2.414 | — | Fits · INT8 |
| 5 | MobileNetV2, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 74% | 0.934 | 1 × 40 × 30 | 8,097 | 431,520 | 263,410 | 694,930 | 8,100 | 4,607 | 13.90 / 6.95 | 0.96 | 201.4 rebuilt ORT | Projected fit |
| 7 | Small DenseNet | INT8 QAT (QNNPACK) | 15 | 1 | 73.22% | 0.95268 | 1 × 48 × 30 | 2,746 | 426,420 | 614,632 | 1,041,052 | 14,400 | 2,746 | 20.82 / 10.41 | 0.777 | 522.7 QNNPACK | Fits · INT8 + QNNPACK |
| 8 | Small DenseNet | INT8 QOperator PTQ | 4 | 3 | 73.16% | 0.9499 | 1 × 48 × 30 | 2,746 | 426,420 | 614,632 | 1,041,052 | 14,400 | 2,746 | 20.82 / 10.41 | 0.777 | 566.9 trained ORT | Fits · INT8 + trained ORT |
| 9 | MobileNetV2, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 73% | 0.927 | 1 × 40 × 30 | 5,934 | 431,520 | 187,878 | 619,398 | 6,600 | 3,430 | 12.39 / 6.19 | 0.75 | 90.2 rebuilt ORT | Projected fit |
| 10 | Fine-tuned wide DS-CNN | INT8 PTQ | 4 | 3 | 72.67% | 0.9253 | 1 × 48 × 30 | 2,954 | 426,420 | 321,312 | 747,732 | 6,480 | 2,954 | 14.95 / 7.48 | 0.696 | 1413.2 trained ORT | Fits · INT8 + trained ORT |
| 11 | Wide DS-CNN | Fixed-grid INT8 QAT export | 4 | 3 | 72.48% | 0.925 | 1 × 48 × 30 | 2,954 | 426,420 | 321,312 | 747,732 | 6,480 | 2,954 | 14.95 / 7.48 | 0.696 | 281.2 trained ORT | Fits · INT8 + trained ORT |
| 12 | 32-band baseline, FFT 512 | INT8 PTQ | 3 | 1 | 72.2% | 0.907 | 1 × 32 × 30 | 5,954 | 197,670 | 164,800 | 362,470 | 2,944 | 5,954 | 7.25 / 3.62 | 1.05 | 98.0 trained ORT | Fits · INT8 + trained ORT |
| 13 | Wide DS-CNN | INT8 PTQ | 4 | 3 | 72.03% | 0.9249 | 1 × 48 × 30 | 2,954 | 426,420 | 321,312 | 747,732 | 6,480 | 2,954 | 14.95 / 7.48 | 0.696 | 221.8 trained ORT | Fits · INT8 + trained ORT |
| 14 | TC-ResNet8, selected seed 1 | INT8 PTQ | 5 | 1 | 71.6% | 0.956 | 1 × 40 × 30 | 14,586 | 202,050 | 123,672 | 325,722 | 1,680 | 14,586 | 6.51 / 3.26 | 2.414 | 160.4 trained ORT | Fits · INT8 + trained ORT |
| 15 | MobileNetV2, 60% parameter target | INT8 PTQ | 6 | 3 | 71.3% | 0.922 | 1 × 40 × 30 | 8,097 | 431,520 | 263,410 | 694,930 | 8,100 | 8,097 | 13.90 / 6.95 | 1.52 | 186.3 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 16 | TC-ResNet8, 75% of channels kept | INT8 PTQ | 5 | 1 | 71.1% | 0.956 | 1 × 40 × 30 | 8,450 | 202,050 | 74,973 | 277,023 | 1,560 | 8,450 | 5.54 / 2.77 | 1.42 | 145.5 trained ORT | Fits · INT8 + trained ORT |
| 17 | MobileNetV2, 40% parameter target | INT8 PTQ | 6 | 3 | 70.9% | 0.922 | 1 × 40 × 30 | 5,934 | 431,520 | 187,878 | 619,398 | 6,600 | 5,934 | 12.39 / 6.19 | 1.15 | 152.8 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 18 | Distilled compact DS-CNN | INT8 PTQ | 4 | 3 | 70.79% | 0.9143 | 1 × 48 × 30 | 1,478 | 426,420 | 163,224 | 589,644 | 4,320 | 1,478 | 11.79 / 5.90 | 0.406 | 239.1 trained ORT | Fits · INT8 + trained ORT |
| 19 | BC-ResNet-1.25, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 70.7% | 0.944 | 1 × 40 × 30 | 12,507 | 431,520 | 1,024,530 | 1,456,050 | 24,000 | 8,055 | 29.12 / 14.56 | 1.88 | 951.6 rebuilt ORT | Projected fit |
| 20 | BC-ResNet-1.25, Uncompressed | INT8 PTQ | 6 | 3 | 70.6% | 0.944 | 1 × 40 × 30 | 12,507 | 431,520 | 1,024,530 | 1,456,050 | 24,000 | 12,507 | 29.12 / 14.56 | 2.59 | 1414.4 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 21 | Compact DS-CNN | INT8 QAT (QNNPACK) | 15 | 1 | 70.58% | 0.907546 | 1 × 48 × 30 | 1,478 | 426,420 | 163,224 | 589,644 | 4,320 | 1,478 | 11.79 / 5.90 | 0.406 | 575.7 QNNPACK | Fits · INT8 + QNNPACK |
| 22 | Distilled compact DS-CNN | INT8 QAT (QNNPACK) | 15 | 1 | 69.71% | 0.913369 | 1 × 48 × 30 | 1,478 | 426,420 | 163,224 | 589,644 | 4,320 | 1,478 | 11.79 / 5.90 | 0.406 | 454.4 QNNPACK | Fits · INT8 + QNNPACK |
| 23 | BC-ResNet-1.25, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 67.8% | 0.935 | 1 × 40 × 30 | 7,310 | 431,520 | 583,220 | 1,014,740 | 15,600 | 4,909 | 20.29 / 10.15 | 1.19 | 1019.9 rebuilt ORT | Projected fit |
| 23 | BC-ResNet-1.25, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 67.8% | 0.93 | 1 × 40 × 30 | 5,115 | 431,520 | 405,418 | 836,938 | 11,400 | 3,534 | 16.74 / 8.37 | 0.89 | 554.8 rebuilt ORT | Projected fit |
| 23 | MobileNetV2, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 6 | 3 | 67.8% | 0.923 | 1 × 40 × 30 | 14,506 | 431,520 | 499,536 | 931,056 | 12,000 | 7,958 | 18.62 / 9.31 | 1.58 | 177.0 rebuilt ORT | Projected fit |
| 26 | Compact DS-CNN | INT8 PTQ | 4 | 3 | 67.29% | 0.9054 | 1 × 48 × 30 | 1,478 | 426,420 | 163,224 | 589,644 | 4,320 | 1,478 | 11.79 / 5.90 | 0.406 | 160.8 trained ORT | Fits · INT8 + trained ORT |
| 27 | MobileNetV2, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 64.8% | 0.918 | 1 × 40 × 30 | 3,215 | 431,520 | 91,060 | 522,580 | 4,020 | 1,922 | 10.45 / 5.23 | 0.46 | 135.4 rebuilt ORT | Projected fit |
| 28 | BC-ResNet-1.25, 60% parameter target | INT8 PTQ | 6 | 3 | 64.7% | 0.932 | 1 × 40 × 30 | 7,310 | 431,520 | 583,220 | 1,014,740 | 15,600 | 7,310 | 20.29 / 10.15 | 1.57 | 1092.3 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 29 | BC-ResNet-1.25, 40% parameter target | INT8 PTQ | 6 | 3 | 64.3% | 0.923 | 1 × 40 × 30 | 5,115 | 431,520 | 405,418 | 836,938 | 11,400 | 5,115 | 16.74 / 8.37 | 1.14 | 770.6 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 30 | BC-ResNet-1.25, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 6 | 3 | 64.2% | 0.923 | 1 × 40 × 30 | 12,507 | 431,520 | 1,024,530 | 1,456,050 | 24,000 | 7,764 | 29.12 / 14.56 | 1.83 | 1087.9 rebuilt ORT | Projected fit |
| 31 | TC-ResNet8, 50% of channels kept | INT8 PTQ | 5 | 1 | 63% | 0.947 | 1 × 40 × 30 | 3,974 | 202,050 | 38,128 | 240,178 | 1,440 | 3,974 | 4.80 / 2.40 | 0.69 | 146.3 trained ORT | Fits · INT8 + trained ORT |
| 32 | MobileNetV2, 25% parameter target | INT8 PTQ | 6 | 3 | 62% | 0.91 | 1 × 40 × 30 | 3,215 | 431,520 | 91,060 | 522,580 | 4,020 | 3,215 | 10.45 / 5.23 | 0.67 | 141.6 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 33 | 40-band baseline + SNR mixing | INT8 PTQ | 3 | 1 | 61.7% | 0.915 | 1 × 40 × 30 | 5,954 | 423,990 | 205,984 | 629,974 | 3,680 | 5,954 | 12.60 / 6.30 | 1.11 | 86.0 trained ORT | Fits · INT8 + trained ORT |
| 34 | BC-ResNet-1.25, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 61.4% | 0.922 | 1 × 40 × 30 | 2,774 | 431,520 | 218,336 | 649,856 | 6,900 | 2,006 | 13.00 / 6.50 | 0.55 | 2304.4 rebuilt ORT | Projected fit |
| 35 | 40-band baseline + QAT8 | INT8 PTQ after QAT | 3 | 1 | 61.2% | 0.928 | 1 × 40 × 30 | 5,954 | 423,990 | 205,984 | 629,974 | 3,680 | 5,954 | 12.60 / 6.30 | 1.11 | 104.0 trained ORT | Fits · INT8 + trained ORT |
| 36 | Pruned DenseNet | INT8 QOperator PTQ | 4 | 3 | 60.51% | 0.936 | 1 × 48 × 30 | 1,360 | 426,420 | 291,056 | 717,476 | 10,080 | 1,360 | 14.35 / 7.17 | 0.458 | 398.3 trained ORT | Fits · INT8 + trained ORT |
| 37 | TC-ResNet8, 35% of channels kept | INT8 PTQ | 5 | 1 | 60.2% | 0.94 | 1 × 40 × 30 | 2,335 | 202,050 | 26,930 | 228,980 | 1,440 | 2,335 | 4.58 / 2.29 | 0.43 | 150.8 trained ORT | Fits · INT8 + trained ORT |
| 38 | Full-width distilled baseline | INT8 PTQ | 3 | 1 | 59.8% | 0.923 | 1 × 40 × 30 | 5,954 | 423,990 | 205,984 | 629,974 | 3,680 | 5,954 | 12.60 / 6.30 | 1.11 | 108.0 trained ORT | Fits · INT8 + trained ORT |
| 39 | Half-width baseline from scratch | INT8 PTQ | 3 | 1 | 59.7% | 0.919 | 1 × 40 × 30 | 1,538 | 423,990 | 56,912 | 480,902 | 2,400 | 1,538 | 9.62 / 4.81 | 0.36 | 105.0 trained ORT | Fits · INT8 + trained ORT |
| 40 | BC-ResNet-1.25, 25% parameter target | INT8 PTQ | 6 | 3 | 59% | 0.914 | 1 × 40 × 30 | 2,774 | 431,520 | 218,336 | 649,856 | 6,900 | 2,774 | 13.00 / 6.50 | 0.68 | 489.6 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 41 | Baseline, 75% of filters kept | INT8 PTQ | 3 | 1 | 58.2% | 0.918 | 1 × 40 × 30 | 3,386 | 423,990 | 119,928 | 543,918 | 3,000 | 3,386 | 10.88 / 5.44 | 0.68 | 94.0 trained ORT | Fits · INT8 + trained ORT |
| 42 | Baseline, 50% of filters kept | INT8 PTQ | 3 | 1 | 55.1% | 0.923 | 1 × 40 × 30 | 1,538 | 423,990 | 56,912 | 480,902 | 2,400 | 1,538 | 9.62 / 4.81 | 0.36 | 93.0 trained ORT | Fits · INT8 + trained ORT |
| 43 | Half-width distilled baseline | INT8 PTQ | 3 | 1 | 50% | 0.896 | 1 × 40 × 30 | 1,538 | 423,990 | 56,912 | 480,902 | 2,400 | 1,538 | 9.62 / 4.81 | 0.36 | 102.0 trained ORT | Fits · INT8 + trained ORT |
| 44 | Baseline CNN, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 38.4% | 0.837 | 1 × 128 × 30 | 3,386 | 932,430 | 383,664 | 1,316,094 | 9,600 | 1,766 | 26.32 / 13.16 | 0.62 | 92.0 rebuilt ORT | Projected fit |
| 45 | Baseline CNN, 60% parameter target | INT8 PTQ | 6 | 3 | 36.9% | 0.827 | 1 × 128 × 30 | 3,386 | 932,430 | 383,664 | 1,316,094 | 9,600 | 3,386 | 26.32 / 13.16 | 0.88 | 62.8 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 46 | Baseline CNN, 40% parameter target | INT8 PTQ | 6 | 3 | 36.1% | 0.829 | 1 × 128 × 30 | 2,372 | 932,430 | 273,640 | 1,206,070 | 8,640 | 2,372 | 24.12 / 12.06 | 0.68 | 60.0 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 47 | Baseline CNN, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 6 | 3 | 35% | 0.816 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 3,006 | 31.83 / 15.91 | 0.89 | 58.5 rebuilt ORT | Projected fit |
| 48 | Baseline CNN, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 34.6% | 0.827 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 3,074 | 31.83 / 15.91 | 0.9 | 59.0 rebuilt ORT | Projected fit |
| 48 | MFCC flux MLP (2 layers) | INT8 PTQ | 7 | 3 | 34.6% | 0.827 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 738 | 20.22 / 10.11 | 0.351 | 3.3 trained ORT | Fits · INT8 + trained ORT |
| 48 | MFCC flux MLP, FFT 2048 / 128 mel | ONNX static int8 | 8 | 3 | 34.6% | 0.827 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 738 | 20.22 / 10.11 | 0.351 | 6.7 trained ORT | Fits · INT8 + trained ORT |
| 51 | Baseline CNN, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 34.5% | 0.825 | 1 × 128 × 30 | 2,372 | 932,430 | 273,640 | 1,206,070 | 8,640 | 1,247 | 24.12 / 12.06 | 0.5 | 57.9 rebuilt ORT | Projected fit |
| 52 | MFCC flux MLP (3 layers) | INT8 QAT (QNNPACK) | 15 | 3 | 34.36% | 0.828395 | 20 | 1,234 | 1,010,390 | 1,184 | 1,011,574 | 52 | 1,234 | 20.23 / 10.12 | 0.43 | 162.4 QNNPACK | Fits · INT8 + QNNPACK |
| 53 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 8 → 4 bits PTQ | 8 | 3 | 34.3% | 0.824 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 739 | 20.22 / 10.11 | 0.351 | — | Projected fit |
| 54 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 8-bit PTQ | 8 | 3 | 34.1% | 0.826 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 772 | 20.22 / 10.11 | 0.356 | — | Projected fit |
| 55 | MFCC flux MLP (3 layers) | INT8 PTQ | 7 | 3 | 34% | 0.828 | 20 | 1,234 | 1,010,390 | 1,184 | 1,011,574 | 52 | 1,234 | 20.23 / 10.12 | 0.43 | 3.8 trained ORT | Fits · INT8 + trained ORT |
| 55 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 8-bit QAT | 8 | 3 | 34% | 0.827 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 772 | 20.22 / 10.11 | 0.356 | — | Projected fit |
| 57 | Baseline CNN, Uncompressed | INT8 PTQ | 6 | 3 | 33.9% | 0.828 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 5,954 | 31.83 / 15.91 | 1.36 | 103.3 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 58 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 8 → 4 bits QAT | 8 | 3 | 33.7% | 0.825 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 739 | 20.22 / 10.11 | 0.351 | — | Projected fit |
| 59 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 6-bit QAT | 8 | 3 | 33.3% | 0.818 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 579 | 20.22 / 10.11 | 0.325 | — | Projected fit |
| 60 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 6-bit PTQ | 8 | 3 | 33% | 0.811 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 579 | 20.22 / 10.11 | 0.325 | — | Projected fit |
| 61 | MFCC 1D CNN | INT8 PTQ | 7 | 3 | 30.8% | 0.702 | 20 × 30 | 2,522 | 1,009,230 | 16,480 | 1,025,710 | 720 | 2,522 | 20.51 / 10.26 | 0.641 | 6.0 trained ORT | Fits · INT8 + trained ORT |
| 62 | MFCC 1D CNN | INT8 QAT (QNNPACK) | 15 | 3 | 30.33% | 0.697874 | 20 × 30 | 2,522 | 1,009,230 | 16,480 | 1,025,710 | 720 | 2,522 | 20.51 / 10.26 | 0.641 | 286.0 QNNPACK | Fits · INT8 + QNNPACK |
| 63 | Log-mel 2D CNN | INT8 PTQ | 7 | 3 | 29.5% | 0.819 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 5,954 | 31.83 / 15.91 | 1.358 | 28.2 trained ORT | Fits · INT8 + trained ORT |
| 64 | MFCC flux logistic | INT8 QAT (QNNPACK) | 15 | 3 | 28.7% | 0.77236 | 20 | 42 | 1,010,390 | 40 | 1,010,430 | 22 | 42 | 20.21 / 10.10 | 0.239 | 83.0 QNNPACK | Fits · INT8 + QNNPACK |
| 65 | MFCC flux logistic | INT8 PTQ | 7 | 3 | 27.5% | 0.771 | 20 | 42 | 1,010,390 | 40 | 1,010,430 | 22 | 42 | 20.21 / 10.10 | 0.239 | 2.9 trained ORT | Fits · INT8 + trained ORT |
| 66 | Three-seed baseline rerun | INT8 PTQ | 4 | 3 | 26.7% | 0.809 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 5,954 | 31.83 / 15.91 | 1.358 | 171.0 trained ORT | Fits · INT8 + trained ORT |
| 67 | Baseline CNN, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 6 | 3 | 25.1% | 0.772 | 1 × 128 × 30 | 1,218 | 932,430 | 134,814 | 1,067,244 | 6,720 | 651 | 21.34 / 10.67 | 0.37 | 57.2 rebuilt ORT | Projected fit |
| 68 | Baseline CNN | INT8 PTQ | 1 | 1 | 24.3% | 0.802 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 5,954 | 31.83 / 15.91 | 1.358 | 164.0 trained ORT | Fits · INT8 + trained ORT |
| 69 | Baseline, 25% of filters kept | INT8 PTQ | 3 | 1 | 22.4% | 0.871 | 1 × 40 × 30 | 410 | 423,990 | 16,936 | 440,926 | 1,800 | 410 | 8.82 / 4.41 | 0.17 | 153.0 trained ORT | Fits · INT8 + trained ORT |
| 70 | MFCC 2D CNN | INT8 PTQ | 7 | 3 | 20.1% | 0.545 | 1 × 20 × 30 | 5,954 | 1,009,230 | 112,240 | 1,121,470 | 1,840 | 5,954 | 22.43 / 11.21 | 1.217 | 8.9 trained ORT | Fits · INT8 + trained ORT |
| 71 | Opening baseline rerun | INT8 PTQ | 4 | 1 | 17.6% | 0.77 | 1 × 128 × 30 | 5,954 | 932,430 | 659,008 | 1,591,438 | 11,776 | 5,954 | 31.83 / 15.91 | 1.358 | 207.0 trained ORT | Fits · INT8 + trained ORT |
| 72 | MFCC 2D CNN | INT8 QAT (QNNPACK) | 15 | 3 | 17.45% | 0.545005 | 1 × 20 × 30 | 5,954 | 1,009,230 | 112,240 | 1,121,470 | 1,840 | 5,954 | 22.43 / 11.21 | 1.217 | 296.5 QNNPACK | Fits · INT8 + QNNPACK |
| 73 | Baseline CNN, 25% parameter target | INT8 PTQ | 6 | 3 | 13.8% | 0.719 | 1 × 128 × 30 | 1,218 | 932,430 | 134,814 | 1,067,244 | 6,720 | 1,218 | 21.34 / 10.67 | 0.46 | 53.0 rebuilt ORT | Fits · INT8 + rebuilt ORT |
| 74 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 4 → 8 bits QAT | 8 | 3 | 11.5% | 0.696 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 436 | 20.22 / 10.11 | 0.302 | — | Projected fit |
| 75 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 4-bit QAT | 8 | 3 | 10.5% | 0.686 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 403 | 20.22 / 10.11 | 0.297 | — | Projected fit |
| 76 | MFCC flux MLP, FFT 2048 / 128 mel | Mixed 4 → 8 bits PTQ | 8 | 3 | 7.7% | 0.682 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 436 | 20.22 / 10.11 | 0.302 | — | Projected fit |
| 77 | MFCC flux MLP, FFT 2048 / 128 mel | Uniform 4-bit PTQ | 8 | 3 | 7.1% | 0.683 | 20 | 738 | 1,010,390 | 704 | 1,011,094 | 52 | 403 | 20.22 / 10.11 | 0.297 | — | Projected fit |

Pooled recall here uses the nominal split-local 1% false-alarm benchmark. For a single threshold carried from validation into the pooled test set, compact DS-CNN INT8 QAT has the highest reported recall among rows with false alarms at or below 1%. It reaches 57.64% recall and 0.127% false alarms at 0.406 estimated µJ per window in one seed. The three-seed compact PTQ reference reaches 53.76% recall and 0.25% false alarms at the same energy estimate.

## 13. INT8 shortlist before follow-up QAT

These are the four highest-recall points on the INT8 energy–recall frontier below 1 estimated µJ per window. Each uses a saved evaluation with INT8 weights and activations and the recorded hardware-cost profile. Ranking uses pooled test recall at the nominal split-local 1% false-alarm point.

| Rank | INT8 candidate | Pooled recall | Tanzania / UK recall | Est. µJ/window | Next quantization or pruning experiment |
|---:|---|---:|---:|---:|---|
| 1 | Small DenseNet · static INT8 PTQ | 73.16% | 82.22% / 44.63% | 0.777 | **Try intermediate structured pruning.** Reduce dense-block growth from four to three channels per layer using the existing L2 ranking and fine-tuning recipe. Compare with the full and existing two-channel versions on the same seeds and INT8 calibration windows. The two-channel version used 0.458 µJ and reached 60.51% pooled recall. |
| 2 | Wide DS-CNN · fine-tuned INT8 PTQ | 72.67% | 84.25% / 35.34% | 0.696 | **Try one intermediate channel budget.** Prune the 12/20/28/32 network to 10/16/22/28 and fine-tune before INT8 PTQ. Train the same widths directly as a control. The existing wide INT8 QAT reached 72.48% at the same cost as the fine-tuned PTQ model. |
| 3 | Distilled compact DS-CNN · INT8 PTQ | 70.79% | 83.91% / 32.46% | 0.406 | **Try fixed-grid INT8 QAT on the compact student.** Fork the same distilled checkpoint into QAT and ordinary fine-tuning arms with equal training schedules, shared calibration, and verified integer exports. Use the supervised compact PTQ model as an operating-point reference. |
| 4 | Half-width baseline CNN · INT8 PTQ, trained from scratch | 59.70% | 69.40% / 36.60% | 0.360 | **Try pruning the last stage only.** Keep the first two widths at 4/8 and compare a 12-channel final stage with the existing 16-channel stage. Compare pruning plus fine-tuning with direct training at 4/8/12 and repeat the original single-seed result across three seeds. |

Use the same calibration window IDs and a validation-derived cutoff for each paired comparison. Report pooled, Tanzania, and UK recall and false alarms after transferring that cutoff. At the same estimated 0.406 µJ, supervised compact PTQ already reaches 53.76% pooled recall at 0.25% false alarms with the transferred cutoff, and the distilled variant reaches 50.32% at 0.14%.

## 14. Original notebook INT8 and lower-bit evaluation coverage

Every one of the 14 model/frontend families in scope has at least one evaluated INT8 reference. The previous shortlist ranks the strongest points below 1 estimated µJ/window using the standard INT8 cost convention. The full inventory contains 43 such evaluation rows, 24 of which are below 1 µJ. This includes both appearances of the same static INT8 two-layer flux benchmark.

The lower-bit column records training or simulation evidence. The baseline, BC-ResNet and MobileNetV2 4/8-bit variants bake lower-bit weights into an ORT INT8 graph. Each tested pruning target has an evaluated ordinary INT8 control at the same pruning target. The two-layer flux MLP has an evaluated static INT8 reference for its Brevitas and HGQ2 comparisons. The savings assigned to packed or simulated precision remain projected.

| Model / frontend family | Best standard INT8 pooled recall / estimated µJ | Best standard INT8 below 1 µJ | Lower-than-8-bit evidence |
|---|---:|---:|---|
| TC-ResNet8 · 40-band log-mel | 74.00% / 2.414 | 63.00% / 0.69 | — |
| MobileNetV2 · 40-band log-mel | 74.30% / 2.63 | 62.00% / 0.67 | 4/8-bit weight QAT with ORT INT8 evaluation |
| Small DenseNet · 48-band log-mel | 73.16% / 0.777 | 73.16% / 0.777 | — |
| Wide DS-CNN · 48-band log-mel | 72.67% / 0.696 | 72.67% / 0.696 | — |
| Baseline CNN · 32-band log-mel | 72.20% / 1.05 | — | — |
| Compact DS-CNN · 48-band log-mel | 70.79% / 0.406 | 70.79% / 0.406 | — |
| BC-ResNet-1.25 · 40-band log-mel | 70.60% / 2.59 | 59.00% / 0.68 | 4/8-bit weight QAT with ORT INT8 evaluation |
| Baseline CNN · 40-band log-mel + SNR mixing | 61.70% / 1.11 | 59.70% / 0.36 | — |
| Baseline CNN · original 128-band log-mel | 36.90% / 0.88 | 36.90% / 0.88 | 4/8-bit weight QAT with ORT INT8 evaluation |
| MFCC flux MLP · two layers | 34.60% / 0.351 | 34.60% / 0.351 | Simulated 6-bit, 4-bit, mixed precision and HGQ2 |
| MFCC flux MLP · three layers | 34.00% / 0.43 | 34.00% / 0.43 | — |
| MFCC 1D CNN | 30.80% / 0.641 | 30.80% / 0.641 | — |
| MFCC flux logistic regression | 27.50% / 0.239 | 27.50% / 0.239 | — |
| MFCC 2D CNN | 20.10% / 1.217 | — | — |

TC-ResNet8 has standalone FP32 results for seeds 0–2. The saved full-width INT8 PTQ and INT8 QAT results use seed 1. Seeds 0 and 2 are the outstanding evaluations if the report requires matched full-width INT8 coverage for every FP32 seed. The flux MLP’s extra-trained FP32 control also has no separately evaluated static ORT INT8 export from that exact checkpoint. These are run-level gaps within families that already have evaluated INT8 models.

## 15. INT8 QAT follow-up

Three epochs of QAT fine-tuning used Adam with an initial learning rate of 0.0003, cosine decay and batch size 128. The MFCC runs reuse all three saved FP32 seeds. The other models were trained again with seed 0 because their original checkpoints were unavailable. The 32-band CNN and DenseNet followed their notebook pretraining schedules. The compact DS-CNN runs used a five-epoch warm-up, with five epochs for the wide teacher and five for the distilled student. Observers were frozen for the final epoch. The converted PyTorch QNNPACK classifiers ran with 8-bit weights and 8-bit activations on the full saved validation and test splits. Each convolution and linear layer's tensor dtypes were checked at runtime. Cost uses the corresponding PTQ architecture and the course budget rules. Host p99 uses one thread at batch 1.

Nominal test recall uses the split-local 1% false-alarm benchmark. The validation cutoff is transferred unchanged for the final two metrics. The paired PTQ recall uses the same starting weights. The MFCC rows use the original calibrated ORT exports, so those comparisons also change the inference backend. The other paired values use QNNPACK PTQ. The retrained seed-0 models use independent starts from the runs in the notebook result tables. For the 32-band CNN, a same-checkpoint QNNPACK PTQ control scored 73.26% nominal pooled recall and 48.98% recall at 0.095% false alarms with the transferred cutoff. QAT reached 75.03% nominal recall and 47.17% recall at the same false-alarm rate. The QAT comparison includes three extra training epochs.

| Configuration | Seed | Pooled recall | Paired PTQ recall | PR-AUC | Tanzania recall | UK recall | Recall at validation cutoff | False alarms at validation cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32-band baseline, FFT 512 | 0 | 75.03% | 73.26% | 0.9312 | 89.86% | 34.36% | 47.17% | 0.10% |
| Compact DS-CNN | 0 | 70.58% | 71.31% | 0.9075 | 83.09% | 33.55% | 57.64% | 0.13% |
| Distilled compact DS-CNN | 0 | 69.71% | 69.62% | 0.9134 | 83.21% | 36.32% | 53.18% | 0.16% |
| Small DenseNet | 0 | 73.22% | 73.00% | 0.9527 | 81.97% | 46.09% | 43.96% | 0.03% |
| Pruned DenseNet | 0 | 78.71% | 72.57% | 0.9649 | 86.68% | 55.86% | 51.15% | 0.10% |
| MFCC 2D CNN | 0 | 37.00% | 43.36% | 0.7765 | 43.55% | 30.46% | 6.66% | 0.00% |
| MFCC 2D CNN | 1 | 8.18% | 8.09% | 0.4545 | 0.88% | 29.80% | 4.80% | 0.00% |
| MFCC 2D CNN | 2 | 7.18% | 8.87% | 0.4040 | 0.29% | 29.80% | 4.63% | 0.00% |
| MFCC 1D CNN | 0 | 22.50% | 22.24% | 0.6185 | 20.15% | 28.66% | 4.93% | 0.00% |
| MFCC 1D CNN | 1 | 35.92% | 37.13% | 0.7618 | 37.24% | 28.18% | 21.59% | 0.22% |
| MFCC 1D CNN | 2 | 32.58% | 33.02% | 0.7133 | 38.01% | 28.99% | 15.19% | 0.13% |
| MFCC flux logistic | 0 | 28.30% | 26.74% | 0.7722 | 37.42% | 1.95% | 41.41% | 4.06% |
| MFCC flux logistic | 1 | 29.12% | 28.00% | 0.7716 | 38.48% | 1.79% | 42.93% | 4.54% |
| MFCC flux logistic | 2 | 28.69% | 27.87% | 0.7733 | 37.07% | 1.63% | 43.01% | 4.57% |
| MFCC flux MLP (3 layers) | 0 | 34.40% | 33.41% | 0.8273 | 44.43% | 4.40% | 41.15% | 2.22% |
| MFCC flux MLP (3 layers) | 1 | 36.26% | 35.48% | 0.8305 | 45.61% | 4.89% | 43.44% | 2.22% |
| MFCC flux MLP (3 layers) | 2 | 32.41% | 32.97% | 0.8275 | 42.90% | 3.42% | 41.58% | 2.00% |

Pruned DenseNet leads the filtered ranking in this seed-0 follow-up. With the same starting weights and QNNPACK backend, nominal pooled recall was 72.57% after PTQ and 78.71% after the extra QAT fine-tuning. With each model's validation cutoff carried into test, PTQ produced 54.35% recall at 0.159% false alarms and QAT produced 51.15% recall at 0.095%. Both variants have a counted cost of 0.458 µJ per window.
