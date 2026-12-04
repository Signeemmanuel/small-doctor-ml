# HumBug mosquito detection

## 1. Audio features and model architectures

We classify 1.92-second audio windows from HumBugDB. The unseen test set combines field recordings from Tanzania and lab recordings from the UK. We tested two audio representations.

- **Log-Mel spectrograms** represent how energy in each mel frequency band changes over time.
- **Mel-frequency cepstral coefficients (MFCCs)** summarize spectral shape using 20 coefficients per frame.

Throughout, pooled test recall refers to the course’s nominal 1% false-alarm benchmark, which sets the threshold using test background scores.

### MFCC models

The **two-layer MLP** had the highest mean pooled test recall among the MFCC architectures in the three-seed sweep. It reached **34.8% in FP32** and **34.6% with INT8 post-training quantization**. It takes 20 flux features, each the mean absolute frame-to-frame change in one coefficient. The 20 → 32 → 2 model has one ReLU hidden layer and **738 trainable parameters**, including biases.

The other MFCC models were a three-layer flux MLP (34.0% FP32 recall), a temporal 1D CNN (30.9%), flux logistic regression (27.3%), and a 2D CNN on the coefficient-by-time matrix (20.2%). The two-layer MLP uses 704 model MACs per window, and the full pipeline uses about 1.01 million MAC-equivalents with the original 128-band frontend. [MFCC architecture sweep](03A_MFCC_Features_and_Classifier_Comparison.ipynb)

### Log-Mel spectrogram models

| Model | Architecture | Pooled test recall |
|---|---|---|
| **Original baseline** | Untweaked course run. Three strided 2D convolutions with 8 → 16 → 32 channels, global average pooling, and a two-logit head on 128-band log-Mel inputs. | **25.0% FP32** and **24.3% INT8 PTQ**. FP32 validation recall was 85.4%. |
| **Base CNN** | The notebook’s name for the three-stage 2D CNN used with band-limited log-Mel and training-time noise mixing. | **61.7% FP32** with 40 bands. The 32-band, 512-point FFT version reached **72.1% FP32** and **72.2% INT8 PTQ**. |
| **Depthwise-separable CNN (DS-CNN)** | A strided convolution followed by three depthwise–pointwise blocks on 48-band log-Mel inputs. | Wide and compact versions reached **72.7%** and **67.4% FP32**, respectively. Their supervised INT8 PTQ runs reached **72.03%** and **67.29%**. |
| **Small DenseNet** | Two dense blocks concatenate earlier feature maps on 48-band inputs. Each dense layer adds four channels in the full model and two in the pruned version. | **73.16%** full and **60.51%** pruned with INT8 PTQ. The pruned model reached **78.71%** in the single-seed INT8 QAT follow-up. |
| **TC-ResNet8** | A temporal 1D residual CNN that treats the 40 mel bands as channels and convolves over time. | **70.0% FP32** across three seeds. The selected seed reached **71.6% INT8 PTQ** and **74.0% INT8 QAT**. |
| **BC-ResNet-1.25** | Broadcast residual blocks process the frequency and time axes separately on 40-band inputs. | **70.6% INT8 PTQ**, full width. |
| **MobileNetV2** | Inverted residual blocks use pointwise expansion, depthwise convolution, and pointwise projection on 40-band inputs. | **74.3% INT8 PTQ**, full width. |

The architecture comparisons reflect the full pipelines, including differences in features and training. [FP32 comparison in the report](report/main.pdf) · [Spectrogram model definitions](02B_DS_CNN_and_Small_DenseNet_Compression.ipynb)

## 2. Compression techniques and their effects

We used post-training quantization and quantization-aware training to lower precision, pruning to reduce model size, and distillation to recover recall in smaller models. The examples below pair each technique with its effect on recall and estimated MCU energy per audio window, including feature extraction.

### Start with INT8 post-training quantization

We first quantized the trained weights and activations to INT8. The original run went from **25.0% to 24.3% recall** and landed at **1.358 µJ per window**. Wide DS-CNN went from **72.7% to 72.03%** at **0.696 µJ**, and the two-layer MFCC MLP went from **34.8% to 34.6%** at **0.351 µJ**. Each model lost less than one percentage point of recall. The report supplies the MCU energy estimate for the INT8 side of these pairs, which we use as the starting cost for the later comparisons. [FP32 comparison in the report](report/main.pdf) · [Baseline notebook](01_HumBugDB_Exploration_and_LogMel_CNN_Baseline.ipynb) · [INT8 costs](humbug_experiments_ranked_by_recall.csv)

### Remove channels or store fewer weights

With INT8 in place, we looked at how much work we could remove. **Structured channel pruning** took MobileNetV2 to a target of 60% of its original parameters, followed by fine-tuning with distillation. Recall fell **3.0 points, from 74.3% to 71.3%**, while energy fell **42%, from 2.63 to 1.52 µJ**. The smaller network also cut total MACs from 931,056 to 694,930. With Small DenseNet, reducing each dense layer from four new channels to two saved a similar **41%**, from **0.777 to 0.458 µJ**, with a larger recall drop of **12.65 points**, from **73.16% to 60.51%** in the INT8 PTQ comparison. [MobileNetV2 compression results](02D_Baseline_BC_ResNet_and_MobileNetV2_Compression.ipynb) · [DenseNet pruning results](02B_DS_CNN_and_Small_DenseNet_Compression.ipynb)

**Unstructured magnitude pruning** kept MobileNetV2’s layer shapes and zeroed 75% of its weights. With indexed sparse weight storage, projected energy fell **40%, from 2.63 to 1.58 µJ**, while recall fell **6.5 points, from 74.3% to 67.8%**. The MAC count stayed at 931,056 because the projection kept dense execution. In this MobileNetV2 experiment, channel pruning saved slightly more energy and preserved more recall. [Sparse storage and MCU costs](humbug_experiments_ranked_by_recall.csv)

### Recover recall within the smaller model’s energy budget

Going from wide to compact DS-CNN lowered INT8 energy **42%, from 0.696 to 0.406 µJ**, while recall fell from **72.03% to 67.29%**. We then used the wide model as a teacher. **Knowledge distillation** brought the compact model up **3.50 points to 70.79%** at the same **0.406 µJ**, with 1,478 weight bytes and 589,644 total MACs. The teacher was used during training. [DS-CNN distillation results](02B_DS_CNN_and_Small_DenseNet_Compression.ipynb)

**INT8 quantization-aware training (QAT)** also kept the inference cost fixed when the architecture and bit width stayed the same. With matched fine-tuning schedules, wide DS-CNN reached **72.67% with PTQ** and **72.48% with QAT**, both at **0.696 µJ**. The single-seed pruned DenseNet trial went from **72.57% with same-start PTQ to 78.71% after three extra QAT epochs**, both at **0.458 µJ**. When each model carried its validation threshold into test, DenseNet PTQ reached **54.35% recall at 0.159% false alarms**, and QAT reached **51.15% at 0.095% false alarms**. [Wide DS-CNN comparison](02B_DS_CNN_and_Small_DenseNet_Compression.ipynb) · [DenseNet QAT follow-up](#int8-qat-follow-up)

### Pack lower-bit weights where they save energy

At the same pruned MobileNetV2 shape, we applied **mixed 4/8-bit weight QAT**. Projected weight storage fell from 8,097 to 4,607 bytes, and energy fell another **37%, from 1.52 to 0.96 µJ**, at the same 694,930 MACs. Recall moved from **71.3% to 74.0%**. Across both steps, the model went from **2.63 to 0.96 µJ**, about **63% less energy**, with recall going from **74.3% to 74.0%**. Recall was evaluated in ONNX Runtime INT8. The energy projection assumes packed weight reads, and the mixed-width run also used extra fine-tuning and different export quantization settings. [MobileNetV2 weights and costs](humbug_experiments_ranked_by_recall.csv)

### Lowering precision in the MFCC MLP saves less end to end

In the **Brevitas** sweep, the uniform 8-bit QAT MLP reached **34.0% recall at 0.356 projected µJ**. Moving to uniform 6-bit QAT saved about **9%**, reaching **33.3% at 0.325 µJ**. Uniform 4-bit QAT saved about **17%**, reaching **0.297 µJ**, with recall down to **10.5%**. Keeping the first layer at 8 bits and using 4 bits in the second recovered **33.7% recall at 0.351 µJ**, about **1%** below the 8-bit energy estimate. Putting the 4 bits in the first layer reached **0.302 µJ**, about **15%** lower, with **11.5% recall**. The first layer was the more sensitive of the two. [Brevitas precision sweep](03B_MFCC_Flux_MLP_Quantization.ipynb)

**HGQ2** learned operand widths. Using static INT8 as the deployment comparison (**34.6% recall at 0.351 µJ**), the lighter precision penalty reached **34.3% at 0.346 projected µJ**, about **1%** less energy. The stronger penalty reached **33.7% at 0.342 projected µJ**, about **3%** less. Even though the stronger penalty cut classifier bit operations by about **38%**, the same MFCC frontend accounted for about **0.232 µJ** in arithmetic alone. That frontend cost explains why the savings on the classifier had a small effect on energy per audio window. [HGQ2 precision sweep](03B_MFCC_Flux_MLP_Quantization.ipynb)

## 3. Apply the MCU energy cuts

**First cut · 4 µJ per window.** Start with the 77 evaluations in the Chit 5 deployment ranking, including projected fits. The ranking applies the counted limits of 16 KiB for weights, 32 KiB for peak model activations, and 100 ms at 50 MMAC/s. The highest estimated energy in this field is **2.63 µJ**, so all **77 of 77** pass the energy ceiling. FP32 results provide the architecture reference for this comparison. [MCU target](targets.md#mcu-a-microcontroller-cortex-m4m7-class-emulated) · [Deployment ranking](humbug_experiments_ranked_by_recall.csv)

**Second cut · 1 µJ per window.** Now **51 of 77** evaluations remain. Use the 32-band Base CNN with INT8 QAT to show what the tighter target costs. It reaches **75.03% recall at 1.05 µJ** and drops out even though it has the second-highest nominal recall in the full ranking. Neither 32-band Base CNN evaluation nor either MFCC 2D CNN evaluation meets the tighter goal. The 128-band and 40-band 2D CNNs still have configurations in the running. [Deployment ranking](humbug_experiments_ranked_by_recall.csv)

| Evaluated model family | At or below 4 µJ | At or below 1 µJ |
|---|---:|---:|
| Log-Mel 2D CNN, including the original run and Base CNN variants | 23 | 13 |
| DS-CNN, wide and compact | 7 | 7 |
| Small DenseNet, full and pruned | 4 | 4 |
| TC-ResNet8 | 5 | 2 |
| BC-ResNet-1.25 | 9 | 3 |
| MobileNetV2 | 9 | 4 |
| MFCC classifiers | 20 | 18 |
| **Total evaluated configurations** | **77** | **51** |

## 4. Reveal the Pareto frontier

### Data for the scatter plots

Use **estimated energy per audio window** for x and **nominal pooled test recall at the 1% false-alarm benchmark** for y. The table keeps the precision available in the source ranking. The **4 µJ** view uses all 77 rows. In the **1 µJ** view, retain rows marked **Yes** and fade rows marked **No**. The frontier uses the **Yes** entries in the last column. **P49 and P50 overlap**, so draw a single marker at that coordinate. Cost evidence distinguishes counted MCU estimates from projected packed or simulated fits. [Source ranking](humbug_experiments_ranked_by_recall.csv)

| Point ID | Model or configuration | Evaluation | Energy (µJ/window) | Pooled recall (%) | Cost evidence | ≤ 1 µJ | Pareto frontier |
|---|---|---|---:|---:|---|:---:|---|
| P01 | Pruned DenseNet | INT8 QAT (QNNPACK) | 0.458 | 78.7105 | Counted | Yes | Yes |
| P02 | 32-band Base CNN, FFT 512 | INT8 QAT (QNNPACK) | 1.050 | 75.0325 | Counted | No | No |
| P03 | MobileNetV2, Uncompressed | INT8 PTQ | 2.630 | 74.30 | Counted | No | No |
| P04 | MobileNetV2, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 1.590 | 74.20 | Projected | No | No |
| P05 | TC-ResNet8, fine-tuned from seed 1 | QNNPACK INT8 QAT | 2.414 | 74.00 | Counted | No | No |
| P06 | MobileNetV2, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.960 | 74.00 | Projected | Yes | No |
| P07 | Small DenseNet | INT8 QAT (QNNPACK) | 0.777 | 73.2151 | Counted | Yes | No |
| P08 | Small DenseNet | INT8 QOperator PTQ | 0.777 | 73.16 | Counted | Yes | No |
| P09 | MobileNetV2, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.750 | 73.00 | Projected | Yes | No |
| P10 | Fine-tuned wide DS-CNN | INT8 PTQ | 0.696 | 72.67 | Counted | Yes | No |
| P11 | Wide DS-CNN | Fixed-grid INT8 QAT export | 0.696 | 72.48 | Counted | Yes | No |
| P12 | 32-band Base CNN, FFT 512 | INT8 PTQ | 1.050 | 72.20 | Counted | No | No |
| P13 | Wide DS-CNN | INT8 PTQ | 0.696 | 72.03 | Counted | Yes | No |
| P14 | TC-ResNet8, selected seed 1 | INT8 PTQ | 2.414 | 71.60 | Counted | No | No |
| P15 | MobileNetV2, 60% parameter target | INT8 PTQ | 1.520 | 71.30 | Counted | No | No |
| P16 | TC-ResNet8, 75% of channels kept | INT8 PTQ | 1.420 | 71.10 | Counted | No | No |
| P17 | MobileNetV2, 40% parameter target | INT8 PTQ | 1.150 | 70.90 | Counted | No | No |
| P18 | Distilled compact DS-CNN | INT8 PTQ | 0.406 | 70.79 | Counted | Yes | Yes |
| P19 | BC-ResNet-1.25, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 1.880 | 70.70 | Projected | No | No |
| P20 | BC-ResNet-1.25, Uncompressed | INT8 PTQ | 2.590 | 70.60 | Counted | No | No |
| P21 | Compact DS-CNN | INT8 QAT (QNNPACK) | 0.406 | 70.5755 | Counted | Yes | No |
| P22 | Distilled compact DS-CNN | INT8 QAT (QNNPACK) | 0.406 | 69.7101 | Counted | Yes | No |
| P23 | BC-ResNet-1.25, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 1.190 | 67.80 | Projected | No | No |
| P24 | BC-ResNet-1.25, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.890 | 67.80 | Projected | Yes | No |
| P25 | MobileNetV2, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 1.580 | 67.80 | Projected | No | No |
| P26 | Compact DS-CNN | INT8 PTQ | 0.406 | 67.29 | Counted | Yes | No |
| P27 | MobileNetV2, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.460 | 64.80 | Projected | Yes | No |
| P28 | BC-ResNet-1.25, 60% parameter target | INT8 PTQ | 1.570 | 64.70 | Counted | No | No |
| P29 | BC-ResNet-1.25, 40% parameter target | INT8 PTQ | 1.140 | 64.30 | Counted | No | No |
| P30 | BC-ResNet-1.25, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 1.830 | 64.20 | Projected | No | No |
| P31 | TC-ResNet8, 50% of channels kept | INT8 PTQ | 0.690 | 63.00 | Counted | Yes | No |
| P32 | MobileNetV2, 25% parameter target | INT8 PTQ | 0.670 | 62.00 | Counted | Yes | No |
| P33 | 40-band Base CNN + SNR mixing | INT8 PTQ | 1.110 | 61.70 | Counted | No | No |
| P34 | BC-ResNet-1.25, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.550 | 61.40 | Projected | Yes | No |
| P35 | 40-band Base CNN + QAT8 | INT8 PTQ after QAT | 1.110 | 61.20 | Counted | No | No |
| P36 | Pruned DenseNet | INT8 QOperator PTQ | 0.458 | 60.51 | Counted | Yes | No |
| P37 | TC-ResNet8, 35% of channels kept | INT8 PTQ | 0.430 | 60.20 | Counted | Yes | No |
| P38 | Full-width distilled 40-band Base CNN | INT8 PTQ | 1.110 | 59.80 | Counted | No | No |
| P39 | Half-width 40-band Base CNN, trained from scratch | INT8 PTQ | 0.360 | 59.70 | Counted | Yes | Yes |
| P40 | BC-ResNet-1.25, 25% parameter target | INT8 PTQ | 0.680 | 59.00 | Counted | Yes | No |
| P41 | 40-band Base CNN, 75% of filters kept | INT8 PTQ | 0.680 | 58.20 | Counted | Yes | No |
| P42 | 40-band Base CNN, 50% of filters kept | INT8 PTQ | 0.360 | 55.10 | Counted | Yes | No |
| P43 | Half-width distilled 40-band Base CNN | INT8 PTQ | 0.360 | 50.00 | Counted | Yes | No |
| P44 | 128-band 2D CNN, 60% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.620 | 38.40 | Projected | Yes | No |
| P45 | 128-band 2D CNN, 60% parameter target | INT8 PTQ | 0.880 | 36.90 | Counted | Yes | No |
| P46 | 128-band 2D CNN, 40% parameter target | INT8 PTQ | 0.680 | 36.10 | Counted | Yes | No |
| P47 | 128-band 2D CNN, 75% unstructured sparsity | INT8 PTQ, sparse storage projected | 0.890 | 35.00 | Projected | Yes | No |
| P48 | 128-band 2D CNN, Unpruned + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.900 | 34.60 | Projected | Yes | No |
| P49 | Two-layer MFCC flux MLP | INT8 PTQ | 0.351 | 34.60 | Counted | Yes | Yes |
| P50 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | ONNX static int8 | 0.351 | 34.60 | Counted | Yes | Shares P49 |
| P51 | 128-band 2D CNN, 40% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.500 | 34.50 | Projected | Yes | No |
| P52 | Three-layer MFCC flux MLP | INT8 QAT (QNNPACK) | 0.430 | 34.3574 | Counted | Yes | No |
| P53 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Mixed 8 → 4 bits PTQ | 0.351 | 34.30 | Projected | Yes | No |
| P54 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Uniform 8-bit PTQ | 0.356 | 34.10 | Projected | Yes | No |
| P55 | Three-layer MFCC flux MLP | INT8 PTQ | 0.430 | 34.00 | Counted | Yes | No |
| P56 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Uniform 8-bit QAT | 0.356 | 34.00 | Projected | Yes | No |
| P57 | 128-band 2D CNN, Uncompressed | INT8 PTQ | 1.360 | 33.90 | Counted | No | No |
| P58 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Mixed 8 → 4 bits QAT | 0.351 | 33.70 | Projected | Yes | No |
| P59 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Uniform 6-bit QAT | 0.325 | 33.30 | Projected | Yes | Yes |
| P60 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Uniform 6-bit PTQ | 0.325 | 33.00 | Projected | Yes | No |
| P61 | MFCC 1D CNN | INT8 PTQ | 0.641 | 30.80 | Counted | Yes | No |
| P62 | MFCC 1D CNN | INT8 QAT (QNNPACK) | 0.641 | 30.3332 | Counted | Yes | No |
| P63 | 128-band log-Mel 2D CNN, MFCC sweep reference | INT8 PTQ | 1.358 | 29.50 | Counted | No | No |
| P64 | MFCC flux logistic regression | INT8 QAT (QNNPACK) | 0.239 | 28.7033 | Counted | Yes | Yes |
| P65 | MFCC flux logistic regression | INT8 PTQ | 0.239 | 27.50 | Counted | Yes | No |
| P66 | 128-band 2D CNN, three-seed rerun | INT8 PTQ | 1.358 | 26.70 | Counted | No | No |
| P67 | 128-band 2D CNN, 25% parameter target + QAT4 | 4/8-bit weight QAT → ORT INT8 | 0.370 | 25.10 | Projected | Yes | No |
| P68 | Original baseline | INT8 PTQ | 1.358 | 24.30 | Counted | No | No |
| P69 | 40-band Base CNN, 25% of filters kept | INT8 PTQ | 0.170 | 22.40 | Counted | Yes | Yes |
| P70 | MFCC 2D CNN | INT8 PTQ | 1.217 | 20.10 | Counted | No | No |
| P71 | 128-band 2D CNN, initial rerun | INT8 PTQ | 1.358 | 17.60 | Counted | No | No |
| P72 | MFCC 2D CNN | INT8 QAT (QNNPACK) | 1.217 | 17.4528 | Counted | No | No |
| P73 | 128-band 2D CNN, 25% parameter target | INT8 PTQ | 0.460 | 13.80 | Counted | Yes | No |
| P74 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Mixed 4 → 8 bits QAT | 0.302 | 11.50 | Projected | Yes | No |
| P75 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Uniform 4-bit QAT | 0.297 | 10.50 | Projected | Yes | No |
| P76 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Mixed 4 → 8 bits PTQ | 0.302 | 7.70 | Projected | Yes | No |
| P77 | Two-layer MFCC flux MLP, FFT 2048 / 128 mel | Uniform 4-bit PTQ | 0.297 | 7.10 | Projected | Yes | No |

### Updated Pareto frontier

A configuration lies on the frontier when no other eligible point delivers at least as much recall for at most as much energy, with an improvement on either measure. Recomputing from the current deployment ranking, including the INT8 QAT follow-up, leaves **seven distinct nominal pooled recall points**. The frontier is the same at both ceilings because every point above 1 µJ was already surpassed on recall by a lower-energy point. The two equivalent static INT8 MLP rows share one point. [Ranked evaluations](humbug_experiments_ranked_by_recall.csv) · [INT8 QAT follow-up](#int8-qat-follow-up)

| Configuration | Est. µJ/window | Pooled recall | Seeds |
|---|---:|---:|---:|
| 40-band Base CNN, 25% of filters kept, INT8 PTQ | 0.170 | 22.40% | 1 |
| MFCC flux logistic regression, INT8 QAT | 0.239 | 28.70% | 3 |
| Two-layer MFCC flux MLP, uniform 6-bit QAT | 0.325 projected | 33.30% | 3 |
| Two-layer MFCC flux MLP, static INT8 PTQ | 0.351 | 34.60% | 3 |
| Half-width 40-band Base CNN, trained from scratch, INT8 PTQ | 0.360 | 59.70% | 1 |
| Distilled compact DS-CNN, INT8 PTQ | 0.406 | 70.79% | 3 |
| Pruned DenseNet, INT8 QAT | 0.458 | 78.71% | 1 |

Read the frontier from left to right. The heavily pruned Base CNN has the lowest energy, followed by the MFCC classifiers. The half-width Base CNN takes recall to **59.70% at 0.360 µJ**. Moving from there to the distilled compact DS-CNN spends another **0.046 µJ** and gains **11.09 percentage points** of recall. The pruned DenseNet adds a further **7.92 points** for **0.052 µJ** more in the saved runs.

## 5. Discuss the finalists

- **Highest nominal recall at either ceiling · Pruned DenseNet with INT8 QAT.** Its **78.71% at 0.458 µJ** is the strongest reported nominal result and leaves substantial room under 1 µJ. It comes from a single-seed follow-up. At the transferred validation threshold, that run gave **51.15% recall at 0.095% false alarms**. [DenseNet QAT follow-up](#int8-qat-follow-up)
- **Lower energy with three-seed nominal evidence · Distilled compact DS-CNN.** It reaches **70.79% at 0.406 µJ**. At that same energy with the validation threshold carried into test, the distilled model reached **50.32% recall at 0.14% false alarms**, and the supervised INT8 PTQ student reached **53.76% at 0.25%**. That makes the supervised version the stronger three-seed compact candidate when recall with a transferred threshold is the priority and both are within the 1% false-alarm cap. [DS-CNN comparisons](02B_DS_CNN_and_Small_DenseNet_Compression.ipynb)
- **Highest reported recall at a transferred threshold in the current ranking · Compact DS-CNN with INT8 QAT.** In one seed it reached **57.64% recall at 0.127% false alarms**, also at **0.406 µJ**. This comparison uses the 16 evaluations that report a transferred threshold and meet both the 1 µJ energy goal and the 1% test false-alarm cap. Use the three-seed PTQ result as the comparison when presenting this follow-up. [Ranked evaluations](humbug_experiments_ranked_by_recall.csv) · [Compact DS-CNN QAT follow-up](#int8-qat-follow-up)

For the final slide, lead with **pruned DenseNet** on the nominal benchmark and **compact DS-CNN** when the validation threshold must carry over to unseen recordings. Show the seed count and measured test false-alarm rate beside each transferred-threshold result.

## INT8 QAT follow-up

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
