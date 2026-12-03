# HumBug mosquito detection

## 1. Audio features and model architectures

We classify 1.92-second audio windows from HumBugDB. The unseen test set combines field recordings from Tanzania and lab recordings from the UK. We tested two audio representations.

- **Log-Mel spectrograms** represent how energy in each mel frequency band changes over time.
- **Mel-frequency cepstral coefficients (MFCCs)** summarize spectral shape using 20 coefficients per frame.

Throughout, pooled test recall refers to the course’s nominal 1% false-alarm benchmark, which sets the threshold using test background scores.

### MFCC models

The **two-layer MLP** had the highest mean pooled test recall among the MFCC architectures in the three-seed sweep. It reached **34.8% in FP32** and **34.6% with INT8 post-training quantization**. It takes 20 flux features, each the mean absolute frame-to-frame change in one coefficient. The 20 → 32 → 2 model has one ReLU hidden layer and **738 trainable parameters**, including biases.

The other MFCC models were a three-layer flux MLP (34.0% FP32 recall), a temporal 1D CNN (30.9%), flux logistic regression (27.3%), and a 2D CNN on the coefficient-by-time matrix (20.2%). The two-layer MLP uses 704 model MACs per window, and the full pipeline uses about 1.01 million MAC-equivalents with the original 128-band frontend. [MFCC architecture sweep](NOTEBOOK_EXPERIMENTS.md#7-mfcc-features-and-lightweight-classifiers)

### Log-Mel spectrogram models

| Model | Architecture and result |
|---|---|
| **Original baseline** | Untweaked course run. Three strided 2D convolutions with 8 → 16 → 32 channels, global average pooling, and a two-logit head on 128-band log-Mel inputs. FP32 recall was 85.4% on validation and 25.0% on the pooled unseen test set. |
| **Base CNN** | The notebook’s name for the three-stage 2D CNN used with the updated frontend and training recipe. Band-limited log-Mel with training-time noise mixing reached 61.7% FP32 recall with 40 bands and 72.1% with 32 bands and a 512-point FFT. |
| **Depthwise-separable CNN (DS-CNN)** | A strided convolution followed by three depthwise–pointwise blocks on 48-band log-Mel inputs. Wide and compact versions reached 72.7% and 67.4% FP32 recall, respectively. |
| **Small DenseNet** | Two dense blocks concatenate earlier feature maps on 48-band inputs. Each dense layer adds four channels in the full model and two in the pruned version. |
| **TC-ResNet8** | A temporal 1D residual CNN that treats the 40 mel bands as channels and convolves over time. |
| **BC-ResNet-1.25** | Broadcast residual blocks process the frequency and time axes separately on 40-band inputs. |
| **MobileNetV2** | Inverted residual blocks use pointwise expansion, depthwise convolution, and pointwise projection on 40-band inputs. |

The architecture comparisons reflect the full pipelines, including differences in features and training. [FP32 results](NOTEBOOK_EXPERIMENTS.md#fp32-reference-evaluations) · [Spectrogram model definitions](NOTEBOOK_EXPERIMENTS.md#4-depthwise-separable-cnn-and-small-densenet)

## 2. Compression techniques and their effects

We used post-training quantization and quantization-aware training to lower precision, pruning to reduce model size, and distillation to recover recall in smaller models. The examples below pair each technique with its effect on recall and estimated MCU energy per audio window, including feature extraction.

### Start with INT8 post-training quantization

We first quantized the trained weights and activations to INT8. The original run went from **25.0% to 24.3% recall** and landed at **1.358 µJ per window**. Wide DS-CNN went from **72.7% to 72.03%** at **0.696 µJ**, and the two-layer MFCC MLP went from **34.8% to 34.6%** at **0.351 µJ**. Each model lost less than one percentage point of recall. The report supplies the MCU energy estimate for the INT8 side of these pairs, which we use as the starting cost for the later comparisons. [FP32 results](NOTEBOOK_EXPERIMENTS.md#fp32-reference-evaluations) · [INT8 costs](NOTEBOOK_EXPERIMENTS.md#budget-passing-8-bit-and-lower-results-by-pooled-recall)

### Remove channels or store fewer weights

With INT8 in place, we looked at how much work we could remove. **Structured channel pruning** took MobileNetV2 to a target of 60% of its original parameters, followed by fine-tuning with distillation. Recall fell **3.0 points, from 74.3% to 71.3%**, while energy fell **42%, from 2.63 to 1.52 µJ**. The smaller network also cut total MACs from 931,056 to 694,930. With Small DenseNet, reducing each dense layer from four new channels to two saved a similar **41%**, from **0.777 to 0.458 µJ**, with a larger recall drop of **12.65 points**, from **73.16% to 60.51%** in the INT8 PTQ comparison. [MobileNetV2 compression results](NOTEBOOK_EXPERIMENTS.md#6-baseline-cnn-bc-resnet-and-mobilenetv2-compression-ladder) · [DenseNet pruning results](NOTEBOOK_EXPERIMENTS.md#4-depthwise-separable-cnn-and-small-densenet)

**Unstructured magnitude pruning** kept MobileNetV2’s layer shapes and zeroed 75% of its weights. With indexed sparse weight storage, projected energy fell **40%, from 2.63 to 1.58 µJ**, while recall fell **6.5 points, from 74.3% to 67.8%**. The MAC count stayed at 931,056 because the projection kept dense execution. In this MobileNetV2 experiment, channel pruning saved slightly more energy and preserved more recall. [Sparse storage and MCU costs](NOTEBOOK_EXPERIMENTS.md#budget-passing-8-bit-and-lower-results-by-pooled-recall)

### Recover recall within the smaller model’s energy budget

Going from wide to compact DS-CNN lowered INT8 energy **42%, from 0.696 to 0.406 µJ**, while recall fell from **72.03% to 67.29%**. We then used the wide model as a teacher. **Knowledge distillation** brought the compact model up **3.50 points to 70.79%** at the same **0.406 µJ**, with 1,478 weight bytes and 589,644 total MACs. The teacher was used during training. [DS-CNN distillation results](NOTEBOOK_EXPERIMENTS.md#4-depthwise-separable-cnn-and-small-densenet)

**INT8 quantization-aware training (QAT)** also kept the inference cost fixed when the architecture and bit width stayed the same. With matched fine-tuning schedules, wide DS-CNN reached **72.67% with PTQ** and **72.48% with QAT**, both at **0.696 µJ**. The single-seed pruned DenseNet trial went from **72.57% with same-start PTQ to 78.71% after three extra QAT epochs**, both at **0.458 µJ**. When each model carried its validation threshold into test, DenseNet PTQ reached **54.35% recall at 0.159% false alarms**, and QAT reached **51.15% at 0.095% false alarms**. [Wide DS-CNN comparison](NOTEBOOK_EXPERIMENTS.md#4-depthwise-separable-cnn-and-small-densenet) · [DenseNet QAT follow-up](NOTEBOOK_EXPERIMENTS.md#15-int8-qat-follow-up)

### Pack lower-bit weights where they save energy

At the same pruned MobileNetV2 shape, we applied **mixed 4/8-bit weight QAT**. Projected weight storage fell from 8,097 to 4,607 bytes, and energy fell another **37%, from 1.52 to 0.96 µJ**, at the same 694,930 MACs. Recall moved from **71.3% to 74.0%**. Across both steps, the model went from **2.63 to 0.96 µJ**, about **63% less energy**, with recall going from **74.3% to 74.0%**. Recall was evaluated in ONNX Runtime INT8. The energy projection assumes packed weight reads, and the mixed-width run also used extra fine-tuning and different export quantization settings. [MobileNetV2 weights and costs](NOTEBOOK_EXPERIMENTS.md#budget-passing-8-bit-and-lower-results-by-pooled-recall)

### Lowering precision in the MFCC MLP saves less end to end

In the **Brevitas** sweep, the uniform 8-bit QAT MLP reached **34.0% recall at 0.356 projected µJ**. Moving to uniform 6-bit QAT saved about **9%**, reaching **33.3% at 0.325 µJ**. Uniform 4-bit QAT saved about **17%**, reaching **0.297 µJ**, with recall down to **10.5%**. Keeping the first layer at 8 bits and using 4 bits in the second recovered **33.7% recall at 0.351 µJ**, about **1%** below the 8-bit energy estimate. Putting the 4 bits in the first layer reached **0.302 µJ**, about **15%** lower, with **11.5% recall**. The first layer was the more sensitive of the two. [Brevitas precision sweep](NOTEBOOK_EXPERIMENTS.md#8-fixed-and-learned-precision-for-the-mfcc-flux-mlp)

**HGQ2** learned operand widths. Using static INT8 as the deployment comparison (**34.6% recall at 0.351 µJ**), the lighter precision penalty reached **34.3% at 0.346 projected µJ**, about **1%** less energy. The stronger penalty reached **33.7% at 0.342 projected µJ**, about **3%** less. Even though the stronger penalty cut classifier bit operations by about **38%**, the same MFCC frontend accounted for about **0.232 µJ** in arithmetic alone. That frontend cost explains why the savings on the classifier had a small effect on energy per audio window. [HGQ2 precision sweep](NOTEBOOK_EXPERIMENTS.md#8-fixed-and-learned-precision-for-the-mfcc-flux-mlp)

## 3. Apply the MCU energy cuts

**First cut · 4 µJ per window.** Start with the 77 evaluations in the Chit 5 deployment ranking, including projected fits. The ranking applies the counted limits of 16 KiB for weights, 32 KiB for peak model activations, and 100 ms at 50 MMAC/s. The highest estimated energy in this field is **2.63 µJ**, so all **77 of 77** pass the energy ceiling. FP32 results provide the architecture reference for this comparison. [MCU budget and ranking](NOTEBOOK_EXPERIMENTS.md#12-mcu-budget-checks)

**Second cut · 1 µJ per window.** Now **51 of 77** evaluations remain. Use the 32-band Base CNN with INT8 QAT to show what the tighter target costs. It reaches **75.03% recall at 1.05 µJ** and drops out even though it has the second-highest nominal recall in the full ranking. Neither 32-band Base CNN evaluation nor either MFCC 2D CNN evaluation meets the tighter goal. The 128-band and 40-band 2D CNNs still have configurations in the running. [Deployment ranking](NOTEBOOK_EXPERIMENTS.md#budget-passing-8-bit-and-lower-results-by-pooled-recall)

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

![Three views of estimated MCU energy versus pooled test recall. The 4 µJ ceiling retains 77 evaluations, the 1 µJ cut retains 51, and seven distinct points form the updated frontier.](HUMBUG_BUDGET_FRONTIER.png)

A configuration lies on the frontier when no other eligible point delivers at least as much recall for at most as much energy, with an improvement on either measure. Recomputing from the current deployment ranking, including the INT8 QAT follow-up, leaves **seven distinct nominal pooled recall points**. The frontier is the same at both ceilings because every point above 1 µJ was already surpassed on recall by a lower-energy point. The two equivalent static INT8 MLP rows share one point. [Ranked evaluations](humbug_experiments_ranked_by_recall.csv) · [INT8 QAT follow-up](NOTEBOOK_EXPERIMENTS.md#15-int8-qat-follow-up)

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

- **Highest nominal recall at either ceiling · Pruned DenseNet with INT8 QAT.** Its **78.71% at 0.458 µJ** is the strongest reported nominal result and leaves substantial room under 1 µJ. It comes from a single-seed follow-up. At the transferred validation threshold, that run gave **51.15% recall at 0.095% false alarms**. [DenseNet QAT follow-up](NOTEBOOK_EXPERIMENTS.md#15-int8-qat-follow-up)
- **Lower energy with three-seed nominal evidence · Distilled compact DS-CNN.** It reaches **70.79% at 0.406 µJ**. At that same energy with the validation threshold carried into test, the distilled model reached **50.32% recall at 0.14% false alarms**, and the supervised INT8 PTQ student reached **53.76% at 0.25%**. That makes the supervised version the stronger three-seed compact candidate when recall with a transferred threshold is the priority and both are within the 1% false-alarm cap. [DS-CNN comparisons](NOTEBOOK_EXPERIMENTS.md#4-depthwise-separable-cnn-and-small-densenet)
- **Highest reported recall at a transferred threshold in the current ranking · Compact DS-CNN with INT8 QAT.** In one seed it reached **57.64% recall at 0.127% false alarms**, also at **0.406 µJ**. This comparison uses the 16 evaluations that report a transferred threshold and meet both the 1 µJ energy goal and the 1% test false-alarm cap. Use the three-seed PTQ result as the comparison when presenting this follow-up. [Ranked evaluations](humbug_experiments_ranked_by_recall.csv) · [Compact DS-CNN QAT follow-up](NOTEBOOK_EXPERIMENTS.md#15-int8-qat-follow-up)

For the final slide, lead with **pruned DenseNet** on the nominal benchmark and **compact DS-CNN** when the validation threshold must carry over to unseen recordings. Show the seed count and measured test false-alarm rate beside each transferred-threshold result.
