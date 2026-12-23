<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-2.2-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-2.3-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Matplotlib-3.10-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/scikit--learn-1.7-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/scikit--image-0.25-2C6E9E?style=for-the-badge&logo=python&logoColor=white" alt="scikit-image">
  <img src="https://img.shields.io/badge/joblib-Model%20Saving-4B8BBE?style=for-the-badge&logo=python&logoColor=white" alt="joblib">
  <img src="https://img.shields.io/badge/PyTorch-CNN%20(next%20step)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

# ☀️ Solar Panel Soiling Detection

**Classifying solar panel photos as _Clean_ or _Dirty_ with computer vision**

---

## 📌 Contents
- [Project Goal](#-project-goal)
- [Technologies](#-technologies)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation and Usage](#-installation-and-usage)
- [Step by Step](#-step-by-step)
- [Results](#-results)
- [Key Findings](#-key-findings)
- [Next Steps](#-next-steps)

---

## 🎯 Project Goal
Classify solar panel photos as **clean** or **dirty**.

Instead of applying a single method, the project **tries and compares several approaches** and picks the best one with a clear justification:
color spaces, histogram operations, filtering, masking, feature extraction and different classifiers.

Metrics: **Accuracy, Precision, Recall, F1, IoU**, plus **Clean Recall** and **Macro F1** (main selection metric).

---

## 🛠 Technologies

| Technology | Used for |
|---|---|
| ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) | Programming language |
| ![Jupyter](https://img.shields.io/badge/-Jupyter-F37626?logo=jupyter&logoColor=white) | One documented notebook per stage |
| ![OpenCV](https://img.shields.io/badge/-OpenCV-5C3EE8?logo=opencv&logoColor=white) | Image loading (`cv2.imread`), color space conversion (`cv2.cvtColor`), histogram equalization, CLAHE, filters |
| ![NumPy](https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white) | Numerical operations on images (mean, standard deviation, percentiles) |
| ![pandas](https://img.shields.io/badge/-pandas-150458?logo=pandas&logoColor=white) | Image list, feature table and result tables (CSV) |
| ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C?logo=plotly&logoColor=white) | All plots and visual comparisons |
| ![scikit-image](https://img.shields.io/badge/-scikit--image-2C6E9E?logo=python&logoColor=white) | Texture features (LBP, GLCM) |
| ![scikit-learn](https://img.shields.io/badge/-scikit--learn-F7931E?logo=scikitlearn&logoColor=white) | k-NN, SVM, Decision Tree, Random Forest, MLP, scaling, metrics, AUC |
| ![joblib](https://img.shields.io/badge/-joblib-4B8BBE?logo=python&logoColor=white) | Saving and loading the best model |
| ![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=pytorch&logoColor=white) | CNN (next step) |

---

## 🗂 Dataset
Solar panel photos taken on different days, 500×500 pixels.

- **683** photos were inspected, **614** were used.
- `Case study 1` was removed because it is a copy of the dirty test images.
- `Case study 2` was not used because it has no labels.

Because the photos are **burst shots** (the same panel photographed a few seconds apart), the data was split **by date, not randomly**. This prevents near-identical photos from appearing in both training and evaluation (data leakage).

| Set | Days | Images | Clean / Dirty | Purpose |
|---|---|---|---|---|
| **Train** | June 7 + July 4 | 341 | 156 / 185 | Train the models |
| **Validation** | July 5 | 61 | 28 / 33 | Select methods and models |
| **Test** | Dataset's test folder | 212 | 61 / 151 | One final, unbiased evaluation |

<p align="center">
  <img src="Results/grafikler/ornek_gorseller.png" width="80%" alt="Sample images">
</p>
<p align="center">
  <img src="Results/grafikler/sinif_dagilimi.png" width="60%" alt="Class distribution">
</p>

---

## 📁 Project Structure
```
Güneş_Paneli/
├── Code/
│   ├── gorsel_kayit.py          # Shared module: paths, oku() (read), kaydet() (save), image list
│   ├── 01_veri_kontrol.ipynb    # Data check, split, baseline
│   ├── 02_renk_uzayi.ipynb      # RGB / HSV / Lab / Gray comparison
│   ├── 03_histogram.ipynb       # equalizeHist and CLAHE experiments
│   ├── 04_filtreleme.ipynb      # Gaussian, Median, Bilateral experiments
│   ├── 05_oznitelik.ipynb       # Extraction of 45 features
│   ├── 06_klasik_ml.ipynb       # k-NN, SVM, Decision Tree, Random Forest
│   └── 07_klasik_test.ipynb     # Test result of the best classical model
├── Veri/                        # Data
│   └── Resized unprocessed images/
│       ├── Training data/{Clean, Dirty}
│       └── Testing data/{Clean, Dirty}
├── Output/                      # Sample processed images (1 clean + 1 dirty)
│   ├── Renk_Uzayi/              # Color spaces
│   ├── Histogram/
│   └── Filtreleme/              # Filtering
└── Results/
    ├── tablolar/                # All CSV results
    ├── grafikler/               # All plots
    └── modeller/                # klasik_en_iyi.pkl (best classical model)
```

---

## ⚙️ Installation and Usage
```bash
pip install opencv-python numpy pandas matplotlib scikit-learn scikit-image joblib jupyter
jupyter notebook
```
Run the notebooks **in order** (`01 → 07`). Each stage uses the decisions and tables saved by the previous one.

Every notebook follows the same layout: **goal / reason / rules** at the top, **Goal · Why · How it works · How to read** before each cell, line-by-line comments in the code and a **summary** at the end.

---

## 🔬 Step by Step

### 1️⃣ Data Check — `01_veri_kontrol.ipynb`
- Checked that every photo opens and has the correct size. The single 501×500 image was resized to 500×500.
- Split the data by date into train / validation / test.
- **Baseline:** a model that labels everything “dirty” gets **71% Accuracy** on the test set, because 71% of the test set is dirty. This shows that Accuracy alone is misleading, so **Macro F1**, which weights both classes equally, was chosen as the main metric (baseline: **0.416**).

---

### 2️⃣ Color Space Selection — `02_renk_uzayi.ipynb`
The mean and standard deviation of every channel were computed, and their ability to separate clean from dirty was measured with **AUC**.

| Color space | Train AUC | Validation AUC |
|---|---|---|
| **Lab** ✅ | **0.689** | **0.668** |
| Gray | 0.637 | 0.642 |
| RGB | 0.612 | 0.634 |
| HSV | 0.595 | 0.631 |

**Why Lab?** Lab separates brightness (L) from color (a, b). Dust neutralizes the panel's color: the blue panel turns gray, and the a and b values move toward the neutral point of 128.

<p align="center">
  <img src="Results/grafikler/renk_uzayi_karsilastirma.png" width="70%" alt="Color space comparison">
</p>

| Clean panel (Lab) | Dirty panel (Lab) |
|---|---|
| <img src="Output/Renk_Uzayi/Temiz_Lab/05_Lab_birlesik.png" width="100%"> | <img src="Output/Renk_Uzayi/Kirli_Lab/05_Lab_birlesik.png" width="100%"> |

---

### 3️⃣ Histogram Operations — `03_histogram.ipynb`
`equalizeHist` and **CLAHE** with different settings were applied to the L channel.

- CLAHE improved the train score (**0.716**) but lowered the validation score (**0.560**).
- No processing gave the best validation score (**0.643**).
- **Decision:** not applied, only reported as tested.

**Why didn't it work?** Equalization stretches each photo's contrast relative to itself. But the information dust provides is exactly the brightness and contrast level: a dirty panel is brighter and has lower contrast. Equalization erases this difference and amplifies small lighting variations on clean panels, making them look dirty.

<p align="center">
  <img src="Results/grafikler/histogram_karsilastirma.png" width="70%" alt="Histogram comparison">
</p>

| Original L | equalizeHist | CLAHE (4, 16) |
|---|---|---|
| <img src="Output/Histogram/Kirli/02_L_ham.png" width="100%"> | <img src="Output/Histogram/Kirli/03_L_equalizeHist.png" width="100%"> | <img src="Output/Histogram/Kirli/09_L_CLAHE_4_16.png" width="100%"> |

---

### 4️⃣ Filtering — `04_filtreleme.ipynb`
Gaussian, Median and Bilateral filters were tested. Acceptance threshold: beat “no filter” on validation by **at least 0.01**.

- Best candidate **Median 5**: only +0.007 on validation, −0.012 on train.
- **Decision:** did not pass the threshold, not applied.

**Why didn't it work?** The photos have no significant noise. Filters also smooth out fine patterns such as dust. Color averages are barely affected by filtering.

<p align="center">
  <img src="Results/grafikler/filtre_karsilastirma.png" width="70%" alt="Filter comparison">
</p>
<p align="center">
  <img src="Output/Filtreleme/Kirli/08_yakin_plan.png" width="70%" alt="Filters close-up">
</p>

---

### ⏭ Masking (skipped)
- **Surface mask** (removing the grid lines): the bright grid acted as a reference to compare the surface against. Removing it lost that information and lowered the score.
- **Dust mask** (thresholding): the threshold depends on lighting, so it worked well on train (0.78) but poorly on validation (0.61). Light dust is a thin layer, not a spot with clear edges.

---

### 5️⃣ Feature Extraction — `05_oznitelik.ipynb`
**45 features** in 4 groups were extracted from each photo:

| Group | Count | Content | Train AUC | Validation AUC |
|---|---|---|---|---|
| **Color** ✅ | 6 | Mean and standard deviation of the L, a, b channels | **0.689** | **0.668** |
| Percentile | 9 | 10th, 50th and 90th percentiles of the channels | 0.685 | 0.619 |
| Histogram | 16 | Histogram bins of the a and b channels | 0.638 | 0.597 |
| Texture | 14 | LBP + GLCM (contrast, homogeneity, energy, correlation) | 0.661 | 0.603 |

**Color** has the smallest gap between train and validation, so **color is the most stable information.**

<p align="center">
  <img src="Results/grafikler/oznitelik_grup_ozet.png" width="70%" alt="Feature groups">
</p>
<p align="center">
  <img src="Results/grafikler/oznitelik_auc_en_iyi15.png" width="70%" alt="Top 15 features">
</p>

---

### 6️⃣ Classical Machine Learning — `06_klasik_ml.ipynb`
5 feature sets × 4 models × different settings = **135 trainings**. Selection was based on **validation Macro F1**.

| Model | Settings tried |
|---|---|
| k-NN | k = 3, 5, 7, 9, 11 |
| SVM | linear and rbf kernel, different C and gamma |
| Decision Tree | max_depth = 3, 5, 7, unlimited |
| Random Forest | 100 / 300 trees, different depths |

🏆 **Best model:** only the 6 color features + **SVM (rbf, C=10, gamma=0.01)** · Validation Macro F1: **0.737**

**Why don't more features help?** As the number of features grew, the models memorized details specific to the training days. A small amount of stable information worked better than a large amount of unstable information.

<p align="center">
  <img src="Results/grafikler/klasik_ml_isi_haritasi.png" width="70%" alt="Model vs feature set heatmap">
</p>

---

### 7️⃣ Test Set Evaluation — `07_klasik_test.ipynb`
The selected model was run on the test set **once**, **without retraining**.

| | Accuracy | Precision | Recall | F1 | IoU | Clean Recall | Macro F1 |
|---|---|---|---|---|---|---|---|
| **Test** | **73.6%** | **95.2%** | 66.2% | 78.1% | 64.1% | **91.8%** | **0.724** |
| Validation | 73.8% | 77.4% | 72.7% | 75.0% | 60.0% | 75.0% | 0.737 |
| Baseline (test) | 71.2% | 71.2% | 100% | 83.2% | 71.2% | 0% | 0.416 |

| Confusion matrix | Accuracy by day |
|---|---|
| <img src="Results/grafikler/klasik_test_karisiklik_matrisi.png" width="100%"> | <img src="Results/grafikler/klasik_test_gunlere_gore.png" width="100%"> |

- Validation and test are almost identical → the model **generalizes to new days.**
- When it says “dirty” it is right **95%** of the time, and it finds **92%** of clean panels.
- **Weakness:** it misses one third of the dirty panels, mostly the **lightly soiled** panels from July 6 and 8.

---

## 📊 Results

| Model | Input | Validation Macro F1 | Test Macro F1 |
|---|---|---|---|
| Baseline | — | 0.351 | 0.416 |
| **SVM (rbf)** | 6 color features | 0.737 | **0.724** |
| MLP (64-32)* | 6 color features | 0.752 | 0.733 |
| Small CNN* | 128×128 photos | 0.768 | 0.806 |

<sub>* Preliminary results, notebooks to be added. CNN results are the average of 3 runs with different random seeds and vary noticeably between runs.</sub>

---

## 💡 Key Findings
- **Color is the stable information that does not depend on lighting or day.** Every operation that changes contrast or texture (histogram equalization, filtering, texture, masking) looked good on the training days but failed on new days.
- The limit of the classical approach is **0.72 Macro F1**: color summaries detect heavy dust but miss light dust.
- The MLP, using the same 6 features, stayed at the same level. The limiting factor is **the features, not the model.**
- The CNN, working directly on pixels, detected light dust better, but is unstable because of the small dataset.

---

## 🚀 Next Steps
- [ ] **Stage 8:** MLP notebook
- [ ] **Stage 9:** CNN with transfer learning (ImageNet weights), early stopping, multiple runs
- [ ] **Stage 10:** Test set evaluation of the best MLP and CNN, comparison of all models
