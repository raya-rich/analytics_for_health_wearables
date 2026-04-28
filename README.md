# Analytics for Health Wearables — Course Exercises

Exercises completed as part of the **Analytics for Health Wearables** course at the **University of Turku**.

The course covers biosignal processing and analysis techniques applied to wearable health data, including ECG, PPG, BCG, and accelerometer signals.

---

## Repository Structure

```
├── AHW_exercise1.ipynb          # Exercise 1: Signal Preprocessing
├── AHW_exercise2.html           # Exercise 2: Time Domain Analysis (HTML export)
├── AHW_exercise3.ipynb          # Exercise 3: Time Domain Analysis Continued
├── AHW_exercise4.ipynb          # Exercise 4: BCG Heart Rate Detection
├── AHW_exercise5.ipynb          # Exercise 5: Activity Recognition
├── AHW_exercise6.ipynb          # Exercise 6: ECG Model Compression
└── competition_exercise_Pulse_.ipynb  # Competition: Heart Rate Extraction from ECG
```

---

## Exercises

### Exercise 1 — Signal Preprocessing
**Goal:** Load, resample, visualize, and filter raw ECG and PPG signals.

- Loaded simultaneously recorded ECG and PPG signals (two PPG sensors, three wavelengths each: green, red, infrared) from CSV files
- Resampled ECG (128 Hz → 200 Hz) and PPG (100 Hz → 200 Hz) to a common sampling frequency
- Visualized signals in both time and frequency domains using FFT and Welch methods
- Applied Butterworth and moving average filters to remove out-of-band noise while preserving the information-carrying frequency bands

**Tools:** `numpy`, `scipy.signal`, `pandas`, `matplotlib`

---

### Exercise 2 — Time Domain Heart Rate & HRV Analysis
**Goal:** Implement peak detection, compute heart rate, and analyse heart rate variability.

- Applied preprocessing and a derivative-based filter for T-wave suppression on ECG signals
- Implemented a local maxima-based peak detection algorithm for both ECG and PPG signals
- Computed heart rate and removed physiologically implausible beats based on RR interval thresholds
- Estimated heart rate variability (HRV) using Poincaré and Lorentz plots
- Computed the average time delay between ECG R-peaks and PPG foot (pulse transit delay)

**Tools:** `numpy`, `scipy`, `matplotlib`

---

### Exercise 3 — Time Domain Analysis Continued
**Goal:** Segment signals, compute ensemble averaged waveforms, and detect atrial fibrillation markers.

- Segmented ECG and PPG signals into 10-second non-overlapping windows (with support for overlapping segmentation)
- Aligned detected heartbeats by their maxima and computed ensemble averaged waveforms
- Extracted time intervals from the averaged waveform, including the T-wave (ECG) and diastolic peak (PPG)
- Developed a metric to distinguish sinus rhythm from atrial fibrillation (AFib), forming the basis of an AFib detection pipeline

**Tools:** `numpy`, `pandas`, `scipy`, `matplotlib`

---

### Exercise 4 — BCG Heart Rate Detection using CWT and Autocorrelation
**Goal:** Extract heart rate from Ballistocardiography (BCG) signals and compare against ECG-derived heart rate.

- Worked with an open dataset containing time-synchronised ECG and BCG signals
- Applied Continuous Wavelet Transform (CWT) for BCG signal decomposition
- Used an autocorrelation-based method to extract heart rate from BCG
- Compared BCG-derived heart rate against ECG-derived heart rate using Median Absolute Error (MAE)

Based on the method described in: [CinC 2022 Paper](https://cinc.org/archives/2022/pdf/CinC2022-364.pdf)

**Tools:** `numpy`, `scipy`, `neurokit2`, `pywavelets`, `sklearn`, `matplotlib`

---

### Exercise 5 — Activity Recognition from Accelerometer Data
**Goal:** Train a machine learning classifier to recognise physical activities from accelerometer signals.

- Preprocessed accelerometer data using low-pass Butterworth filtering and resampling
- Extracted time and frequency domain features from segmented accelerometer windows
- Trained an XGBoost classifier to recognise 8 activities: lying, sitting, standing, walking, jogging, stair climbing (up/down), and cycling
- Evaluated model performance using leave-one-subject-out cross-validation and a held-out test set
- Visualised results with confusion matrices

**Tools:** `numpy`, `pandas`, `scipy`, `sklearn`, `xgboost`, `matplotlib`

---

### Exercise 6 — Compressing a Pretrained ECG Model
**Goal:** Apply model compression techniques to reduce a pretrained ECG classification model to under 1 MB while maintaining predictive performance.

- Used a pretrained SEResNet18 model trained on the PhysioNet CINC 2021 dataset for multilabel ECG classification
- Applied structured pruning to remove redundant network weights
- Applied quantization to reduce model precision and size
- Evaluated the trade-off between model size and classification performance (ROC-AUC, F1-score)

**Tools:** `torch`, `torch_pruning`, `fvcore`, `torchinfo`, `scipy`, `sklearn`, `matplotlib`

---

### Competition Exercise — Heart Rate Extraction from ECG
**Goal:** Implement a heart rate extraction pipeline that minimises Mean Absolute Error (MAE) against ground truth values.

- Dataset: 200 ECG segments, each 30 seconds long, sampled at 200 Hz
- Applied Butterworth bandpass filtering (5–30 Hz) to suppress baseline wander and high-frequency noise
- Implemented R-peak detection based on the Pan-Tompkins algorithm with local adaptive thresholding and temporal refinement
- Derived heart rate from RR intervals and evaluated performance using MAE


**Tools:** `numpy`, `scipy`, `matplotlib`

---

## Author

**Richana Rayasim Richi**  
Student ID: 2510209  
University of Turku  
richana.r.richi@utu.fi
