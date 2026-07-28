# 🏥 Detecting Body-Focused Repetitive Behaviors from Wearable Sensor Data

![Python](https://img.shields.io/badge/Python-3.10-blue)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Healthcare AI](https://img.shields.io/badge/Domain-Healthcare-red)

## ⭐ Project Highlights

- Built a subject-aware machine learning pipeline for detecting Body-Focused Repetitive Behaviors (BFRBs).
- Used leakage-safe GroupKFold validation to prevent subject-level data leakage.
- Compared multiple wearable sensor modalities through an ablation study.
- Developed a cost-sensitive LightGBM classifier for multiclass gesture recognition.
- Achieved **0.7460 mean Composite F1 Score** on cross-validation.
- Achieved **0.9516 Binary F1 Score** for BFRB detection.

  ## 📂 Repository Structure

```text
CMI-Wearable-Behavior-Detection/
│
├── CMI_Detect_Behavior_with_Sensor_Data.ipynb   # End-to-end machine learning pipeline
├── README.md                                   # Project documentation
├── requirements.txt                            # Python dependencies
├── images/                                     # Figures and visualizations
└── docs/                                       # Additional project documentation
```

## Project Overview

This project develops a machine learning pipeline to detect **Body-Focused Repetitive Behaviors (BFRBs)**, such as hair pulling, skin pinching, and scratching, using multimodal sensor data collected from a wrist-worn device.

The project is based on the **CMI Detect Behavior with Sensor Data** challenge and focuses on three major goals:

- Building a leakage-safe subject-level validation pipeline
- Measuring the value of different wearable sensor modalities
- Improving detection performance using cost-sensitive LightGBM

The final model achieved a mean cross-validated composite F1 score of **0.7460** and an out-of-fold binary BFRB detection F1 score of **0.9516**.

---

## Business and Clinical Context

Body-Focused Repetitive Behaviors are repetitive self-directed actions such as hair pulling, skin picking, scratching, and pinching. These behaviors may be difficult to monitor continuously in real-world settings.

Wearable sensors may help support:

- Continuous behavioral monitoring
- Mental health screening
- Early detection of repetitive behavior patterns
- Remote patient monitoring
- Objective measurement of treatment response

This project evaluates whether wrist-based multimodal sensors can distinguish BFRB-like gestures from non-target everyday movements.

---

## Dataset Overview

The training dataset contains raw time-series measurements collected from wrist-worn sensors.

| Dataset Characteristic | Value |
|---|---:|
| Raw sensor rows | 574,945 |
| Total columns | 341 |
| Gesture sequences | 8,151 |
| Unique subjects | 81 |
| Final prediction classes | 9 |

The final target contains:

- Eight BFRB-related gesture classes
- One combined `non_target` class

All non-target gestures were collapsed into a single class to match the competition evaluation setup.

---

## Sensor Modalities

The wearable device contained three major sensor groups.

### Inertial Measurement Unit

The IMU captured wrist motion and orientation using acceleration and rotational measurements.

Examples include:

- Accelerometer signals
- Orientation signals
- Wrist movement patterns

### Thermopile Sensors

Thermopile sensors captured temperature-related information that may help distinguish when the hand is close to the face or body.

### Time-of-Flight Sensors

Time-of-flight sensors captured proximity and spatial information. These features helped identify whether the wrist was approaching areas such as the face, neck, or head.

---

## Project Workflow

The end-to-end workflow consisted of:

1. Downloading and loading the competition dataset
2. Inspecting raw sensor signals and metadata
3. Converting time-series rows into sequence-level features
4. Collapsing non-target gestures into one class
5. Splitting data by subject using GroupKFold
6. Training an IMU-only baseline model
7. Adding thermopile and time-of-flight features
8. Conducting a sensor ablation study
9. Training a cost-sensitive LightGBM model
10. Generating out-of-fold predictions
11. Performing per-class and binary error analysis

---

## Feature Engineering

The original dataset contained multiple time-series rows for every gesture sequence.

To create one modeling record per sequence, statistical aggregation was applied to sensor columns.

Sequence-level features included statistics such as:

- Mean
- Standard deviation
- Minimum
- Maximum

The initial IMU feature table contained 29 columns.

After incorporating thermopile and time-of-flight summaries, the complete multimodal dataset contained hundreds of engineered sequence-level features.

---

## Validation Strategy

A random train-test split was not used because multiple sequences belonged to the same subjects.

Randomly splitting sequences could place gestures from the same person in both training and validation data, causing subject leakage and overly optimistic performance.

The project therefore used:

```python
GroupKFold(n_splits=5)
```

The subject identifier was used as the grouping variable.

This ensured that:

- The same subject never appeared in both training and validation folds
- Validation performance represented generalization to unseen people
- Reported scores were more realistic for wearable deployment

---

## Evaluation Metric

The project used the competition’s composite evaluation metric.

The score combines:

- Binary F1 for distinguishing BFRB from non-BFRB behavior
- Macro F1 for classifying the individual BFRB gesture types

This metric rewards both reliable screening performance and accurate gesture-level classification.

---

## Baseline Model

A tree-based baseline model was first trained using only IMU-derived features.

### IMU-Only Cross-Validation Results

| Fold | Composite F1 |
|---|---:|
| Fold 1 | 0.5214 |
| Fold 2 | 0.6347 |
| Fold 3 | 0.6071 |
| Fold 4 | 0.5856 |
| Fold 5 | 0.6168 |
| **Mean** | **0.5931** |

The baseline demonstrated that wrist motion alone contained useful behavioral information, but additional sensor modalities were needed for stronger performance.

---

## Sensor Ablation Study

A sensor ablation study was performed to measure the incremental contribution of thermopile and time-of-flight sensors.

| Sensor Configuration | Mean CV Composite F1 |
|---|---:|
| IMU only | 0.5931 |
| IMU + Thermopile | 0.6385 |
| IMU + Time-of-Flight | 0.6473 |
| IMU + Thermopile + Time-of-Flight | 0.6538 |

### Key Finding

Time-of-flight proximity features provided the largest individual improvement over the IMU-only baseline.

The improvement from `0.5931` to `0.6538` shows that multimodal sensing significantly improved the model’s ability to separate visually and anatomically similar behaviors.

---

## Final Model

The final model used **LightGBM** with all sensor modalities.

LightGBM was selected because it:

- Handles high-dimensional tabular data efficiently
- Captures nonlinear relationships
- Works well with engineered statistical features
- Supports class weighting
- Trains quickly compared with many deep learning alternatives

The final classification problem contained nine classes:

1. Above ear - pull hair
2. Cheek - pinch skin
3. Eyebrow - pull hair
4. Eyelash - pull hair
5. Forehead - pull hairline
6. Forehead - scratch
7. Neck - pinch skin
8. Neck - scratch
9. Non-target

---

## Final Cross-Validation Results

| Fold | Composite F1 | Best Iteration |
|---|---:|---:|
| Fold 1 | 0.6901 | 88 |
| Fold 2 | 0.7697 | 108 |
| Fold 3 | 0.7612 | 89 |
| Fold 4 | 0.7396 | 106 |
| Fold 5 | 0.7693 | 115 |
| **Mean** | **0.7460** | — |

The LightGBM model improved the mean composite F1 score from:

```text
0.6538 → 0.7460
```

This represents a substantial improvement over the all-sensor baseline model.

---

## Model Comparison

| Model | Sensor Configuration | Mean CV Score |
|---|---|---:|
| Baseline tree model | IMU only | 0.5931 |
| Baseline tree model | IMU + Thermopile | 0.6385 |
| Baseline tree model | IMU + Time-of-Flight | 0.6473 |
| Baseline tree model | All sensors | 0.6538 |
| **LightGBM** | **All sensors** | **0.7460** |

---

## Out-of-Fold Performance

Out-of-fold predictions were generated across all five validation folds to provide an unbiased view of model performance.

### Overall Multiclass Results

| Metric | Score |
|---|---:|
| Accuracy | 0.666 |
| Macro F1 | 0.547 |
| Weighted F1 | 0.658 |
| Binary BFRB F1 | 0.9516 |

The binary score shows that the model was highly effective at separating BFRB-related behavior from non-target behavior.

Fine-grained classification among similar BFRB subtypes remained more challenging.

---

## Per-Class Results

| Gesture Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Above ear - pull hair | 0.660 | 0.671 | 0.666 |
| Cheek - pinch skin | 0.468 | 0.479 | 0.473 |
| Eyebrow - pull hair | 0.422 | 0.361 | 0.389 |
| Eyelash - pull hair | 0.468 | 0.366 | 0.411 |
| Forehead - pull hairline | 0.618 | 0.553 | 0.584 |
| Forehead - scratch | 0.614 | 0.667 | 0.639 |
| Neck - pinch skin | 0.417 | 0.377 | 0.396 |
| Neck - scratch | 0.428 | 0.461 | 0.444 |
| Non-target | 0.891 | 0.959 | 0.923 |

The non-target class achieved the strongest performance, with an F1 score of **0.923**.

---

## Error Analysis

The largest errors occurred between gestures involving nearby anatomical locations or similar wrist movements.

The most common confusion pairs included:

| Actual Gesture | Predicted Gesture | Count |
|---|---|---:|
| Neck - pinch skin | Neck - scratch | 206 |
| Neck - scratch | Neck - pinch skin | 165 |
| Eyelash - pull hair | Cheek - pinch skin | 108 |
| Eyelash - pull hair | Eyebrow - pull hair | 101 |
| Forehead - pull hairline | Forehead - scratch | 101 |
| Eyebrow - pull hair | Eyelash - pull hair | 86 |
| Cheek - pinch skin | Eyelash - pull hair | 83 |

These errors are understandable because several gesture pairs involve:

- Similar wrist trajectories
- Adjacent facial or neck regions
- Comparable hand orientation
- Limited anatomical localization from a wrist-mounted device

The model was more successful at detecting whether a BFRB occurred than determining the exact subtype.

---

## Key Findings

### Multimodal sensing improved performance

Adding thermopile and time-of-flight data improved the mean composite F1 score from `0.5931` to `0.6538`.

### Proximity sensing added the most value

The IMU + time-of-flight configuration outperformed IMU + thermopile, suggesting proximity data was especially valuable for distinguishing gestures near the face and neck.

### LightGBM produced the strongest performance

The final LightGBM model increased the mean composite F1 score to `0.7460`.

### Binary detection was highly reliable

The model achieved a binary BFRB versus non-BFRB out-of-fold F1 score of `0.9516`.

### Fine-grained gesture classification remained difficult

Most classification errors involved closely related gestures or anatomically adjacent regions.

---

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Matplotlib
- Seaborn
- SciPy
- Google Colab
- Jupyter Notebook
- Kaggle API

---

## Repository Structure

```text
CMI-Wearable-Behavior-Detection/
│
├── README.md
├── requirements.txt
├── CMI_Detect_Behavior_with_Sensor_Data.ipynb
│
├── images/
│   └── README.md
│
└── docs/
    └── README.md
```

Additional visualizations will be added to the `images` folder as the repository is expanded.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/pareekshith-adla/CMI-Wearable-Behavior-Detection.git
```

Move into the project directory:

```bash
cd CMI-Wearable-Behavior-Detection
```

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

---

## How to Run the Project

Open the notebook using Jupyter:

```bash
jupyter notebook CMI_Detect_Behavior_with_Sensor_Data.ipynb
```

The notebook was originally developed in Google Colab and downloads the competition dataset using the Kaggle API.

To run the complete notebook, you will need:

1. A Kaggle account
2. A Kaggle API token
3. Access to the CMI Detect Behavior with Sensor Data competition dataset
4. A valid `kaggle.json` credential file

Do not upload personal Kaggle credentials to GitHub.

---

## Data Availability

The competition dataset is not included in this repository because of its size and Kaggle competition distribution requirements.

The notebook contains instructions for downloading the data through the Kaggle API.

---

## Future Improvements

Potential improvements include:

- Adding temporal and frequency-domain features
- Using wavelet or Fourier-based signal representations
- Applying sequence models such as LSTMs or Transformers
- Building separate binary and multiclass models
- Performing subject-specific calibration
- Improving missing-sensor robustness
- Using attention-based multimodal fusion
- Applying probability calibration
- Optimizing decision thresholds
- Testing deployment on streaming wearable data

---

## Portfolio Highlights

- Built a subject-aware machine learning pipeline using wearable IMU, thermopile, and time-of-flight sensor data.
- Used leakage-safe five-fold GroupKFold validation across 81 subjects.
- Conducted a multimodal sensor ablation study to quantify the contribution of each sensor group.
- Improved mean composite F1 from 0.5931 with IMU-only features to 0.7460 using cost-sensitive LightGBM.
- Achieved a binary BFRB detection F1 score of 0.9516.
- Performed detailed per-class and confusion-matrix error analysis.
- Identified practical limitations of wrist-based sensing for fine-grained anatomical localization.

---

## Disclaimer

This project is intended for educational and portfolio purposes.

The model is not a medical device and should not be used for diagnosis or clinical decision-making without further validation, regulatory review, and prospective clinical testing.

---

## Author

**Pareekshith Reddy Adla**

Healthcare Data Analyst | Healthcare AI | Machine Learning

- GitHub: [pareekshith-adla](https://github.com/pareekshith-adla)
- LinkedIn: [Pareekshith Reddy Adla](https://www.linkedin.com/in/pareekshith-adla-)
