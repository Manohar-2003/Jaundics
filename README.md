## Machine Learning Approach

ScleraAI will explore two approaches to image classification:

1. Traditional Machine Learning
2. Deep Learning using Convolutional Neural Networks (CNN)

The initial development will use Traditional Machine Learning to establish a baseline model. Deep Learning will be explored in a later phase for comparison.

### 1. Traditional Machine Learning

Traditional Machine Learning uses numerical features extracted from images to train a classification model.

**Workflow:**

`Eye Image → Image Processing → Feature Extraction → ML Model → Prediction`

**Technologies:**
- **OpenCV:** Image processing and region extraction.
- **NumPy:** Numerical calculations on image data.
- **Pandas:** Organising dataset information and extracted features.
- **Scikit-learn:** Training and evaluating classification algorithms.

**Feature extraction examples:**
- Average red channel value.
- Average green channel value.
- Average blue channel value.
- Average brightness.
- Colour distribution within the selected sclera region.

**Algorithms to evaluate:**
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

**Why Traditional Machine Learning first?**

- Easier to understand and implement.
- Requires less computational power than training a CNN from scratch.
- Helps establish a baseline for model evaluation.
- Makes it easier to understand feature extraction, training and testing.

### 2. Deep Learning – CNN

A Convolutional Neural Network (CNN) is a deep-learning architecture designed for image-processing tasks.

Unlike traditional machine learning, a CNN can automatically learn useful visual features from training images.

**Workflow:**

`Eye Image → CNN → Feature Learning → Classification → Prediction`

**Technologies to explore:**
- PyTorch or TensorFlow.
- CNN architecture.
- Image augmentation.
- Transfer learning.

**Why explore CNN later?**

- Learns visual patterns directly from images.
- Reduces the need for manually designed image features.
- Provides an alternative approach for image classification.
- Allows comparison with the traditional ML baseline.

### 3. Traditional ML vs Deep Learning

| Comparison | Traditional ML | Deep Learning |
|---|---|---|
| Input | Extracted numerical features | Images |
| Feature extraction | Designed by developer | Learned during training |
| Algorithms | Random Forest, SVM, Decision Tree | CNN, ResNet |
| Data requirements | Often lower | Often higher |
| Computational requirements | Usually lower | Usually higher |
| Complexity | Lower initially | Higher |
| Framework | Scikit-learn | PyTorch / TensorFlow |

### 4. ScleraAI Development Strategy

**Phase 1 – Traditional Machine Learning**
- Prepare synthetic eye-image datasets.
- Process images using OpenCV.
- Extract numerical colour features.
- Train classification models using Scikit-learn.
- Evaluate and compare different algorithms.

**Phase 2 – Deep Learning**
- Explore CNN-based image classification.
- Train or fine-tune a suitable model using PyTorch or TensorFlow.
- Evaluate its performance against the traditional ML baseline.

**Phase 3 – Model Comparison**
- Compare both approaches using consistent data splits and evaluation metrics.
- Evaluate precision, recall, F1-score and confusion matrices.
- Investigate limitations and possible improvements.

### 5. Important Research Limitation

The initial dataset will contain AI-generated synthetic eye images. These images are intended for software development, experimentation and pipeline testing.

A model trained and tested on synthetic images cannot establish clinical jaundice-detection performance.

Future clinical evaluation will require genuine eye images with reliable clinical labels, preferably linked to serum bilirubin measurements, appropriate permissions and independent validation.

**ScleraAI is an experimental research prototype, not a medical diagnostic system.**


<img width="1780" height="2152" alt="image" src="https://github.com/user-attachments/assets/7124f369-b37b-43e4-aa6e-a7c06a58cf0f" />

2. Explanation of each layer
Layer	                  Responsibility	                   Technology
1.Dataset generation	 Generate artificial eye images	    AI image generation
2.Dataset management	 Store and validate images	          Python, Pillow
3.Preprocessing	       Resize, normalize, quality check    OpenCV
4.Eye detection	       Locate eye region	                MediaPipe
5.Sclera extraction	    Extract white-eye region	          OpenCV
6.Feature extraction	 Calculate colour features	             NumPy
7.Model training	       Train classification model	       Scikit-learn
8.Evaluation	          Evaluate model performance	       Scikit-learn
9.Backend	             Handle prediction requests          FastAPI
10.Frontend	                User interaction	                HTML, CSS, JS


Final project technology architecture
ScleraAI
│
├── Dataset Layer
│   ├── AI-generated images
│   └── Future real images
│
├── Processing Layer
│   ├── Validation
│   ├── Preprocessing
│   ├── Eye detection
│   └── Sclera extraction
│
├── Machine Learning Layer
│   ├── Feature extraction
│   ├── Model training
│   └── Model evaluation
│
├── Backend Layer
│   └── FastAPI
│
└── Frontend Layer
    ├── Image upload
    ├── Image preview
    └── Results

# ScleraAI
│
├── 1. Project Overview
├── 2. Problem Statement
├── 3. Project Objectives
├── 4. Technology Stack
├── 5. System Architecture
├── 6. Machine Learning Approach  ← Add this section
├── 7. Dataset Description
├── 8. Project Development Phases
├── 9. Model Evaluation
├── 10. Project Limitations
└── 11. Future Improvements
