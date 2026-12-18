# Jaundics
jaundics project
Step 1 – Let's begin


1. Development architecture
   
   Component	         Selection
  OS	             -   Windows 11
  Language	       -   Python 3.12
  Editor	         -   VS Code
  Image generation -   AI-generated images
  Image processing -	 OpenCV, Pillow
  Data analysis    -   NumPy, Pandas
  ML	             -   Scikit-learn
  Visualization    -	 Matplotlib

Our structure will look like this:



ScleraAI/
│
├── dataset/
│   └── synthetic/
│       ├── normal/
│       └── simulated_yellow/
│
├── notebooks/
├── image_processing/
├── models/
├── backend/
├── frontend/
└── tests/

What each library does:
Library	Purpose
NumPy 	      Numerical calculations
Pandas	      Dataset management
Pillow	      Image handling
OpenCV	      Image processing
Matplotlib	  Image visualization
Seaborn	      Statistical charts
Scikit-learn	ML algorithms
Jupyter	      Interactive experiments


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
   
