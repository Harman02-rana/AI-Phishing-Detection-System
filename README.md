# AI-Based Phishing Detection System

An AI-powered phishing detection capstone project designed to identify suspicious URLs and phishing emails, with a focus on adversarial robustness and explainable predictions.

## Project Overview

Phishing attacks use deceptive URLs and email content to trick users into revealing sensitive information. This project aims to build a detection system with two complementary components:

1. **URL Detection:** Analyses URL structure and lexical characteristics to identify potentially malicious links.
2. **Email Detection:** Analyses email subject and body content to distinguish phishing emails from legitimate messages.

The long-term goal is to combine both detection components into one integrated application.

## Current Development Status

| Component | Status |
|---|---|
| URL dataset preparation | Completed |
| URL feature extraction | Implemented |
| URL model training | Completed |
| Model comparison | Completed |
| URL adversarial attack experiments | Preliminary testing completed |
| URL normalisation defence | Implemented |
| Adversarial training | Experimental |
| Email detection pipeline | Under testing |
| Explainable AI integration | Pending integration |
| Combined detection system | Pending |
| Web application | Planned |

## URL Detection

The URL detection component uses the UCI PhiUSIIL Phishing URL dataset.

Dataset: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

The URL pipeline includes:
- URL lexical and structural feature extraction
- Logistic Regression
- Random Forest
- Extra Trees
- Host-based train, validation and test splitting
- URL normalisation
- Adversarial URL transformations

### Preliminary held-out test results

| Metric | Score |
|---|---:|
| Accuracy | 99.60% |
| Precision | 99.86% |
| Recall | 99.22% |
| F1-score | 99.54% |
| ROC-AUC | 99.82% |

These results are from the current dataset split and should not be interpreted as guaranteed real-world detection performance.

### Adversarial Testing

Initial experiments tested three synthetic URL transformations:

- Character substitution
- Homoglyph substitution
- URL encoding

In a preliminary sample of 500 phishing URLs, the experiment recorded zero successful evasions for each tested transformation. These results require further validation using stronger and more diverse attack samples.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Jupyter Notebook
- Joblib
- Git and GitHub

## Project Structure

```text
AI-Phishing-Detection-System/
│
├── src/
│   └── url_detection/
│       ├── features.py
│       ├── train.py
│       ├── predict.py
│       ├── url_attacks.py
│       └── url_normalize.py
│
├── data/                  # Local datasets, not committed
├── artifacts/             # Local trained models, not committed
├── README.md
├── .gitignore
├── requirements-url.txt
├── prepare_phiusiil.py
└── download_dataset.py
```

## Running the URL Detection Model

### 1. Clone the repository

```bash
git clone https://github.com/Harman02-rana/AI-Phishing-Detection-System.git
cd AI-Phishing-Detection-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements-url.txt
```

### 4. Prepare the dataset

Download the PhiUSIIL dataset and prepare the URL CSV using the provided dataset preparation scripts.

### 5. Train the model

```bash
python -m src.url_detection.train --data data/urls/urls.csv
```

### 6. Test a URL

```bash
python -m src.url_detection.predict "https://example.com"
```

## Dataset Attribution

The URL detection component uses the PhiUSIIL Phishing URL dataset from the UCI Machine Learning Repository. The dataset is distributed under CC BY 4.0. Please retain the required attribution when using or redistributing the dataset.

## Future Improvements

- Complete and validate the email detection pipeline.
- Integrate explainable AI for URL and email predictions.
- Evaluate against more diverse adversarial attacks.
- Combine URL and email predictions.
- Build an interactive detection dashboard.
- Perform end-to-end testing and deployment.

## Project Disclaimer

This project is developed for educational and defensive cybersecurity purposes. Predictions are model-based assessments and should not be treated as definitive proof that a URL or email is safe or malicious.

---

**Project:** AI-Based Phishing Detection System  
**Developer:** Aditya Thakur  
**Degree:** B.Tech Computer Science and Engineering (Artificial Intelligence)  
**Project Type:** Final-Year Capstone
