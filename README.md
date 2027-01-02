
# Lung Cancer Classification — Logistic Regression From Scratch

A binary classification project implementing **Logistic Regression from scratch using NumPy**, with an interactive Streamlit application for exploring model predictions.

The primary objective of this project was to understand and implement the mathematical foundations of logistic regression, including the sigmoid function, binary cross-entropy loss, gradient calculation, and gradient descent — rather than to develop a clinically reliable prediction model.

## Overview

This project implements a logistic regression classifier without relying on machine learning libraries such as Scikit-learn for model training.

The implementation covers the complete learning process, from data preprocessing and feature normalization to parameter optimization and prediction.

A Streamlit application provides an interactive interface where users can input demographic information, lifestyle factors, and symptoms to observe the model's predictions.

**The project focuses on demonstrating an understanding of the logistic regression algorithm and its implementation from first principles.**

## Key Features

- **Logistic Regression From Scratch:** Implemented using NumPy, including the sigmoid activation function, cost function, gradient calculation, and gradient descent.
- **Data Preprocessing:** Categorical feature encoding, feature-target separation, train-test splitting, and age normalization.
- **Model Persistence:** Saves the trained model using Joblib, including learned parameters and normalization statistics.
- **Interactive Application:** Streamlit interface for entering input features and viewing classification predictions and probabilities.
- **Modular Codebase:** Separates model implementation, preprocessing, application logic, and experimentation.

## Project Structure

```text
Lung-Cancer-Predictor/
│
├── models/
│   └── logistic_regression.pkl
│
├── notebooks/
│   └── (Jupyter notebooks)
│
├── src/
│   ├── models/
│   │   └── logistic_regression.py
│   │
│   └── preprocess.py
│
├── test/
│   └── (Model and preprocessing tests)
│
├── app.py
├── .gitignore
└── README.md
```

### Directory Breakdown

| Directory / File | Description |
|---|---|
| `models/` | Stores the serialized, trained logistic regression model. |
| `notebooks/` | Jupyter notebooks for experimentation, exploration, and visualization. |
| `src/models/` | Contains the custom logistic regression implementation. |
| `src/preprocess.py` | Handles data loading, preprocessing, feature encoding, normalization, and dataset splitting. |
| `test/` | Contains tests for the project's components. |
| `app.py` | Streamlit application providing the interactive prediction interface. |
| `.gitignore` | Specifies files and directories excluded from version control. |

## Logistic Regression Implementation

The classifier is implemented entirely using NumPy, without using Scikit-learn's logistic regression implementation.

The following components were implemented:

### 1. Sigmoid Function

Maps the linear combination of input features to a probability between 0 and 1.

$$
\begin{aligned}
f_{w,b}(x) &= \frac{1}{1 + e^{-z}} \\[8pt]
            &= \frac{1}{1 + e^{-(w^T x + b)}}
\end{aligned}
$$

### 2. Binary Cross-Entropy Cost Function

Measures the difference between predicted probabilities and actual labels.
$$
\begin{aligned}
J(w,b) = -\frac{1}{m}\sum_{i=1}^{m}
\Big[
&y^{(i)}\log\left(f_{w,b}(x^{(i)})\right) \\
&+ (1-y^{(i)})\log\left(1-f_{w,b}(x^{(i)})\right)
\Big]
\end{aligned}
$$

### 3. Gradient Calculation

Computes the gradients of the cost function with respect to the weights and bias.

### 4. Gradient Descent

Iteratively updates the model parameters to minimize the cost function.

$$
\begin{aligned}
w_j &:= w_j - \alpha \frac{\partial J(w,b)}{\partial w_j} \\[10pt]
b &:= b - \alpha \frac{\partial J(w,b)}{\partial b}
\end{aligned}
$$

The implementation also supports configurable learning rates, iteration counts, and classification thresholds.

## Dataset

The dataset used in this project was obtained from Kaggle:

**[Lung Cancer Dataset — Kaggle](https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer)**

It contains demographic, lifestyle, and symptom-related features, with lung cancer status as the target variable.

The dataset contains a significant class imbalance:

- **270 samples:** Positive lung cancer cases.
- **39 samples:** Negative lung cancer cases.

This imbalance affects the model's ability to learn and distinguish between the two classes, resulting in unreliable predictions.

## Limitations and Considerations

An important consideration when evaluating this project is the class imbalance in the dataset.

With substantially more positive samples than negative samples, the model tends to favor the majority class. Consequently, its predictions are biased and do not demonstrate reliable classification performance.

**This project is not intended to showcase predictive accuracy.** Its primary purpose is to demonstrate:

- Understanding of the mathematical foundations of logistic regression.
- Ability to translate mathematical equations into working Python code.
- Implementation of an optimization algorithm using NumPy.
- Understanding of data preprocessing and feature normalization.
- Ability to organize a machine learning project into reusable modules and deploy an interactive application.

The model is an educational demonstration only. It has not been clinically validated and must not be used for medical diagnosis, screening, or treatment decisions.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/GirishAdhikari/Lung-Cancer-Predictor.git
```

Navigate to the project directory:

```bash
cd Lung-Cancer-Predictor
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas streamlit joblib matplotlib jupyter
```

### 4. Run the Application

Make sure the trained model is available at `models/logistic_regression.pkl`.

Launch the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser, allowing you to interact with the model by entering demographic information, lifestyle factors, and symptoms.

### 5. Explore the Implementation

To examine the implementation and experiments, explore the following:

- `src/models/logistic_regression.py` — Logistic regression implementation.
- `src/preprocess.py` — Data preprocessing pipeline.
- `notebooks/` — Jupyter notebooks for experimentation and visualization.

## Technologies Used

- **Python** — Core programming language.
- **NumPy** — Numerical computation and implementation of logistic regression.
- **Pandas** — Dataset loading and preprocessing.
- **Matplotlib** — Data visualization.
- **Joblib** — Model serialization and loading.
- **Streamlit** — Interactive web application.
- **Jupyter Notebook** — Experimentation and exploration.

---

## Acknowledgements

Dataset: [Lung Cancer Dataset by mysarahmadbhat on Kaggle](https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer).

This project was developed as a hands-on learning exercise to deepen my understanding of machine learning algorithms and their underlying mathematical foundations.
