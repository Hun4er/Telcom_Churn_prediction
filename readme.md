# Customer Churn Prediction

A machine learning web application that predicts whether a telecom
customer is likely to churn. The project uses **XGBoost** for
classification and **Streamlit** for the interactive user interface.

## Project Overview

Customer churn prediction helps identify customers who may leave a
service so that businesses can take retention actions.

This project:

-   Preprocesses customer data.
-   Encodes categorical and binary features.
-   Handles class imbalance using **SMOTE**.
-   Trains an **XGBoost Classifier**.
-   Saves the trained model and encoders using `joblib`.
-   Provides a Streamlit interface for entering customer information.
-   Displays the predicted churn class, prediction confidence, risk
    level, and probability chart.

## Technologies Used

-   Python
-   Pandas
-   Scikit-learn
-   XGBoost
-   Imbalanced-learn (SMOTE)
-   Joblib
-   Streamlit
-   Plotly
-   Jupyter Notebook

## Project Structure

``` text
Customer Churn Prediction/
│
├── churn_app.py
├── customer_churn(1).ipynb
├── customer_churn_model.pkl
├── churn_encoders.pkl
└── README.md
```

### Main Files

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `churn_app.py`                      Streamlit application for customer
                                      churn prediction

  `customer_churn.ipynb`           Data preprocessing, model training,
                                      evaluation, and model saving

  `customer_churn_model.pkl`          Saved trained XGBoost model

  `churn_encoders.pkl`                Saved `LabelEncoder` objects used
                                      during training

  `README.md`                         Project documentation
  -----------------------------------------------------------------------

## Machine Learning Workflow

The project follows this workflow:

``` text
Customer Dataset
       ↓
Data Preprocessing
       ↓
Feature Encoding
       ↓
Train / Test Split
       ↓
SMOTE on Training Data
       ↓
XGBoost Classifier
       ↓
Model Evaluation
       ↓
Save Model + Encoders
       ↓
Streamlit Application
       ↓
Customer Input
       ↓
Same Feature Encoding
       ↓
Churn Prediction
```

## Data Preprocessing

The notebook converts several binary fields into numeric values:

``` python
{"Yes": 1, "No": 0}
```

Gender is converted using:

``` python
{"Male": 1, "Female": 0}
```

The categorical features are encoded using `LabelEncoder`.

The saved encoders are stored in:

``` text
churn_encoders.pkl
```

This allows the Streamlit application to use the same encoders that were
fitted during model training.

## Features

The model uses 19 input attributes:

-   Gender
-   Senior Citizen
-   Partner
-   Dependents
-   Tenure
-   Phone Service
-   Multiple Lines
-   Internet Service
-   Online Security
-   Online Backup
-   Device Protection
-   Tech Support
-   Streaming TV
-   Streaming Movies
-   Contract
-   Paperless Billing
-   Payment Method
-   Monthly Charges
-   Total Charges

## Handling Class Imbalance

The training notebook uses **SMOTE (Synthetic Minority Over-sampling
Technique)** to balance the training data.

The important point is that the train/test split is performed before
applying SMOTE, so the test data remains separate from the resampling
process.

``` python
smote = SMOTE(random_state=42)
x_train_balanced, y_train_balanced = smote.fit_resample(
    x_train,
    y_train
)
```

## Model

The project uses an `XGBClassifier`.

The trained model is saved with:

``` python
joblib.dump(xgb_model, "customer_churn_model.pkl")
```

The encoders are saved with:

``` python
joblib.dump(encoders, "churn_encoders.pkl")
```

The Streamlit application loads these files before making predictions.

## Streamlit Application

The application provides input controls for the customer attributes and
includes:

-   Demographic information
-   Service information
-   Account information
-   Churn prediction
-   Prediction confidence
-   Churn probability
-   Risk level
-   Prediction probability chart
-   Model information
-   Top predictors

Example prediction output:

``` text
Prediction: Will Stay
Confidence: 92.7%
Risk Level: Low
```

The confidence shown by the application is the model's probability for
its predicted class. It should not be interpreted as the overall
accuracy of the model.

## Model Performance

The application currently displays a test accuracy of approximately
**77%**.

This is the model's reported test accuracy and is different from the
confidence shown for an individual prediction.

For example:

``` text
Model test accuracy:        77%
Individual prediction:
No Churn probability:       92.7%
Churn probability:           7.3%
```

## Installation

### 1. Clone or download the project

Open a terminal in the project directory.

### 2. Install dependencies

``` bash
pip install pandas scikit-learn xgboost imbalanced-learn joblib streamlit plotly
```

If you have a `requirements.txt` file, install it with:

``` bash
pip install -r requirements.txt
```

### 3. Make sure the model files exist

The Streamlit application expects these files in the project directory:

``` text
customer_churn_model.pkl
churn_encoders.pkl
```

If they do not exist, run the training notebook and execute the
model-saving cells.

## Running the Application

Run:

``` bash
streamlit run churn_app.py
```

Streamlit will provide a local URL, normally similar to:

``` text
http://localhost:8501
```

Open the URL in your browser.

## Important Preprocessing Note

The preprocessing used during prediction must match the preprocessing
used during model training.

For example, categorical values must use the same spelling and
capitalization as the values used when the `LabelEncoder` objects were
fitted.

Examples include:

``` text
Month-to-month
One year
Two year
Fiber optic
Electronic check
Mailed check
```

Changing these values to different spellings or capitalization can cause
encoder errors such as:

``` text
ValueError: y contains previously unseen labels
```

The Streamlit application therefore uses the saved encoders from
`churn_encoders.pkl`.

## Prediction Logic

The application obtains class probabilities using:

``` python
proba = model.predict_proba(input_df)[0]
```

The predicted class is obtained using:

``` python
prediction = model.predict(input_df)[0]
```

The risk level is currently determined from the churn probability:

``` text
Churn probability > 70%  → High
Churn probability > 40%  → Medium
Otherwise                → Low
```


