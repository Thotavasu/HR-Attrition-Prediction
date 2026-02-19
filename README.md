HR Attrition Prediction

A machine learning project to predict employee attrition using classification models such as Logistic Regression and Random Forest. This project aims to help HR teams identify employees at risk of leaving the organization and take proactive measures.

Table of Contents

Project Overview

Dataset

Installation

Usage

Models

Results

Conclusion

License

Project Overview

Employee attrition can be costly for organizations. This project uses historical HR data to build machine learning models that predict whether an employee is likely to leave. The pipeline includes:

Data preprocessing

Feature selection

Model training and evaluation

Saving the best performing model

Dataset

The dataset includes employee details such as:

Age, Gender, Department

Job Role, Monthly Income, Years at Company

Performance Rating, Work-Life Balance, etc.

Note: Ensure your dataset is clean and preprocessed before training the models.

Usage

Run the main script to train and evaluate models:

python main.py


The script trains Logistic Regression and Random Forest classifiers, evaluates them on accuracy, precision, recall, F1-score, and ROC-AUC, and saves the best performing model.

Models

Logistic Regression

Random Forest Classifier

You can easily extend this project to include other classifiers such as XGBoost, SVM, or Neural Networks.

Results
Logistic Regression

Accuracy: 0.861

Precision: 0.615

Recall: 0.340

F1 Score: 0.438

ROC-AUC: 0.807

Classification Report:

Class	Precision	Recall	F1-score	Support
0	0.88	0.96	0.92	247
1	0.62	0.34	0.44	47
Accuracy	-	-	0.86	294
Macro avg	0.75	0.65	0.68	294
Weighted avg	0.84	0.86	0.84	294
Random Forest

Accuracy: 0.830

Precision: 0.364

Recall: 0.085

F1 Score: 0.138

ROC-AUC: 0.790

Classification Report:

Class	Precision	Recall	F1-score	Support
0	0.85	0.97	0.91	247
1	0.36	0.09	0.14	47
Accuracy	-	-	0.83	294
Macro avg	0.61	0.53	0.52	294
Weighted avg	0.77	0.83	0.78	294

The Logistic Regression model performed better overall and is saved as the best model.

Conclusion

This project demonstrates how machine learning can help predict employee attrition. Logistic Regression achieved better performance compared to Random Forest for this dataset. The model can be deployed for HR analytics to reduce turnover and improve employee retention.