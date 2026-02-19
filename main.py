import joblib
from src.preprocessing import load_data, preprocess_data
from src.train import train_logistic_regression, train_random_forest
from src.evaluate import evaluate_model

def main():
    df = load_data("C:/Users/thota/OneDrive/Desktop/HR-Attrition-Prediction/data/hr_data.csv")

    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    print("Training Logistic Regression...")
    lr_model = train_logistic_regression(X_train, y_train)

    print("Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train)

    print("\nLogistic Regression Results:")
    lr_metrics = evaluate_model(lr_model, X_test, y_test)

    print("\nRandom Forest Results:")
    rf_metrics = evaluate_model(rf_model, X_test, y_test)

    best_model = rf_model if rf_metrics["roc_auc"] > lr_metrics["roc_auc"] else lr_model
    joblib.dump(best_model, "models/best_model.pkl")

    print("\nBest model saved successfully.")

if __name__ == "__main__":
    main()