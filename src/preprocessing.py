import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):

    df = df.dropna(subset=["Attrition"])

    
    y = df["Attrition"].map({"No": 0, "Yes": 1})

    
    X = df.drop("Attrition", axis=1)

    
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].mean())

    
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        X[col] = X[col].fillna(X[col].mode()[0])

    
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler
