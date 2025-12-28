import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression

data= load_breast_cancer()
X=data.data
y=data.target


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

s=StandardScaler()
X_train=s.fit_transform(X_train)
X_test=s.transform(X_test)

l=LogisticRegression()
l.fit(X_train,y_train)
joblib.dump(l, "model.pkl")
joblib.dump(s, "scaler.pkl")

