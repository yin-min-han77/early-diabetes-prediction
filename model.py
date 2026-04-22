from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
early_stage_diabetes_risk_prediction = fetch_ucirepo(id=529) 
  
# data (as pandas dataframes) 
X = early_stage_diabetes_risk_prediction.data.features 
y = early_stage_diabetes_risk_prediction.data.targets 

import pandas as pd 
from sklearn.model_selection import train_test_split

df = pd.concat([X, y], axis = 1)
bi_columns = df.select_dtypes(include = 'O')

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in bi_columns.columns:
    bi_columns[col] = le.fit_transform(bi_columns[col])

df_processed = pd.concat([df['age'], bi_columns], axis = 1)

X = df_processed.drop(columns= 'class')
y = df_processed['class']

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size= 0.2, random_state= 42)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, KFold
import pickle

# ── Train Model 2 
model = RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_split=5,
    min_samples_leaf=2, random_state=42
)

model.fit(X_train, y_train)

# ── Evaluate 
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
pos_label = y.unique()[1]

# ── Save with Pickle 
with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\n Model saved as 'diabetes_model.pkl'")

# ── Load & Test 
with open('diabetes_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

print("Model loaded successfully!")














