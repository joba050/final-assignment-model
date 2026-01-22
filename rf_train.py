import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.ensemble import  StackingClassifier

from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error

import warnings
warnings.filterwarnings("ignore")

import pickle

df = pd.read_csv('train_loan.csv')
print(df.head())

df.columns=[
    'Loan_ID','Gender','Married','Dependents','Education',
    'Self_Employed','ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term',
    'Credit_History','Property_Area','Loan_Status'
    
]

len(df.columns)

if 'Loan_ID' in df.columns:
  df.drop( columns = ['Loan_ID'], inplace=True )

len(df.columns)

X = df.drop('Loan_Status',axis=1)
y = df['Loan_Status']

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

numeric_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns

num_transformer = Pipeline (
    steps = [
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)

cat_transformer = Pipeline( steps = [
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
] )

preprocessor = ColumnTransformer(
    transformers = [
        ('num',num_transformer,numeric_features),
        ('cat',cat_transformer,categorical_features)
    ]
)

rf_pipeline = Pipeline(
    steps = [
        ('preprocessor',preprocessor),
        ('model',RandomForestClassifier(n_estimators=100,random_state=42))
    ]
)

rf_pipeline.fit(X_train,y_train)

y_pred = rf_pipeline.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report

acc = accuracy_score(y_test,y_pred)
print(acc)

from sklearn.model_selection import cross_val_score 

# 5 fold cv

cv_scores = cross_val_score( rf_pipeline,X_train,y_train,cv=5, scoring='accuracy' )

print(cv_scores)

print(np.mean(cv_scores))

print(np.std(cv_scores))

from scipy.stats import randint

param_dist = {
    'model__n_estimators' : randint(80,500) ,
    'model__max_depth': [None,10,20],
    'model__min_samples_split' : randint(1,10)
}

from sklearn.model_selection import RandomizedSearchCV

random_search = RandomizedSearchCV(
    estimator = rf_pipeline,
    param_distributions = param_dist,
    n_iter=1,
    cv = 5 ,
    scoring = 'accuracy',
    verbose = 2,
    random_state = 42
    
)

random_search.fit(X_train,y_train)

print(random_search.best_params_)

rf_pipeline = Pipeline(
    steps = [
        ('preprocessor',preprocessor),
        ('model',RandomForestClassifier(n_estimators=428,max_depth = 20,min_samples_split = 4,random_state=42))
    ]
)

rf_pipeline.fit(X_train,y_train)

y_pred = rf_pipeline.predict(X_test)

acc = accuracy_score(y_test,y_pred)
print(acc)

with open('rf_loan_model.pkl','wb') as f:
  pickle.dump(rf_pipeline,f)

print('random forest model saved as rf_loan_model.pkl')
