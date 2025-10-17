This documentation provides a detailed technical explanation of the XGBoost-based predictive modeling pipeline for forecasting IEP (Individualized Education Plan) implementation outcomes.



workflow:

i.   Data preprocessing

ii.  Feature engineering (ordinal and categorical handling)

iii. Model training with balanced weighting

iv.  Performance evaluation and visualization

v.   Feature importance extraction

The model integrates educational and family related features to predict levels of agreement (Strongly Disagree to Strongly Agree) on IEP implementation effectiveness.




<===============================Data Processing Workflow================================>
Input Data (asd_dataset.csv)

Number of Records in dataset: 312 (rows)
Features: 24 raw variables(columns) (expanded to 33 after encoding)

Target: IEP_Implemented (Ordinal: 0–4)



Data cleaning and Normalization
Steps that are being performed:

All strings were firstly converted to standard ASCII format.
Whitespaces were stripped and missing/irregular entries were cleaned.
Likert-scale responses were also replacedd with numerical equivalents:
ordinal_mapping = {
    "Strongly Disagree": 0,
    "Disagree": 1,
    "Neutral": 2,
    "Agree": 3,
    "Strongly Agree": 4
}

Yes/No/Don’t know fields were converted to binary/neutral form.





Applied one-hot encoding to nominal categorical variables:
categorical_cols = [
    "Gender", "Age_Group", "Relationship_to_Child",
    "Highest_Education", "ASD_Experience_Years",
    "School_Type", "ASD_Teacher_Training"
]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)




Target Balancing
The dataset was moderately imbalanced:

0 (Strongly Disagree):  44
1 (Disagree):          139
2 (Neutral):            53
3 (Agree):              63
4 (Strongly Agree):     13


To counteract it, class-balanced sample weights were computed using:

from sklearn.utils.class_weight import compute_sample_weight
sample_weight_train = compute_sample_weight('balanced', y=y_train)





<==================================Model Configuration=================================>
Model Choice
Algorithm: XGBoost



Hyperparameters:
Parameter	            Value
n_estimators	        500
learning_rate	        0.05
max_depth	            6
eval_metric	            'mlogloss'
random_state	        42
n_jobs	                -1
early_stopping_rounds	20




Training Command:
xgb_model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    random_state=42,
    eval_metric='mlogloss',
    n_jobs=-1
)

xgb_model.fit(
    X_train, y_train,
    sample_weight=sample_weight_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=20,
    verbose=False
)





<================================Model Evaluation===============================>
Accuracy Metrics
Metric	                             Value
Test Accuracy	                     0.635
Cross-Validation Accuracy(5-fold)    0.581 ± 0.342



Classification Report
Class	              Precision	  Recall	F1-score	Support
Strongly Disagree	  0.60	      0.33	    0.43	    9
Disagree	          0.85	      0.82	    0.84	    28
Neutral	              0.50	      0.73	    0.59	    11
Agree	              0.46	      0.46	    0.46	    13
Strongly Agree	      0.00	      0.00	    0.00	    2

         accuracy                           0.63        63
        macro avg       0.48      0.47      0.46        63
     weighted avg       0.65      0.63      0.63        63


Observation: Class imbalance affects extremes (0 and 4). The model performs best in mid-range classes (Disagree–Agree).



Confusion Matrix

Code used to derived the confusion matrix:

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Str Dis', 'Dis', 'Neut', 'Agr', 'Str Agr'],
            yticklabels=['Str Dis', 'Dis', 'Neut', 'Agr', 'Str Agr'])
plt.title('Confusion Matrix - IEP Implementation Prediction')


Code Interpretation:
Diagonal cells show correct predictions.
While the Off-diagonal dispersion shows confusion between “Neutral” and “Agree,” and between “Disagree” and “Strongly Disagree.”





<============================Feature Importance==============================>
Extraction
code used to derived Feature importance scores from trained XGBoost model:

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values(by='Importance', ascending=False)




Top 15 Features
Rank	     Feature	                             Score
1.           Highest_Education_Postgraduate      | Importance: 0.0683
2.           Inclusion_Policy                    | Importance: 0.0661
3.           Learning_Resources_Available        | Importance: 0.0650
4.           Highest_Education_Secondary         | Importance: 0.0601
5.           Adapted_Learning_Env                | Importance: 0.0518
6.           Home_School_Strategy_Alignment      | Importance: 0.0514
7.           Daily_Routine_Consistency           | Importance: 0.0487
8.           School_Type_Special Education       | Importance: 0.0487
9.           Digital_Tools_Use                   | Importance: 0.0461
10.          Age_Group_50 and above              | Importance: 0.0386
11.          School_Type_Mainstream              | Importance: 0.0382
12.          Emotional_Stress                    | Importance: 0.0330
13.          Assistive_Tech_Used                 | Importance: 0.0315
14.          Relationship_to_Child_Teacher       | Importance: 0.0314
15.          Home_Learning_Participation         | Importance: 0.0291




Visualization code:

plt.barh(top_features['Feature'], top_features['Importance'])
plt.title('Top 15 Features for Predicting IEP Implementation')




Domain-Level Contribution
Domain	                 Aggregate-Importance       Percentage
Educational Factors	     0.234	                    47.7%
Family Factors	         0.256	                    52.3%




<=====================Saved Artifacts============================>
File	                                Description
asd_support_xgboost_model.pkl	        Trained XGBoost model
feature_importance_results.pkl	        DataFrame of ranked feature importance
feature_encoders.pkl	                Dictionary of encoders
confusion_matrix.png	                Visualization of classification outcomes
xgboost_feature_importance.png	        Bar chart of top predictors
