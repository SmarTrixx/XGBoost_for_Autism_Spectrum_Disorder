import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load and preprocess data
df = pd.read_csv("asd_dataset.csv")

print("=" * 60)
print("AUTISM SUPPORT PREDICTIVE MODELING")
print("=" * 60)
print(f"Original dataset shape: {df.shape}")

# Map ordinal responses to numerical values
ordinal_mapping = {
    "Strongly Disagree": 0,  # Changed to start from 0
    "Disagree": 1,
    "Neutral": 2,
    "Agree": 3,
    "Strongly Agree": 4,
    "Don't know": 2,  # Treat as neutral
    "Don't know": 2
}

ordinal_columns = [
    "Adapted_Learning_Env", "Assistive_Tech_Used", "Inclusion_Policy",
    "IEP_Implemented", "Teacher_Collab_Specialist", "Home_Learning_Participation",
    "Daily_Routine_Consistency", "Learning_Resources_Available", "Caregiver_Training",
    "Financial_Limitation", "Emotional_Stress", "Parent_Teacher_Communication",
    "Home_School_Strategy_Alignment", "Cultural_Beliefs_Influence", "Digital_Tools_Use",
    "School_Respects_Culture", "School_Family_Alignment"
]

for col in ordinal_columns:
    df[col] = df[col].map(ordinal_mapping)

# Encode categorical variables
categorical_cols = ["Gender", "Age_Group", "Relationship_to_Child", "Highest_Education", 
                    "ASD_Experience_Years", "School_Type", "ASD_Teacher_Training"]

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Define features and target
X = df.drop(columns=["IEP_Implemented"])
y = df["IEP_Implemented"]

print(f"Final dataset shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts().sort_index()}")
print(f"Target values: 0=Strongly Disagree, 1=Disagree, 2=Neutral, 3=Agree, 4=Strongly Agree")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# =============================================================================
# OBJECTIVE (iii): XGBoost Feature Importance Evaluation
# =============================================================================

print("\n" + "=" * 50)
print("OBJECTIVE (iii): XGBOOST FEATURE IMPORTANCE")
print("=" * 50)

# Train XGBoost model
xgb_model = xgb.XGBClassifier(
    random_state=42,
    eval_metric='mlogloss',
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1
)

xgb_model.fit(X_train, y_train)

# Feature importance
importance_scores = xgb_model.feature_importances_
feature_names = X.columns

# Create feature importance DataFrame
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance_scores
}).sort_values(by='Importance', ascending=False)

print("\nTOP 15 MOST IMPORTANT FEATURES FOR AUTISM SUPPORT:")
print("=" * 55)
for i, row in feature_importance_df.head(15).iterrows():
    print(f"{row['Feature']:35} | Importance: {row['Importance']:.4f}")

# Visualize feature importance
plt.figure(figsize=(12, 8))
top_features = feature_importance_df.head(15)
plt.barh(top_features['Feature'], top_features['Importance'])
plt.gca().invert_yaxis()
plt.xlabel('Feature Importance Score', fontsize=12)
plt.title('Top 15 Features for Predicting IEP Implementation\n(XGBoost Feature Importance)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('xgboost_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# OBJECTIVE (iv): Predictive Model Development
# =============================================================================

print("\n" + "=" * 50)
print("OBJECTIVE (iv): PREDICTIVE MODEL PERFORMANCE")
print("=" * 50)

# Predictions
y_pred = xgb_model.predict(X_test)
y_pred_proba = xgb_model.predict_proba(X_test)

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(xgb_model, X, y, cv=5, scoring='accuracy')

print(f"\nModel Accuracy: {accuracy:.3f}")
print(f"Cross-Validation Accuracy (5-fold): {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, 
                          target_names=['Strongly Disagree', 'Disagree', 'Neutral', 'Agree', 'Strongly Agree']))

# Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Str Dis', 'Dis', 'Neut', 'Agr', 'Str Agr'],
            yticklabels=['Str Dis', 'Dis', 'Neut', 'Agr', 'Str Agr'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - IEP Implementation Prediction', fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# Model Interpretation & Decision Support
# =============================================================================

print("\n" + "=" * 50)
print("MODEL INTERPRETATION & DECISION SUPPORT INSIGHTS")
print("=" * 50)

# Analyze top features
top_5_features = feature_importance_df.head(5)['Feature'].tolist()
print(f"\nTop 5 Most Influential Factors:")
for i, feature in enumerate(top_5_features, 1):
    print(f"{i}. {feature}")

# Save model and artifacts
joblib.dump(xgb_model, "asd_support_xgboost_model.pkl")
joblib.dump(label_encoders, "feature_encoders.pkl")
joblib.dump(feature_importance_df, "feature_importance_results.pkl")

print(f"\n✅ MODEL SAVED SUCCESSFULLY")
print(f"📊 Feature importance analysis completed")
print(f"🤖 Predictive model ready for decision support")
print(f"📁 Files saved:")
print(f"   - asd_support_xgboost_model.pkl (Trained model)")
print(f"   - feature_encoders.pkl (Data encoders)")
print(f"   - feature_importance_results.pkl (Importance scores)")

# Feature categories analysis
educational_factors = ["School_Type", "ASD_Teacher_Training", "Adapted_Learning_Env", 
                     "Assistive_Tech_Used", "Inclusion_Policy", "Teacher_Collab_Specialist",
                     "Learning_Resources_Available"]

family_factors = ["Home_Learning_Participation", "Daily_Routine_Consistency", 
                "Caregiver_Training", "Financial_Limitation", "Emotional_Stress",
                "Parent_Teacher_Communication", "Home_School_Strategy_Alignment",
                "Cultural_Beliefs_Influence", "School_Family_Alignment"]

edu_importance = feature_importance_df[feature_importance_df['Feature'].isin(educational_factors)]['Importance'].sum()
family_importance = feature_importance_df[feature_importance_df['Feature'].isin(family_factors)]['Importance'].sum()

print(f"\nDOMAIN IMPORTANCE ANALYSIS:")
print(f"Educational Factors: {edu_importance:.3f} ({edu_importance/(edu_importance+family_importance)*100:.1f}%)")
print(f"Family Factors: {family_importance:.3f} ({family_importance/(edu_importance+family_importance)*100:.1f}%)")

# Additional insights for decision support
print(f"\n🔍 KEY INSIGHTS FOR DECISION SUPPORT:")
print(f"1. Most critical factor: {top_5_features[0]}")
print(f"2. Educational factors contribute: {edu_importance/(edu_importance+family_importance)*100:.1f}% to prediction")
print(f"3. Family factors contribute: {family_importance/(edu_importance+family_importance)*100:.1f}% to prediction")
print(f"4. Model reliability: {cv_scores.mean():.1%} cross-validation accuracy")

# Create a simple decision support example
print(f"\n🎯 DECISION SUPPORT APPLICATION:")
print("The model can help educators and parents by:")
print("• Identifying which factors most influence successful IEP implementation")
print("• Prioritizing interventions based on feature importance")
print("• Predicting the likelihood of successful support outcomes")
print("• Guiding resource allocation for maximum impact")