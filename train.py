import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("student_placement_synthetic.csv")

X = df.drop(['placement_status', 'salary_package_lpa'], axis=1)
y = df['placement_status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

categorical_features = ['branch', 'college_tier']
numerical_features = [
    'cgpa', 'backlogs', 'coding_skills', 'dsa_score',
    'aptitude_score', 'communication_skills', 'ml_knowledge',
    'system_design', 'internships', 'projects_count',
    'certifications', 'hackathons', 'open_source_contributions',
    'extracurriculars'
]

preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)],
    remainder='passthrough'
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))
])

model.fit(X_train, y_train)
joblib.dump(model, "placement_predictor.pkl")
print("Model trained and saved!")