import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("dataset/student_data.csv")

# Convert text to numbers
data['participation'] = data['participation'].map({
    'Low': 0,
    'Medium': 1,
    'High': 2
})

# Input & Output
X = data[['study_hours', 'attendance', 'exam_days', 'internal_marks', 'participation']]
y = data['performance']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model/student_model.pkl", "wb"))

print("New model trained successfully!")