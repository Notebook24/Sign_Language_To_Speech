import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import pickle

# Load dataset
data = pd.read_csv("data.csv")

# Split features and labels
X = data.iloc[:, :-1].values  # 63 landmark values
y = data.iloc[:, -1]   # A / B / C

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (SVM works VERY well for this)
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Accuracy check
print("Accuracy:", model.score(X_test, y_test))

# Save model
pickle.dump(model, open("model.pkl", "wb"))
print("Model saved!")