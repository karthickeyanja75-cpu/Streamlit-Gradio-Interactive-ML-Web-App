"""Train the wine cultivar classifier and save it to model.joblib."""
import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

FEATURES = ["alcohol", "flavanoids", "color_intensity", "hue", "proline"]

data = load_wine(as_frame=True)
X, y = data.data[FEATURES], data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)
print(f"Test accuracy: {accuracy:.3f}")
print(classification_report(y_test, pred))

joblib.dump({"model": model, "features": FEATURES, "accuracy": accuracy},
            "model.joblib", compress=3)
