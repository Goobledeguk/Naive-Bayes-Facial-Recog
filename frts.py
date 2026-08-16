import numpy as np
# --- Sklearn Data/Preparation Modules ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# --- Sklearn Model Module ---
from sklearn.ensemble import RandomForestClassifier
# --- Sklearn Evaluation Modules ---
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- 1. Create a Synthetic Dataset (NumPy arrays only) ---

np.random.seed(42)
n_samples = 1000

# Define feature arrays (using NumPy only)
tenure = np.random.randint(1, 72, n_samples).reshape(-1, 1)
charge = np.random.uniform(20, 120, n_samples).reshape(-1, 1)
contract = np.random.choice(['Month-to-month', 'One Year', 'Two Year'], n_samples, p=[0.6, 0.25, 0.15]).reshape(-1, 1)
calls = np.random.randint(0, 6, n_samples).reshape(-1, 1)
fiber = np.random.choice(['Yes', 'No'], n_samples, p=[0.4, 0.6]).reshape(-1, 1)
gender = np.random.choice(['Male', 'Female'], n_samples).reshape(-1, 1)

# Combine all features into one 2D NumPy array
X = np.hstack((tenure, charge, contract, calls, fiber, gender))

# Create the Churn target variable (0 or 1)
# The logic is based on the previously defined probabilities: low tenure, high charge, many calls -> higher churn
churn_prob = (
    0.3 * (1 - tenure.flatten() / 72) +
    0.2 * (charge.flatten() / 120) +
    0.4 * (calls.flatten() / 5)
)
y = (churn_prob + np.random.uniform(-0.1, 0.1, n_samples) > 0.4).astype(int)

# Define column indices for later use (important when not using column names)
COLUMNS = {
    'Tenure_Months': 0,
    'Monthly_Charge': 1,
    'Contract_Type': 2,
    'Customer_Service_Calls': 3,
    'Has_Fiber_Optic': 4,
    'Gender': 5
}
numerical_features = [COLUMNS['Tenure_Months'], COLUMNS['Monthly_Charge'], COLUMNS['Customer_Service_Calls']]
categorical_features = [COLUMNS['Contract_Type'], COLUMNS['Has_Fiber_Optic'], COLUMNS['Gender']]
target_names = ['No Churn', 'Yes Churn']

print(f"Total samples: {len(X)}")
print(f"Churn rate: {np.mean(y) * 100:.2f}%")


# --- 2. Data Preprocessing using Sklearn Pipeline and ColumnTransformer ---

# A. Create the preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        # Apply standard scaling to numerical features
        ('num', StandardScaler(), numerical_features),
        # Apply One-Hot Encoding to categorical features (handle_unknown='ignore' prevents errors on unseen categories)
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])

# B. Create the full machine learning pipeline
# This chains the preprocessing steps and the final Random Forest model
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    ))
])

# --- 3. Feature and Target Setup & Splitting ---

# Split the original NumPy data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# --- 4. Train and Evaluate the Pipeline ---

# The .fit() method now handles all scaling and encoding internally!
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)

print("\n--- Model Evaluation (Random Forest Classifier with Pipeline) ---")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")

# Detailed Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix (Actual vs. Predicted):")
print(cm)

# --- 5. Real-Life Deployment Example (Predicting a single, raw NumPy input) ---
# New customer features: Tenure=5, Charge=110, Contract='Month-to-month', Calls=4, Fiber='Yes', Gender='Female'
new_customer_raw = np.array([[5, 110.0, 'Month-to-month', 4, 'Yes', 'Female']])

# The pipeline handles all preprocessing on the raw input automatically!
churn_probability = pipeline.predict_proba(new_customer_raw)[0, 1]

print("\n--- Deployment Scenario (Pure NumPy Input) ---")
print(f"Input features: {new_customer_raw[0]}")
print(f"**Predicted Churn Probability: {churn_probability:.2%}**")

# Business Action Rule:
if churn_probability > 0.40:
    print("\nACTION: Flag this customer for an immediate retention offer.")
else:
    print("\nNO ACTION: Customer is low-risk for churn.")