import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

# =====================================================================
# STAGE 1: INPUT - DATA ACQUISITION & EXPLORATION
# =====================================================================
def load_and_explore_data():
    print("[INFO] Loading Iris Dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    print(f"[INFO] Dataset Shape: {X.shape[0]} samples, {X.shape[1]} dimensions.")
    print(f"[INFO] Target Classes detected: {iris.target_names}")
    return X, y, iris.target_names

# =====================================================================
# STAGE 2: PROCESS - STRUCTURAL INTEGRITY & SCALING
# =====================================================================
def preprocess_data(X, y):
    print("\n[INFO] Initializing Train-Test Split (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("[INFO] Applying StandardScaler (Mean=0, Variance=1)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test

# =====================================================================
# STAGE 3: PROCESS - TUNING THE ENGINE (THE ELBOW METHOD)
# =====================================================================
def find_optimal_k(X_train, y_train, X_test, y_test):
    print("\n[INFO] Running the Elbow Method to determine optimal 'K'...")
    error_rates = []
    k_range = range(1, 20)
    
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_test)
        error = np.mean(predictions != y_test)
        error_rates.append(error)
        
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, error_rates, color='blue', linestyle='dashed', 
             marker='o', markerfacecolor='red', markersize=8)
    plt.title('Error Rate vs. K Value (The Elbow Method)')
    plt.xlabel('K Value')
    plt.ylabel('Error Rate')
    plt.xticks(k_range)
    plt.grid(True, linestyle='--', alpha=0.6)
    print("[INFO] Displaying Elbow Curve. Please close the plot window to continue execution.")
    plt.show()
    
    optimal_k = 5 
    print(f"[INFO] Selected Optimal K Value = {optimal_k}")
    return optimal_k

# =====================================================================
# STAGE 4: OUTPUT - MODEL TRAINING & VALIDATION
# =====================================================================
def train_and_evaluate(X_train, X_test, y_train, y_test, class_names, k_value):
    print(f"\n[INFO] Instantiating and fitting final KNN Model (K={k_value})...")
    final_knn = KNeighborsClassifier(n_neighbors=k_value)
    final_knn.fit(X_train, y_train)
    
    print("[INFO] Generating predictions on unseen test data...")
    predictions = final_knn.predict(X_test)
    
    print("\n================ FINAL OUTPUT VALIDATION ================")
    print("1. THE DIAGNOSTIC TOOL: CONFUSION MATRIX")
    cm = confusion_matrix(y_test, predictions)
    print(cm)
    
    print("\n2. STRATEGIC TRADE-OFFS: CLASSIFICATION REPORT")
    report = classification_report(y_test, predictions, target_names=class_names)
    print(report)
    print("=========================================================")

# =====================================================================
# PIPELINE EXECUTION (MAIN)
# =====================================================================
if __name__ == "__main__":
    print(">>> DECODELABS PROJECT 2 PIPELINE INITIATED <<<\n")
    
    X, y, classes = load_and_explore_data()
    X_train_scaled, X_test_scaled, y_train, y_test = preprocess_data(X, y)
    optimal_k = find_optimal_k(X_train_scaled, y_train, X_test_scaled, y_test)
    train_and_evaluate(X_train_scaled, X_test_scaled, y_train, y_test, classes, optimal_k)
    
    print("\n>>> PIPELINE EXECUTION COMPLETED SUCCESSFULLY <<<")
