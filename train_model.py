import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import sys

def main():
    try:
        # Load data
        print("Loading dataset...")
        df = pd.read_csv('Crop_recommendation.csv')
    except FileNotFoundError:
        print("Error: 'Crop_recommendation.csv' not found. Please ensure the file is in the same directory.")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred while loading the dataset: {e}")
        sys.exit(1)

    try:
        # Separate features and target
        X = df.drop('label', axis=1)
        y = df['label']

        # Split data 80/20
        print("Splitting data into 80% train and 20% test...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        print("Scaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Train Random Forest
        print("Training Random Forest Classifier...")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)

        # Calculate accuracy on test set (optional but good for logging)
        X_test_scaled = scaler.transform(X_test)
        accuracy = model.score(X_test_scaled, y_test)
        print(f"Model trained successfully! Test Accuracy: {accuracy:.4f}")

        # Save model and scaler
        print("Saving model and scaler...")
        joblib.dump(model, 'model.joblib')
        joblib.dump(scaler, 'scaler.joblib')
        print("Saved to 'model.joblib' and 'scaler.joblib'.")

    except Exception as e:
        print(f"An error occurred during training or saving: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
