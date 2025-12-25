import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import accuracy_score

# -------------------------------
# 1. Load and Prepare Data
# -------------------------------
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Select first 50 samples
X_train = X_train[:50]
y_train = y_train[:50]
X_test = X_test[:50]
y_test = y_test[:50]

# Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

# -------------------------------
# 2. Define CNN Model
# -------------------------------
def create_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# -------------------------------
# 3. Train Ensemble Models
# -------------------------------
ensemble_models = []
num_models = 5

for i in range(num_models):
    print(f"\nTraining model {i+1}/{num_models}")

    X_boot, y_boot = resample(X_train, y_train, replace=True)
    model = create_cnn()

    model.fit(
        X_boot, y_boot,
        epochs=3,
        verbose=0
    )

    ensemble_models.append(model)

# -------------------------------
# 4. Ensemble Evaluation
# -------------------------------
def ensemble_predict(models, X):
    predictions = np.zeros((X.shape[0], 10))
    for model in models:
        predictions += model.predict(X, verbose=0)
    predictions /= len(models)
    return np.argmax(predictions, axis=1)

val_preds_ensemble = ensemble_predict(ensemble_models, X_val)
test_preds_ensemble = ensemble_predict(ensemble_models, X_test)

ensemble_val_acc = accuracy_score(y_val, val_preds_ensemble)
ensemble_test_acc = accuracy_score(y_test, test_preds_ensemble)

# -------------------------------
# 5. Single Model Training
# -------------------------------
single_model = create_cnn()
single_model.fit(
    X_train, y_train,
    epochs=3,
    verbose=0
)

val_preds_single = np.argmax(single_model.predict(X_val, verbose=0), axis=1)
test_preds_single = np.argmax(single_model.predict(X_test, verbose=0), axis=1)

single_val_acc = accuracy_score(y_val, val_preds_single)
single_test_acc = accuracy_score(y_test, test_preds_single)

# -------------------------------
# 6. Results
# -------------------------------
print("\n📊 RESULTS")
print("--------------------------------------------------")
print(f"Ensemble Validation Accuracy : {ensemble_val_acc:.2f}")
print(f"Ensemble Test Accuracy       : {ensemble_test_acc:.2f}")
print("--------------------------------------------------")
print(f"Single Model Validation Acc  : {single_val_acc:.2f}")
print(f"Single Model Test Accuracy   : {single_test_acc:.2f}")
print("--------------------------------------------------")
