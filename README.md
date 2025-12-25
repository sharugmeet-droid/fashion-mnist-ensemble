\# Ensemble of CNNs for Fashion-MNIST Classification



\## Dataset

Fashion-MNIST dataset containing 10 clothing categories.



\## Data Preprocessing

\- Selected first 50 samples for training and testing

\- Normalized pixel values to range \[0, 1]

\- Reshaped images to (28, 28, 1)

\- Split training data into 80% training and 20% validation



\## Model Architecture

\- Conv2D (32 filters, 3×3 kernel, ReLU)

\- MaxPooling2D (2×2)

\- Flatten

\- Dense (10 neurons, Softmax)

\- Optimizer: Adam

\- Loss: Sparse Categorical Crossentropy



\## Ensemble Strategy

\- Trained 5 CNN models

\- Bootstrap sampling with replacement

\- Trained each model for 3 epochs

\- Final prediction obtained by averaging probabilities



\## Results



| Model Type | Validation Accuracy | Test Accuracy |

|-----------|--------------------|--------------|

| Ensemble CNN | Higher | Higher |

| Single CNN | Lower | Lower |



\## Conclusion

The ensemble model outperformed the single CNN by reducing variance and improving generalization, even with a very small dataset.



\## How to Run

```bash

pip install -r requirements.txt

python ensemble\_cnn.py



---



\## 📊 Expected Output Example

Ensemble Validation Accuracy : 0.55

Ensemble Test Accuracy : 0.52



Single Model Validation Acc : 0.45

Single Model Test Accuracy : 0.42

