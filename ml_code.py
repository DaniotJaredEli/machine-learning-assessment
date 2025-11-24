import math
import numpy as np
from collections import Counter

# Question 4: KNN Implementation
def predict_knn(new_point, data, k):
    distances = []
    
    for features, label in data:
        # Calculate Euclidean distance
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(new_point, features)))
        distances.append((distance, label))
    
    # Get k nearest neighbors
    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]
    
    # Majority vote
    labels = [label for _, label in k_nearest]
    most_common = Counter(labels).most_common(1)
    return most_common[0][0]

# Question 5: Logistic Regression
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Example usage
z = 1.72
prob = sigmoid(z)
print(f"Probability: {prob:.4f}")
classification = 1 if prob > 0.5 else 0
print(f"Classification: {classification}")

# Test KNN with sample data
if __name__ == "__main__":
    sample_data = [
        ([160, 55], 0),
        ([175, 70], 1),
        ([165, 60], 0),
        ([180, 80], 1),
        ([158, 52], 0)
    ]
    
    new_person = [170, 65]
    prediction = predict_knn(new_person, sample_data, k=3)
    print(f"KNN Prediction: {prediction} (0=female, 1=male)")