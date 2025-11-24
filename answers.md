# Machine Learning Assessment Answers

## Part I - Conceptual Questions

### 1. Classification Basics
a. **Classification** predicts categories/groups, **regression** predicts continuous values.

b. **Binary classification examples:**
   - Spam vs Not-spam emails
   - Sick vs Healthy patient
   
   **Multiclass classification examples:**
   - Animal types (cat/dog/bird)
   - Movie genres (action/comedy/drama)

c. **Evaluation metrics:**
   - **Accuracy:** (Correct predictions) / (Total predictions)
   - **Precision:** (True Positives) / (True Positives + False Positives)
   - **Recall:** (True Positives) / (True Positives + False Negatives)
   - **F1 Score:** 2 × (Precision × Recall) / (Precision + Recall)
   - **Confusion Matrix:** Table showing correct vs incorrect predictions

### 2. Logistic Regression
a. Logistic regression is considered a **classification algorithm** because it predicts **probabilities of categories** (0 or 1) rather than continuous values.

b. The **sigmoid function** converts any input value to a probability between 0 and 1.

c. **Advantages:** Fast training, easy to interpret | **Disadvantages:** Cannot handle complex patterns, assumes linear relationship

### 3. K-Nearest Neighbors (KNN)
a. **Non-parametric:** Doesn't make assumptions about data distribution | **Lazy learning:** Doesn't learn until prediction time

b. **KNN classification steps:**
   1. Calculate distances to all training points
   2. Select K nearest neighbors
   3. Majority vote decides the class

c. **Small K:** Sensitive to noise and outliers | **Large K:** Smoother decision boundaries but may underfit

d. **Feature scaling** ensures all features contribute equally to distance calculations