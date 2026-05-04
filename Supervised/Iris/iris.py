# Demo for Iris classification using scikit-learn

# 1. Load libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# 2. Load Iris dataset
iris = load_iris()
X = iris.data          # features
y = iris.target        # labels, multi class

# 3. Train-test split: 20% for training and 80% evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create Decision Tree model
# Split: criterition. "gini" or "entropy"
dt = DecisionTreeClassifier(
    criterion="gini",      # or "entropy"
    max_depth=3,           # control overfitting
    random_state=42
)

# 5. Train the model
# Need to deploy model.
# x：花的数值。y:分类标签
dt.fit(X_train, y_train)# plt.savefig("iris_tree.png", dpi=150)  # save instead of showing


# 6. Make predictions
y_pred = dt.predict(X_test)

# 7. Evaluate
# y_test: actual. y_pred: predicted.
print("Accuracy:", accuracy_score(y_test, y_pred))

# print(classification_report(y_test, y_pred))
# 8. Sample prediction with custom data
sample_flower = [[5.1, 3.5, 1.4, 0.2]]  # Example: sepal length, sepal width, petal length, petal width
predition = dt.predict(sample_flower)
species_name = iris.target_names
print("Sample flower features: {sample_flower[0]}")
print("Predicted species:", species_name[predition[0]])

# print the tree
plt.figure(figsize=(12, 5))
plot_tree(
    dt,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True,
)
plt.show()

