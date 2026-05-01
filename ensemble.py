import numpy as np

# =========================
# Decision Tree
# =========================
class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
        self.feature_idx = None  # For Random Forest compatibility

    def fit(self, X, y):
        self.tree = self._build_tree(X, y)

    def _gini(self, y):
        classes = np.unique(y)
        impurity = 1
        for c in classes:
            p = np.sum(y == c) / len(y)
            impurity -= p ** 2
        return impurity

    def _best_split(self, X, y):
        best_feature, best_thresh, best_gain = None, None, -1
        parent_impurity = self._gini(y)

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])

            for t in thresholds:
                left = y[X[:, feature] < t]
                right = y[X[:, feature] >= t]

                if len(left) == 0 or len(right) == 0:
                    continue

                n = len(y)
                gain = parent_impurity - (
                    (len(left)/n)*self._gini(left) +
                    (len(right)/n)*self._gini(right)
                )

                if gain > best_gain:
                    best_feature = feature
                    best_thresh = t
                    best_gain = gain

        return best_feature, best_thresh

    def _build_tree(self, X, y, depth=0):
        if (len(np.unique(y)) == 1 or
            depth >= self.max_depth or
            len(y) < self.min_samples_split):
            return np.bincount(y.astype(int)).argmax()

        feature, threshold = self._best_split(X, y)

        if feature is None:
            return np.bincount(y.astype(int)).argmax()

        left_idx = X[:, feature] < threshold
        right_idx = X[:, feature] >= threshold

        left = self._build_tree(X[left_idx], y[left_idx], depth+1)
        right = self._build_tree(X[right_idx], y[right_idx], depth+1)

        return (feature, threshold, left, right)

    def _predict_one(self, x, node):
        if not isinstance(node, tuple):
            return node

        feature, threshold, left, right = node

        if x[feature] < threshold:
            return self._predict_one(x, left)
        else:
            return self._predict_one(x, right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])


# =========================
# Random Forest
# =========================
class RandomForest:
    def __init__(self, n_estimators=10, max_depth=5, max_features=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.trees = []
        
        if random_state:
            np.random.seed(random_state)

    def fit(self, X, y):
        n_samples, n_features = X.shape

        for _ in range(self.n_estimators):
            indices = np.random.choice(n_samples, n_samples, replace=True)

            if self.max_features:
                feat_idx = np.random.choice(n_features, self.max_features, replace=False)
            else:
                feat_idx = np.arange(n_features)

            X_sample = X[indices][:, feat_idx]
            y_sample = y[indices]

            tree = DecisionTree(max_depth=self.max_depth)
            tree.feature_idx = feat_idx
            tree.fit(X_sample, y_sample)

            self.trees.append(tree)

    def predict(self, X):
        predictions = []

        for tree in self.trees:
            preds = tree.predict(X[:, tree.feature_idx])
            predictions.append(preds)

        predictions = np.array(predictions)
        return np.apply_along_axis(lambda x: np.bincount(x.astype(int)).argmax(), axis=0, arr=predictions)


# =========================
# Gradient Boosting (Fixed for Binary Classification)
# =========================
class GradientBoosting:
    def __init__(self, n_estimators=20, learning_rate=0.1, max_depth=3, random_state=None):
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.models = []
        self.initial_pred = 0
        
        if random_state:
            np.random.seed(random_state)

    def _sigmoid(self, x):
        # Clip to avoid overflow
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y, X_val=None, y_val=None, patience=5):
        # Initialize with log-odds
        p = np.mean(y)
        # Avoid log(0) or log(1)
        p = np.clip(p, 1e-15, 1 - 1e-15)
        self.initial_pred = np.log(p / (1 - p))
        current_pred = np.full(len(y), self.initial_pred)
        
        best_val_loss = float('inf')
        no_improve = 0
        
        for i in range(self.n_estimators):
            # Compute pseudo-residuals using gradient of binary cross-entropy
            p_pred = self._sigmoid(current_pred)
            residuals = y - p_pred
            
            # Fit tree to residuals (regression problem)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            
            # Update predictions
            current_pred += self.lr * tree.predict(X)
            self.models.append(tree)
            
            # Early stopping if validation data provided
            if X_val is not None and y_val is not None:
                val_pred = self.predict_proba(X_val)
                val_loss = -np.mean(y_val * np.log(val_pred + 1e-15) + 
                                   (1 - y_val) * np.log(1 - val_pred + 1e-15))
                
                if val_loss < best_val_loss - 1e-7:
                    best_val_loss = val_loss
                    no_improve = 0
                else:
                    no_improve += 1
                    
                if no_improve >= patience:
                    print(f"Early stopping at iteration {i+1}")
                    self.models = self.models[:i+1]
                    break

    def predict_proba(self, X):
        pred = np.full(X.shape[0], self.initial_pred)
        for model in self.models:
            pred += self.lr * model.predict(X)
        return self._sigmoid(pred)
    
    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int)


# =========================
# Example Usage
# =========================
if __name__ == "__main__":
    # Simple dataset
    X = np.array([
        [25, 60],
        [30, 70],
        [35, 80],
        [40, 90],
        [20, 50],
        [45, 95]
    ])
    
    # 0 = Safe, 1 = Risk
    y = np.array([0, 0, 1, 1, 0, 1])
    
    print("=" * 50)
    print("ENSEMBLE METHODS FROM SCRATCH")
    print("=" * 50)
    
    print("\n=== Decision Tree ===")
    tree = DecisionTree(max_depth=3)
    tree.fit(X, y)
    predictions = tree.predict(X)
    print(f"Predictions: {predictions}")
    print(f"Accuracy: {np.mean(predictions == y):.2%}")
    
    print("\n=== Random Forest ===")
    rf = RandomForest(n_estimators=5, max_depth=3, max_features=1, random_state=42)
    rf.fit(X, y)
    predictions = rf.predict(X)
    print(f"Predictions: {predictions}")
    print(f"Accuracy: {np.mean(predictions == y):.2%}")
    
    print("\n=== Gradient Boosting ===")
    gb = GradientBoosting(n_estimators=10, learning_rate=0.1, max_depth=2, random_state=42)
    gb.fit(X, y)
    predictions = gb.predict(X)
    probabilities = gb.predict_proba(X)
    print(f"Predictions: {predictions}")
    print(f"Probabilities: {[f'{p:.3f}' for p in probabilities]}")
    print(f"Accuracy: {np.mean(predictions == y):.2%}")
    
    # Additional test with a slightly larger dataset
    print("\n" + "=" * 50)
    print("ADDITIONAL TEST WITH MORE DATA")
    print("=" * 50)
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 100
    X_large = np.random.randn(n_samples, 3)
    y_large = (X_large[:, 0] + X_large[:, 1] - X_large[:, 2] > 0).astype(int)
    
    # Split into train/test
    split = int(0.8 * n_samples)
    X_train, X_test = X_large[:split], X_large[split:]
    y_train, y_test = y_large[:split], y_large[split:]
    
    # Test Random Forest
    rf_large = RandomForest(n_estimators=10, max_depth=3, max_features=2, random_state=42)
    rf_large.fit(X_train, y_train)
    rf_acc = np.mean(rf_large.predict(X_test) == y_test)
    print(f"Random Forest Test Accuracy: {rf_acc:.2%}")
    
    # Test Gradient Boosting
    gb_large = GradientBoosting(n_estimators=20, learning_rate=0.1, max_depth=2, random_state=42)
    gb_large.fit(X_train, y_train)
    gb_acc = np.mean(gb_large.predict(X_test) == y_test)
    print(f"Gradient Boosting Test Accuracy: {gb_acc:.2%}")