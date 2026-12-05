from collections import Counter
from math import ceil
from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    feature_vector = np.asarray(feature_vector, dtype=float)
    order = np.argsort(feature_vector)
    feature_sorted = feature_vector[order]
    target_sorted = np.asarray(target_vector)[order]
    n = len(target_sorted)

    split_indices = np.flatnonzero(feature_sorted[:-1] < feature_sorted[1:])
    left_size = split_indices + 1
    valid = (left_size >= min_samples_leaf) & (n - left_size >= min_samples_leaf)
    split_indices = split_indices[valid]
    if len(split_indices) == 0:
        return np.array([]), np.array([]), None, None

    low = feature_sorted[split_indices]
    high = feature_sorted[split_indices + 1]
    thresholds = low / 2 + high / 2
    thresholds = np.where(thresholds > low, thresholds, high)

    positive_counts = np.cumsum(target_sorted != target_sorted[0])
    left_size = split_indices + 1
    right_size = n - left_size
    left_positive = positive_counts[split_indices]
    right_positive = positive_counts[-1] - left_positive

    gini_left = left_positive * ((left_size - left_positive) / left_size)
    gini_right = right_positive * ((right_size - right_positive) / right_size)
    ginis = -2 * (gini_left + gini_right) / n
    best_index = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-15))[0]

    return thresholds, ginis, thresholds[best_index], ginis[best_index]


def _min_samples_count(value, default, n_samples):
    if value is None:
        return default
    if isinstance(value, Integral):
        return value
    return max(default, ceil(value * n_samples))


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        types = [feature_types] if isinstance(feature_types, str) else feature_types
        if any(feature_type not in ('real', 'categorical') for feature_type in types):
            raise ValueError('There is unknown feature type')
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if (np.all(sub_y == sub_y[0])
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(sub_y) < max(self._min_samples_split, 2 * self._min_samples_leaf)):
            node['type'] = 'terminal'
            node['class'] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        positive = sub_y == self.classes_[1]
        for feature, feature_type in enumerate(self._feature_types):
            column = sub_X[:, feature]
            if feature_type == 'categorical':
                counts = Counter(column)
                if len(counts) == 1:
                    continue
                positive_counts = Counter(column[positive])
                sorted_categories = sorted(counts, key=lambda x: positive_counts[x] / counts[x])
                categories_map = {category: i for i, category in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[value] for value in column])
            else:
                feature_vector = column.astype(float)

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, self._min_samples_leaf)
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold
                if feature_type == 'categorical':
                    threshold_best = {value for value, code in categories_map.items() if code < threshold}
                else:
                    threshold_best = threshold

        if feature_best is None:
            node['type'] = 'terminal'
            node['class'] = Counter(sub_y).most_common(1)[0][0]
            return

        node['type'] = 'nonterminal'
        node['feature_split'] = feature_best
        if self._feature_types[feature_best] == 'real':
            node['threshold'] = threshold_best
        else:
            node['categories_split'] = threshold_best
        node['left_child'], node['right_child'] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node['left_child'], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        if node['type'] == 'terminal':
            return node['class']

        feature = node['feature_split']
        if self._feature_types[feature] == 'real':
            go_left = float(x[feature]) < node['threshold']
        else:
            go_left = x[feature] in node['categories_split']

        child = node['left_child'] if go_left else node['right_child']
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        feature_types = self.feature_types
        if isinstance(feature_types, str) and X.ndim == 2:
            feature_types = [feature_types] * X.shape[1]
        if X.shape != (y.size, len(feature_types)) or y.ndim != 1 or not y.size:
            raise ValueError('X, y and feature_types have incompatible shapes')
        classes = np.unique(y)
        if len(classes) > 2:
            raise ValueError('DecisionTree supports binary classification only')
        self._min_samples_split = _min_samples_count(self.min_samples_split, 2, len(y))
        self._min_samples_leaf = _min_samples_count(self.min_samples_leaf, 1, len(y))
        self._feature_types = feature_types
        self.classes_ = classes
        self._tree = {}
        self._fit_node(X, y, self._tree)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=object)
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted, dtype=self.classes_.dtype)
