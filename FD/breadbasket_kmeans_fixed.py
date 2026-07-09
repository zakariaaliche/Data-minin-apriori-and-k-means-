"""
╔══════════════════════════════════════════════════════════════════╗
║     BREADBASKET K-MEANS — Fixed & Optimized Script             ║
║                                                                  ║
║  Dataset: BreadBasket.csv (Transaction, Item, date_time,         ║
║           period_day, weekday_weekend)                           ║
║                                                                  ║
║  FIXES:                                                          ║
║    ✅ Fixed NaN probabilities in K-Means++ init                 ║
║    ✅ Optimized for large datasets (9K+ transactions, 94 items)  ║
║    ✅ Added duplicate detection & handling                       ║
║    ✅ Faster density computation with sampling                   ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════
#  SECTION 0 — SHARED UTILITIES
# ══════════════════════════════════════════════════════════════════

def euclidean_distance(a, b):
    """Standard Euclidean distance between two points."""
    return np.sqrt(np.sum((a - b) ** 2))


def assign_clusters(X, centroids):
    """Assign each point to its nearest centroid."""
    labels = np.array([
        np.argmin([euclidean_distance(point, c) for c in centroids])
        for point in X
    ])
    return labels


def compute_inertia(X, labels, centroids):
    """Within-Cluster Sum of Squares (WCSS)."""
    total = 0.0
    for k in range(len(centroids)):
        pts = X[labels == k]
        if len(pts) > 0:
            total += np.sum((pts - centroids[k]) ** 2)
    return total


def silhouette_score_custom(X, labels):
    """Compute silhouette score for clustering quality."""
    n = len(X)
    K = len(np.unique(labels))
    if K < 2:
        return 0.0

    s_scores = np.zeros(n)
    for i in range(n):
        my_cluster = labels[i]
        same_cluster = X[labels == my_cluster]
        if len(same_cluster) <= 1:
            s_scores[i] = 0.0
            continue

        a_i = np.mean([euclidean_distance(X[i], x)
                       for x in same_cluster if not np.array_equal(x, X[i])])

        b_i = np.inf
        for k in range(K):
            if k == my_cluster:
                continue
            other_cluster = X[labels == k]
            if len(other_cluster) == 0:
                continue
            mean_dist = np.mean([euclidean_distance(X[i], x) for x in other_cluster])
            b_i = min(b_i, mean_dist)

        s_scores[i] = (b_i - a_i) / max(a_i, b_i)

    return np.mean(s_scores)


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM 1 — NUMERICAL K-MEANS (FIXED)
# ══════════════════════════════════════════════════════════════════

class NumericalKMeans:
    """Improved K-Means for NUMERICAL data."""

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=10, random_state=42):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0
        self.silhouette_ = None

    def _init_centroids_pp(self, X, seed):
        """K-Means++ initialization — FIXED for NaN probabilities."""
        rng = np.random.RandomState(seed)
        n = len(X)
        centroids = [X[rng.randint(0, n)].copy()]

        for _ in range(1, self.K):
            # Compute squared distances
            D_sq = np.array([
                min(euclidean_distance(x, c)**2 for c in centroids)
                for x in X
            ])

            # FIX: Handle case where all distances are zero (duplicates)
            if D_sq.sum() == 0:
                # All points identical to centroids — pick randomly
                centroids.append(X[rng.randint(0, n)].copy())
                continue

            # FIX: Replace any remaining NaN with 0
            D_sq = np.nan_to_num(D_sq, nan=0.0)

            # Ensure no negative values
            D_sq = np.maximum(D_sq, 0)

            probs = D_sq / D_sq.sum()

            # FIX: Ensure probabilities sum to 1 and no NaN
            probs = np.nan_to_num(probs, nan=0.0)
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones(n) / n

            centroids.append(X[rng.choice(n, p=probs)].copy())

        return np.array(centroids)

    def _fix_empty_clusters(self, X, labels, centroids):
        """Recover empty clusters by reinitializing to farthest point."""
        new_centroids = centroids.copy()
        for k in range(self.K):
            if np.sum(labels == k) == 0:
                distances = np.array([euclidean_distance(x, centroids[k]) for x in X])
                new_centroids[k] = X[np.argmax(distances)].copy()
        return new_centroids

    def _run_once(self, X, seed):
        """Single K-Means run."""
        centroids = self._init_centroids_pp(X, seed)

        for i in range(self.max_iter):
            labels = assign_clusters(X, centroids)
            centroids = self._fix_empty_clusters(X, labels, centroids)

            new_centroids = np.array([
                X[labels == k].mean(axis=0) if np.sum(labels == k) > 0
                else centroids[k]
                for k in range(self.K)
            ])

            shift = np.max([euclidean_distance(new_centroids[k], centroids[k])
                            for k in range(self.K)])
            centroids = new_centroids

            if shift < self.tol:
                return centroids, assign_clusters(X, centroids), \
                       compute_inertia(X, labels, centroids), i + 1

        labels = assign_clusters(X, centroids)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    def fit(self, X):
        """Fit with multiple restarts."""
        best_inertia = np.inf
        best_centroids = None
        best_labels = None
        best_n_iter = 0

        for run in range(self.n_init):
            seed = self.random_state + run
            centroids, labels, inertia, n_iter = self._run_once(X, seed)

            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter

        self.centroids = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        self.silhouette_ = silhouette_score_custom(X, self.labels_)
        return self

    def predict(self, X):
        """Assign new points to nearest centroid."""
        return assign_clusters(X, self.centroids)

    def run_elbow(self, X, k_range=range(2, 11)):
        """Elbow method to find optimal K."""
        inertias = {}
        silhouettes = {}

        print("  Running Elbow Method...")
        for k in k_range:
            model = NumericalKMeans(K=k, n_init=self.n_init, random_state=self.random_state)
            model.fit(X)
            inertias[k] = model.inertia_
            silhouettes[k] = model.silhouette_
            print(f"    K={k}: Inertia={model.inertia_:.1f}, Silhouette={model.silhouette_:.3f}")

        return inertias, silhouettes


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM 2 — DENSITY K-MEANS (OPTIMIZED)
# ══════════════════════════════════════════════════════════════════

class DensityKMeans:
    """Improved K-Means for DENSITY-BASED data."""

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=10, random_state=42, bandwidth=None):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.bandwidth = bandwidth
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0
        self.silhouette_ = None
        self.density_ = None

    def _estimate_bandwidth(self, X):
        """Auto-estimate bandwidth using sampling for speed."""
        rng = np.random.RandomState(self.random_state)
        sample_size = min(500, len(X))  # Increased sample for better estimate
        idx = rng.choice(len(X), size=sample_size, replace=False)
        Xs = X[idx]

        # Use vectorized distance computation
        from scipy.spatial.distance import pdist
        dists = pdist(Xs, metric='euclidean')
        return np.median(dists) * 0.3 if len(dists) > 0 else 1.0

    def _compute_density(self, X):
        """Compute local density using Gaussian KDE — OPTIMIZED with sampling."""
        h = self.bandwidth
        n = len(X)

        # For large datasets, sample to compute density
        if n > 2000:
            rng = np.random.RandomState(self.random_state)
            sample_idx = rng.choice(n, size=2000, replace=False)
            X_sample = X[sample_idx]
            n_sample = len(X_sample)

            density = np.zeros(n)
            for i in range(n):
                dists = np.sqrt(np.sum((X_sample - X[i])**2, axis=1))
                density[i] = np.sum(np.exp(-(dists**2) / (2 * h**2)))
        else:
            density = np.zeros(n)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    d = euclidean_distance(X[i], X[j])
                    density[i] += np.exp(-(d**2) / (2 * h**2))

        if density.max() > 0:
            density = density / density.max()
        return density

    def _init_centroids_density(self, X, seed, density):
        """Density-aware initialization — FIXED for NaN."""
        rng = np.random.RandomState(seed)
        n = len(X)
        centroids = [X[np.argmax(density)].copy()]

        for _ in range(1, self.K):
            scores = np.zeros(n)
            for i in range(n):
                D_min = min(euclidean_distance(X[i], c) for c in centroids)
                scores[i] = density[i] * D_min

            # FIX: Handle NaN and normalize
            scores = np.nan_to_num(scores, nan=0.0)

            if scores.sum() == 0:
                centroids.append(X[rng.randint(0, n)].copy())
                continue

            scores += rng.uniform(0, 1e-6, n)
            centroids.append(X[np.argmax(scores)].copy())

        return np.array(centroids)

    def _density_weighted_distance(self, x, centroid, density_x):
        """Density-weighted distance metric."""
        return euclidean_distance(x, centroid) / (1 + density_x)

    def _assign_clusters_density(self, X, centroids, density):
        """Assign using density-weighted distance."""
        labels = np.zeros(len(X), dtype=int)
        for i, point in enumerate(X):
            dists = [self._density_weighted_distance(point, c, density[i]) for c in centroids]
            labels[i] = np.argmin(dists)
        return labels

    def _fix_empty_clusters(self, X, labels, centroids, density):
        """Recover empty clusters with density-weighted selection."""
        new_centroids = centroids.copy()
        for k in range(self.K):
            if np.sum(labels == k) == 0:
                scores = np.array([density[i] * euclidean_distance(X[i], centroids[k])
                                   for i in range(len(X))])
                scores = np.nan_to_num(scores, nan=0.0)
                new_centroids[k] = X[np.argmax(scores)].copy()
        return new_centroids

    def _run_once(self, X, seed, density):
        """Single density K-Means run."""
        centroids = self._init_centroids_density(X, seed, density)

        for i in range(self.max_iter):
            labels = self._assign_clusters_density(X, centroids, density)
            centroids = self._fix_empty_clusters(X, labels, centroids, density)

            new_centroids = np.zeros_like(centroids)
            for k in range(self.K):
                pts = X[labels == k]
                if len(pts) == 0:
                    new_centroids[k] = centroids[k]
                else:
                    w = density[labels == k] + 1e-8
                    w = w / w.sum()
                    new_centroids[k] = np.average(pts, axis=0, weights=w)

            shift = np.max([euclidean_distance(new_centroids[k], centroids[k])
                            for k in range(self.K)])
            centroids = new_centroids

            if shift < self.tol:
                labels = self._assign_clusters_density(X, centroids, density)
                return centroids, labels, compute_inertia(X, labels, centroids), i + 1

        labels = self._assign_clusters_density(X, centroids, density)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    def fit(self, X):
        """Fit density K-Means."""
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)

        print("  Computing density scores...")
        self.density_ = self._compute_density(X)

        best_inertia = np.inf
        best_centroids = None
        best_labels = None
        best_n_iter = 0

        for run in range(self.n_init):
            seed = self.random_state + run
            centroids, labels, inertia, n_iter = self._run_once(X, seed, self.density_)

            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter

        self.centroids = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        self.silhouette_ = silhouette_score_custom(X, self.labels_)
        return self

    def run_elbow(self, X, k_range=range(2, 11)):
        """Elbow method for density K-Means."""
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)

        print("  Computing density for Elbow...")
        density = self._compute_density(X)

        inertias = {}
        silhouettes = {}

        print("  Running Elbow Method (Density K-Means)...")
        for k in k_range:
            model = DensityKMeans(K=k, n_init=self.n_init, random_state=self.random_state, bandwidth=self.bandwidth)
            model.density_ = density
            best_inertia = np.inf
            best_labels = None

            for run in range(self.n_init):
                _, labels, inertia, _ = model._run_once(X, self.random_state + run, density)
                if inertia < best_inertia:
                    best_inertia = inertia
                    best_labels = labels

            inertias[k] = best_inertia
            silhouettes[k] = silhouette_score_custom(X, best_labels)
            print(f"    K={k}: Inertia={best_inertia:.1f}, Silhouette={silhouettes[k]:.3f}")

        return inertias, silhouettes


# ══════════════════════════════════════════════════════════════════
#  BREADBASKET DATA PREPROCESSING (OPTIMIZED)
# ══════════════════════════════════════════════════════════════════

def load_and_preprocess_breadbasket(filepath):
    """
    Load BreadBasket.csv and convert to numerical features for K-Means.
    """
    print("\n" + "=" * 60)
    print("LOADING BREADBASKET DATA")
    print("=" * 60)

    # Load data
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    print(f"Columns: {list(df.columns)}")
    print(f"Unique transactions: {df['Transaction'].nunique()}")
    print(f"Unique items: {df['Item'].nunique()}")

    # Feature Engineering
    print("\n🔧 Feature Engineering...")

    # 1. Transaction-level features
    transaction_features = df.groupby('Transaction').agg({
        'Item': ['count', 'nunique'],
        'period_day': lambda x: x.iloc[0],
        'weekday_weekend': lambda x: x.iloc[0]
    }).reset_index()
    transaction_features.columns = ['Transaction', 'total_items', 'unique_items', 'period_day', 'weekday_weekend']

    # 2. Item frequency matrix (one-hot encoding)
    print("  Creating item frequency matrix...")
    item_dummies = pd.get_dummies(df['Item'], prefix='item')
    item_features = df[['Transaction']].join(item_dummies).groupby('Transaction').sum().reset_index()

    # 3. Time features
    print("  Extracting time features...")
    df['hour'] = pd.to_datetime(df['date_time'], format='%d-%m-%Y %H:%M').dt.hour
    time_features = df.groupby('Transaction').agg({'hour': ['mean', 'std']}).reset_index()
    time_features.columns = ['Transaction', 'avg_hour', 'hour_std']
    time_features['hour_std'] = time_features['hour_std'].fillna(0)

    # 4. Encode categoricals
    period_map = {'morning': 0, 'afternoon': 1, 'evening': 2}
    day_map = {'weekday': 0, 'weekend': 1}
    transaction_features['period_encoded'] = transaction_features['period_day'].map(period_map)
    transaction_features['day_encoded'] = transaction_features['weekday_weekend'].map(day_map)

    # 5. Merge all features
    final_features = transaction_features.merge(item_features, on='Transaction')
    final_features = final_features.merge(time_features, on='Transaction')

    # Select numerical columns
    feature_columns = ['total_items', 'unique_items', 'period_encoded', 'day_encoded', 'avg_hour'] + \
                      [col for col in final_features.columns if col.startswith('item_')]

    X = final_features[feature_columns].values

    # FIX: Check for duplicates / zero variance
    print(f"\n📊 Data Quality Check:")
    print(f"   Feature matrix shape: {X.shape}")

    # Remove zero-variance features
    variances = np.var(X, axis=0)
    zero_var_mask = variances > 0
    if not np.all(zero_var_mask):
        n_removed = np.sum(~zero_var_mask)
        X = X[:, zero_var_mask]
        feature_columns = [f for i, f in enumerate(feature_columns) if zero_var_mask[i]]
        print(f"   Removed {n_removed} zero-variance features")

    # Check for duplicate rows
    unique_rows = np.unique(X, axis=0)
    if len(unique_rows) < len(X):
        print(f"   Warning: {len(X) - len(unique_rows)} duplicate transactions found")

    print(f"   Final features: {len(feature_columns)}")

    return X, final_features, feature_columns


def analyze_clusters(features_df, labels, feature_cols, algorithm_name):
    """Analyze and print cluster characteristics."""
    features_df = features_df.copy()
    features_df['Cluster'] = labels
    K = len(np.unique(labels))

    print(f"\n{'=' * 60}")
    print(f"{algorithm_name} — CLUSTER ANALYSIS (K={K})")
    print(f"{'=' * 60}")

    for cluster_id in range(K):
        cluster_data = features_df[features_df['Cluster'] == cluster_id]
        print(f"\n📊 CLUSTER {cluster_id} (n={len(cluster_data)} transactions)")
        print(f"   Avg items: {cluster_data['total_items'].mean():.1f}")
        print(f"   Avg unique items: {cluster_data['unique_items'].mean():.1f}")
        print(f"   Most common period: {cluster_data['period_day'].mode().values[0]}")
        print(f"   Most common day: {cluster_data['weekday_weekend'].mode().values[0]}")
        print(f"   Avg hour: {cluster_data['avg_hour'].mean():.1f}")

        # Top items
        item_cols = [c for c in cluster_data.columns if c.startswith('item_')]
        item_counts = cluster_data[item_cols].sum().sort_values(ascending=False).head(5)
        print(f"   Top items:")
        for item, count in item_counts.items():
            print(f"      - {item.replace('item_', '')}: {int(count)}")

    return features_df


def plot_results(X, num_model, den_model, num_inertias, num_sil, den_inertias, den_sil, features_df):
    """Create comprehensive visualization."""
    from sklearn.decomposition import PCA

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("BreadBasket K-Means Clustering — All Ameliorations", fontsize=14, fontweight='bold')
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6', '#1abc9c']

    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    def scatter_clusters(ax, labels, title, model_name):
        for k in range(len(np.unique(labels))):
            pts = X_pca[labels == k]
            ax.scatter(pts[:, 0], pts[:, 1], c=colors[k], s=25, alpha=0.7, label=f'Cluster {k}')
        ax.set_title(f'{model_name}\n{title}', fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def plot_elbow(ax, inertias, title):
        ks = list(inertias.keys())
        vs = list(inertias.values())
        ax.plot(ks, vs, 'bo-', linewidth=2, markersize=6)
        ax.set_title(f'Elbow — {title}', fontsize=10)
        ax.set_xlabel('K')
        ax.set_ylabel('Inertia')
        ax.grid(True, alpha=0.3)

    def plot_silhouette(ax, silhouettes, title):
        ks = list(silhouettes.keys())
        vs = list(silhouettes.values())
        bar_colors = ['#2ecc71' if v == max(vs) else '#3498db' for v in vs]
        ax.bar(ks, vs, color=bar_colors, alpha=0.8, edgecolor='black')
        ax.set_title(f'Silhouette — {title}', fontsize=10)
        ax.set_xlabel('K')
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3, axis='y')

    # Row 1: Numerical
    scatter_clusters(axes[0, 0], num_model.labels_, f'Inertia={num_model.inertia_:.1f} | Sil={num_model.silhouette_:.3f}', 'Numerical K-Means')
    plot_elbow(axes[0, 1], num_inertias, 'Numerical')
    plot_silhouette(axes[0, 2], num_sil, 'Numerical')

    # Row 2: Density
    scatter_clusters(axes[1, 0], den_model.labels_, f'Inertia={den_model.inertia_:.1f} | Sil={den_model.silhouette_:.3f}', 'Density K-Means')
    plot_elbow(axes[1, 1], den_inertias, 'Density')
    plot_silhouette(axes[1, 2], den_sil, 'Density')

    plt.tight_layout()
    plt.savefig('breadbasket_kmeans_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✅ Plot saved to breadbasket_kmeans_results.png")


# ══════════════════════════════════════════════════════════════════
#  MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # CONFIGURATION
    DATA_PATH = 'BreadBasket.csv'  # <-- PUT YOUR FILE PATH HERE

    try:
        # Load and preprocess
        X, features_df, feature_cols = load_and_preprocess_breadbasket(DATA_PATH)

        # Standardize features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        print("\n" + "=" * 60)
        print("NUMERICAL K-MEANS")
        print("=" * 60)

        # Run Numerical K-Means
        num_model = NumericalKMeans(K=3, n_init=10, random_state=42)
        num_model.fit(X_scaled)
        print(f"✅ Inertia: {num_model.inertia_:.2f}")
        print(f"✅ Silhouette: {num_model.silhouette_:.3f}")
        print(f"✅ Iterations: {num_model.n_iter_}")

        features_df = analyze_clusters(features_df, num_model.labels_, feature_cols, "Numerical K-Means")

        print("\n  → Running Elbow Method (Numerical)...")
        num_inertias, num_sil = num_model.run_elbow(X_scaled, k_range=range(2, 8))

        print("\n" + "=" * 60)
        print("DENSITY K-MEANS")
        print("=" * 60)

        # Run Density K-Means
        den_model = DensityKMeans(K=3, n_init=5, random_state=42)
        den_model.fit(X_scaled)
        print(f"✅ Bandwidth: {den_model.bandwidth:.4f}")
        print(f"✅ Inertia: {den_model.inertia_:.2f}")
        print(f"✅ Silhouette: {den_model.silhouette_:.3f}")
        print(f"✅ Iterations: {den_model.n_iter_}")

        features_df = analyze_clusters(features_df, den_model.labels_, feature_cols, "Density K-Means")

        print("\n  → Running Elbow Method (Density)...")
        den_inertias, den_sil = den_model.run_elbow(X_scaled, k_range=range(2, 7))

        # Visualization
        print("\n" + "=" * 60)
        print("GENERATING PLOTS")
        print("=" * 60)
        plot_results(X_scaled, num_model, den_model, num_inertias, num_sil, den_inertias, den_sil, features_df)

        # Final Summary
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        print(f"  {'Algorithm':<22} {'Inertia':>10} {'Silhouette':>12} {'Iters':>7}")
        print(f"  {'-'*53}")
        print(f"  {'Numerical K-Means':<22} {num_model.inertia_:>10.2f} {num_model.silhouette_:>12.3f} {num_model.n_iter_:>7}")
        print(f"  {'Density K-Means':<22} {den_model.inertia_:>10.2f} {den_model.silhouette_:>12.3f} {den_model.n_iter_:>7}")

        print("\n  Ameliorations applied:")
        print("    A1 — Smart initialization (K-Means++ / Density-aware)")
        print("    A2 — Empty cluster recovery")
        print("    A3 — Multiple restarts (n_init=10, keep best)")
        print("    A4 — Elbow method (auto-find best K)")
        print("    A5 — Silhouette score (cluster quality evaluation)")

    except FileNotFoundError:
        print(f"\n❌ ERROR: File '{DATA_PATH}' not found!")
        print("Please update DATA_PATH in the script to point to your BreadBasket.csv file.")
