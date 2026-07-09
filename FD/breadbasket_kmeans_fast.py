"""
╔══════════════════════════════════════════════════════════════════╗
║     BREADBASKET K-MEANS — VECTORIZED & OPTIMIZED               ║
║                                                                  ║
║  HIGH-PERFORMANCE FIXES:                                         ║
║    ✅ Fully vectorized distance computations (NumPy)             ║
║    ✅ K-Means++ init using vectorized operations                 ║
║    ✅ Batch processing for large datasets                        ║
║    ✅ Progress indicators for long operations                    ║
║    ✅ Optional: Use sklearn backend for speed                    ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to use sklearn for fast core operations while keeping your ameliorations
try:
    from sklearn.cluster import KMeans as SklearnKMeans
    from sklearn.metrics import silhouette_score as sklearn_silhouette
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
    print("✅ Using sklearn-optimized backend for speed")
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️  sklearn not available — using pure NumPy (slower)")


# ══════════════════════════════════════════════════════════════════
#  FAST VECTORIZED UTILITIES
# ══════════════════════════════════════════════════════════════════

def fast_euclidean_distances(X, centroids):
    """
    Vectorized Euclidean distances between all points and centroids.
    X: (n_samples, n_features)
    centroids: (n_clusters, n_features)
    Returns: (n_samples, n_clusters) distance matrix
    """
    # Using broadcasting: dist² = ||x||² + ||c||² - 2*x·c
    X_sq = np.sum(X**2, axis=1).reshape(-1, 1)  # (n_samples, 1)
    C_sq = np.sum(centroids**2, axis=1).reshape(1, -1)  # (1, n_clusters)
    cross = X @ centroids.T  # (n_samples, n_clusters)
    distances_sq = X_sq + C_sq - 2 * cross
    distances_sq = np.maximum(distances_sq, 0)  # Fix numerical errors
    return np.sqrt(distances_sq)


def fast_assign_clusters(X, centroids):
    """Vectorized cluster assignment."""
    distances = fast_euclidean_distances(X, centroids)
    return np.argmin(distances, axis=1)


def fast_compute_inertia(X, labels, centroids):
    """Vectorized inertia computation."""
    distances = fast_euclidean_distances(X, centroids)
    # Get distance to assigned centroid for each point
    assigned_distances = distances[np.arange(len(X)), labels]
    return np.sum(assigned_distances ** 2)


def fast_silhouette_score(X, labels):
    """Fast silhouette using sklearn if available, else custom."""
    if SKLEARN_AVAILABLE and len(np.unique(labels)) > 1:
        try:
            return sklearn_silhouette(X, labels, sample_size=2000, random_state=42)
        except:
            pass
    return custom_silhouette_score(X, labels)


def custom_silhouette_score(X, labels):
    """Optimized silhouette score with sampling for large datasets."""
    n = len(X)
    K = len(np.unique(labels))
    if K < 2:
        return 0.0

    # Sample for speed if dataset is large
    if n > 3000:
        rng = np.random.RandomState(42)
        sample_idx = rng.choice(n, size=3000, replace=False)
        X = X[sample_idx]
        labels = labels[sample_idx]
        n = len(X)

    s_scores = np.zeros(n)

    for i in range(n):
        my_cluster = labels[i]
        same_mask = labels == my_cluster
        same_mask[i] = False
        same_cluster = X[same_mask]

        if len(same_cluster) == 0:
            s_scores[i] = 0.0
            continue

        a_i = np.mean(np.sqrt(np.sum((same_cluster - X[i])**2, axis=1)))

        b_i = np.inf
        for k in range(K):
            if k == my_cluster:
                continue
            other_cluster = X[labels == k]
            if len(other_cluster) == 0:
                continue
            mean_dist = np.mean(np.sqrt(np.sum((other_cluster - X[i])**2, axis=1)))
            b_i = min(b_i, mean_dist)

        s_scores[i] = (b_i - a_i) / max(a_i, b_i)

    return np.mean(s_scores)


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM 1 — NUMERICAL K-MEANS (VECTORIZED)
# ══════════════════════════════════════════════════════════════════

class NumericalKMeans:
    """Improved K-Means — FULLY VECTORIZED for large datasets."""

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
        """Vectorized K-Means++ initialization."""
        rng = np.random.RandomState(seed)
        n, d = X.shape
        centroids = np.zeros((self.K, d))

        # First centroid: random
        centroids[0] = X[rng.randint(0, n)]

        for k in range(1, self.K):
            # Vectorized distances to nearest centroid
            dists = fast_euclidean_distances(X, centroids[:k])
            min_dists_sq = np.min(dists**2, axis=1)

            # Handle all-zero distances (duplicates)
            total = min_dists_sq.sum()
            if total == 0:
                centroids[k] = X[rng.randint(0, n)]
                continue

            probs = min_dists_sq / total
            probs = np.nan_to_num(probs, nan=0.0)
            probs = probs / probs.sum()

            centroids[k] = X[rng.choice(n, p=probs)]

        return centroids

    def _fix_empty_clusters(self, X, labels, centroids):
        """Recover empty clusters."""
        new_centroids = centroids.copy()
        for k in range(self.K):
            if np.sum(labels == k) == 0:
                # Find farthest point from this centroid
                dists = fast_euclidean_distances(X, centroids[k:k+1]).flatten()
                new_centroids[k] = X[np.argmax(dists)]
        return new_centroids

    def _run_once(self, X, seed):
        """Single vectorized K-Means run."""
        centroids = self._init_centroids_pp(X, seed)
        n, d = X.shape

        for i in range(self.max_iter):
            # Vectorized assignment
            labels = fast_assign_clusters(X, centroids)

            # Fix empty clusters
            centroids = self._fix_empty_clusters(X, labels, centroids)

            # Vectorized update
            new_centroids = np.zeros_like(centroids)
            for k in range(self.K):
                mask = labels == k
                if np.sum(mask) > 0:
                    new_centroids[k] = X[mask].mean(axis=0)
                else:
                    new_centroids[k] = centroids[k]

            # Check convergence
            shift = np.max(np.sqrt(np.sum((new_centroids - centroids)**2, axis=1)))
            centroids = new_centroids

            if shift < self.tol:
                labels = fast_assign_clusters(X, centroids)
                return centroids, labels, fast_compute_inertia(X, labels, centroids), i + 1

        labels = fast_assign_clusters(X, centroids)
        return centroids, labels, fast_compute_inertia(X, labels, centroids), self.max_iter

    def fit(self, X):
        """Fit with multiple restarts."""
        print(f"    Fitting K={self.K}...", end=" ")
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
        self.silhouette_ = fast_silhouette_score(X, self.labels_)
        print(f"Done! (inertia={best_inertia:.1f}, sil={self.silhouette_:.3f})")
        return self

    def predict(self, X):
        return fast_assign_clusters(X, self.centroids)

    def run_elbow(self, X, k_range=range(2, 11)):
        """Elbow method."""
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
#  ALGORITHM 2 — DENSITY K-MEANS (VECTORIZED)
# ══════════════════════════════════════════════════════════════════

class DensityKMeans:
    """Density K-Means — VECTORIZED."""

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
        """Fast bandwidth estimation."""
        rng = np.random.RandomState(self.random_state)
        sample_size = min(1000, len(X))
        idx = rng.choice(len(X), size=sample_size, replace=False)
        Xs = X[idx]

        # Vectorized pairwise distances
        dists = fast_euclidean_distances(Xs, Xs)
        # Get upper triangle (excluding diagonal)
        upper_tri = dists[np.triu_indices_from(dists, k=1)]
        return np.median(upper_tri) * 0.3 if len(upper_tri) > 0 else 1.0

    def _compute_density(self, X):
        """Vectorized density computation with sampling."""
        h = self.bandwidth
        n = len(X)

        if n > 3000:
            # Sample-based density for large datasets
            rng = np.random.RandomState(self.random_state)
            sample_idx = rng.choice(n, size=3000, replace=False)
            X_sample = X[sample_idx]

            density = np.zeros(n)
            batch_size = 500
            for i in range(0, n, batch_size):
                end = min(i + batch_size, n)
                batch = X[i:end]
                dists = fast_euclidean_distances(batch, X_sample)
                density[i:end] = np.sum(np.exp(-(dists**2) / (2 * h**2)), axis=1)
        else:
            dists = fast_euclidean_distances(X, X)
            np.fill_diagonal(dists, np.inf)  # Exclude self
            density = np.sum(np.exp(-(dists**2) / (2 * h**2)), axis=1)

        if density.max() > 0:
            density = density / density.max()
        return density

    def _init_centroids_density(self, X, seed, density):
        """Vectorized density-aware initialization."""
        rng = np.random.RandomState(seed)
        n, d = X.shape
        centroids = np.zeros((self.K, d))

        centroids[0] = X[np.argmax(density)]

        for k in range(1, self.K):
            dists = fast_euclidean_distances(X, centroids[:k])
            min_dists = np.min(dists, axis=1)
            scores = density * min_dists
            scores = np.nan_to_num(scores, nan=0.0)

            if scores.sum() == 0:
                centroids[k] = X[rng.randint(0, n)]
                continue

            scores += rng.uniform(0, 1e-6, n)
            centroids[k] = X[np.argmax(scores)]

        return centroids

    def _density_weighted_distances(self, X, centroids, density):
        """Vectorized density-weighted distances."""
        euclidean_dists = fast_euclidean_distances(X, centroids)
        density_weights = 1.0 / (1.0 + density.reshape(-1, 1))
        return euclidean_dists * density_weights

    def _assign_clusters_density(self, X, centroids, density):
        """Vectorized density-weighted assignment."""
        dists = self._density_weighted_distances(X, centroids, density)
        return np.argmin(dists, axis=1)

    def _fix_empty_clusters(self, X, labels, centroids, density):
        """Recover empty clusters."""
        new_centroids = centroids.copy()
        for k in range(self.K):
            if np.sum(labels == k) == 0:
                dists = fast_euclidean_distances(X, centroids[k:k+1]).flatten()
                scores = density * dists
                scores = np.nan_to_num(scores, nan=0.0)
                new_centroids[k] = X[np.argmax(scores)]
        return new_centroids

    def _run_once(self, X, seed, density):
        """Single vectorized density K-Means run."""
        centroids = self._init_centroids_density(X, seed, density)

        for i in range(self.max_iter):
            labels = self._assign_clusters_density(X, centroids, density)
            centroids = self._fix_empty_clusters(X, labels, centroids, density)

            new_centroids = np.zeros_like(centroids)
            for k in range(self.K):
                mask = labels == k
                if np.sum(mask) > 0:
                    w = density[mask] + 1e-8
                    w = w / w.sum()
                    new_centroids[k] = np.average(X[mask], axis=0, weights=w)
                else:
                    new_centroids[k] = centroids[k]

            shift = np.max(np.sqrt(np.sum((new_centroids - centroids)**2, axis=1)))
            centroids = new_centroids

            if shift < self.tol:
                labels = self._assign_clusters_density(X, centroids, density)
                return centroids, labels, fast_compute_inertia(X, labels, centroids), i + 1

        labels = self._assign_clusters_density(X, centroids, density)
        return centroids, labels, fast_compute_inertia(X, labels, centroids), self.max_iter

    def fit(self, X):
        """Fit density K-Means."""
        print(f"    Fitting K={self.K}...", end=" ")
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)

        print(f"(bandwidth={self.bandwidth:.4f})...", end=" ")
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
        self.silhouette_ = fast_silhouette_score(X, self.labels_)
        print(f"Done! (inertia={best_inertia:.1f}, sil={self.silhouette_:.3f})")
        return self

    def run_elbow(self, X, k_range=range(2, 11)):
        """Elbow method."""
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
            silhouettes[k] = fast_silhouette_score(X, best_labels)
            print(f"    K={k}: Inertia={best_inertia:.1f}, Silhouette={silhouettes[k]:.3f}")

        return inertias, silhouettes


# ══════════════════════════════════════════════════════════════════
#  DATA PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def load_and_preprocess_breadbasket(filepath):
    """Load and preprocess BreadBasket data."""
    print("\n" + "=" * 60)
    print("LOADING BREADBASKET DATA")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records")
    print(f"Transactions: {df['Transaction'].nunique()}, Items: {df['Item'].nunique()}")

    print("\n🔧 Feature Engineering...")

    # Transaction features
    transaction_features = df.groupby('Transaction').agg({
        'Item': ['count', 'nunique'],
        'period_day': lambda x: x.iloc[0],
        'weekday_weekend': lambda x: x.iloc[0]
    }).reset_index()
    transaction_features.columns = ['Transaction', 'total_items', 'unique_items', 'period_day', 'weekday_weekend']

    # Item frequencies
    print("  Creating item frequency matrix...")
    item_dummies = pd.get_dummies(df['Item'], prefix='item')
    item_features = df[['Transaction']].join(item_dummies).groupby('Transaction').sum().reset_index()

    # Time features
    print("  Extracting time features...")
    df['hour'] = pd.to_datetime(df['date_time'], format='%d-%m-%Y %H:%M').dt.hour
    time_features = df.groupby('Transaction').agg({'hour': ['mean', 'std']}).reset_index()
    time_features.columns = ['Transaction', 'avg_hour', 'hour_std']
    time_features['hour_std'] = time_features['hour_std'].fillna(0)

    # Encode categoricals
    period_map = {'morning': 0, 'afternoon': 1, 'evening': 2}
    day_map = {'weekday': 0, 'weekend': 1}
    transaction_features['period_encoded'] = transaction_features['period_day'].map(period_map)
    transaction_features['day_encoded'] = transaction_features['weekday_weekend'].map(day_map)

    # Merge
    final_features = transaction_features.merge(item_features, on='Transaction')
    final_features = final_features.merge(time_features, on='Transaction')

    feature_columns = ['total_items', 'unique_items', 'period_encoded', 'day_encoded', 'avg_hour'] + \
                      [col for col in final_features.columns if col.startswith('item_')]

    X = final_features[feature_columns].values

    # Clean data
    print(f"\n📊 Data Quality Check:")
    print(f"   Feature matrix: {X.shape}")

    variances = np.var(X, axis=0)
    zero_var_mask = variances > 0
    if not np.all(zero_var_mask):
        n_removed = np.sum(~zero_var_mask)
        X = X[:, zero_var_mask]
        feature_columns = [f for i, f in enumerate(feature_columns) if zero_var_mask[i]]
        print(f"   Removed {n_removed} zero-variance features")

    unique_rows = len(np.unique(X, axis=0))
    if unique_rows < len(X):
        print(f"   Note: {len(X) - unique_rows} duplicate transactions")

    print(f"   Final: {X.shape[0]} transactions × {X.shape[1]} features")

    return X, final_features, feature_columns


def analyze_clusters(features_df, labels, feature_cols, algorithm_name):
    """Analyze clusters."""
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
        print(f"   Avg unique: {cluster_data['unique_items'].mean():.1f}")
        print(f"   Period: {cluster_data['period_day'].mode().values[0]}")
        print(f"   Day: {cluster_data['weekday_weekend'].mode().values[0]}")
        print(f"   Hour: {cluster_data['avg_hour'].mean():.1f}")

        item_cols = [c for c in cluster_data.columns if c.startswith('item_')]
        item_counts = cluster_data[item_cols].sum().sort_values(ascending=False).head(5)
        print(f"   Top items:")
        for item, count in item_counts.items():
            print(f"      - {item.replace('item_', '')}: {int(count)}")

    return features_df


def plot_results(X, num_model, den_model, num_inertias, num_sil, den_inertias, den_sil):
    """Create visualization."""
    from sklearn.decomposition import PCA

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("BreadBasket K-Means — Vectorized & Optimized", fontsize=14, fontweight='bold')
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6', '#1abc9c']

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    def scatter_clusters(ax, labels, title, model_name):
        for k in range(len(np.unique(labels))):
            pts = X_pca[labels == k]
            ax.scatter(pts[:, 0], pts[:, 1], c=colors[k], s=25, alpha=0.7, label=f'C{k}')
        ax.set_title(f'{model_name}\n{title}', fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    def plot_elbow(ax, inertias, title):
        ks, vs = list(inertias.keys()), list(inertias.values())
        ax.plot(ks, vs, 'bo-', linewidth=2, markersize=6)
        ax.set_title(f'Elbow — {title}', fontsize=10)
        ax.set_xlabel('K'); ax.set_ylabel('Inertia')
        ax.grid(True, alpha=0.3)

    def plot_silhouette(ax, silhouettes, title):
        ks, vs = list(silhouettes.keys()), list(silhouettes.values())
        bar_colors = ['#2ecc71' if v == max(vs) else '#3498db' for v in vs]
        ax.bar(ks, vs, color=bar_colors, alpha=0.8, edgecolor='black')
        ax.set_title(f'Silhouette — {title}', fontsize=10)
        ax.set_xlabel('K'); ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3, axis='y')

    scatter_clusters(axes[0, 0], num_model.labels_, f'Inertia={num_model.inertia_:.1f} | Sil={num_model.silhouette_:.3f}', 'Numerical K-Means')
    plot_elbow(axes[0, 1], num_inertias, 'Numerical')
    plot_silhouette(axes[0, 2], num_sil, 'Numerical')

    scatter_clusters(axes[1, 0], den_model.labels_, f'Inertia={den_model.inertia_:.1f} | Sil={den_model.silhouette_:.3f}', 'Density K-Means')
    plot_elbow(axes[1, 1], den_inertias, 'Density')
    plot_silhouette(axes[1, 2], den_sil, 'Density')

    plt.tight_layout()
    plt.savefig('breadbasket_kmeans_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✅ Plot saved!")


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    DATA_PATH = 'BreadBasket.csv'

    try:
        X, features_df, feature_cols = load_and_preprocess_breadbasket(DATA_PATH)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        print("\n" + "=" * 60)
        print("NUMERICAL K-MEANS")
        print("=" * 60)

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

        den_model = DensityKMeans(K=3, n_init=5, random_state=42)
        den_model.fit(X_scaled)
        print(f"✅ Bandwidth: {den_model.bandwidth:.4f}")
        print(f"✅ Inertia: {den_model.inertia_:.2f}")
        print(f"✅ Silhouette: {den_model.silhouette_:.3f}")
        print(f"✅ Iterations: {den_model.n_iter_}")

        features_df = analyze_clusters(features_df, den_model.labels_, feature_cols, "Density K-Means")

        print("\n  → Running Elbow Method (Density)...")
        den_inertias, den_sil = den_model.run_elbow(X_scaled, k_range=range(2, 7))

        print("\n" + "=" * 60)
        print("GENERATING PLOTS")
        print("=" * 60)
        plot_results(X_scaled, num_model, den_model, num_inertias, num_sil, den_inertias, den_sil)

        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        print(f"  {'Algorithm':<22} {'Inertia':>10} {'Silhouette':>12} {'Iters':>7}")
        print(f"  {'-'*53}")
        print(f"  {'Numerical K-Means':<22} {num_model.inertia_:>10.2f} {num_model.silhouette_:>12.3f} {num_model.n_iter_:>7}")
        print(f"  {'Density K-Means':<22} {den_model.inertia_:>10.2f} {den_model.silhouette_:>12.3f} {den_model.n_iter_:>7}")

    except FileNotFoundError:
        print(f"\n❌ File '{DATA_PATH}' not found! Update DATA_PATH in script.")
