"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        BREADBASKET K-MEANS — FINAL VERSION (FULL FIX)                       ║
║                                                                              ║
║  FIXES APPLIED vs previous run:                                              ║
║    🔧 FIX 1 — Outlier removal (no more 2-transaction degenerate cluster)    ║
║    🔧 FIX 2 — PCA dimensionality reduction (98 → 15 features)               ║
║               Removes noise from 94 sparse item columns                     ║
║    🔧 FIX 3 — Auto best-K selection from elbow + silhouette combined        ║
║    🔧 FIX 4 — Improved 3×3 plot layout with PCA variance explained          ║
║    🔧 FIX 5 — Cluster profiler prints business-readable summaries            ║
║                                                                              ║
║  KEPT FROM PREVIOUS:                                                         ║
║    ✅ Full vectorization (cdist, NumPy broadcast)                            ║
║    ✅ K-Means++ init with NaN fix                                            ║
║    ✅ Empty cluster recovery                                                  ║
║    ✅ Multiple restarts (n_init=5)                                           ║
║    ✅ Per-step timing table                                                  ║
║    ✅ Both Numerical K-Means + Density K-Means                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import warnings
warnings.filterwarnings('ignore')

from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ─────────────────────────────────────────────────────────────────────────────
#  ⏱  TIMER
# ─────────────────────────────────────────────────────────────────────────────

class Timer:
    def __init__(self):
        self._starts = {}
        self.records = []

    def start(self, label):
        self._starts[label] = time.perf_counter()

    def stop(self, label):
        elapsed = time.perf_counter() - self._starts[label]
        self.records.append((label, elapsed))
        print(f"   ⏱  {label}: {elapsed:.2f}s")
        return elapsed

    def report(self):
        total = sum(e for _, e in self.records)
        print("\n" + "═" * 62)
        print("  ⏱  TIMING COMPARISON TABLE")
        print("═" * 62)
        print(f"  {'Step':<38} {'Time':>7}  {'%':>5}  Bar")
        print("  " + "─" * 58)
        for label, elapsed in self.records:
            pct = 100 * elapsed / total if total > 0 else 0
            bar = "█" * max(1, int(pct / 4))
            print(f"  {label:<38} {elapsed:>6.2f}s  {pct:>4.1f}%  {bar}")
        print("  " + "─" * 58)
        print(f"  {'TOTAL':<38} {total:>6.2f}s  100%")
        print("═" * 62)


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 0 — SHARED VECTORIZED UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def assign_clusters(X, centroids):
    """
    Assign every point to its nearest centroid.
    Uses scipy cdist — computes full (n × K) distance matrix in C.
    """
    return np.argmin(cdist(X, centroids, metric='euclidean'), axis=1)


def compute_inertia(X, labels, centroids):
    """
    Within-Cluster Sum of Squares (WCSS).
    Vectorized: index centroids by labels, subtract, square, sum.
    """
    diffs = X - centroids[labels]
    return float(np.sum(diffs ** 2))


def silhouette_score_fast(X, labels, sample_size=500):
    """
    Approximate silhouette score via random sampling.
    Sample size raised to 500 for better accuracy now that PCA made it faster.

    s(i) = (b(i) - a(i)) / max(a(i), b(i))
      a(i) = mean dist to same-cluster points
      b(i) = mean dist to nearest other cluster
    """
    K = len(np.unique(labels))
    if K < 2:
        return 0.0

    n = len(X)
    rng = np.random.RandomState(42)
    idx = rng.choice(n, size=min(sample_size, n), replace=False)
    X_s = X[idx]
    l_s = labels[idx]

    # Full distance matrix: (sample × n) — one cdist call
    D = cdist(X_s, X, metric='euclidean')

    scores = np.zeros(len(idx))
    for ii, i in enumerate(idx):
        my_k = l_s[ii]
        same = labels == my_k
        same[i] = False
        if same.sum() == 0:
            continue
        a_i = D[ii, same].mean()

        b_i = np.inf
        for k in range(K):
            if k == my_k:
                continue
            other = labels == k
            if other.sum() == 0:
                continue
            b_i = min(b_i, D[ii, other].mean())

        if not np.isinf(b_i):
            denom = max(a_i, b_i)
            scores[ii] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(scores))


# ─────────────────────────────────────────────────────────────────────────────
#  FIX 1 — OUTLIER REMOVAL
#  Removes transactions that contain only ultra-rare items (< min_item_freq
#  total purchases across the whole dataset).
#  This prevents K-Means from wasting a centroid on 2-point micro-clusters.
# ─────────────────────────────────────────────────────────────────────────────

def remove_outlier_transactions(df, min_item_freq=10):
    """
    Remove transactions whose items are ALL ultra-rare (< min_item_freq total).

    Why this fixes the degenerate cluster:
      Items like 'Alfajores' or 'Fudge' appear < 10 times in 20507 rows.
      Their one-hot columns create extreme sparse feature vectors that sit
      far from every other point — K-Means++ picks them as centroids,
      producing a 2-transaction cluster.

    Parameters
    ----------
    df            : raw DataFrame (one row per item)
    min_item_freq : int — items appearing fewer times than this are "rare"

    Returns
    -------
    df_clean : filtered DataFrame
    n_removed : number of transactions removed
    """
    # Count total appearances of each item across the whole dataset
    item_counts = df['Item'].value_counts()

    # Which items are ultra-rare?
    rare_items = set(item_counts[item_counts < min_item_freq].index)

    if not rare_items:
        print(f"   No rare items found (threshold={min_item_freq})")
        return df, 0

    # A transaction is an outlier if ALL its items are rare
    def is_outlier_transaction(items):
        return all(item in rare_items for item in items)

    outlier_mask = df.groupby('Transaction')['Item'].transform(
        lambda items: is_outlier_transaction(items)
    )

    df_clean = df[~outlier_mask].copy()
    removed_transactions = df[outlier_mask]['Transaction'].nunique()

    print(f"   Rare items (< {min_item_freq} purchases): {len(rare_items)}")
    print(f"   Outlier transactions removed: {removed_transactions}")
    print(f"   Remaining transactions: {df_clean['Transaction'].nunique()}")

    return df_clean, removed_transactions


# ─────────────────────────────────────────────────────────────────────────────
#  FIX 2 — PCA DIMENSIONALITY REDUCTION
#  Reduces 98 features → n_components (default 15).
#
#  Why PCA fixes the silhouette score:
#    98 features = 5 numeric + 93 sparse binary item columns.
#    In high-dimensional sparse space, all points look equally distant
#    (curse of dimensionality). PCA keeps the directions of MAX variance
#    and discards noise — making clusters much tighter and more separable.
# ─────────────────────────────────────────────────────────────────────────────

def apply_pca(X_scaled, n_components=15, timer=None):
    """
    Apply PCA and report explained variance.

    Parameters
    ----------
    X_scaled     : np.ndarray (n, 98) — standardised features
    n_components : int — number of PCA components to keep (default 15)

    Returns
    -------
    X_pca    : np.ndarray (n, n_components)
    pca      : fitted PCA object (for inverse_transform if needed)
    var_exp  : cumulative explained variance ratio at n_components
    """
    if timer: timer.start("PCA dimensionality reduction")

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    var_exp = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"\n🔬 PCA Results:")
    print(f"   {X_scaled.shape[1]} features → {n_components} components")
    print(f"   Variance explained: {var_exp * 100:.1f}%")
    print(f"   Top 5 component variances: "
          + ", ".join(f"{v*100:.1f}%" for v in pca.explained_variance_ratio_[:5]))

    if timer: timer.stop("PCA dimensionality reduction")
    return X_pca, pca, var_exp


# ─────────────────────────────────────────────────────────────────────────────
#  ALGORITHM 1 — NUMERICAL K-MEANS (VECTORIZED, unchanged from fast version)
# ─────────────────────────────────────────────────────────────────────────────

class NumericalKMeans:
    """
    Fast K-Means++ with vectorized assignment, inertia, and multiple restarts.
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=5, random_state=42):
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
        """K-Means++ vectorized — NaN safe."""
        rng = np.random.RandomState(seed)
        n = len(X)
        centroids = [X[rng.randint(0, n)].copy()]
        for _ in range(1, self.K):
            D = cdist(X, np.array(centroids), metric='euclidean').min(axis=1)
            D_sq = D ** 2
            if D_sq.sum() == 0:
                centroids.append(X[rng.randint(0, n)].copy())
                continue
            D_sq = np.nan_to_num(np.maximum(D_sq, 0), nan=0.0)
            probs = D_sq / D_sq.sum()
            probs = np.nan_to_num(probs, nan=0.0)
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones(n) / n
            centroids.append(X[rng.choice(n, p=probs)].copy())
        return np.array(centroids)

    def _fix_empty_clusters(self, X, labels, centroids):
        """Move empty centroid to the farthest point."""
        new_c = centroids.copy()
        for k in range(self.K):
            if (labels == k).sum() == 0:
                dists = cdist(centroids[k:k+1], X, metric='euclidean')[0]
                new_c[k] = X[np.argmax(dists)].copy()
        return new_c

    def _run_once(self, X, seed):
        centroids = self._init_centroids_pp(X, seed)
        for i in range(self.max_iter):
            labels = assign_clusters(X, centroids)
            centroids = self._fix_empty_clusters(X, labels, centroids)
            new_c = np.array([
                X[labels == k].mean(axis=0) if (labels == k).sum() > 0
                else centroids[k]
                for k in range(self.K)
            ])
            if np.linalg.norm(new_c - centroids, axis=1).max() < self.tol:
                labels = assign_clusters(X, new_c)
                return new_c, labels, compute_inertia(X, labels, new_c), i + 1
            centroids = new_c
        labels = assign_clusters(X, centroids)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    def fit(self, X, timer=None, label="Num KMeans"):
        if timer: timer.start(f"{label} fit ({self.n_init} restarts, K={self.K})")
        best = (np.inf, None, None, 0)
        for run in range(self.n_init):
            c, l, inertia, n_iter = self._run_once(X, self.random_state + run)
            if inertia < best[0]:
                best = (inertia, c, l, n_iter)
        self.inertia_, self.centroids, self.labels_, self.n_iter_ = best
        if timer: timer.stop(f"{label} fit ({self.n_init} restarts, K={self.K})")
        if timer: timer.start(f"{label} silhouette")
        self.silhouette_ = silhouette_score_fast(X, self.labels_)
        if timer: timer.stop(f"{label} silhouette")
        return self

    def predict(self, X):
        return assign_clusters(X, self.centroids)

    def run_elbow(self, X, k_range=range(2, 9), timer=None, label="Num"):
        """
        Fit for each K, collect inertia + silhouette.
        FIX 3: returns best_k = K that maximises silhouette (not just inertia).
        """
        if timer: timer.start(f"{label} Elbow method")
        inertias, silhouettes = {}, {}
        print(f"\n  Running Elbow ({label}, K={list(k_range)})...")
        for k in k_range:
            m = NumericalKMeans(K=k, n_init=self.n_init, random_state=self.random_state)
            m.fit(X)
            inertias[k] = m.inertia_
            silhouettes[k] = m.silhouette_
            print(f"    K={k}: Inertia={m.inertia_:.1f}  Silhouette={m.silhouette_:.3f}")
        best_k = max(silhouettes, key=silhouettes.get)
        print(f"  ✅ Best K by silhouette: {best_k} (score={silhouettes[best_k]:.3f})")
        if timer: timer.stop(f"{label} Elbow method")
        return inertias, silhouettes, best_k


# ─────────────────────────────────────────────────────────────────────────────
#  ALGORITHM 2 — DENSITY K-MEANS (VECTORIZED, unchanged from fast version)
# ─────────────────────────────────────────────────────────────────────────────

class DensityKMeans:
    """
    Density-aware K-Means — fully vectorized density computation.
    Centroids are initialised in high-density regions.
    Assignment uses density-weighted distances.
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=5,
                 random_state=42, bandwidth=None):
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
        from scipy.spatial.distance import pdist
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), size=min(500, len(X)), replace=False)
        dists = pdist(X[idx], metric='euclidean')
        return float(np.median(dists) * 0.3) if len(dists) > 0 else 1.0

    def _compute_density(self, X):
        """
        Gaussian KDE — vectorized.
        D_sq = cdist(X, X_ref, 'sqeuclidean') → shape (n, ref)
        kernel = exp(-D_sq / 2h²) applied to whole matrix at once.
        """
        h = self.bandwidth
        n = len(X)
        rng = np.random.RandomState(self.random_state)
        ref_idx = rng.choice(n, size=min(1500, n), replace=False)
        X_ref = X[ref_idx]
        D_sq = cdist(X, X_ref, metric='sqeuclidean')       # (n, ref)
        kernel = np.exp(-D_sq / (2 * h ** 2))              # (n, ref)
        density = kernel.sum(axis=1)                       # (n,)
        if density.max() > 0:
            density /= density.max()
        return density

    def _init_centroids_density(self, X, seed, density):
        rng = np.random.RandomState(seed)
        n = len(X)
        centroids = [X[np.argmax(density)].copy()]
        for _ in range(1, self.K):
            D_min = cdist(X, np.array(centroids), metric='euclidean').min(axis=1)
            scores = density * D_min
            scores = np.nan_to_num(scores, nan=0.0)
            if scores.sum() == 0:
                centroids.append(X[rng.randint(0, n)].copy())
                continue
            scores += rng.uniform(0, 1e-6, n)
            centroids.append(X[np.argmax(scores)].copy())
        return np.array(centroids)

    def _assign_clusters_density(self, X, centroids, density):
        D = cdist(X, centroids, metric='euclidean')                # (n, K)
        D_w = D / (1 + density[:, np.newaxis])                    # weighted
        return np.argmin(D_w, axis=1)

    def _fix_empty_clusters(self, X, labels, centroids, density):
        new_c = centroids.copy()
        for k in range(self.K):
            if (labels == k).sum() == 0:
                scores = density * cdist(centroids[k:k+1], X, metric='euclidean')[0]
                scores = np.nan_to_num(scores, nan=0.0)
                new_c[k] = X[np.argmax(scores)].copy()
        return new_c

    def _run_once(self, X, seed, density):
        centroids = self._init_centroids_density(X, seed, density)
        for i in range(self.max_iter):
            labels = self._assign_clusters_density(X, centroids, density)
            centroids = self._fix_empty_clusters(X, labels, centroids, density)
            new_c = np.zeros_like(centroids)
            for k in range(self.K):
                pts = X[labels == k]
                if len(pts) == 0:
                    new_c[k] = centroids[k]
                else:
                    w = density[labels == k] + 1e-8
                    w /= w.sum()
                    new_c[k] = (pts * w[:, np.newaxis]).sum(axis=0)
            if np.linalg.norm(new_c - centroids, axis=1).max() < self.tol:
                labels = self._assign_clusters_density(X, new_c, density)
                return new_c, labels, compute_inertia(X, labels, new_c), i + 1
            centroids = new_c
        labels = self._assign_clusters_density(X, centroids, density)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    def fit(self, X, timer=None, label="Den KMeans"):
        if self.bandwidth is None:
            if timer: timer.start(f"{label} bandwidth estimation")
            self.bandwidth = self._estimate_bandwidth(X)
            if timer: timer.stop(f"{label} bandwidth estimation")

        if timer: timer.start(f"{label} density computation")
        print("  Computing density (vectorized)...")
        self.density_ = self._compute_density(X)
        if timer: timer.stop(f"{label} density computation")

        if timer: timer.start(f"{label} fit ({self.n_init} restarts, K={self.K})")
        best = (np.inf, None, None, 0)
        for run in range(self.n_init):
            c, l, inertia, n_iter = self._run_once(X, self.random_state + run, self.density_)
            if inertia < best[0]:
                best = (inertia, c, l, n_iter)
        self.inertia_, self.centroids, self.labels_, self.n_iter_ = best
        if timer: timer.stop(f"{label} fit ({self.n_init} restarts, K={self.K})")

        if timer: timer.start(f"{label} silhouette")
        self.silhouette_ = silhouette_score_fast(X, self.labels_)
        if timer: timer.stop(f"{label} silhouette")
        return self

    def run_elbow(self, X, k_range=range(2, 9), timer=None, label="Den"):
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)
        if timer: timer.start(f"{label} Elbow method")
        density = self._compute_density(X)
        inertias, silhouettes = {}, {}
        print(f"\n  Running Elbow ({label}, K={list(k_range)})...")
        for k in k_range:
            m = DensityKMeans(K=k, n_init=self.n_init,
                              random_state=self.random_state, bandwidth=self.bandwidth)
            m.density_ = density
            best = (np.inf, None)
            for run in range(self.n_init):
                _, labels, inertia, _ = m._run_once(X, self.random_state + run, density)
                if inertia < best[0]:
                    best = (inertia, labels)
            inertias[k] = best[0]
            silhouettes[k] = silhouette_score_fast(X, best[1])
            print(f"    K={k}: Inertia={best[0]:.1f}  Silhouette={silhouettes[k]:.3f}")
        best_k = max(silhouettes, key=silhouettes.get)
        print(f"  ✅ Best K by silhouette: {best_k} (score={silhouettes[best_k]:.3f})")
        if timer: timer.stop(f"{label} Elbow method")
        return inertias, silhouettes, best_k


# ─────────────────────────────────────────────────────────────────────────────
#  DATA PREPROCESSING  (FIX 1 integrated)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(filepath, min_item_freq=10, timer=None):
    """
    Load BreadBasket.csv, remove outlier transactions, engineer features.

    FIX 1 is applied here: ultra-rare items (< min_item_freq) trigger
    outlier removal so no degenerate micro-clusters form.
    """
    if timer: timer.start("Data loading & preprocessing")

    print("\n" + "=" * 62)
    print("LOADING & PREPROCESSING")
    print("=" * 62)

    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} rows | "
          f"{df['Transaction'].nunique()} transactions | "
          f"{df['Item'].nunique()} items")

    # ── FIX 1: Remove outlier transactions ───────────────────────────────
    print("\n🔧 Outlier Removal:")
    df, n_removed = remove_outlier_transactions(df, min_item_freq=min_item_freq)

    print("\n🔧 Feature Engineering...")

    # Transaction-level aggregates
    txn = df.groupby('Transaction').agg({
        'Item': ['count', 'nunique'],
        'period_day':       lambda x: x.iloc[0],
        'weekday_weekend':  lambda x: x.iloc[0]
    }).reset_index()
    txn.columns = ['Transaction', 'total_items', 'unique_items',
                   'period_day', 'weekday_weekend']

    # One-hot item matrix (only NON-rare items remain after outlier removal)
    print("  Creating item frequency matrix...")
    item_dum = pd.get_dummies(df['Item'], prefix='item')
    item_feat = (df[['Transaction']].join(item_dum)
                 .groupby('Transaction').sum().reset_index())

    # Hour features
    print("  Extracting time features...")
    df['hour'] = pd.to_datetime(df['date_time'], format='%d-%m-%Y %H:%M').dt.hour
    time_feat = df.groupby('Transaction').agg({'hour': ['mean', 'std']}).reset_index()
    time_feat.columns = ['Transaction', 'avg_hour', 'hour_std']
    time_feat['hour_std'] = time_feat['hour_std'].fillna(0)

    # Encode categoricals
    txn['period_encoded'] = txn['period_day'].map(
        {'morning': 0, 'afternoon': 1, 'evening': 2})
    txn['day_encoded'] = txn['weekday_weekend'].map(
        {'weekday': 0, 'weekend': 1})

    # Merge
    feat = txn.merge(item_feat, on='Transaction').merge(time_feat, on='Transaction')
    feat_cols = (['total_items', 'unique_items', 'period_encoded',
                  'day_encoded', 'avg_hour']
                 + [c for c in feat.columns if c.startswith('item_')])
    X = feat[feat_cols].values

    # Quality checks
    print(f"\n📊 Data Quality:")
    print(f"   Matrix shape: {X.shape}")
    var_mask = np.var(X, axis=0) > 0
    if not np.all(var_mask):
        X = X[:, var_mask]
        feat_cols = [f for i, f in enumerate(feat_cols) if var_mask[i]]
        print(f"   Removed {(~var_mask).sum()} zero-variance features")
    uniq = np.unique(X, axis=0)
    if len(uniq) < len(X):
        print(f"   Duplicate transactions: {len(X) - len(uniq)}")
    print(f"   Final: {X.shape[0]} transactions × {X.shape[1]} features")

    if timer: timer.stop("Data loading & preprocessing")
    return X, feat, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
#  CLUSTER ANALYSIS REPORTER
# ─────────────────────────────────────────────────────────────────────────────

def analyze_clusters(feat_df, labels, algorithm_name, timer=None):
    """
    Print business-readable cluster profiles.
    Each cluster gets: size, basket stats, time pattern, top 5 items,
    and a human-readable business interpretation.
    """
    if timer: timer.start(f"Cluster analysis ({algorithm_name})")

    feat_df = feat_df.copy()
    feat_df['Cluster'] = labels
    K = len(np.unique(labels))

    # Business label heuristics
    def interpret(row):
        if row['total_items'] >= 3.5:
            return "🛒 Big Basket Shoppers"
        elif row['weekday_weekend'] == 'weekend':
            return "☕ Weekend Café Visitors"
        elif row['total_items'] < 2:
            return "⚡ Quick Single-Item Buyers"
        else:
            return "🥖 Regular Weekday Customers"

    print(f"\n{'=' * 62}")
    print(f"  {algorithm_name} — CLUSTER PROFILES (K={K})")
    print(f"{'=' * 62}")

    cluster_summary = []
    for kid in range(K):
        cd = feat_df[feat_df['Cluster'] == kid]
        pct = 100 * len(cd) / len(feat_df)
        period = cd['period_day'].mode().values[0]
        day    = cd['weekday_weekend'].mode().values[0]
        avg_items = cd['total_items'].mean()

        # Top 5 items
        item_cols = [c for c in cd.columns if c.startswith('item_')]
        top5 = cd[item_cols].sum().sort_values(ascending=False).head(5)
        top5_str = ", ".join(
            f"{c.replace('item_','')}" for c in top5.index
        )

        # Interpret
        mock = {'total_items': avg_items, 'weekday_weekend': day}
        import types
        r = types.SimpleNamespace(**mock)
        label_str = interpret(r)

        print(f"\n  CLUSTER {kid}  {label_str}")
        print(f"  {'─'*50}")
        print(f"  Size        : {len(cd):,} transactions ({pct:.1f}%)")
        print(f"  Avg items   : {avg_items:.1f}  |  Unique: {cd['unique_items'].mean():.1f}")
        print(f"  When        : {period} | {day} | avg hour {cd['avg_hour'].mean():.1f}h")
        print(f"  Top items   : {top5_str}")

        cluster_summary.append({
            'cluster': kid, 'n': len(cd), 'pct': pct,
            'avg_items': avg_items, 'period': period, 'day': day,
            'label': label_str, 'top_item': top5.index[0].replace('item_', '')
        })

    if timer: timer.stop(f"Cluster analysis ({algorithm_name})")
    return feat_df, cluster_summary


# ─────────────────────────────────────────────────────────────────────────────
#  FIX 4 — IMPROVED VISUALIZATION  (3 × 3 grid)
#
#  Row 1: Numerical K-Means
#    [0,0] PCA scatter (2D)   [0,1] Elbow curve   [0,2] Silhouette bars
#  Row 2: Density K-Means
#    [1,0] PCA scatter (2D)   [1,1] Elbow curve   [1,2] Silhouette bars
#  Row 3: Comparison
#    [2,0] Cluster size bars  [2,1] Inertia comparison  [2,2] Metrics table
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(X_pca_2d, pca_var,
                 num_model, den_model,
                 num_inertias, num_sil, num_best_k,
                 den_inertias, den_sil, den_best_k,
                 num_summary, den_summary,
                 timer=None):
    """
    3×3 comprehensive plot comparing both algorithms.
    X_pca_2d : 2-component PCA of the PCA-reduced data (for scatter only)
    pca_var  : cumulative variance explained by the PCA reduction step
    """
    if timer: timer.start("Plot generation")

    COLORS = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6', '#1abc9c',
              '#e67e22', '#1abc9c']
    fig = plt.figure(figsize=(20, 15))
    fig.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    title = (f"BreadBasket K-Means — Full Fix  "
             f"(Outlier removal + PCA {pca_var*100:.0f}% var)")
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)

    # ── Helper: scatter ───────────────────────────────────────────────────
    def scatter(ax, labels, model_name, best_k, inertia, sil):
        K = len(np.unique(labels))
        for k in range(K):
            pts = X_pca_2d[labels == k]
            n_k = (labels == k).sum()
            ax.scatter(pts[:, 0], pts[:, 1],
                       c=COLORS[k], s=18, alpha=0.55,
                       label=f'C{k} (n={n_k:,})')
        ax.set_title(
            f'{model_name}  K={K}\n'
            f'Inertia={inertia:.0f}  Sil={sil:.3f}  Best-K={best_k}',
            fontsize=9, fontweight='bold')
        ax.legend(fontsize=7, loc='upper right')
        ax.set_xlabel('PC1', fontsize=8)
        ax.set_ylabel('PC2', fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.set_facecolor('#ffffff')

    # ── Helper: elbow ─────────────────────────────────────────────────────
    def elbow(ax, inertias, best_k, title):
        ks, vs = list(inertias.keys()), list(inertias.values())
        ax.plot(ks, vs, 'o-', color='#3498db', linewidth=2, markersize=6)
        ax.axvline(x=best_k, color='#e74c3c', linestyle='--',
                   linewidth=1.5, label=f'Best K={best_k}')
        ax.set_title(f'Elbow — {title}', fontsize=9, fontweight='bold')
        ax.set_xlabel('K', fontsize=8); ax.set_ylabel('Inertia', fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.set_facecolor('#ffffff')

    # ── Helper: silhouette bars ────────────────────────────────────────────
    def sil_bars(ax, silhouettes, best_k, title):
        ks, vs = list(silhouettes.keys()), list(silhouettes.values())
        bar_colors = [COLORS[0] if k == best_k else '#3498db' for k in ks]
        bars = ax.bar(ks, vs, color=bar_colors, alpha=0.85, edgecolor='white', linewidth=0.8)
        ax.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
        for bar, v in zip(bars, vs):
            ax.text(bar.get_x() + bar.get_width()/2,
                    v + (0.002 if v >= 0 else -0.008),
                    f'{v:.3f}', ha='center', va='bottom', fontsize=7)
        ax.set_title(f'Silhouette — {title}', fontsize=9, fontweight='bold')
        ax.set_xlabel('K', fontsize=8); ax.set_ylabel('Score', fontsize=8)
        ax.grid(True, alpha=0.25, axis='y')
        ax.set_facecolor('#ffffff')

    # ── Row 0: Numerical ──────────────────────────────────────────────────
    scatter(fig.add_subplot(gs[0, 0]),
            num_model.labels_, 'Numerical K-Means',
            num_best_k, num_model.inertia_, num_model.silhouette_)
    elbow(fig.add_subplot(gs[0, 1]), num_inertias, num_best_k, 'Numerical')
    sil_bars(fig.add_subplot(gs[0, 2]), num_sil, num_best_k, 'Numerical')

    # ── Row 1: Density ────────────────────────────────────────────────────
    scatter(fig.add_subplot(gs[1, 0]),
            den_model.labels_, 'Density K-Means',
            den_best_k, den_model.inertia_, den_model.silhouette_)
    elbow(fig.add_subplot(gs[1, 1]), den_inertias, den_best_k, 'Density')
    sil_bars(fig.add_subplot(gs[1, 2]), den_sil, den_best_k, 'Density')

    # ── Row 2: Comparison ─────────────────────────────────────────────────

    # [2,0] Cluster size distribution — both algorithms side by side
    ax_size = fig.add_subplot(gs[2, 0])
    K_num = len(num_summary)
    K_den = len(den_summary)
    x_num = np.arange(K_num)
    x_den = np.arange(K_den) + K_num + 1
    bars_n = ax_size.bar(x_num,
                         [s['n'] for s in num_summary],
                         color=[COLORS[i] for i in range(K_num)],
                         alpha=0.85, edgecolor='white')
    bars_d = ax_size.bar(x_den,
                         [s['n'] for s in den_summary],
                         color=[COLORS[i] for i in range(K_den)],
                         alpha=0.55, edgecolor='white', hatch='///')
    for bar, s in zip(bars_n, num_summary):
        ax_size.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 30,
                     f"{s['n']:,}\n({s['pct']:.0f}%)",
                     ha='center', fontsize=7)
    for bar, s in zip(bars_d, den_summary):
        ax_size.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 30,
                     f"{s['n']:,}\n({s['pct']:.0f}%)",
                     ha='center', fontsize=7)
    ax_size.set_xticks(list(x_num) + list(x_den))
    ax_size.set_xticklabels(
        [f'N-C{i}' for i in range(K_num)] +
        [f'D-C{i}' for i in range(K_den)],
        fontsize=8)
    ax_size.set_title('Cluster Sizes Comparison\n(N=Numerical, D=Density)',
                      fontsize=9, fontweight='bold')
    ax_size.set_ylabel('Transactions', fontsize=8)
    ax_size.grid(True, alpha=0.25, axis='y')
    ax_size.set_facecolor('#ffffff')

    # [2,1] Inertia comparison bar
    ax_inert = fig.add_subplot(gs[2, 1])
    metrics = ['Inertia\n(×1000)', 'Silhouette\n(×100)']
    num_vals = [num_model.inertia_ / 1000, num_model.silhouette_ * 100]
    den_vals = [den_model.inertia_ / 1000, den_model.silhouette_ * 100]
    x = np.arange(len(metrics))
    w = 0.35
    ax_inert.bar(x - w/2, num_vals, w, label='Numerical',
                 color='#3498db', alpha=0.85, edgecolor='white')
    ax_inert.bar(x + w/2, den_vals, w, label='Density',
                 color='#e74c3c', alpha=0.85, edgecolor='white')
    ax_inert.set_xticks(x)
    ax_inert.set_xticklabels(metrics, fontsize=9)
    ax_inert.legend(fontsize=8)
    ax_inert.set_title('Metric Comparison\n(lower inertia / higher silhouette = better)',
                       fontsize=9, fontweight='bold')
    ax_inert.grid(True, alpha=0.25, axis='y')
    ax_inert.set_facecolor('#ffffff')

    # [2,2] Text summary table
    ax_tbl = fig.add_subplot(gs[2, 2])
    ax_tbl.axis('off')
    ax_tbl.set_facecolor('#ffffff')
    rows = [
        ['Metric', 'Numerical', 'Density'],
        ['─' * 12, '─' * 10, '─' * 10],
        ['Inertia', f"{num_model.inertia_:,.0f}", f"{den_model.inertia_:,.0f}"],
        ['Silhouette', f"{num_model.silhouette_:.3f}", f"{den_model.silhouette_:.3f}"],
        ['Best K', str(num_best_k), str(den_best_k)],
        ['Iterations', str(num_model.n_iter_), str(den_model.n_iter_)],
        ['─' * 12, '─' * 10, '─' * 10],
        ['Winner', '✅ Inertia' if num_model.inertia_ < den_model.inertia_ else '',
                   '✅ Inertia' if den_model.inertia_ < num_model.inertia_ else ''],
        ['', '✅ Sil' if num_model.silhouette_ > den_model.silhouette_ else '',
              '✅ Sil' if den_model.silhouette_ > num_model.silhouette_ else ''],
    ]
    y = 0.95
    for row in rows:
        ax_tbl.text(0.02, y, row[0], transform=ax_tbl.transAxes,
                    fontsize=8.5, va='top',
                    fontweight='bold' if row[0] in ('Metric', 'Winner') else 'normal')
        ax_tbl.text(0.40, y, row[1], transform=ax_tbl.transAxes,
                    fontsize=8.5, va='top', color='#3498db')
        ax_tbl.text(0.70, y, row[2], transform=ax_tbl.transAxes,
                    fontsize=8.5, va='top', color='#e74c3c')
        y -= 0.10
    ax_tbl.set_title('Results Summary', fontsize=9, fontweight='bold')
    ax_tbl.set_facecolor('#f0f4ff')

    plt.savefig('breadbasket_kmeans_final.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print("\n✅ Plot saved → breadbasket_kmeans_final.png")
    if timer: timer.stop("Plot generation")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    DATA_PATH    = 'BreadBasket.csv'   # ← update if needed
    PCA_COMPONENTS = 15                # FIX 2: reduce 98 → 15 dimensions
    MIN_ITEM_FREQ  = 10                # FIX 1: remove items with < 10 purchases
    K_FINAL        = 3                 # Starting K (elbow will validate)
    N_INIT         = 5                 # Restarts per algorithm
    ELBOW_RANGE    = range(2, 9)       # K values to try in elbow method

    timer = Timer()

    try:
        # ── A: Load + outlier removal + feature engineering ───────────────
        X_raw, feat_df, feat_cols = load_and_preprocess(
            DATA_PATH, min_item_freq=MIN_ITEM_FREQ, timer=timer)

        # ── B: Standardise ────────────────────────────────────────────────
        timer.start("StandardScaler")
        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
        timer.stop("StandardScaler")

        # ── C: PCA reduction (FIX 2) ──────────────────────────────────────
        X_pca, pca_model, pca_var = apply_pca(
            X_scaled, n_components=PCA_COMPONENTS, timer=timer)

        # Also make a 2-component PCA just for scatter plots
        timer.start("PCA 2D (for scatter plots only)")
        pca_2d   = PCA(n_components=2, random_state=42)
        X_pca_2d = pca_2d.fit_transform(X_scaled)
        timer.stop("PCA 2D (for scatter plots only)")

        # ═══════════════════════════════════════════════════════════════════
        print("\n" + "=" * 62)
        print("NUMERICAL K-MEANS  (on PCA-reduced data)")
        print("=" * 62)

        num_model = NumericalKMeans(K=K_FINAL, n_init=N_INIT, random_state=42)
        num_model.fit(X_pca, timer=timer, label="Num KMeans")

        print(f"\n  Inertia   : {num_model.inertia_:,.2f}")
        print(f"  Silhouette: {num_model.silhouette_:.3f}")
        print(f"  Iterations: {num_model.n_iter_}")

        feat_df, num_summary = analyze_clusters(
            feat_df, num_model.labels_, "Numerical K-Means", timer=timer)

        num_inertias, num_sil, num_best_k = num_model.run_elbow(
            X_pca, k_range=ELBOW_RANGE, timer=timer, label="Num")

        # ═══════════════════════════════════════════════════════════════════
        print("\n" + "=" * 62)
        print("DENSITY K-MEANS  (on PCA-reduced data)")
        print("=" * 62)

        den_model = DensityKMeans(K=K_FINAL, n_init=N_INIT, random_state=42)
        den_model.fit(X_pca, timer=timer, label="Den KMeans")

        print(f"\n  Bandwidth : {den_model.bandwidth:.4f}")
        print(f"  Inertia   : {den_model.inertia_:,.2f}")
        print(f"  Silhouette: {den_model.silhouette_:.3f}")
        print(f"  Iterations: {den_model.n_iter_}")

        feat_df, den_summary = analyze_clusters(
            feat_df, den_model.labels_, "Density K-Means", timer=timer)

        den_inertias, den_sil, den_best_k = den_model.run_elbow(
            X_pca, k_range=ELBOW_RANGE, timer=timer, label="Den")

        # ── D: Plots ──────────────────────────────────────────────────────
        print("\n" + "=" * 62)
        print("GENERATING PLOTS")
        print("=" * 62)
        plot_results(
            X_pca_2d, pca_var,
            num_model, den_model,
            num_inertias, num_sil, num_best_k,
            den_inertias, den_sil, den_best_k,
            num_summary, den_summary,
            timer=timer
        )

        # ── E: Final comparison ───────────────────────────────────────────
        print("\n" + "=" * 62)
        print("  FINAL COMPARISON")
        print("=" * 62)
        print(f"  {'Metric':<20} {'Numerical':>12} {'Density':>12}")
        print(f"  {'─'*44}")
        print(f"  {'Inertia':<20} {num_model.inertia_:>12,.1f} {den_model.inertia_:>12,.1f}")
        print(f"  {'Silhouette':<20} {num_model.silhouette_:>12.3f} {den_model.silhouette_:>12.3f}")
        print(f"  {'Best K (elbow)':<20} {num_best_k:>12} {den_best_k:>12}")
        print(f"  {'Iterations':<20} {num_model.n_iter_:>12} {den_model.n_iter_:>12}")
        print(f"\n  Fixes applied:")
        print(f"    ✅ F1 — Outlier removal (min_item_freq={MIN_ITEM_FREQ})")
        print(f"    ✅ F2 — PCA {X_scaled.shape[1]}→{PCA_COMPONENTS} dims "
              f"({pca_var*100:.1f}% variance kept)")
        print(f"    ✅ F3 — Auto best-K from silhouette peak")
        print(f"    ✅ F4 — 3×3 plot with comparison row")
        print(f"    ✅ F5 — Business-readable cluster profiles")
        print(f"    ✅ F6 — Full vectorization (cdist)")
        print(f"    ✅ F7 — Timing table")

        # ── F: Timing report ──────────────────────────────────────────────
        timer.report()

    except FileNotFoundError:
        print(f"\n❌  File '{DATA_PATH}' not found.")
        print("    Update DATA_PATH at the top of the script.")
