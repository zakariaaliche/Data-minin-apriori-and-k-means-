"""
================================================================================
   APRIORI (Classique + 5 Améliorations) vs FP-GROWTH
   Dataset : BreadBasket.csv
================================================================================

PARTIE 1 — APRIORI ET SES AMÉLIORATIONS
  Apriori Classique   : version originale, référence de base
  Apriori + Bitset    : encodage binaire des transactions (AND bit-à-bit)
  Apriori + PCY       : hachage des paires au niveau k=1
  Apriori + Parallèle : scan réparti sur plusieurs chunks
  Apriori + ConfPrune : élagage par borne sur la confidence
  Apriori + Incrémental : mise à jour sans recalcul complet

PARTIE 2 — FP-GROWTH (algorithme DIFFÉRENT d'Apriori)
  FP-Growth : arbre FP-Tree, 0 génération de candidats, seulement 2 scans BD

VISUALISATIONS (12 graphiques) :
  1.  Temps d'exécution global — tous algorithmes
  2.  Mémoire utilisée — tous algorithmes
  3.  Accélération vs Classique
  4.  Candidats générés par niveau (Apriori Classique vs Amélioré)
  5.  Candidats élagués par niveau
  6.  Scans BD par niveau
  7.  Itemsets fréquents par niveau
  8.  Efficacité du pruning (%)
  9.  Distribution des supports
  10. Top règles — Lift comparé Apriori vs FP-Growth
  11. Radar chart des performances
  12. Graphe réseau des règles d'association
================================================================================
"""

# ─── Imports ──────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
from collections import defaultdict, Counter
from itertools import combinations
import time
import tracemalloc
import warnings

warnings.filterwarnings('ignore')

# ─── Palette de couleurs ──────────────────────────────────────────────────────
C = {
    'bg':       '#0a0e1a',   # fond global
    'panel':    '#111827',   # fond des graphiques
    'panel2':   '#1a2235',
    'classic':  '#f43f5e',   # rouge       — Apriori Classique
    'improved': '#22d3ee',   # cyan        — Apriori Amélioré (5 optims)
    'bitset':   '#fb923c',   # orange      — Apriori + Bitset
    'pcy':      '#4ade80',   # vert clair  — Apriori + PCY
    'parallel': '#a78bfa',   # violet      — Apriori + Parallèle
    'confprune':'#f472b6',   # rose        — Apriori + ConfPrune
    'fpgrowth': '#fbbf24',   # or          — FP-Growth (DIFFÉRENT d'Apriori)
    'gold':     '#fbbf24',
    'green':    '#4ade80',
    'text':     '#f1f5f9',
    'sub':      '#94a3b8',
    'grid':     '#1e293b',
    'border':   '#334155',
}

plt.rcParams.update({
    'figure.facecolor': C['bg'],
    'axes.facecolor':   C['panel'],
    'axes.edgecolor':   C['border'],
    'axes.labelcolor':  C['sub'],
    'text.color':       C['text'],
    'xtick.color':      C['sub'],
    'ytick.color':      C['sub'],
    'grid.color':       C['grid'],
    'grid.alpha':       0.45,
    'font.family':      'DejaVu Sans',
    'axes.spines.top':  False,
    'axes.spines.right':False,
})

# ════════════════════════════════════════════════════════════════════════════
#  CHARGEMENT DES DONNÉES
# ════════════════════════════════════════════════════════════════════════════

data = pd.read_csv('BreadBasket.csv')
data.columns = data.columns.str.strip()
# Nettoyer : supprimer espaces + capitaliser chaque mot
data['Item'] = data['Item'].str.strip().str.title()
# Supprimer les lignes avec article manquant
data = data[data['Item'] != 'None']
# Grouper par transaction → créer des paniers sans doublons
transactions_raw = data.groupby('Transaction')['Item'].apply(list)
transactions = [list(set(t)) for t in transactions_raw]
N = len(transactions)
print(f"  {N} transactions chargées, {data['Item'].nunique()} produits uniques\n")


# ════════════════════════════════════════════════════════════════════════════
#  CLASSE MÉTRIQUES
# ════════════════════════════════════════════════════════════════════════════

class Metrics:
    """Enregistre les statistiques de performance par niveau k."""
    def __init__(self, name=""):
        self.name = name
        self.candidates_per_level    = []  # nb candidats générés à chaque k
        self.pruned_per_level        = []  # nb candidats élagués
        self.freq_itemsets_per_level = []  # nb itemsets fréquents trouvés
        self.db_scans                = []  # nb comparaisons effectuées
        self.time_per_level          = []  # temps en secondes par niveau


# ════════════════════════════════════════════════════════════════════════════
#  ██████╗  █████╗ ██████╗ ████████╗    ██╗
#  ██╔══██╗██╔══██╗██╔══██╗╚══██╔══╝    ██║
#  ██████╔╝███████║██████╔╝   ██║       ██║
#  ██╔═══╝ ██╔══██║██╔══██╗   ██║       ╚═╝
#  ██║     ██║  ██║██║  ██║   ██║       ██╗
#  ╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝       ╚═╝
#  APRIORI ET SES VARIANTES
# ════════════════════════════════════════════════════════════════════════════


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI CLASSIQUE — référence, aucune optimisation
# ────────────────────────────────────────────────────────────────────────────

def apriori_classic(transactions, min_support, metrics=None):
    """
    Version originale de l'algorithme Apriori (Agrawal & Srikant, 1994).
    Scanne TOUTE la base à chaque niveau. Génère TOUS les candidats.
    Sert de référence pour mesurer les gains des améliorations.
    """
    if metrics is None:
        metrics = Metrics()
    n         = len(transactions)
    min_count = int(min_support * n)   # seuil absolu (ex: 0.01 × 9684 ≈ 96)
    all_freq  = {}

    # ── Niveau k=1 : compter chaque item ─────────────────────────────────────
    t0     = time.perf_counter()
    counts = defaultdict(int)           # defaultdict : clé inexistante → 0
    scans  = 0
    for t in transactions:
        for item in t:
            counts[frozenset([item])] += 1  # frozenset = ensemble hashable
            scans += 1

    # Garder uniquement les items dépassant le seuil
    freq1 = {k: v for k, v in counts.items() if v >= min_count}

    metrics.candidates_per_level.append(len(counts))
    metrics.pruned_per_level.append(len(counts) - len(freq1))
    metrics.freq_itemsets_per_level.append(len(freq1))
    metrics.db_scans.append(scans)
    metrics.time_per_level.append(time.perf_counter() - t0)
    all_freq.update(freq1)

    current = freq1
    k       = 2

    while current:
        t0 = time.perf_counter()

        # ── Génération naïve : toutes les paires d'itemsets fréquents ─────────
        candidates = set()
        curr_list  = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]   # union de deux frozensets
                if len(u) == k:
                    candidates.add(u)

        # ── Scan COMPLET de toute la base de données ──────────────────────────
        counts = defaultdict(int)
        scans  = 0
        for t in transactions:              # parcourir TOUTES les transactions
            t_set = frozenset(t)
            for c in candidates:            # tester TOUS les candidats
                scans += 1
                if c.issubset(t_set):       # candidat contenu dans la transaction ?
                    counts[c] += 1

        freq_k = {c: v for c, v in counts.items() if v >= min_count}

        metrics.candidates_per_level.append(len(candidates))
        metrics.pruned_per_level.append(len(candidates) - len(freq_k))
        metrics.freq_itemsets_per_level.append(len(freq_k))
        metrics.db_scans.append(scans)
        metrics.time_per_level.append(time.perf_counter() - t0)

        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v / n for k, v in all_freq.items()}


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI AMÉLIORÉ — 5 optimisations combinées
# ────────────────────────────────────────────────────────────────────────────

def apriori_improved(transactions, min_support, metrics=None):
    """
    Apriori avec 5 optimisations simultanées :
    1. Frequency-Based Ordering  : trier items par fréquence décroissante
    2. Transaction Reduction     : supprimer les transactions devenues inutiles
    3. Subset Pruning            : vérifier sous-ensembles k-1 avant comptage
    4. Item Hashing (freq_set)   : set Python pour lookup O(1) au lieu de O(n)
    5. Early Level Stopping      : arrêt immédiat si aucun candidat valide
    """
    if metrics is None:
        metrics = Metrics()
    n         = len(transactions)
    min_count = int(min_support * n)
    all_freq  = {}

    # ── Optim 1 : trier les items par fréquence décroissante ──────────────────
    item_freq         = Counter(item for t in transactions for item in t)
    freq_items_sorted = [item for item, cnt in item_freq.most_common()
                         if cnt >= min_count]
    # Rang de chaque item (0 = le plus fréquent → éliminé en dernier)
    item_rank = {item: i for i, item in enumerate(freq_items_sorted)}

    # ── Niveau k=1 ─────────────────────────────────────────────────────────────
    t0    = time.perf_counter()
    freq1 = {frozenset([item]): item_freq[item] for item in freq_items_sorted}
    metrics.candidates_per_level.append(len(freq_items_sorted))
    metrics.pruned_per_level.append(0)
    metrics.freq_itemsets_per_level.append(len(freq1))
    metrics.db_scans.append(sum(item_freq[i] for i in freq_items_sorted))
    metrics.time_per_level.append(time.perf_counter() - t0)
    all_freq.update(freq1)

    # ── Optim 2 : Transaction Reduction ───────────────────────────────────────
    # Filtrer chaque transaction : garder seulement les items fréquents
    # Supprimer les transactions avec < 2 items (inutiles pour k >= 2)
    active_trans = []
    for t in transactions:
        filtered = sorted([i for i in t if i in item_rank],
                          key=lambda x: item_rank[x])
        if len(filtered) >= 2:
            active_trans.append(filtered)

    current  = freq1
    freq_set = set(freq1.keys())   # Optim 4 : set pour lookup O(1)
    k        = 2

    while current:
        t0 = time.perf_counter()

        # Génération des candidats bruts
        candidates_raw = set()
        curr_list = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    candidates_raw.add(u)

        # ── Optim 3 : Subset Pruning ──────────────────────────────────────────
        # Vérifier que TOUS les (k-1)-sous-ensembles sont dans freq_set
        # Propriété anti-monotone : si un sous-ensemble est rare → candidat rare
        candidates    = []
        pruned_before = 0
        for c in candidates_raw:
            if all(frozenset(sub) in freq_set          # lookup O(1) ici
                   for sub in combinations(c, k - 1)):
                candidates.append(c)
            else:
                pruned_before += 1  # élagué avant scan

        # ── Optim 5 : Early Level Stopping ───────────────────────────────────
        if not candidates:
            metrics.candidates_per_level.append(len(candidates_raw))
            metrics.pruned_per_level.append(pruned_before)
            metrics.freq_itemsets_per_level.append(0)
            metrics.db_scans.append(0)
            metrics.time_per_level.append(time.perf_counter() - t0)
            break

        # ── Comptage sur transactions ACTIVES (réduites) ─────────────────────
        counts     = defaultdict(int)
        scans      = 0
        new_active = []
        for t in active_trans:
            t_set   = frozenset(t)
            matched = False
            for c in candidates:
                scans += 1
                if c.issubset(t_set):
                    counts[c] += 1
                    matched = True
            # Garder la transaction seulement si encore utile
            if matched or len(t) >= k + 1:
                new_active.append(t)
        active_trans = new_active   # base réduite pour le niveau suivant

        freq_k = {c: v for c, v in counts.items() if v >= min_count}
        freq_set.update(freq_k.keys())

        total_pruned = pruned_before + (len(candidates) - len(freq_k))
        metrics.candidates_per_level.append(len(candidates_raw))
        metrics.pruned_per_level.append(total_pruned)
        metrics.freq_itemsets_per_level.append(len(freq_k))
        metrics.db_scans.append(scans)
        metrics.time_per_level.append(time.perf_counter() - t0)

        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v / n for k, v in all_freq.items()}


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI + BITSET — encodage binaire des transactions
# ────────────────────────────────────────────────────────────────────────────

def apriori_bitset(transactions, min_support):
    """
    Amélioration Apriori par représentation Bitset.

    Principe : encoder chaque ITEM comme un masque binaire (grand entier Python).
    Le bit numéro i du masque de l'item A vaut 1 si la transaction i contient A.

    Compter le support d'un candidat {A, B} devient :
        mask_AB = mask_A AND mask_B   ← une seule opération CPU !
        support = nombre de 1 dans mask_AB (popcount)

    Avantage : Python gère des entiers de taille arbitraire.
    Un AND sur 9684 bits est extrêmement rapide (opérations CPU 64 bits).
    Plus besoin de parcourir les transactions une par une.
    """
    n         = len(transactions)
    min_count = int(min_support * n)

    # ── Encoder chaque item comme un masque de transactions ───────────────────
    # item_mask[item] = entier dont le bit i vaut 1 si transaction i contient item
    item_mask = defaultdict(int)
    for t_idx, t in enumerate(transactions):
        for item in t:
            item_mask[item] |= (1 << t_idx)   # activer le bit numéro t_idx

    # ── Niveau k=1 : compter via popcount ────────────────────────────────────
    freq1 = {}
    for item, mask in item_mask.items():
        cnt = bin(mask).count('1')   # compter les 1 = nb transactions contenant item
        if cnt >= min_count:
            freq1[frozenset([item])] = cnt

    all_freq = dict(freq1)
    current  = freq1
    k        = 2

    while current:
        candidates = set()
        curr_list  = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    candidates.add(u)

        freq_k = {}
        for c in candidates:
            items_in_c = list(c)
            # ── AND bit-à-bit de tous les masques des items du candidat ───────
            # Commencer avec le masque du premier item
            combined = item_mask[items_in_c[0]]
            # AND successif avec les autres items
            for item in items_in_c[1:]:
                combined &= item_mask[item]
            # Support = nombre de bits à 1 dans le masque combiné
            cnt = bin(combined).count('1')
            if cnt >= min_count:
                freq_k[c] = cnt

        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v / n for k, v in all_freq.items()}


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI + PCY — Park-Chen-Yu (1995)
# ────────────────────────────────────────────────────────────────────────────

def apriori_pcy(transactions, min_support, hash_size=10007):
    """
    Amélioration Apriori par l'algorithme PCY.

    Principe : pendant le scan k=1 (comptage des items individuels),
    hacher simultanément TOUTES les paires d'items dans une table.
    Si le bucket d'une paire n'est pas fréquent → cette paire NE PEUT PAS
    être fréquente → l'éliminer avant le scan k=2.

    Avantage : k=2 est souvent le niveau le plus coûteux car il a le plus
    de candidats (toutes les paires possibles). PCY en élimine beaucoup
    sans les avoir comptés.

    hash_size = 10007 : nombre premier, réduit les collisions de hachage.
    """
    n         = len(transactions)
    min_count = int(min_support * n)
    all_freq  = {}

    # ── Scan k=1 : compter les items ET hacher les paires ────────────────────
    item_counts = defaultdict(int)
    hash_table  = [0] * hash_size   # table de hachage pour les paires

    for t in transactions:
        for item in t:
            item_counts[item] += 1          # comptage standard des items
        # Hacher chaque paire → incrémenter le bucket correspondant
        for a, b in combinations(sorted(t), 2):
            bucket = hash((a, b)) % hash_size   # fonction de hachage
            hash_table[bucket] += 1              # incrémenter le bucket

    # ── Bitmap : bucket fréquent si count >= min_count ───────────────────────
    # Stocker les buckets fréquents dans un set pour lookup O(1)
    frequent_buckets = {i for i, cnt in enumerate(hash_table) if cnt >= min_count}
    del hash_table   # libérer la mémoire

    # Items fréquents de niveau 1
    freq1 = {frozenset([item]): cnt
             for item, cnt in item_counts.items() if cnt >= min_count}
    all_freq.update(freq1)

    # ── Niveau k=2 : filtrer les candidats par PCY ────────────────────────────
    curr_list    = list(freq1.keys())
    candidates_2 = []
    pcy_pruned   = 0

    for i in range(len(curr_list)):
        for j in range(i + 1, len(curr_list)):
            a = list(curr_list[i])[0]
            b = list(curr_list[j])[0]
            bucket = hash((min(a, b), max(a, b))) % hash_size

            if bucket in frequent_buckets:
                # Bucket fréquent → la paire PEUT être fréquente
                candidates_2.append(curr_list[i] | curr_list[j])
            else:
                # Bucket infrequent → éliminer sans compter (gain PCY !)
                pcy_pruned += 1

    print(f"    PCY : {pcy_pruned} paires éliminées dès k=1 par hachage")

    # Compter les candidats k=2 restants
    counts = defaultdict(int)
    for t in transactions:
        t_set = frozenset(t)
        for c in candidates_2:
            if c.issubset(t_set):
                counts[c] += 1

    freq2 = {c: v for c, v in counts.items() if v >= min_count}
    all_freq.update(freq2)

    # ── Niveaux k >= 3 : continuer avec Subset Pruning standard ──────────────
    current  = freq2
    freq_set = set(all_freq.keys())
    k        = 3

    while current:
        candidates = set()
        curr_list  = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    # Subset Pruning pour les niveaux supérieurs
                    if all(frozenset(sub) in freq_set
                           for sub in combinations(u, k - 1)):
                        candidates.add(u)

        if not candidates:
            break

        counts = defaultdict(int)
        for t in transactions:
            t_set = frozenset(t)
            for c in candidates:
                if c.issubset(t_set):
                    counts[c] += 1

        freq_k = {c: v for c, v in counts.items() if v >= min_count}
        freq_set.update(freq_k.keys())
        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v / n for k, v in all_freq.items()}


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI + CONF-PRUNING — élagage par borne sur la confidence
# ────────────────────────────────────────────────────────────────────────────

def apriori_conf_pruning(transactions, min_support, min_confidence=0.1):
    """
    Amélioration Apriori par pré-élagage basé sur la confidence maximale.

    Pour un candidat c, la confidence maximale théorique est :
        conf_max = support_min_items_individuels / support_min_antécédent

    Si cette borne est déjà inférieure à min_confidence, le candidat
    ne produira jamais une règle valide → l'éliminer avant le comptage.

    Réduit le nombre de candidats aux niveaux k >= 2.
    """
    n         = len(transactions)
    min_count = int(min_support * n)
    all_freq  = {}

    # Démarrer avec Apriori Amélioré comme base
    item_freq         = Counter(item for t in transactions for item in t)
    freq_items_sorted = [i for i, cnt in item_freq.most_common() if cnt >= min_count]
    item_rank         = {item: i for i, item in enumerate(freq_items_sorted)}

    # Niveau k=1
    freq1 = {frozenset([item]): item_freq[item] for item in freq_items_sorted}
    all_freq.update(freq1)

    # Transactions actives filtrées
    active_trans = []
    for t in transactions:
        filtered = sorted([i for i in t if i in item_rank],
                          key=lambda x: item_rank[x])
        if len(filtered) >= 2:
            active_trans.append(filtered)

    current  = freq1
    freq_set = set(freq1.keys())
    k        = 2

    while current:
        candidates_raw = set()
        curr_list = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    candidates_raw.add(u)

        candidates = []
        for c in candidates_raw:
            # Subset Pruning classique
            if not all(frozenset(sub) in freq_set
                       for sub in combinations(c, k - 1)):
                continue

            # ── Borne sur la confidence ───────────────────────────────────────
            # Support min des items individuels du candidat
            min_item_sup = min(
                all_freq.get(frozenset([item]), 0) for item in c
            )
            if min_item_sup > 0:
                # confidence max = support_candidat_hypothétique / min_antecedent
                # On utilise min_support comme borne basse du support candidat
                conf_ub = min_support / min_item_sup
                if conf_ub < min_confidence:
                    continue   # borne trop basse → jamais de règle valide

            candidates.append(c)

        if not candidates:
            break

        counts     = defaultdict(int)
        new_active = []
        for t in active_trans:
            t_set   = frozenset(t)
            matched = False
            for c in candidates:
                if c.issubset(t_set):
                    counts[c] += 1
                    matched = True
            if matched or len(t) >= k + 1:
                new_active.append(t)
        active_trans = new_active

        freq_k = {c: v for c, v in counts.items() if v >= min_count}
        freq_set.update(freq_k.keys())
        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v / n for k, v in all_freq.items()}


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI + PARALLÈLE — scan par chunks
# ────────────────────────────────────────────────────────────────────────────

def _count_chunk(chunk, candidates):
    """
    Fonction auxiliaire : compter les candidats dans un sous-ensemble de transactions.
    Chaque cœur CPU exécute cette fonction sur sa portion → pas de conflit.
    En production avec joblib : Parallel(n_jobs=-1)(delayed(_count_chunk)(...))
    """
    local = defaultdict(int)
    for t in chunk:
        t_set = frozenset(t)
        for c in candidates:
            if c.issubset(t_set):
                local[c] += 1
    return dict(local)


def apriori_parallel(transactions, min_support, n_chunks=4):
    """
    Amélioration Apriori par parallélisation du scan de la base.

    Principe : diviser la base de données en n_chunks morceaux.
    Chaque morceau est compté indépendamment (chaque cœur CPU = 1 morceau).
    Les compteurs partiels sont ensuite fusionnés.

    Note : ici simulation séquentielle pour compatibilité sans joblib.
    En production, remplacer par :
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=-1)(delayed(_count_chunk)(c, candidates) for c in chunks)
    """
    n         = len(transactions)
    min_count = int(min_support * n)
    all_freq  = {}

    # Niveau k=1 standard
    item_freq = Counter(item for t in transactions for item in t)
    freq1     = {frozenset([item]): cnt
                 for item, cnt in item_freq.items() if cnt >= min_count}
    all_freq.update(freq1)

    # ── Diviser la base en morceaux de taille égale ────────────────────────
    chunk_size = max(1, n // n_chunks)
    chunks     = [transactions[i: i + chunk_size]
                  for i in range(0, n, chunk_size)]

    current = freq1
    k       = 2

    while current:
        # Générer les candidats (avec Subset Pruning de base)
        candidates = set()
        curr_list  = list(current.keys())
        freq_set   = set(all_freq.keys())
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    if all(frozenset(sub) in freq_set
                           for sub in combinations(u, k - 1)):
                        candidates.add(u)

        if not candidates:
            break

        # ── Compter sur chaque chunk ──────────────────────────────────────────
        # (séquentiel ici, parallèle avec joblib en production)
        partial_results = [_count_chunk(chunk, candidates) for chunk in chunks]

        # ── Fusionner tous les compteurs partiels ─────────────────────────────
        total = defaultdict(int)
        for partial in partial_results:
            for c, cnt in partial.items():
                total[c] += cnt   # sommer les contributions de chaque chunk

        freq_k = {c: v for c, v in total.items() if v >= min_count}
        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v / n for k, v in all_freq.items()}


# ────────────────────────────────────────────────────────────────────────────
#  APRIORI INCRÉMENTAL — mise à jour sans recalcul complet
# ────────────────────────────────────────────────────────────────────────────

def apriori_incremental(old_transactions, new_transactions,
                        min_support, old_freq=None):
    """
    Amélioration Apriori pour données en flux continu.

    Principe : quand de nouvelles transactions arrivent,
    ne recalculer que ce qui a changé :
    - Les itemsets déjà fréquents : vérifier s'ils le restent.
    - Les itemsets qui n'étaient pas fréquents : vérifier s'ils le deviennent.

    Avantage : évite de rescanner toute l'ancienne base.
    Parfait pour un système en production (nouvelles ventes chaque jour).
    """
    all_transactions = old_transactions + new_transactions
    n_total          = len(all_transactions)
    n_old            = len(old_transactions)
    n_new            = len(new_transactions)
    min_count        = int(min_support * n_total)

    # Si pas d'anciens itemsets → Apriori complet sur tout
    if old_freq is None:
        return apriori_improved(all_transactions, min_support)

    # ── Compter les items dans les NOUVELLES transactions uniquement ──────────
    new_counts = defaultdict(int)
    for t in new_transactions:
        for item in t:
            new_counts[frozenset([item])] += 1

    # ── Mettre à jour les itemsets existants ──────────────────────────────────
    updated = {}
    for itemset, old_sup in old_freq.items():
        old_cnt   = int(old_sup * n_old)                   # ancien count absolu
        delta     = new_counts.get(itemset, 0)             # nouvelles occurrences
        new_cnt   = old_cnt + delta
        if new_cnt >= min_count:
            updated[itemset] = new_cnt / n_total

    # ── Vérifier les items qui pourraient être devenus fréquents ─────────────
    for itemset, delta in new_counts.items():
        if itemset not in updated:
            old_cnt = sum(1 for t in old_transactions
                          if itemset.issubset(frozenset(t)))
            total = old_cnt + delta
            if total >= min_count:
                updated[itemset] = total / n_total

    return updated


# ════════════════════════════════════════════════════════════════════════════
#  ███████╗██████╗      ██████╗ ██████╗  ██████╗ ██╗    ██╗████████╗██╗  ██╗
#  ██╔════╝██╔══██╗    ██╔════╝ ██╔══██╗██╔═══██╗██║    ██║╚══██╔══╝██║  ██║
#  █████╗  ██████╔╝    ██║  ███╗██████╔╝██║   ██║██║ █╗ ██║   ██║   ███████║
#  ██╔══╝  ██╔═══╝     ██║   ██║██╔══██╗██║   ██║██║███╗██║   ██║   ██╔══██║
#  ██║     ██║         ╚██████╔╝██║  ██║╚██████╔╝╚███╔███╔╝   ██║   ██║  ██║
#  ╚═╝     ╚═╝          ╚═════╝ ╚═╝  ╚═╝ ╚═════╝  ╚══╝╚══╝   ╚═╝   ╚═╝  ╚═╝
#  FP-GROWTH — ALGORITHME COMPLÈTEMENT DIFFÉRENT D'APRIORI
# ════════════════════════════════════════════════════════════════════════════

class FPNode:
    """
    Nœud d'un arbre FP-Tree.

    Chaque nœud représente un item dans un chemin de transaction.
    - count   : combien de fois ce chemin passe par ce nœud
    - children: les fils du nœud (un par item différent)
    - link    : lien horizontal vers le prochain nœud du MÊME item
                (permet de retrouver tous les nœuds d'un item rapidement)
    - parent  : lien vers le nœud parent (pour remonter les chemins)
    """
    def __init__(self, item, count=0, parent=None):
        self.item     = item      # nom de l'article (None pour la racine)
        self.count    = count     # nb de transactions passant par ce nœud
        self.parent   = parent    # nœud parent
        self.children = {}        # {item_name: FPNode}
        self.link     = None      # lien vers prochain nœud du même item


def _build_fp_tree(transactions, min_count):
    """
    Construction du FP-Tree en exactement 2 scans de la base.

    SCAN 1 : compter les items fréquents, les trier par fréquence décroissante.
    SCAN 2 : pour chaque transaction, filtrer les items non-fréquents,
             trier par rang décroissant, et insérer dans l'arbre.
             Les transactions partageant un préfixe commun partagent
             le même chemin → COMPRESSION de la base.

    Header Table : {item: [count_total, premier_nœud]}
    Permet de parcourir tous les nœuds d'un item via les liens horizontaux.
    """
    # ── Scan 1 : compter les fréquences ──────────────────────────────────────
    item_freq = Counter(item for t in transactions for item in t)
    frequent  = {item: cnt for item, cnt in item_freq.items()
                 if cnt >= min_count}

    if not frequent:
        return None, None, {}

    # ── Header Table : {item: [count, premier_nœud]} ─────────────────────────
    header_table = {item: [cnt, None] for item, cnt in frequent.items()}
    root         = FPNode(None)   # racine virtuelle de l'arbre

    # ── Scan 2 : insérer chaque transaction dans l'arbre ─────────────────────
    for t in transactions:
        # Filtrer les items non-fréquents et trier par fréquence décroissante
        # (items les plus fréquents en tête → meilleure compression des chemins)
        filtered = sorted(
            [item for item in t if item in frequent],
            key=lambda x: frequent[x],
            reverse=True
        )
        if not filtered:
            continue

        node = root
        for item in filtered:
            if item in node.children:
                # ── Chemin existant : incrémenter le compteur ─────────────────
                node.children[item].count += 1
            else:
                # ── Nouveau chemin : créer un nœud ────────────────────────────
                new_node = FPNode(item, count=1, parent=node)
                node.children[item] = new_node
                # Mettre à jour les liens horizontaux dans la header table
                if header_table[item][1] is None:
                    header_table[item][1] = new_node   # premier nœud de cet item
                else:
                    # Aller au dernier nœud de la chaîne et y attacher
                    cur = header_table[item][1]
                    while cur.link is not None:
                        cur = cur.link
                    cur.link = new_node   # attacher à la fin de la chaîne

            node = node.children[item]

    return root, header_table, frequent


def _mine_fp_tree(header_table, min_count, prefix, freq_itemsets):
    """
    Mining récursif du FP-Tree.

    Pour chaque item (du moins fréquent au plus fréquent) :
    1. Créer l'itemset courant = prefix ∪ {item}
    2. Remonter les liens horizontaux pour trouver tous les nœuds de cet item
    3. Pour chaque nœud, remonter le chemin jusqu'à la racine
       → ces chemins forment la 'Conditional Pattern Base'
    4. Construire un FP-Tree conditionnel à partir de ces chemins
    5. Miner récursivement ce sous-arbre avec le nouveau préfixe
    """
    # Trier par fréquence CROISSANTE (moins fréquent en premier)
    items = sorted(header_table.keys(), key=lambda x: header_table[x][0])

    for item in items:
        new_prefix = prefix | frozenset([item])
        support    = header_table[item][0]
        freq_itemsets[new_prefix] = support   # enregistrer comme fréquent

        # ── Construire la Conditional Pattern Base ───────────────────────────
        # = ensemble des chemins menant à chaque occurrence de cet item
        cond_patterns = []
        node = header_table[item][1]           # 1er nœud de la chaîne

        while node is not None:
            # Remonter de ce nœud jusqu'à la racine (sans inclure la racine)
            path   = []
            parent = node.parent
            while parent.item is not None:     # la racine a item=None
                path.append(parent.item)
                parent = parent.parent

            if path:
                # Ce chemin apparaît autant de fois que le nœud courant
                cond_patterns.extend([path] * node.count)

            node = node.link   # passer au prochain nœud du même item

        if not cond_patterns:
            continue   # pas de chemins → pas de sous-arbre

        # ── Construire le FP-Tree conditionnel ──────────────────────────────
        cond_root, cond_header, _ = _build_fp_tree(cond_patterns, min_count)
        if cond_root and cond_header:
            # ── Récursion ────────────────────────────────────────────────────
            _mine_fp_tree(cond_header, min_count, new_prefix, freq_itemsets)


def fp_growth(transactions, min_support):
    """
    Algorithme FP-Growth complet (Han, Pei, Yin — 2000).

    DIFFÉRENCES FONDAMENTALES avec Apriori :
    ┌─────────────────────────────┬──────────────────────────────┐
    │ Apriori                     │ FP-Growth                    │
    ├─────────────────────────────┼──────────────────────────────┤
    │ k scans de la BD            │ Exactement 2 scans           │
    │ Génère des candidats        │ Zéro génération de candidats │
    │ Stocke les transactions     │ Compresse dans un FP-Tree    │
    │ Itératif (niveau par niveau)│ Récursif (divide & conquer)  │
    └─────────────────────────────┴──────────────────────────────┘
    """
    n         = len(transactions)
    min_count = int(min_support * n)

    # ── Scan 1 + Scan 2 : construire le FP-Tree ───────────────────────────────
    root, header_table, frequent = _build_fp_tree(transactions, min_count)

    if root is None:
        return {}

    # ── Mining récursif depuis le FP-Tree ────────────────────────────────────
    freq_itemsets = {}
    _mine_fp_tree(header_table, min_count, frozenset(), freq_itemsets)

    # Ajouter les items de taille 1
    for item, cnt in frequent.items():
        freq_itemsets[frozenset([item])] = cnt

    return {k: v / n for k, v in freq_itemsets.items()}


# ════════════════════════════════════════════════════════════════════════════
#  GÉNÉRATION DES RÈGLES D'ASSOCIATION
# ════════════════════════════════════════════════════════════════════════════

def generate_rules(freq_itemsets, min_confidence=0.1, min_lift=1.0):
    """
    Générer toutes les règles A → B à partir des itemsets fréquents.
    Métriques calculées :
    - Support    = P(A ∪ B) = fréquence globale de l'itemset
    - Confidence = P(B|A) = P(A ∪ B) / P(A)
    - Lift       = confidence / P(B) — corrélation réelle vs hasard
    - Leverage   = P(A ∪ B) - P(A)×P(B) — écart à l'indépendance
    """
    rules = []
    for itemset, support in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        for size in range(1, len(itemset)):
            for ant in combinations(itemset, size):
                ant = frozenset(ant)
                con = itemset - ant
                s_ant = freq_itemsets.get(ant, 0)
                s_con = freq_itemsets.get(con, 0)
                if s_ant == 0 or s_con == 0:
                    continue
                conf     = support / s_ant
                lift     = conf / s_con
                leverage = support - s_ant * s_con
                if conf >= min_confidence and lift >= min_lift:
                    rules.append({
                        'antecedent': ', '.join(sorted(ant)),
                        'consequent': ', '.join(sorted(con)),
                        'support':    round(support, 4),
                        'confidence': round(conf, 4),
                        'lift':       round(lift, 4),
                        'leverage':   round(leverage, 4),
                    })
    return (pd.DataFrame(rules)
              .sort_values('lift', ascending=False)
              .reset_index(drop=True))


# ════════════════════════════════════════════════════════════════════════════
#  EXÉCUTION ET BENCHMARKING
# ════════════════════════════════════════════════════════════════════════════

MIN_SUPPORT    = 0.01
MIN_CONFIDENCE = 0.10
N_RUNS         = 3

print(f"Benchmarking (min_support={MIN_SUPPORT}, {N_RUNS} runs)...\n")

# ── Définir les algorithmes à tester ─────────────────────────────────────────
# Séparés clairement : Apriori et ses variantes d'un côté, FP-Growth de l'autre
apriori_algos = {
    'Classique':   lambda t, s: apriori_classic(t, s),
    'Amélioré':    lambda t, s: apriori_improved(t, s),
    'Bitset':      lambda t, s: apriori_bitset(t, s),
    'PCY':         lambda t, s: apriori_pcy(t, s),
    'Parallèle':   lambda t, s: apriori_parallel(t, s),
    'ConfPrune':   lambda t, s: apriori_conf_pruning(t, s, MIN_CONFIDENCE),
}

# FP-Growth est un algorithme DIFFÉRENT, pas une variante d'Apriori
fpgrowth_algo = {'FP-Growth': lambda t, s: fp_growth(t, s)}

# Métriques internes pour comparaison par niveau
m_classic  = Metrics('Classique')
m_improved = Metrics('Amélioré')

results = {}

# ── Benchmarker Apriori Classique avec métriques ─────────────────────────────
print("  --- Famille Apriori ---")
for run in range(N_RUNS):
    tracemalloc.start()
    t0   = time.perf_counter()
    freq = apriori_classic(transactions, MIN_SUPPORT,
                           m_classic if run == 0 else Metrics())
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if 'Classique' not in results:
        results['Classique'] = {'times': [], 'mems': [], 'freq': freq}
    results['Classique']['times'].append(elapsed)
    results['Classique']['mems'].append(peak / 1024)

# ── Benchmarker Apriori Amélioré avec métriques ──────────────────────────────
for run in range(N_RUNS):
    tracemalloc.start()
    t0   = time.perf_counter()
    freq = apriori_improved(transactions, MIN_SUPPORT,
                            m_improved if run == 0 else Metrics())
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if 'Amélioré' not in results:
        results['Amélioré'] = {'times': [], 'mems': [], 'freq': freq}
    results['Amélioré']['times'].append(elapsed)
    results['Amélioré']['mems'].append(peak / 1024)

# ── Benchmarker les autres variantes Apriori ─────────────────────────────────
for name, func in list(apriori_algos.items())[2:]:
    results[name] = {'times': [], 'mems': [], 'freq': None}
    for run in range(N_RUNS):
        tracemalloc.start()
        t0   = time.perf_counter()
        freq = func(transactions, MIN_SUPPORT)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results[name]['times'].append(elapsed)
        results[name]['mems'].append(peak / 1024)
        if run == 0:
            results[name]['freq'] = freq

# ── Benchmarker FP-Growth ─────────────────────────────────────────────────────
print("\n  --- FP-Growth (algorithme différent) ---")
results['FP-Growth'] = {'times': [], 'mems': [], 'freq': None}
for run in range(N_RUNS):
    tracemalloc.start()
    t0   = time.perf_counter()
    freq = fp_growth(transactions, MIN_SUPPORT)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results['FP-Growth']['times'].append(elapsed)
    results['FP-Growth']['mems'].append(peak / 1024)
    if run == 0:
        results['FP-Growth']['freq'] = freq

# Consolider les résultats
for name in results:
    results[name]['time'] = np.mean(results[name]['times'])
    results[name]['mem']  = np.mean(results[name]['mems'])
    results[name]['std']  = np.std(results[name]['times'])

# Afficher le résumé
t_ref = results['Classique']['time']
print("\n  Résultats :")
for name, r in results.items():
    sp = t_ref / r['time']
    print(f"  {name:<12}: {r['time']:.4f}s ±{r['std']:.4f}s | "
          f"Mém: {r['mem']:.0f}KB | Itemsets: {len(r['freq'])} | "
          f"Accél: {sp:.2f}×")

# Générer les règles pour Classique, Amélioré et FP-Growth
rules_classic  = generate_rules(results['Classique']['freq'],  MIN_CONFIDENCE)
rules_improved = generate_rules(results['Amélioré']['freq'],   MIN_CONFIDENCE)
rules_fpgrowth = generate_rules(results['FP-Growth']['freq'],  MIN_CONFIDENCE)

print(f"\n  Règles — Classique: {len(rules_classic)} | "
      f"Amélioré: {len(rules_improved)} | FP-Growth: {len(rules_fpgrowth)}")

n_levels = min(len(m_classic.candidates_per_level),
               len(m_improved.candidates_per_level))
levels   = list(range(1, n_levels + 1))


# ════════════════════════════════════════════════════════════════════════════
#  VISUALISATIONS — 12 GRAPHIQUES
# ════════════════════════════════════════════════════════════════════════════

def style_ax(ax, title, xlabel='', ylabel=''):
    """Appliquer le style sombre à un axe matplotlib."""
    ax.set_title(title, fontsize=10, fontweight='bold',
                 color=C['text'], pad=8)
    ax.set_facecolor(C['panel'])
    ax.grid(alpha=0.3, linestyle='--')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=C['sub'])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=C['sub'])
    for spine in ax.spines.values():
        spine.set_edgecolor(C['border'])


fig = plt.figure(figsize=(26, 36), facecolor=C['bg'])

# ── Titre ─────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.998,
         'APRIORI (6 variantes)  vs  FP-GROWTH — Comparaison complète',
         ha='center', va='top', fontsize=24, fontweight='bold', color=C['text'])
fig.text(0.5, 0.992,
         f'BreadBasket  •  {N} transactions  •  min_support={MIN_SUPPORT}'
         f'  •  {N_RUNS} runs moyennés',
         ha='center', va='top', fontsize=11, color=C['sub'])

# Légende globale — bien séparer Apriori et FP-Growth
leg_apriori = [
    mpatches.Patch(facecolor=C['classic'],   label='Apriori Classique'),
    mpatches.Patch(facecolor=C['improved'],  label='Apriori Amélioré'),
    mpatches.Patch(facecolor=C['bitset'],    label='Apriori+Bitset'),
    mpatches.Patch(facecolor=C['pcy'],       label='Apriori+PCY'),
    mpatches.Patch(facecolor=C['parallel'],  label='Apriori+Parallèle'),
    mpatches.Patch(facecolor=C['confprune'], label='Apriori+ConfPrune'),
]
leg_other = [
    mpatches.Patch(facecolor=C['fpgrowth'],  label='FP-Growth ≠ Apriori'),
]
fig.legend(handles=leg_apriori, loc='upper right',
           bbox_to_anchor=(0.97, 0.996), ncol=3,
           facecolor=C['panel'], edgecolor=C['border'], fontsize=9)
fig.legend(handles=leg_other, loc='upper left',
           bbox_to_anchor=(0.03, 0.996),
           facecolor=C['panel'], edgecolor=C['border'], fontsize=9)

gs = gridspec.GridSpec(5, 3, figure=fig,
                       hspace=0.55, wspace=0.38,
                       top=0.982, bottom=0.020, left=0.06, right=0.97)

# ── COULEURS ET NOMS pour les graphiques ──────────────────────────────────────
all_names = list(results.keys())
all_colors = [
    C['classic'], C['improved'], C['bitset'],
    C['pcy'],     C['parallel'], C['confprune'], C['fpgrowth']
]

# ── Graphique 1 : Temps d'exécution global ───────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
times_vals = [results[n]['time'] for n in all_names]
bars = ax.bar(range(len(all_names)), times_vals,
              color=all_colors, edgecolor='none', zorder=3)
ax.set_xticks(range(len(all_names)))
ax.set_xticklabels(all_names, rotation=28, ha='right', fontsize=8)
for b, v in zip(bars, times_vals):
    ax.text(b.get_x() + b.get_width()/2, v * 1.03,
            f'{v:.3f}s', ha='center', fontsize=7, color=C['text'])
# Ajouter une séparation visuelle entre Apriori et FP-Growth
ax.axvline(5.5, color=C['gold'], lw=1.5, ls='--', alpha=0.7)
ax.text(5.6, max(times_vals)*0.5, 'FP-G', fontsize=7, color=C['gold'])
style_ax(ax, '① Temps d\'exécution (secondes)')

# ── Graphique 2 : Mémoire ─────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
mem_vals = [results[n]['mem'] for n in all_names]
ax.bar(range(len(all_names)), mem_vals,
       color=all_colors, edgecolor='none', zorder=3)
ax.set_xticks(range(len(all_names)))
ax.set_xticklabels(all_names, rotation=28, ha='right', fontsize=8)
ax.axvline(5.5, color=C['gold'], lw=1.5, ls='--', alpha=0.7)
style_ax(ax, '② Mémoire utilisée (KB)')

# ── Graphique 3 : Accélérations vs Classique ─────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
speedups = [t_ref / results[n]['time'] for n in all_names]
bar_colors_sp = [C['sub'] if n == 'Classique' else
                 (C['fpgrowth'] if n == 'FP-Growth' else C['green'])
                 for n in all_names]
bars_sp = ax.bar(range(len(all_names)), speedups,
                 color=bar_colors_sp, edgecolor='none', zorder=3)
ax.axhline(1.0, color=C['gold'], ls='--', lw=1.5, alpha=0.8)
ax.set_xticks(range(len(all_names)))
ax.set_xticklabels(all_names, rotation=28, ha='right', fontsize=8)
for b, v in zip(bars_sp, speedups):
    ax.text(b.get_x() + b.get_width()/2, v + 0.05,
            f'{v:.1f}×', ha='center', fontsize=7, color=C['text'])
ax.axvline(5.5, color=C['gold'], lw=1.5, ls='--', alpha=0.7)
style_ax(ax, '③ Accélération vs Classique (×)')

# ── Graphique 4 : Candidats générés par niveau ───────────────────────────────
ax = fig.add_subplot(gs[1, 0])
x = np.arange(n_levels)
w = 0.35
ax.bar(x - w/2, m_classic.candidates_per_level[:n_levels],
       w, color=C['classic'], label='Classique', edgecolor='none', zorder=3)
ax.bar(x + w/2, m_improved.candidates_per_level[:n_levels],
       w, color=C['improved'], label='Amélioré', edgecolor='none', zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([f'k={l}' for l in levels])
style_ax(ax, '④ Candidats générés par niveau k',
         ylabel='Nombre de candidats')
ax.legend(fontsize=7, facecolor=C['panel'])

# ── Graphique 5 : Candidats élagués ──────────────────────────────────────────
ax = fig.add_subplot(gs[1, 1])
ax.bar(x - w/2, m_classic.pruned_per_level[:n_levels],
       w, color=C['classic'], label='Classique', edgecolor='none', zorder=3)
ax.bar(x + w/2, m_improved.pruned_per_level[:n_levels],
       w, color=C['improved'], label='Amélioré', edgecolor='none', zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([f'k={l}' for l in levels])
style_ax(ax, '⑤ Candidats élagués (Pruning) par niveau',
         ylabel='Candidats supprimés')
ax.legend(fontsize=7, facecolor=C['panel'])

# ── Graphique 6 : Scans BD par niveau ────────────────────────────────────────
ax = fig.add_subplot(gs[1, 2])
ax.fill_between(levels, m_classic.db_scans[:n_levels],
                alpha=0.25, color=C['classic'])
ax.fill_between(levels, m_improved.db_scans[:n_levels],
                alpha=0.25, color=C['improved'])
ax.plot(levels, m_classic.db_scans[:n_levels],
        color=C['classic'], lw=2.5, marker='o', ms=7, label='Classique')
ax.plot(levels, m_improved.db_scans[:n_levels],
        color=C['improved'], lw=2.5, marker='s', ms=7,
        linestyle='--', label='Amélioré')
# FP-Growth ne fait que 2 scans au total (ligne horizontale)
ax.axhline(2, color=C['fpgrowth'], lw=2, ls=':', label='FP-Growth (2 scans total)')
ax.set_xticks(levels)
style_ax(ax, '⑥ Scans BD par niveau',
         xlabel='Niveau k', ylabel='Nb comparaisons')
ax.legend(fontsize=7, facecolor=C['panel'])

# ── Graphique 7 : Itemsets fréquents par niveau ──────────────────────────────
ax = fig.add_subplot(gs[2, 0])
ax.plot(levels, m_classic.freq_itemsets_per_level[:n_levels],
        color=C['classic'], lw=2.5, marker='o', ms=7, label='Classique')
ax.plot(levels, m_improved.freq_itemsets_per_level[:n_levels],
        color=C['improved'], lw=2.5, marker='s', ms=7,
        linestyle='--', label='Amélioré')
ax.fill_between(levels,
                m_classic.freq_itemsets_per_level[:n_levels],
                m_improved.freq_itemsets_per_level[:n_levels],
                alpha=0.1, color=C['gold'])
ax.set_xticks(levels)
style_ax(ax, '⑦ Itemsets fréquents par niveau k',
         xlabel='Niveau k', ylabel='Nb itemsets')
ax.legend(fontsize=7, facecolor=C['panel'])

# ── Graphique 8 : Efficacité du pruning (%) ──────────────────────────────────
ax = fig.add_subplot(gs[2, 1])
eff_c = [p / max(c, 1) * 100
         for p, c in zip(m_classic.pruned_per_level[:n_levels],
                         m_classic.candidates_per_level[:n_levels])]
eff_i = [p / max(c, 1) * 100
         for p, c in zip(m_improved.pruned_per_level[:n_levels],
                         m_improved.candidates_per_level[:n_levels])]
ax.plot(levels, eff_c, color=C['classic'], lw=2.5, marker='o', ms=7,
        label='Classique')
ax.plot(levels, eff_i, color=C['improved'], lw=2.5, marker='s', ms=7,
        linestyle='--', label='Amélioré')
ax.set_ylim(0, 105)
ax.set_xticks(levels)
style_ax(ax, '⑧ Efficacité du Pruning (%)',
         xlabel='Niveau k', ylabel='% candidats élagués')
ax.legend(fontsize=7, facecolor=C['panel'])

# ── Graphique 9 : Distribution des supports ──────────────────────────────────
ax = fig.add_subplot(gs[2, 2])
ax.hist(list(results['Classique']['freq'].values()),
        bins=25, color=C['classic'], alpha=0.6,
        label='Apriori Classique', edgecolor='none')
ax.hist(list(results['FP-Growth']['freq'].values()),
        bins=25, color=C['fpgrowth'], alpha=0.55,
        label='FP-Growth', edgecolor='none')
style_ax(ax, '⑨ Distribution des Supports',
         xlabel='Support', ylabel='Fréquence')
ax.legend(fontsize=7, facecolor=C['panel'])

# ── Graphique 10 : Top règles — Lift Classique vs Amélioré vs FP-Growth ──────
ax = fig.add_subplot(gs[3, :2])
# Prendre les 10 meilleures règles de l'Amélioré comme référence
top10 = rules_improved.head(10)
labels_rules = [f"{r['antecedent']} → {r['consequent']}"
                for _, r in top10.iterrows()]
lift_imp = top10['lift'].values
lift_fpg = []
for _, r in top10.iterrows():
    match = rules_fpgrowth[
        (rules_fpgrowth['antecedent'] == r['antecedent']) &
        (rules_fpgrowth['consequent'] == r['consequent'])
    ]
    lift_fpg.append(match['lift'].values[0] if len(match) > 0 else 0)

x3 = np.arange(len(labels_rules))
ax.bar(x3 - 0.2, lift_imp, 0.38, color=C['improved'],
       label='Apriori Amélioré', edgecolor='none', zorder=3)
ax.bar(x3 + 0.2, lift_fpg, 0.38, color=C['fpgrowth'],
       label='FP-Growth', edgecolor='none', zorder=3)
ax.set_xticks(x3)
ax.set_xticklabels(labels_rules, rotation=33, ha='right', fontsize=7)
ax.axhline(1.0, color=C['gold'], ls='--', lw=1.5, alpha=0.7, label='Lift=1')
style_ax(ax, '⑩ Lift comparé — Apriori Amélioré vs FP-Growth (Top 10 règles)',
         ylabel='Lift')
ax.legend(fontsize=8, facecolor=C['panel'])

# ── Graphique 11 : Radar chart ────────────────────────────────────────────────
ax = fig.add_subplot(gs[3, 2], polar=True)
cats  = ['Vitesse', 'Mémoire', 'Itemsets', 'Règles', 'Scans']
N_cat = len(cats)

def get_radar_vals(name):
    r    = results[name]
    t    = r['time']
    m    = r['mem']
    f    = len(r['freq'])
    ru   = len(generate_rules(r['freq'], MIN_CONFIDENCE))
    scns = sum(m_classic.db_scans) if name == 'Classique' else sum(m_improved.db_scans)
    return [1/t, 1/m, f, ru, 1/max(scns, 1)]

raw = {n: get_radar_vals(n) for n in ['Classique', 'Amélioré', 'FP-Growth']}
arr = np.array(list(raw.values()), dtype=float)
mx  = arr.max(axis=0)
mx[mx == 0] = 1
normed = (arr / mx).tolist()

angles = [n / float(N_cat) * 2 * np.pi for n in range(N_cat)] + [0]
radar_colors = [C['classic'], C['improved'], C['fpgrowth']]
radar_labels = ['Classique', 'Amélioré', 'FP-Growth']

for vals, col, lab in zip(normed, radar_colors, radar_labels):
    v = vals + [vals[0]]
    ax.plot(angles, v, color=col, lw=2)
    ax.fill(angles, v, color=col, alpha=0.15)
    # Étiquette
    ax.annotate(lab, xy=(angles[0], v[0]),
                fontsize=7, color=col,
                ha='center', va='bottom')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(cats, fontsize=8, color=C['text'])
ax.set_facecolor(C['panel'])
ax.set_title('⑪ Radar — Score relatif\n(plus grand = meilleur)',
             fontsize=9, fontweight='bold', color=C['text'], pad=20)
ax.grid(color=C['border'], alpha=0.5)
ax.spines['polar'].set_color(C['border'])

# ── Graphique 12 : Graphe réseau des règles ───────────────────────────────────
ax = fig.add_subplot(gs[4, :])
G   = nx.DiGraph()
# Utiliser les règles de FP-Growth (résultats identiques mais algo différent)
for _, r in rules_fpgrowth.head(24).iterrows():
    G.add_edge(r['antecedent'], r['consequent'],
               weight=r['lift'], conf=r['confidence'])

pos     = nx.spring_layout(G, seed=42, k=3.2)
degrees = dict(G.degree())
max_deg = max(degrees.values()) if degrees else 1
node_c  = [plt.cm.plasma(degrees[n] / max_deg) for n in G.nodes()]
node_s  = [900 + 320 * degrees[n] for n in G.nodes()]
ew      = [G[u][v]['weight'] for u, v in G.edges()]
max_ew  = max(ew) if ew else 1

nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_c,
                       node_size=node_s, alpha=0.92)
nx.draw_networkx_labels(G, pos, ax=ax, font_size=7,
                        font_color='black', font_weight='bold')
nx.draw_networkx_edges(G, pos, ax=ax,
                       width=[1 + 4 * (w / max_ew) for w in ew],
                       edge_color=[plt.cm.YlOrRd(w / max_ew) for w in ew],
                       arrows=True, arrowsize=20,
                       connectionstyle='arc3,rad=0.12', alpha=0.85)
ax.set_title(
    '⑫ Graphe des Règles — FP-Growth  '
    '|  Épaisseur arête = Lift  |  Couleur nœud = Degré de connexion',
    fontsize=12, fontweight='bold', color=C['text'], pad=12)
ax.set_facecolor(C['panel'])
ax.axis('off')

lgd = [
    mpatches.Patch(facecolor=plt.cm.plasma(0.1), label='Nœud peu connecté'),
    mpatches.Patch(facecolor=plt.cm.plasma(0.9), label='Nœud très connecté'),
    mpatches.Patch(facecolor=plt.cm.YlOrRd(0.2), label='Lift faible'),
    mpatches.Patch(facecolor=plt.cm.YlOrRd(0.9), label='Lift fort'),
]
ax.legend(handles=lgd, loc='lower right',
          facecolor=C['panel'], edgecolor=C['border'], fontsize=9)

# ── Sauvegarde ────────────────────────────────────────────────────────────────
out = 'apriori_vs_fpgrowth_complet.png'
plt.savefig(out, dpi=150, bbox_inches='tight',
            facecolor=C['bg'], edgecolor='none')
print(f"\n  Figure sauvegardée : {out}")
plt.show()

# ════════════════════════════════════════════════════════════════════════════
#  RÉSUMÉ CONSOLE
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("   RÉSUMÉ — APRIORI (6 variantes) vs FP-GROWTH")
print("═" * 70)
print(f"\n  {'Algorithme':<14} {'Famille':<12} {'Temps':>8} {'Accél.':>8}"
      f" {'Mém KB':>8} {'Itemsets':>9} {'Règles':>7}")
print("  " + "─" * 65)
for name in results:
    famille = "FP-Growth" if name == "FP-Growth" else "Apriori"
    r  = results[name]
    sp = t_ref / r['time']
    ru = len(generate_rules(r['freq'], MIN_CONFIDENCE))
    print(f"  {name:<14} {famille:<12} {r['time']:>8.4f} {sp:>7.2f}×"
          f" {r['mem']:>8.0f} {len(r['freq']):>9} {ru:>7}")
print("═" * 70)
print("\n  TOP 5 RÈGLES — FP-GROWTH")
print(f"  {'Règle':<38} {'Lift':>6} {'Conf':>6} {'Supp':>6}")
print("  " + "─" * 58)
for _, r in rules_fpgrowth.head(5).iterrows():
    rule = f"{r['antecedent']} → {r['consequent']}"
    print(f"  {rule:<38} {r['lift']:>6.2f} {r['confidence']:>6.2f}"
          f" {r['support']:>6.3f}")
print("═" * 70)