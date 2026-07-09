"""
===============================================================================
   APRIORI CLASSIQUE  vs  APRIORI AMÉLIORÉ  —  Comparaison complète
   Dataset : BreadBasket.csv
===============================================================================

AMÉLIORATIONS IMPLÉMENTÉES DANS APRIORI+:
  1. Élagage anticipé des transactions (Transaction Reduction)
     → On supprime dès qu'un item ne peut plus contribuer
  2. Bitset / frozenset hashing optimisé (Item Hashing)
     → On hache les items pour accélérer les recherches de sous-ensembles
  3. Pruning des candidats par sous-ensembles (Subset Pruning)
     → On génère uniquement les candidats dont TOUS les sous-ensembles k-1 sont fréquents
  4. Tri décroissant par fréquence (Frequency-Based Ordering)
     → Les items rares sont éliminés en premier, réduisant l'espace de recherche
  5. Early stopping par niveau (Level Pruning)
     → On arrête si le nombre de candidats est insuffisant
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import networkx as nx
from collections import defaultdict, Counter # pour comptage rapide
import time
import itertools
import tracemalloc # pour mesurer la mémoire en temps reel 
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
#  PALETTE & STYLE
# ══════════════════════════════════════════════════════════════════════════════
C = {
    'bg':      '#0a0e1a',
    'panel':   '#111827',
    'panel2':  '#1a2235',
    'classic': '#f43f5e',   # rouge  → Apriori classique
    'improved':'#22d3ee',   # cyan   → Apriori amélioré
    'gold':    '#fbbf24',
    'green':   '#4ade80',
    'purple':  '#a78bfa',
    'text':    '#f1f5f9',
    'sub':     '#94a3b8',
    'grid':    '#1e293b',
    'border':  '#334155',
}

plt.rcParams.update({
    'figure.facecolor':  C['bg'],
    'axes.facecolor':    C['panel'],
    'axes.edgecolor':    C['border'],
    'axes.labelcolor':   C['sub'],
    'text.color':        C['text'],
    'xtick.color':       C['sub'],
    'ytick.color':       C['sub'],
    'grid.color':        C['grid'],
    'grid.alpha':        0.5,
    'font.family':       'DejaVu Sans',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

# ══════════════════════════════════════════════════════════════════════════════
#  CHARGEMENT DES DONNÉES
# ══════════════════════════════════════════════════════════════════════════════
data = pd.read_csv('BreadBasket.csv')

data.columns = data.columns.str.strip()
data['Item'] = data['Item'].str.strip().str.title()
data = data[data['Item'] != 'None'] # filtrages ds lignes 

transactions_raw = data.groupby('Transaction')['Item'].apply(list)
transactions = [list(set(t)) for t in transactions_raw] #transaction dans ligne et onleve les doublons
N = len(transactions)

print(f" {N} transactions chargées, {data['Item'].nunique()} produits uniques")

# ══════════════════════════════════════════════════════════════════════════════
#  MÉTRIQUES DE SUIVI INTERNE
# ══════════════════════════════════════════════════════════════════════════════
class Metrics:
    def __init__(self, name):
        self.name = name
        self.candidates_per_level   = []   # nb candidats générés par niveau k
        self.pruned_per_level       = []   # nb candidats élagués par niveau k
        self.freq_itemsets_per_level= []   # nb itemsets fréquents par niveau k
        self.db_scans               = []   # nb comparaisons BD par niveau k
        self.time_per_level         = []   # temps (s) par niveau k
     #class pour chaque niveau 
# ══════════════════════════════════════════════════════════════════════════════
#  APRIORI CLASSIQUE
# ══════════════════════════════════════════════════════════════════════════════
def apriori_classic(transactions, min_support, metrics: Metrics):
    n = len(transactions)
    min_count = int(min_support * n) # nombre  absolu de support min support aussi min seuil minimal
    all_freq  = {}

    # Niveau 1
    t0 = time.perf_counter()
    counts = defaultdict(int)
    scans = 0
    for t in transactions:
        for item in t:
            counts[frozenset([item])] += 1
            scans += 1
    freq1 = {k: v for k, v in counts.items() if v >= min_count}
    metrics.candidates_per_level.append(len(counts))
    metrics.pruned_per_level.append(len(counts) - len(freq1))
    metrics.freq_itemsets_per_level.append(len(freq1))
    metrics.db_scans.append(scans)
    metrics.time_per_level.append(time.perf_counter() - t0)
    all_freq.update(freq1)
#hashable ici 
    current = freq1
    k = 2
    while current:
        t0 = time.perf_counter()
        # Génération des candidats (jointure naïve)
        candidates = set()
        curr_list = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i+1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    candidates.add(u)

        # Comptage — scan complet de la BD
        counts = defaultdict(int)
        scans = 0
        for t in transactions:
            t_set = frozenset(t)
            for c in candidates:
                scans += 1
                if c.issubset(t_set): #contenu dans la transaction 
                    counts[c] += 1

        freq_k = {c: v for c, v in counts.items() if v >= min_count}
        pruned = len(candidates) - len(freq_k)
        metrics.candidates_per_level.append(len(candidates))
        metrics.pruned_per_level.append(pruned)
        metrics.freq_itemsets_per_level.append(len(freq_k))
        metrics.db_scans.append(scans)
        metrics.time_per_level.append(time.perf_counter() - t0)
        all_freq.update(freq_k)
        current = freq_k
        k += 1

    return {k: v/n for k, v in all_freq.items()}

# ══════════════════════════════════════════════════════════════════════════════
#  APRIORI AMÉLIORÉ  (5 optimisations)
# ══════════════════════════════════════════════════════════════════════════════
def apriori_improved(transactions, min_support, metrics: Metrics):
    """
    Améliorations appliquées :
    1. Frequency-Based Ordering  — tri items par fréquence décroissante
    2. Transaction Reduction     — suppression des transactions inutiles
    3. Subset Pruning            — candidats dont tous les k-1 sous-ensembles sont fréquents
    4. Item Hashing              — ensembles hashés pour lookup O(1)
    5. Early Level Stopping      — arrêt si aucun candidat viable
    """
    n = len(transactions)
    min_count = int(min_support * n)
    all_freq  = {}

    # ── Amélioration 1 : Frequency-Based Ordering ───────────────────────────
    item_freq = Counter(item for t in transactions for item in t)
    # Garder uniquement items fréquents, trier par fréquence desc
    freq_items_sorted = [item for item, cnt in item_freq.most_common()
                         if cnt >= min_count]
    item_rank = {item: i for i, item in enumerate(freq_items_sorted)}
 #le rang de chaque item dans la liste triée (pour trier les transactions ensuite) 
 #les reres au dernier 
    # ── Niveau 1 ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    freq1 = {}
    scans = 0
    for item in freq_items_sorted:
        freq1[frozenset([item])] = item_freq[item]
        scans += item_freq[item]

    metrics.candidates_per_level.append(len(freq_items_sorted))
    metrics.pruned_per_level.append(0)
    metrics.freq_itemsets_per_level.append(len(freq1))
    metrics.db_scans.append(sum(item_freq[i] for i in freq_items_sorted))
    metrics.time_per_level.append(time.perf_counter() - t0)
    all_freq.update(freq1)

    # ── Amélioration 2 : Transaction Reduction ──────────────────────────────
    # On filtre chaque transaction : garder seulement les items fréquents,
    # triés par rang. On supprime les transactions de taille < 2.
    active_trans = [] #on reduit en core plus au fur et au mesure 
    for t in transactions:
        filtered = sorted([i for i in t if i in item_rank],
                          key=lambda x: item_rank[x])
        if len(filtered) >= 2:
            active_trans.append(filtered)

    current = freq1
    freq_set = set(freq1.keys())   # pour lookup rapide
    k = 2

    while current:
        t0 = time.perf_counter()

        # ── Amélioration 3 : Subset Pruning ──────────────────────────────────
        # Générer les candidats et vérifier que TOUS les (k-1)-sous-ensembles
        # sont dans l'ensemble des itemsets fréquents connus
        candidates_raw = set()
        curr_list = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i+1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    candidates_raw.add(u)

        pruned_before = 0
        candidates = []
        for c in candidates_raw:
            # Vérifier tous les sous-ensembles (k-1)
            valid = all(
                frozenset(sub) in freq_set
                for sub in itertools.combinations(c, k-1)
            )
            if valid:
                candidates.append(c)
            else:
                pruned_before += 1

        # ── Amélioration 4 : Early Level Stopping ────────────────────────────
        if not candidates:
            metrics.candidates_per_level.append(len(candidates_raw))
            metrics.pruned_per_level.append(pruned_before)
            metrics.freq_itemsets_per_level.append(0)
            metrics.db_scans.append(0)
            metrics.time_per_level.append(time.perf_counter() - t0)
            break
            #on mantient un set de itemsets frequentes O(1) accelerre massivemnt le subset 
        # Comptage sur transactions réduites
        counts = defaultdict(int)
        scans = 0
        new_active = []
        for t in active_trans:
            t_set = frozenset(t)
            matched = False
            for c in candidates:
                scans += 1
                if c.issubset(t_set):
                    counts[c] += 1
                    matched = True
            # ── Transaction Reduction : garder si au moins un candidat matché
            if matched or len(t) >= k + 1:
                new_active.append(t)
        active_trans = new_active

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

    return {k: v/n for k, v in all_freq.items()}

# ══════════════════════════════════════════════════════════════════════════════
#  GÉNÉRATION DES RÈGLES
# ══════════════════════════════════════════════════════════════════════════════
def generate_rules(freq_itemsets, min_confidence=0.1, min_lift=1.0):
    rules = []
    for itemset, support in freq_itemsets.items():
        if len(itemset) < 2: continue
        for size in range(1, len(itemset)):
            for ant in itertools.combinations(itemset, size):
                ant = frozenset(ant); con = itemset - ant
                as_ = freq_itemsets.get(ant, 0)
                cs  = freq_itemsets.get(con, 0)
                if as_ == 0 or cs == 0: continue
                conf = support / as_
                lift = conf / cs
                if conf >= min_confidence and lift >= min_lift:
                    rules.append({
                        'antecedent': ', '.join(sorted(ant)),
                        'consequent': ', '.join(sorted(con)),
                        'support':    round(support, 4),
                        'confidence': round(conf, 4),
                        'lift':       round(lift, 4),
                        'leverage':   round(support - as_*cs, 4),
                    })
    return pd.DataFrame(rules).sort_values('lift', ascending=False).reset_index(drop=True)

# ══════════════════════════════════════════════════════════════════════════════
#  EXÉCUTION & MESURE
# ══════════════════════════════════════════════════════════════════════════════
MIN_SUPPORT = 0.01
N_RUNS = 5   # Moyenner sur plusieurs runs pour stabiliser les temps

print(f"\nExécution sur {N_RUNS} runs (min_support={MIN_SUPPORT})...\n")

# — Apriori classique —
times_classic  = []
mem_classic    = []
m_classic = Metrics('Apriori Classique')

for run in range(N_RUNS):
    tracemalloc.start()
    t0 = time.perf_counter()
    freq_classic = apriori_classic(transactions, MIN_SUPPORT,
                                   Metrics('') if run > 0 else m_classic)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    times_classic.append(elapsed)
    mem_classic.append(peak / 1024)   # KB

t_classic = np.mean(times_classic)
m_classic_kb = np.mean(mem_classic)
print(f"  Apriori Classique : {t_classic:.4f}s ± {np.std(times_classic):.4f}s  "
      f"| Mémoire: {m_classic_kb:.0f} KB")

# — Apriori amélioré —
times_improved = []
mem_improved   = []
m_improved = Metrics('Apriori Amélioré')

for run in range(N_RUNS):
    tracemalloc.start()
    t0 = time.perf_counter()
    freq_improved = apriori_improved(transactions, MIN_SUPPORT,
                                     Metrics('') if run > 0 else m_improved)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    times_improved.append(elapsed)
    mem_improved.append(peak / 1024)

t_improved = np.mean(times_improved)
m_improved_kb = np.mean(mem_improved)
speedup = t_classic / t_improved
print(f"  Apriori Amélioré  : {t_improved:.4f}s ± {np.std(times_improved):.4f}s  "
      f"| Mémoire: {m_improved_kb:.0f} KB")
print(f"  → Accélération: {speedup:.2f}x  | Réduction mémoire: "
      f"{(1-m_improved_kb/m_classic_kb)*100:.1f}%\n")

# Règles
rules_classic  = generate_rules(freq_classic,  min_confidence=0.1)
rules_improved = generate_rules(freq_improved, min_confidence=0.1)
print(f"  Itemsets Classique : {len(freq_classic)}   | Règles: {len(rules_classic)}")
print(f"  Itemsets Amélioré  : {len(freq_improved)}  | Règles: {len(rules_improved)}")

# Aligner les niveaux pour comparaison
n_levels = min(len(m_classic.candidates_per_level),
               len(m_improved.candidates_per_level))

# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE PRINCIPALE — 12 DIAGRAMMES DE COMPARAISON
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(24, 34), facecolor=C['bg'])

# ── Titre ─────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.997,
         'APRIORI CLASSIQUE  vs  APRIORI AMÉLIORÉ',
         ha='center', va='top', fontsize=28, fontweight='bold',
         color=C['text'])
fig.text(0.5, 0.990,
         f'BreadBasket  •  {N} transactions  •  min_support={MIN_SUPPORT}  •  {N_RUNS} runs moyennés',
         ha='center', va='top', fontsize=12, color=C['sub'])

# Légende globale
leg = [mpatches.Patch(facecolor=C['classic'],  label='Apriori Classique'),
       mpatches.Patch(facecolor=C['improved'], label='Apriori Amélioré')]
fig.legend(handles=leg, loc='upper right', bbox_to_anchor=(0.97, 0.993),
           facecolor=C['panel'], edgecolor=C['border'],
           fontsize=11, framealpha=0.9)

gs = gridspec.GridSpec(5, 3, figure=fig,
                       hspace=0.52, wspace=0.38,
                       top=0.982, bottom=0.022, left=0.06, right=0.97)

levels = list(range(1, n_levels+1))

def style_ax(ax, title, xlabel='', ylabel=''):
    ax.set_title(title, fontsize=11, fontweight='bold',
                 color=C['text'], pad=9)
    ax.set_facecolor(C['panel'])
    ax.grid(alpha=0.35, linestyle='--')
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color=C['sub'])
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color=C['sub'])
    for spine in ax.spines.values():
        spine.set_edgecolor(C['border'])

# ── 1. Temps d'exécution global ───────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
bh = ax.bar(['Classique', 'Amélioré'], [t_classic, t_improved],
            color=[C['classic'], C['improved']], width=0.45,
            edgecolor='none', zorder=3)
style_ax(ax, ' Temps d\'exécution (secondes)')
for b, v in zip(bh, [t_classic, t_improved]):
    ax.text(b.get_x()+b.get_width()/2, v+0.002,
            f'{v:.4f}s', ha='center', fontweight='bold',
            fontsize=12, color=C['text'])
ax.text(0.5, 0.88, f' {speedup:.2f}× plus rapide',
        transform=ax.transAxes, ha='center', fontsize=11,
        color=C['green'], fontweight='bold')

# ── 2. Mémoire utilisée ───────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
bh = ax.bar(['Classique', 'Amélioré'], [m_classic_kb, m_improved_kb],
            color=[C['classic'], C['improved']], width=0.45,
            edgecolor='none', zorder=3)
style_ax(ax, ' Mémoire utilisée (KB)')
for b, v in zip(bh, [m_classic_kb, m_improved_kb]):
    ax.text(b.get_x()+b.get_width()/2, v+0.5,
            f'{v:.0f} KB', ha='center', fontweight='bold',
            fontsize=12, color=C['text'])
saving = (1 - m_improved_kb/m_classic_kb)*100
ax.text(0.5, 0.88, f' {saving:.1f}% de mémoire en moins',
        transform=ax.transAxes, ha='center', fontsize=10,
        color=C['green'], fontweight='bold')

# ── 3. Candidats générés par niveau ──────────────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
x = np.arange(n_levels); w = 0.35
ax.bar(x - w/2, m_classic.candidates_per_level[:n_levels],
       w, color=C['classic'], label='Classique', edgecolor='none', zorder=3)
ax.bar(x + w/2, m_improved.candidates_per_level[:n_levels],
       w, color=C['improved'], label='Amélioré', edgecolor='none', zorder=3)
ax.set_xticks(x); ax.set_xticklabels([f'k={l}' for l in levels])
style_ax(ax, ' Candidats générés par niveau', ylabel='Nombre de candidats')
ax.legend(fontsize=8, facecolor=C['panel'])

# ── 4. Itemsets fréquents par niveau ─────────────────────────────────────────
ax = fig.add_subplot(gs[1, 0])
ax.plot(levels, m_classic.freq_itemsets_per_level[:n_levels],
        color=C['classic'], lw=2.5, marker='o', ms=7, label='Classique', zorder=3)
ax.plot(levels, m_improved.freq_itemsets_per_level[:n_levels],
        color=C['improved'], lw=2.5, marker='s', ms=7, label='Amélioré',
        linestyle='--', zorder=3)
ax.fill_between(levels, m_classic.freq_itemsets_per_level[:n_levels],
                m_improved.freq_itemsets_per_level[:n_levels],
                alpha=0.1, color=C['gold'])
style_ax(ax, ' Itemsets fréquents par niveau k',
         xlabel='Niveau k', ylabel='Nb itemsets')
ax.legend(fontsize=8, facecolor=C['panel'])
ax.set_xticks(levels)

# ── 5. Candidats élagués par niveau ──────────────────────────────────────────
ax = fig.add_subplot(gs[1, 1])
x = np.arange(n_levels); w = 0.35
ax.bar(x - w/2, m_classic.pruned_per_level[:n_levels],
       w, color=C['classic'], label='Classique', edgecolor='none', zorder=3)
ax.bar(x + w/2, m_improved.pruned_per_level[:n_levels],
       w, color=C['improved'], label='Amélioré', edgecolor='none', zorder=3)
ax.set_xticks(x); ax.set_xticklabels([f'k={l}' for l in levels])
style_ax(ax, ' Candidats élagués (Pruning) par niveau', ylabel='Candidats supprimés')
ax.legend(fontsize=8, facecolor=C['panel'])

# ── 6. Scans de la BD par niveau ─────────────────────────────────────────────
ax = fig.add_subplot(gs[1, 2])
ax.fill_between(levels, m_classic.db_scans[:n_levels],
                alpha=0.3, color=C['classic'])
ax.fill_between(levels, m_improved.db_scans[:n_levels],
                alpha=0.3, color=C['improved'])
ax.plot(levels, m_classic.db_scans[:n_levels],
        color=C['classic'], lw=2.5, marker='o', ms=7, label='Classique', zorder=3)
ax.plot(levels, m_improved.db_scans[:n_levels],
        color=C['improved'], lw=2.5, marker='s', ms=7, label='Amélioré',
        linestyle='--', zorder=3)
style_ax(ax, ' Comparaisons BD par niveau (DB Scans)',
         xlabel='Niveau k', ylabel='Nb comparaisons')
ax.legend(fontsize=8, facecolor=C['panel'])
ax.set_xticks(levels)

# ── 7. Temps par niveau ───────────────────────────────────────────────────────
ax = fig.add_subplot(gs[2, 0])
ax.bar(np.arange(n_levels) - 0.18,
       [v*1000 for v in m_classic.time_per_level[:n_levels]],
       0.35, color=C['classic'], label='Classique', edgecolor='none', zorder=3)
ax.bar(np.arange(n_levels) + 0.18,
       [v*1000 for v in m_improved.time_per_level[:n_levels]],
       0.35, color=C['improved'], label='Amélioré', edgecolor='none', zorder=3)
ax.set_xticks(np.arange(n_levels))
ax.set_xticklabels([f'k={l}' for l in levels])
style_ax(ax, '⏱ Temps par niveau k (ms)', ylabel='Millisecondes')
ax.legend(fontsize=8, facecolor=C['panel'])

# ── 8. Efficacité du pruning (%) ─────────────────────────────────────────────
ax = fig.add_subplot(gs[2, 1])
eff_classic  = [p/max(c,1)*100 for p, c in zip(
    m_classic.pruned_per_level[:n_levels],
    m_classic.candidates_per_level[:n_levels])]
eff_improved = [p/max(c,1)*100 for p, c in zip(
    m_improved.pruned_per_level[:n_levels],
    m_improved.candidates_per_level[:n_levels])]
ax.plot(levels, eff_classic, color=C['classic'], lw=2.5, marker='o', ms=7,
        label='Classique', zorder=3)
ax.plot(levels, eff_improved, color=C['improved'], lw=2.5, marker='s', ms=7,
        linestyle='--', label='Amélioré', zorder=3)
ax.set_ylim(0, 105)
style_ax(ax, ' Efficacité du Pruning (%)',
         xlabel='Niveau k', ylabel='% candidats élagués')
ax.legend(fontsize=8, facecolor=C['panel'])
ax.set_xticks(levels)

# ── 9. Radar chart des performances ──────────────────────────────────────────
ax = fig.add_subplot(gs[2, 2], polar=True)
categories = ['Vitesse', 'Pruning', 'Mémoire', 'Itemsets', 'Règles']
N_cat = len(categories)

# Normaliser chaque dimension (1.0 = meilleur)
def norm(val_c, val_i, higher_better=True):
    if val_c == 0 and val_i == 0: return 0.5, 0.5
    total = val_c + val_i
    if higher_better:
        return val_i/total, val_c/total   # amélioré d'abord
    else:
        return val_c/total, val_i/total

s1,s2 = norm(t_classic, t_improved, higher_better=False)           # vitesse (moins=mieux)
p1,p2 = norm(sum(m_improved.pruned_per_level), sum(m_classic.pruned_per_level))  # pruning
m1,m2 = norm(m_classic_kb, m_improved_kb, higher_better=False)     # mémoire
it1,it2= norm(len(freq_improved), len(freq_classic))                 # itemsets
r1,r2 = norm(len(rules_improved), len(rules_classic))               # règles

vals_imp = [s1, p1, m1, it1, r1]
vals_cla = [s2, p2, m2, it2, r2]
# Fermer le cercle
vals_imp += [vals_imp[0]]; vals_cla += [vals_cla[0]]

angles = [n/float(N_cat)*2*np.pi for n in range(N_cat)]
angles += angles[:1]

ax.plot(angles, vals_imp, color=C['improved'], lw=2.5, zorder=3)
ax.fill(angles, vals_imp, color=C['improved'], alpha=0.25)
ax.plot(angles, vals_cla, color=C['classic'], lw=2.5, zorder=3)
ax.fill(angles, vals_cla, color=C['classic'], alpha=0.25)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=9, color=C['text'])
ax.set_facecolor(C['panel'])
ax.set_title(' Radar — Score relatif\n(plus grand = meilleur)',
             fontsize=10, fontweight='bold', color=C['text'], pad=20)
ax.grid(color=C['border'], alpha=0.5)
ax.tick_params(colors=C['sub'])
ax.spines['polar'].set_color(C['border'])

# ── 10. Distribution Support (FP itemsets) ───────────────────────────────────
ax = fig.add_subplot(gs[3, 0])
sup_c = list(freq_classic.values())
sup_i = list(freq_improved.values())
ax.hist(sup_c, bins=20, color=C['classic'], alpha=0.6, label='Classique',
        edgecolor='none', zorder=3)
ax.hist(sup_i, bins=20, color=C['improved'], alpha=0.6, label='Amélioré',
        edgecolor='none', zorder=3)
style_ax(ax, '📊 Distribution du Support',
         xlabel='Support', ylabel='Fréquence')
ax.legend(fontsize=8, facecolor=C['panel'])

# ── 11. Top règles : Lift comparé ─────────────────────────────────────────────
ax = fig.add_subplot(gs[3, 1:])
top_c = rules_classic.head(10)
top_i = rules_improved.head(10)
# Créer un union des règles
all_rule_labels = list(dict.fromkeys(
    [f"{r['antecedent']} → {r['consequent']}" for _, r in top_i.iterrows()] +
    [f"{r['antecedent']} → {r['consequent']}" for _, r in top_c.iterrows()]
))[:12]

lift_c_vals = []
lift_i_vals = []
for label in all_rule_labels:
    ant, con = label.split(' → ')
    rc = rules_classic[(rules_classic['antecedent']==ant)&(rules_classic['consequent']==con)]
    ri = rules_improved[(rules_improved['antecedent']==ant)&(rules_improved['consequent']==con)]
    lift_c_vals.append(rc['lift'].values[0] if len(rc)>0 else 0)
    lift_i_vals.append(ri['lift'].values[0] if len(ri)>0 else 0)

x = np.arange(len(all_rule_labels)); w = 0.38
ax.bar(x - w/2, lift_c_vals, w, color=C['classic'],
       label='Classique', edgecolor='none', zorder=3)
ax.bar(x + w/2, lift_i_vals, w, color=C['improved'],
       label='Amélioré', edgecolor='none', zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(all_rule_labels, rotation=35, ha='right', fontsize=7.5)
ax.axhline(1.0, color=C['gold'], ls='--', lw=1.5, alpha=0.8, label='Lift=1')
style_ax(ax, ' Comparaison Lift — Top règles Classique vs Amélioré',
         ylabel='Lift')
ax.legend(fontsize=9, facecolor=C['panel'])

# ── 12. Graphe réseau des règles (Amélioré) ───────────────────────────────────
ax = fig.add_subplot(gs[4, :])
top_rules_graph = rules_improved.head(22)
G = nx.DiGraph()
for _, r in top_rules_graph.iterrows():
    G.add_edge(r['antecedent'], r['consequent'],
               weight=r['lift'], conf=r['confidence'])

pos = nx.spring_layout(G, seed=42, k=2.8)
degrees = dict(G.degree())
max_deg = max(degrees.values()) if degrees else 1

# Colorer les nœuds selon leur degré
node_colors = [plt.cm.plasma(degrees[n]/max_deg) for n in G.nodes()]
node_sizes  = [900 + 350*degrees[n] for n in G.nodes()]
edge_weights = [G[u][v]['weight'] for u,v in G.edges()]
max_ew = max(edge_weights) if edge_weights else 1

nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                       node_size=node_sizes, alpha=0.92)
nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                        font_color='black', font_weight='bold')
nx.draw_networkx_edges(G, pos, ax=ax,
                       width=[1 + 4*(w/max_ew) for w in edge_weights],
                       edge_color=[plt.cm.YlOrRd(w/max_ew) for w in edge_weights],
                       arrows=True, arrowsize=20,
                       connectionstyle='arc3,rad=0.12', alpha=0.85)
ax.set_title(
    ' Graphe des Règles — Apriori Amélioré  |  Épaisseur = Lift  |  Couleur nœud = Degré de connexion',
    fontsize=13, fontweight='bold', color=C['text'], pad=14)
ax.set_facecolor(C['panel']); ax.axis('off')

sm_node = plt.cm.ScalarMappable(cmap='plasma')
sm_node.set_array([])
sm_edge = plt.cm.ScalarMappable(cmap='YlOrRd')
sm_edge.set_array([])

lgd2 = [mpatches.Patch(facecolor=plt.cm.plasma(0.1), label='Peu connecté'),
        mpatches.Patch(facecolor=plt.cm.plasma(0.9), label='Très connecté'),
        mpatches.Patch(facecolor=plt.cm.YlOrRd(0.1), label='Lift faible (bord)'),
        mpatches.Patch(facecolor=plt.cm.YlOrRd(0.9), label='Lift fort (bord)')]
ax.legend(handles=lgd2, loc='lower right', facecolor=C['panel'],
          edgecolor=C['border'], fontsize=9)

# ══════════════════════════════════════════════════════════════════════════════
#  SAUVEGARDE
# ══════════════════════════════════════════════════════════════════════════════
out = 'apriori_classic_vs_improved.png'
plt.savefig(out, dpi=150, bbox_inches='tight',
            facecolor=C['bg'], edgecolor='none')
print(f"\nFigure sauvegardée : {out}")

# ══════════════════════════════════════════════════════════════════════════════
#  RÉSUMÉ CONSOLE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("   RÉSUMÉ COMPARATIF — APRIORI CLASSIQUE vs AMÉLIORÉ")
print("═"*65)
print(f"  {'Métrique':<35} {'Classique':>12} {'Amélioré':>12}")
print("  " + "─"*60)
print(f"  {'Temps moyen (s)':<35} {t_classic:>12.4f} {t_improved:>12.4f}")
print(f"  {'Accélération':<35} {'—':>12} {speedup:>11.2f}×")
print(f"  {'Mémoire (KB)':<35} {m_classic_kb:>12.0f} {m_improved_kb:>12.0f}")
print(f"  {'Réduction mémoire':<35} {'—':>12} {saving:>10.1f}%")
print(f"  {'Itemsets fréquents':<35} {len(freq_classic):>12} {len(freq_improved):>12}")
print(f"  {'Règles générées':<35} {len(rules_classic):>12} {len(rules_improved):>12}")
tot_cand_c = sum(m_classic.candidates_per_level)
tot_cand_i = sum(m_improved.candidates_per_level)
print(f"  {'Total candidats générés':<35} {tot_cand_c:>12} {tot_cand_i:>12}")
tot_pr_c = sum(m_classic.pruned_per_level)
tot_pr_i = sum(m_improved.pruned_per_level)
print(f"  {'Total candidats élagués':<35} {tot_pr_c:>12} {tot_pr_i:>12}")
print(f"  {'Total scans BD':<35} {sum(m_classic.db_scans):>12} {sum(m_improved.db_scans):>12}")
print("═"*65)
print("\n  TOP 5 RÈGLES — APRIORI AMÉLIORÉ")
print(f"  {'Règle':<38} {'Lift':>6} {'Conf':>6} {'Supp':>6}")
print("  " + "─"*58)
for _, r in rules_improved.head(5).iterrows():
    rule = f"{r['antecedent']} → {r['consequent']}"
    print(f"  {rule:<38} {r['lift']:>6.2f} {r['confidence']:>6.2f} {r['support']:>6.3f}")
print("═"*65)
import cv2
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import itertools
import time

# =========================
# Helper pour dessiner des graphiques avec OpenCV
# =========================
def draw_bar_chart(title, labels, values, colors, size=(800,600), show_values=True):
    """
    Dessine un graphique à barres avec OpenCV
    labels: noms des catégories
    values: valeurs correspondantes
    colors: liste de BGR tuples
    """
    width, height = size
    img = np.zeros((height, width, 3), dtype=np.uint8) + 30  # fond gris foncé
    margin = 80
    max_val = max(values) * 1.1

    n = len(values)
    bar_width = (width - 2*margin) // n - 20

    for i, val in enumerate(values):
        x1 = margin + i*(bar_width + 20)
        y1 = int(height - margin - (val/max_val)*(height-2*margin))
        x2 = x1 + bar_width
        y2 = height - margin
        cv2.rectangle(img, (x1, y1), (x2, y2), colors[i], -1)
        if show_values:
            cv2.putText(img, f"{val:.2f}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        # label
        cv2.putText(img, labels[i], (x1, height-margin+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.putText(img, title, (width//4, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    return img

def draw_line_chart(title, x_labels, series_dict, size=(800,600)):
    """
    series_dict: {'label': (values, color BGR)}
    """
    width, height = size
    img = np.zeros((height, width, 3), dtype=np.uint8) + 30
    margin = 80
    n = len(x_labels)
    max_val = max(max(values[0]) for values in series_dict.values()) * 1.1

    for label, (values, color) in series_dict.items():
        pts = []
        for i, val in enumerate(values):
            x = margin + i*((width - 2*margin)//(n-1))
            y = int(height - margin - (val/max_val)*(height-2*margin))
            pts.append((x,y))
        for i in range(1, len(pts)):
            cv2.line(img, pts[i-1], pts[i], color, 2)
        # draw points
        for x,y in pts:
            cv2.circle(img, (x,y), 5, color, -1)
        cv2.putText(img, label, (pts[-1][0]+5, pts[-1][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # labels x
    for i, xl in enumerate(x_labels):
        x = margin + i*((width - 2*margin)//(n-1))
        cv2.putText(img, xl, (x-10, height-margin+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    # titre
    cv2.putText(img, title, (width//4, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    return img

# =========================
# Charger et préparer les données
# =========================
data = pd.read_csv('BreadBasket.csv')
data.columns = data.columns.str.strip()
data['Item'] = data['Item'].str.strip().str.title()
data = data[data['Item'] != 'None']
transactions_raw = data.groupby('Transaction')['Item'].apply(list)
transactions = [list(set(t)) for t in transactions_raw]
N = len(transactions)
print(f"{N} transactions, {data['Item'].nunique()} produits uniques")

# =========================
# Metrics helper
# =========================
class Metrics:
    def __init__(self):
        self.candidates_per_level   = []
        self.pruned_per_level       = []
        self.freq_itemsets_per_level= []
        self.db_scans               = []
        self.time_per_level         = []

# =========================
# Apriori classique
# =========================
def apriori_classic(transactions, min_support, metrics: Metrics):
    n = len(transactions)
    min_count = int(min_support * n)
    all_freq = {}
    # k=1
    counts = defaultdict(int)
    scans = 0
    for t in transactions:
        for item in t:
            counts[frozenset([item])] += 1
            scans += 1
    freq1 = {k:v for k,v in counts.items() if v>=min_count}
    metrics.candidates_per_level.append(len(counts))
    metrics.pruned_per_level.append(len(counts)-len(freq1))
    metrics.freq_itemsets_per_level.append(len(freq1))
    metrics.db_scans.append(scans)
    metrics.time_per_level.append(0.0)
    all_freq.update(freq1)

    current = freq1
    k=2
    while current:
        candidates = set()
        curr_list = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i+1,len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u)==k: candidates.add(u)
        counts = defaultdict(int)
        scans=0
        for t in transactions:
            t_set = frozenset(t)
            for c in candidates:
                scans+=1
                if c.issubset(t_set): counts[c]+=1
        freq_k = {c:v for c,v in counts.items() if v>=min_count}
        metrics.candidates_per_level.append(len(candidates))
        metrics.pruned_per_level.append(len(candidates)-len(freq_k))
        metrics.freq_itemsets_per_level.append(len(freq_k))
        metrics.db_scans.append(scans)
        metrics.time_per_level.append(0.0)
        all_freq.update(freq_k)
        current = freq_k
        k+=1
    return {k:v/n for k,v in all_freq.items()}

# =========================
# Apriori amélioré (simplifié)
# =========================
def apriori_improved(transactions, min_support, metrics: Metrics):
    n = len(transactions)
    min_count = int(min_support * n)
    all_freq = {}

    item_freq = Counter(item for t in transactions for item in t)
    freq_items_sorted = [i for i,cnt in item_freq.most_common() if cnt>=min_count]
    item_rank = {item:i for i,item in enumerate(freq_items_sorted)}

    # k=1
    freq1 = {frozenset([item]): item_freq[item] for item in freq_items_sorted}
    metrics.candidates_per_level.append(len(freq_items_sorted))
    metrics.pruned_per_level.append(0)
    metrics.freq_itemsets_per_level.append(len(freq1))
    metrics.db_scans.append(sum(item_freq[i] for i in freq_items_sorted))
    metrics.time_per_level.append(0.0)
    all_freq.update(freq1)

    active_trans = []
    for t in transactions:
        filtered = sorted([i for i in t if i in item_rank], key=lambda x: item_rank[x])
        if len(filtered)>=2:
            active_trans.append(filtered)

    current = freq1
    freq_set = set(freq1.keys())
    k=2
    while current:
        candidates_raw = set()
        curr_list = list(current.keys())
        for i in range(len(curr_list)):
            for j in range(i+1,len(curr_list)):
                u = curr_list[i]|curr_list[j]
                if len(u)==k: candidates_raw.add(u)
        candidates=[]
        pruned_before=0
        for c in candidates_raw:
            if all(frozenset(sub) in freq_set for sub in itertools.combinations(c,k-1)):
                candidates.append(c)
            else:
                pruned_before+=1
        if not candidates: break

        counts=defaultdict(int)
        scans=0
        new_active=[]
        for t in active_trans:
            t_set=frozenset(t)
            matched=False
            for c in candidates:
                scans+=1
                if c.issubset(t_set):
                    counts[c]+=1
                    matched=True
            if matched or len(t)>=k+1: new_active.append(t)
        active_trans=new_active

        freq_k={c:v for c,v in counts.items() if v>=min_count}
        freq_set.update(freq_k.keys())

        total_pruned = pruned_before + (len(candidates)-len(freq_k))
        metrics.candidates_per_level.append(len(candidates_raw))
        metrics.pruned_per_level.append(total_pruned)
        metrics.freq_itemsets_per_level.append(len(freq_k))
        metrics.db_scans.append(scans)
        metrics.time_per_level.append(0.0)
        all_freq.update(freq_k)
        current=freq_k
        k+=1
    return {k:v/n for k,v in all_freq.items()}

# =========================
# Exécution
# =========================
MIN_SUPPORT=0.01
m_classic = Metrics()
m_improved = Metrics()
freq_classic = apriori_classic(transactions, MIN_SUPPORT, m_classic)
freq_improved = apriori_improved(transactions, MIN_SUPPORT, m_improved)

# =========================
# Créer les diagrammes OpenCV
# =========================
colors_classic = [(0,0,255)]*len(m_classic.candidates_per_level)
colors_improved= [(255,255,0)]*len(m_improved.candidates_per_level)
labels = [f'k={i+1}' for i in range(len(m_classic.candidates_per_level))]

bar_candidates = draw_bar_chart('Candidats générés', labels,
                                m_classic.candidates_per_level, colors_classic)
bar_freq = draw_bar_chart('Itemsets fréquents', labels,
                         m_classic.freq_itemsets_per_level, colors_classic)
line_db_scans = draw_line_chart('DB Scans', labels,
                                {'Classique': (m_classic.db_scans, (0,0,255)),
                                 'Amélioré': (m_improved.db_scans, (255,255,0))})
line_pruned = draw_line_chart('Candidats élagués', labels,
                              {'Classique': (m_classic.pruned_per_level, (0,0,255)),
                               'Amélioré': (m_improved.pruned_per_level, (255,255,0))})

# =========================
# Affichage OpenCV
# =========================
cv2.imshow('Bar Candidats', bar_candidates)
cv2.imshow('Bar Itemsets', bar_freq)
cv2.imshow('Line DB Scans', line_db_scans)
cv2.imshow('Line Pruned', line_pruned)
cv2.waitKey(0)
cv2.destroyAllWindows()
import cv2
import numpy as np

# 🔹 Créer image
img = np.ones((600, 900, 3), dtype=np.uint8) * 255

# 🔹 Données automatiques (issues de ton code)
labels = ['Temps (s)', 'Mémoire (KB)', 'Candidats', 'Scans BD']
classic_vals = [
    t_classic,
    m_classic_kb,
    sum(m_classic.candidates_per_level),
    sum(m_classic.db_scans)
]

improved_vals = [
    t_improved,
    m_improved_kb,
    sum(m_improved.candidates_per_level),
    sum(m_improved.db_scans)
]

# 🔹 Normalisation (pour affichage correct)
max_val = max(classic_vals + improved_vals)

# 🔹 Paramètres graphique
bar_width = 60
space = 100
start_x = 100
base_y = 500

# 🔹 Dessiner barres
for i in range(len(labels)):
    # Normaliser hauteur
    h1 = int((classic_vals[i] / max_val) * 300)
    h2 = int((improved_vals[i] / max_val) * 300)

    x1 = start_x + i * space * 2
    x2 = x1 + bar_width + 20

    # Classique (rouge)
    cv2.rectangle(img, (x1, base_y - h1), (x1 + bar_width, base_y), (0,0,255), -1)

    # Amélioré (jaune)
    cv2.rectangle(img, (x2, base_y - h2), (x2 + bar_width, base_y), (0,255,255), -1)

    # Labels
    cv2.putText(img, labels[i], (x1-10, base_y + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

# 🔹 Titre
cv2.putText(img, "Comparaison Apriori", (250, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)

# 🔹 Légende
cv2.putText(img, "Classique", (650, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
cv2.putText(img, "Ameliore", (650, 140),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

# 🔹 Affichage
cv2.imshow("Diagramme Automatique Apriori", img)
cv2.waitKey(0)
cv2.destroyAllWindows() 
