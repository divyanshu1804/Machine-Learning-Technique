# VOLUME 4 — WEEK 3
## K-Means & Kernel K-Means

> **⚠️ PRIORITY: ⭐ (insurance only).** K-Means appeared **0 times** in 110 PYQ
> questions. Budget **30 minutes**. Read for MCQ-level facts, not deep drilling.
> Two things here *do* transfer: (a) the **k vs bias/variance** intuition which
> mirrors KNN (Week 7), and (b) the **Kernel trick** reuse.

---

## 1. WHY THIS TOPIC EXISTS

Tumhare paas 10,000 customers ka data hai. Koi label nahi. Tum jaanna chahte ho:
**"Kitne types ke customers hain, aur kaun kis type mein hai?"**

Yeh **clustering** hai — unsupervised learning ka classic problem.

**K-Means** sabse simple aur sabse popular clustering algorithm hai.

| Use case | What clusters mean |
|---|---|
| Customer segmentation | "budget buyers", "premium buyers", "occasional" |
| Image compression | reduce 16M colours to 16 colours (each = a cluster centre) |
| Document grouping | topics |
| Anomaly detection | points far from every centre |
| Vector quantization | replace each point by its centre |

---

## 2. SIMPLE INTUITION

Ek room mein 100 log khade hain. Tumhe **3 groups** banane hain.

**K-Means ka tareeka:**
1. Randomly 3 jagah pe "flags" gaad do (initial centres)
2. Har banda apne **nearest flag** ke paas chala jaaye
3. Har flag apne group ke **center** pe shift ho jaaye
4. Repeat 2–3 jab tak koi hile nahi

Bas. Yehi poora algorithm hai.

```
   ITERATION 1              ITERATION 2             CONVERGED
   ●  ●    ▲                ●  ●                    ●  ●
    ● ●   ●  ●               ●▲●   ●  ●              ▲
   ●   ●    ●               ●   ●   ▲                ● ●    ●  ●
       ▲                                                     ▲
     ●    ●   ●               ●    ●   ●              ●    ●   ●
       ●  ●  ●                  ● ▲●  ●                 ● ● ●
      ▲                                                  ▲

  ▲ = centre (randomly placed)  → centres move toward their points → stable
```

---

## 3. REAL-LIFE ANALOGY

### 🍕 The Pizza Shop Analogy (best one)
Sheher mein 3 pizza shops kholni hain, taaki har customer ka **travel distance minimum** ho.

1. Randomly 3 jagah shop kholo
2. Har customer nearest shop pe jaayega (**assignment step**)
3. Har shop apne customers ke **center of mass** pe shift ho jaaye (**update step**)
4. Repeat

Yehi K-Means hai. Objective: **total squared travel distance minimise karna.**

### 🏫 The Class Monitor Analogy
Class ko 3 groups mein baantna hai. Pehle 3 random monitors chuno. Har student
nearest monitor ke saath baithe. Phir har group apne "average seat" pe monitor
shift kare.

---

## 4. THE OBJECTIVE FUNCTION

$$\boxed{J = \sum_{k=1}^{K}\sum_{x_i \in C_k}\|x_i - \mu_k\|^2}$$

| Symbol | Meaning |
|---|---|
| $K$ | number of clusters (a **hyperparameter**, you choose it) |
| $C_k$ | the set of points assigned to cluster $k$ |
| $\mu_k$ | the centroid (mean) of cluster $k$ |
| $\|x_i-\mu_k\|^2$ | squared Euclidean distance |
| $J$ | **within-cluster sum of squares (WCSS)**, also called *distortion* or *inertia* |

**Goal:** minimise $J$ over both the assignments **and** the centres.

---

## 5. LLOYD'S ALGORITHM (the standard K-Means)

```
┌─────────────────────────────────────────────────────────────────┐
│  INPUT: x₁..x_n ,  K                                            │
├─────────────────────────────────────────────────────────────────┤
│  STEP 0: INITIALISE                                             │
│      pick K initial centres μ₁..μ_K                             │
│      (randomly, or with K-Means++)                              │
│                                                                 │
│  REPEAT until nothing changes:                                  │
│                                                                 │
│    STEP 1: ASSIGNMENT (E-step-like)                             │
│        for each point xᵢ:                                       │
│            zᵢ = argmin_k ‖xᵢ − μ_k‖²                            │
│        (assign each point to its NEAREST centre)                │
│                                                                 │
│    STEP 2: UPDATE (M-step-like)                                 │
│        for each cluster k:                                      │
│            μ_k = (1/|C_k|) Σ_{xᵢ ∈ C_k} xᵢ                      │
│        (move each centre to the MEAN of its points)             │
│                                                                 │
│  OUTPUT: assignments z and centres μ                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 6. WHY IT CONVERGES — THE PROOF (simple and worth knowing)

**Claim.** $J$ decreases (or stays equal) at every step, and K-Means terminates in
finitely many iterations.

**Step 1 decreases $J$.** Each point moves to its *nearest* centre. For each $i$,
$\|x_i - \mu_{z_i^{new}}\|^2 \le \|x_i - \mu_{z_i^{old}}\|^2$ by definition of argmin.
Summing, $J$ cannot increase. ✅

**Step 2 decreases $J$.** For a fixed cluster $C_k$, minimise $f(\mu) = \sum_{x\in C_k}\|x-\mu\|^2$:
$$\frac{df}{d\mu} = \sum_{x\in C_k} -2(x - \mu) = 0 \;\Longrightarrow\; \mu = \frac{1}{|C_k|}\sum_{x\in C_k}x$$
**The mean is provably the minimiser.** So Step 2 also cannot increase $J$. ✅

**Termination.** There are finitely many possible assignments ($K^n$). $J$ never
increases and each *change* strictly decreases it. So no assignment can repeat ⇒
the algorithm must stop. ∎

| ⚠️ **CRITICAL CAVEAT (classic MCQ)** |
|---|
| K-Means converges to a **LOCAL** minimum, **NOT** the global minimum. Different initialisations give different answers. |
| **Why:** the joint optimisation over discrete assignments + continuous centres is NP-hard. Lloyd's is a greedy heuristic. |
| **Fix in practice:** run it 10–20 times with different seeds and keep the run with the lowest $J$. |

---

## 7. WHY THE MEAN? (a small derivation the professor might ask)

Minimise $f(\mu) = \sum_{i=1}^{m}\|x_i - \mu\|^2$.

$$\frac{\partial f}{\partial\mu} = \sum_{i=1}^m 2(\mu - x_i) = 2m\mu - 2\sum x_i = 0$$
$$\mu = \frac1m\sum_i x_i \quad\text{= the mean} \;\blacksquare$$

**Key insight:** the **squared** Euclidean distance is what makes the mean optimal.
- Squared L2 distance → the **mean** is optimal → **K-Means**
- L1 (Manhattan) distance → the **median** is optimal → **K-Medians**
- Restricted to actual data points → **K-Medoids** (robust to outliers)

---

## 8. WORKED NUMERICAL — FULL K-MEANS BY HAND

**Problem.** Points: $A(1,1), B(2,1), C(4,3), D(5,4)$. $K=2$. Initial centres $\mu_1 = A = (1,1)$, $\mu_2 = B = (2,1)$.

### Iteration 1 — Assignment

| Point | $d^2$ to $\mu_1(1,1)$ | $d^2$ to $\mu_2(2,1)$ | Assign |
|---|---|---|---|
| A(1,1) | 0 | 1 | **C1** |
| B(2,1) | 1 | 0 | **C2** |
| C(4,3) | $9+4=13$ | $4+4=8$ | **C2** |
| D(5,4) | $16+9=25$ | $9+9=18$ | **C2** |

$C_1 = \{A\}$, $C_2 = \{B, C, D\}$

### Iteration 1 — Update
$\mu_1 = (1,1)$
$\mu_2 = \left(\frac{2+4+5}{3}, \frac{1+3+4}{3}\right) = \left(\frac{11}{3}, \frac83\right) = (3.67, 2.67)$

### Iteration 2 — Assignment

| Point | $d^2$ to $(1,1)$ | $d^2$ to $(3.67,2.67)$ | Assign |
|---|---|---|---|
| A(1,1) | 0 | $7.13+2.79 = 9.92$ | **C1** |
| B(2,1) | 1 | $2.79+2.79 = 5.58$ | **C1** ← changed! |
| C(4,3) | 13 | $0.11+0.11 = 0.22$ | **C2** |
| D(5,4) | 25 | $1.77+1.77 = 3.54$ | **C2** |

$C_1 = \{A,B\}$, $C_2 = \{C,D\}$

### Iteration 2 — Update
$\mu_1 = (1.5, 1)$, $\mu_2 = (4.5, 3.5)$

### Iteration 3 — Assignment

| Point | $d^2$ to $(1.5,1)$ | $d^2$ to $(4.5,3.5)$ | Assign |
|---|---|---|---|
| A | 0.25 | 18.5 | C1 |
| B | 0.25 | 12.5 | C1 |
| C | 10.25 | 0.5 | C2 |
| D | 21.25 | 0.5 | C2 |

**No change ⇒ CONVERGED.** ✅

**Final:** $C_1 = \{A,B\}$ with $\mu_1 = (1.5,1)$; $C_2 = \{C,D\}$ with $\mu_2 = (4.5,3.5)$

**Final objective:**
$$J = 0.25 + 0.25 + 0.5 + 0.5 = 1.5$$

> **⚡ EXAM SHORTCUT:** always use **squared** distances — never take square roots.
> Ranking is identical and you save enormous time.

---

## 9. CHOOSING K — THE ELBOW METHOD

```
   J (WCSS)
    │ ●
    │
    │    ●
    │
    │        ●
    │            ● ← "ELBOW" — after this, adding clusters barely helps
    │                ●   ●   ●   ●
    └────────────────────────────────► K
      1   2   3   4   5   6   7   8

   Pick K at the elbow.  Here: K = 4
```

| ⚠️ **KEY FACT (very common MCQ)** |
|---|
| $J$ is **monotonically non-increasing** in $K$. At $K = n$, $J = 0$ (every point is its own centre). **So you can NEVER choose $K$ by minimising $J$** — you'd always get $K=n$. |
| That's exactly why the *elbow* (a change in slope) is used rather than the minimum. |

**Other methods:** silhouette score, gap statistic, BIC/AIC (for GMM).

---

## 10. K-MEANS++ INITIALISATION

Random initialisation can be terrible (two centres landing inside the same true cluster).

```
K-MEANS++ ALGORITHM
  1. Pick the first centre uniformly at random from the data
  2. For each remaining centre:
       compute D(x) = distance from x to the NEAREST chosen centre
       pick the next centre with probability ∝ D(x)²
  3. Then run standard Lloyd's
```

**Intuition:** spread the initial centres out. Points far from all current centres
are much more likely to be picked.

**Guarantee:** K-Means++ gives an expected $O(\log K)$ approximation to the optimal $J$.

---

## 11. ASSUMPTIONS

| # | Assumption | If violated |
|---|---|---|
| 1 | Clusters are roughly **spherical** | elongated clusters get split incorrectly |
| 2 | Clusters have **similar sizes** | large clusters "steal" points from small ones |
| 3 | Clusters have **similar densities** | dense clusters get over-split |
| 4 | **Euclidean distance** is meaningful | fails for categorical / high-dim data |
| 5 | $K$ is **known** | must be chosen externally |
| 6 | Every point belongs to **exactly one** cluster (hard assignment) | GMM allows soft assignments |

---

## 12. LIMITATIONS

1. **Local minima** — result depends on initialisation
2. **$K$ must be specified** in advance
3. **Only spherical clusters** — cannot find rings, moons, spirals
4. **Sensitive to outliers** (mean is not robust)
5. **Sensitive to feature scaling** — standardise first
6. **Hard assignment** — no notion of "this point is 60% cluster 1"
7. **Fails on non-convex clusters**

```
   WHERE K-MEANS FAILS                WHAT IT PRODUCES
   (two concentric rings)             (nonsense — cuts through both rings)

      ●●●●●                              ●●●●●
    ●●     ●●                          ▲▲     ●●
   ●  ○○○○  ●                         ▲  ○○|○○  ●
   ●  ○    ○ ●                        ▲  ○  |  ○ ●
   ●  ○○○○  ●                          ▲ ○○|○○  ●
    ●●     ●●                          ▲▲     ●●
      ●●●●●                              ●●●●●
                                        left half | right half
   Answer: use KERNEL K-MEANS
```

---

## 13. KERNEL K-MEANS

Same idea as Kernel PCA: run K-Means **in a feature space** where the clusters become
spherical.

### The problem
In feature space we'd compute $\|\phi(x_i) - \mu_k^\phi\|^2$ — but we can't compute
$\phi$, so we can't compute the centroid $\mu_k^\phi$ either!

### The trick
Expand the distance and express everything through kernels. With
$\mu_k^\phi = \frac{1}{|C_k|}\sum_{j\in C_k}\phi(x_j)$:

$$\|\phi(x_i) - \mu_k^\phi\|^2 = \underbrace{k(x_i,x_i)}_{\text{same for all }k} - \frac{2}{|C_k|}\sum_{j\in C_k}k(x_i,x_j) + \frac{1}{|C_k|^2}\sum_{j,l\in C_k}k(x_j,x_l)$$

**Everything is a kernel evaluation. No φ needed.** ✅

Since the first term $k(x_i,x_i)$ is the same for every $k$, it doesn't affect the
argmin — so for assignment you only need:

$$\boxed{z_i = \arg\min_k \left[-\frac{2}{|C_k|}\sum_{j\in C_k}k(x_i,x_j) + \frac{1}{|C_k|^2}\sum_{j,l\in C_k}k(x_j,x_l)\right]}$$

### Algorithm
```
1. Compute K (n×n)
2. Initialise assignments randomly
3. REPEAT:
     a. For each point i and cluster k, compute the distance above
     b. Assign i to the argmin cluster
     c. (No explicit centre update — the centre is IMPLICIT
         in the membership sets)
   UNTIL no assignment changes
```

> **⭐ THE KEY STRUCTURAL DIFFERENCE FROM K-MEANS:**
> In Kernel K-Means there is **no explicit centroid**. The centroid exists only
> implicitly, as an average of $\phi$'s. This is a favourite conceptual MCQ.

---

## 14. K-MEANS vs KERNEL K-MEANS — COMPARISON TABLE

| Aspect | K-Means | Kernel K-Means |
|---|---|---|
| Cluster shape | **Spherical / convex only** | **Arbitrary, non-convex** |
| Explicit centroid? | ✅ $\mu_k \in \mathbb{R}^d$ | ❌ implicit only |
| Distance | $\|x-\mu_k\|^2$ | expanded kernel expression |
| Needs the data at test time? | ❌ (just the centres) | ✅ **the whole training set** |
| Complexity per iteration | $O(nKd)$ | $O(n^2)$ |
| Memory | $O(Kd)$ | $O(n^2)$ for $K$ |
| Scales to large $n$? | ✅ yes | ❌ no |
| Hyperparameters | $K$ | $K$, kernel, kernel params |
| Interpretability | high (centres are real points in $\mathbb{R}^d$) | low |
| Linear kernel | — | **reduces exactly to K-Means** |

---

## 15. K-MEANS vs GMM (Week 4) — the comparison you'll need

| Aspect | K-Means | GMM |
|---|---|---|
| Assignment | **Hard** (0 or 1) | **Soft** (probabilities/responsibilities) |
| Cluster shape | spherical, equal size | **elliptical**, any covariance |
| Parameters | centres $\mu_k$ | $\mu_k$, $\Sigma_k$, mixing weights $\pi_k$ |
| Algorithm | Lloyd's | **EM** |
| Objective | minimise WCSS | maximise likelihood |
| Probabilistic? | ❌ | ✅ generative model |
| Speed | fast | slower |
| Relationship | **K-Means is the limiting case of GMM** with $\Sigma_k = \sigma^2I$ and $\sigma^2\to 0$ | |

> 🔑 **THE BIG CONNECTION:** K-Means is "hard EM". The assignment step ≈ E-step;
> the centre update ≈ M-step. **Same skeleton, hard vs soft assignments.**

---

## 16. EDGE CASES

| Case | What happens |
|---|---|
| $K = 1$ | One cluster; $\mu$ = global mean; $J$ = total variance × $n$ |
| $K = n$ | Each point is its own cluster; $J = 0$ |
| $K > n$ | Impossible — some clusters must be empty |
| **Empty cluster** during iteration | Standard fix: re-initialise that centre at the point furthest from its centre |
| All points identical | All centres collapse to that point; $J = 0$ |
| Two centres initialised identically | They stay identical forever — a degenerate run |
| Data has an outlier | The mean is dragged toward it; consider K-Medoids |

---

## 17. FLOWCHART

```
                ┌──────────────────────────┐
                │  K-Means question        │
                └────────────┬─────────────┘
                             ↓
                ┌────────────────────────────────┐
                │ What's asked?                  │
                └─┬─────────┬─────────┬──────────┘
     ┌────────────┘         │         └────────────┐
     ↓                      ↓                      ↓
┌─────────────┐    ┌──────────────────┐   ┌─────────────────┐
│ RUN ONE     │    │ FINAL OBJECTIVE  │   │ CONCEPTUAL      │
│ ITERATION   │    │ J                │   ├─────────────────┤
├─────────────┤    ├──────────────────┤   │ • local min ✓   │
│ 1. d² to    │    │ J = Σₖ Σ_{x∈Cₖ}  │   │ • K↑ ⇒ J↓ always│
│    each μ   │    │      ‖x − μₖ‖²   │   │ • spherical only│
│ 2. assign   │    │                  │   │ • hard assign   │
│    argmin   │    │ use SQUARED      │   │ • mean is       │
│ 3. μ = mean │    │ distances        │   │   optimal centre│
│    of group │    └──────────────────┘   │ • sensitive to  │
│ 4. repeat   │                           │   init + outlier│
└─────────────┘                           └─────────────────┘

   ⚡ ALWAYS use squared distance — never √
```

---

## 18. MEMORY TRICKS

### 🧠 "**A-U-A-U**" — Assign, Update, Assign, Update
The entire algorithm is just these two steps alternating.

### 🧠 "**Nearest flag, then move the flag**"
Assignment = go to your nearest flag. Update = flag moves to the group's centre.

### 🧠 "**MEAN for L2, MEDIAN for L1**"
Squared distance → mean is optimal (K-Means). Absolute distance → median (K-Medians).

### 🧠 "**K-Means = hard GMM**"
Hard assignment vs soft responsibility. Same skeleton.

### 🧠 "**J only goes DOWN**"
Both steps are guaranteed non-increasing. If your $J$ goes up, you made an arithmetic error.

### 🧠 "**Local, not global**"
The single most-tested conceptual fact about K-Means.

---

## 19. CONNECTIONS

### ← Previous
- **PCA (W1)**: often run PCA before K-Means to reduce dimensions and denoise
- **Kernel PCA (W2)**: Kernel K-Means uses the exact same kernel trick

### → Future
- **GMM / EM (W4)**: K-Means is the hard-assignment limit of GMM; Lloyd's is hard EM
- **KNN (W7)** ⭐: **both use Euclidean distance and "nearest" logic**. Note the crucial
  contrast — KNN is **supervised** (uses labels), K-Means is **unsupervised**. This is
  a favourite confusion for MCQs. Both also share the "**$k$ ↑ ⇒ smoother/coarser**"
  intuition.
- **Vector quantization / compression**

---

## 20. INTERVIEW INSIGHTS

| Question | Answer |
|---|---|
| Does K-Means always converge? | Yes, to a **local** minimum, in finitely many steps. |
| Why can't we minimise $J$ over $K$? | $J$ decreases monotonically in $K$; you'd always pick $K = n$. |
| Why the mean? | It's the provable minimiser of the sum of squared distances. |
| K-Means vs KNN? | Completely different: K-Means = unsupervised clustering; KNN = supervised classification. Only the word "K" and Euclidean distance are shared. |
| Is K-Means deterministic? | No — depends on initialisation. Fix the seed or use K-Means++. |
| Complexity? | $O(nKd)$ per iteration. |
| How to handle categorical data? | K-Modes, or one-hot + a suitable distance. |
| Why standardise first? | Otherwise the large-scale feature dominates the Euclidean distance. |

---

## 21. TYPICAL IITM WORDING

| Phrase | Meaning |
|---|---|
| "within-cluster sum of squares" | $J$ |
| "distortion" / "inertia" | also $J$ |
| "perform one iteration of K-Means" | do Assignment then Update, **once** |
| "does K-Means find the global optimum?" | **No — local only** |
| "as K increases, J ___" | **decreases (non-increasing)** |
| "hard vs soft assignment" | K-Means vs GMM |
| "the centroid is not explicitly computed" | Kernel K-Means |

---

## 22. COMMON MISTAKES

| # | Mistake | Fix |
|---|---|---|
| 1 | Taking square roots of distances | Use $d^2$; the argmin is the same |
| 2 | Updating the centres **before** assigning all points | Assign **all**, then update **all** |
| 3 | Thinking K-Means finds the global optimum | It's a local optimum |
| 4 | Choosing $K$ by minimising $J$ | Always gives $K=n$; use the elbow |
| 5 | Confusing K-Means with KNN | Unsupervised vs supervised |
| 6 | Forgetting to standardise features | Scale dominates the distance |
| 7 | Expecting K-Means to find rings/moons | It can't — use Kernel K-Means |
| 8 | Thinking Kernel K-Means has explicit centroids | It doesn't |
| 9 | Reporting $J$ with unsquared distances | $J$ uses **squared** distances by definition |

---

## 23. SHORTCUTS

| Situation | Shortcut |
|---|---|
| Assignment step | Compare $d^2$; skip the square root |
| 1-D data | Just compare $\|x - \mu\|$ on the number line; midpoint decides |
| "Will it converge?" | Yes, always — $J$ is non-increasing and there are finitely many states |
| "Compute $J$" | Sum the squared distances from each point to **its own** centre |
| Symmetric data | Centres usually land at obvious symmetry points — sanity-check |
| One iteration only | Don't run to convergence unless asked |
| Kernel K-Means distance | Drop the $k(x_i,x_i)$ term — it's constant across clusters |

---

## 24. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║                 K-MEANS — EVERYTHING ON ONE PAGE                 ║
╠══════════════════════════════════════════════════════════════════╣
║ OBJECTIVE:  J = Σₖ Σ_{xᵢ∈Cₖ} ‖xᵢ − μₖ‖²   (WCSS / distortion)    ║
║                                                                  ║
║ LLOYD'S ALGORITHM                                                ║
║   0. initialise K centres (random or K-Means++)                  ║
║   1. ASSIGN:  zᵢ = argmin_k ‖xᵢ − μₖ‖²                           ║
║   2. UPDATE:  μₖ = mean of the points in Cₖ                      ║
║   3. repeat 1-2 until assignments stop changing                  ║
║                                                                  ║
║ FACTS THAT ARE ALWAYS TESTED                                     ║
║   • Converges — but to a LOCAL minimum only                      ║
║   • J is NON-INCREASING at every step                            ║
║   • J decreases monotonically as K increases; J(K=n) = 0         ║
║     ⇒ never choose K by minimising J — use the ELBOW             ║
║   • The MEAN is the provable optimal centre (for squared L2)     ║
║   • Spherical clusters only; sensitive to init, scale, outliers  ║
║   • HARD assignment (GMM is soft)                                ║
║   • Unsupervised (KNN is supervised — don't confuse!)            ║
║                                                                  ║
║ KERNEL K-MEANS                                                   ║
║   ‖φ(xᵢ) − μₖ^φ‖² = k(xᵢ,xᵢ) − (2/|Cₖ|)Σ_{j∈Cₖ}k(xᵢ,xⱼ)          ║
║                     + (1/|Cₖ|²)Σ_{j,l∈Cₖ}k(xⱼ,x_l)               ║
║   • NO explicit centroid                                         ║
║   • handles non-convex clusters                                  ║
║   • O(n²), must store all data                                   ║
║   • linear kernel ⇒ ordinary K-Means                             ║
║                                                                  ║
║ RELATIONSHIPS                                                    ║
║   K-Means  = hard-assignment limit of GMM (Σ = σ²I, σ²→0)        ║
║   Lloyd's  = hard EM                                             ║
║   L2 → mean (K-Means) ;  L1 → median (K-Medians)                 ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 25. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** Points $1, 2, 9, 10$ on a line. $K=2$, initial centres $\mu_1=1$, $\mu_2=10$. One iteration?
> Assign: 1→C1(d=0), 2→C1(d=1 vs 8), 9→C2(d=8 vs 1), 10→C2.
> Update: $\mu_1 = 1.5$, $\mu_2 = 9.5$. **Converged.** *45 sec.*

**Q2.** For Q1, compute the final $J$.
> $J = 0.25 + 0.25 + 0.25 + 0.25 = \mathbf{1.0}$

**Q3.** True/False: K-Means always finds the global minimum.
> **FALSE.** Local minimum only.

**Q4.** As $K$ increases from 1 to $n$, what happens to $J$?
> It **decreases monotonically** to 0.

**Q5.** Does K-Means use labels?
> **No.** It's unsupervised.

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** Points $(0,0),(0,2),(3,0),(3,2)$. $K=2$, initial $\mu_1=(0,0)$, $\mu_2=(3,2)$. Run to convergence.
> Iter 1 assign: $(0,0)$: $d^2 = 0$ vs $13$ → C1. $(0,2)$: $4$ vs $9$ → C1. $(3,0)$: $9$ vs $4$ → C2. $(3,2)$: $13$ vs $0$ → C2.
> Update: $\mu_1 = (0,1)$, $\mu_2 = (3,1)$.
> Iter 2: same assignment. **Converged.** $J = 1+1+1+1 = \mathbf{4}$.

**Q7.** Same points, initial $\mu_1 = (0,0)$, $\mu_2 = (0,2)$. What happens?
> $(3,0)$: $9$ vs $13$ → C1. $(3,2)$: $13$ vs $9$ → C2.
> $C_1 = \{(0,0),(3,0)\}$, $C_2 = \{(0,2),(3,2)\}$; $\mu_1 = (1.5,0)$, $\mu_2=(1.5,2)$; $J = 2.25\times4 = \mathbf{9}$.
> **Different initialisation ⇒ different (worse) local minimum.** This is the whole point.

**Q8.** Which cluster shapes can K-Means find?
> **Spherical / roughly convex, similar-sized** clusters only.

**Q9.** What's the complexity of one K-Means iteration?
> $O(nKd)$.

**Q10.** What is $J$ when $K = n$?
> **0** — each point is its own centre.

**Q11.** Why is the mean the optimal centre?
> $\frac{d}{d\mu}\sum\|x_i-\mu\|^2 = 0 \Rightarrow \mu = \bar x$.

**Q12.** MSQ: Which are true about K-Means?
> ✅ converges in finite steps · ✅ objective is non-increasing · ✅ needs $K$ in advance
> ❌ finds the global optimum · ❌ handles non-convex clusters

**Q13.** What happens if a cluster becomes empty?
> Re-initialise its centre — commonly at the point furthest from its current centre.

**Q14.** What does K-Means++ improve?
> The **initialisation** — it spreads initial centres out, giving better and more
> reliable local optima.

**Q15.** Standardisation: why?
> Euclidean distance is dominated by the largest-scale feature otherwise.

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** Can K-Means's objective ever increase during a run?
> **No.** Both steps are provably non-increasing. If it increased, you erred.

**Q17.** Two initial centres are placed at the same point. What happens?
> They remain identical forever (identical assignments, identical means) ⇒ effectively $K-1$ clusters.

**Q18.** How is K-Means related to GMM?
> K-Means is the limit of GMM with $\Sigma_k = \sigma^2 I$ as $\sigma^2 \to 0$: soft
> responsibilities become hard 0/1 assignments.

**Q19.** How is the Assignment step like the E-step of EM?
> Both compute cluster membership given the current parameters. E-step gives soft
> probabilities; Assignment gives hard 0/1.

**Q20.** Why does Kernel K-Means have no explicit centroid?
> Because $\mu_k^\phi = \frac{1}{|C_k|}\sum\phi(x_j)$ lives in a space we never
> construct. Only *distances* to it are computable, via kernels.

**Q21.** Concentric circles. K-Means with $K=2$ — result?
> It cuts the picture in half (e.g. left/right), completely ignoring the ring
> structure. **Use Kernel K-Means with an RBF kernel.**

**Q22.** K-Means vs KNN — biggest difference?
> **Supervision.** K-Means is unsupervised clustering; KNN is supervised
> classification/regression. The shared "K" is a coincidence of naming.

**Q23.** One extreme outlier. Effect?
> It drags its cluster's mean far away, often forming a nearly-singleton cluster.
> **K-Medoids** is the robust alternative.

**Q24.** Why is squared distance used and not plain distance?
> Because the **mean** is the minimiser of squared distance — that's what makes the
> update step have a closed form. With plain L1 distance you'd get the median instead.

**Q25.** In Kernel K-Means, why can you drop the $k(x_i,x_i)$ term when assigning?
> It's identical for every cluster $k$, so it doesn't change the argmin.

### LEVEL 4 — HARD (5)

**Q26.** Prove K-Means terminates in finitely many iterations.
> There are at most $K^n$ possible assignments. $J$ is a function of the assignment
> (given the optimal centres for it) and strictly decreases whenever the assignment
> changes. So no assignment can recur ⇒ finitely many changes ⇒ termination. ∎

**Q27.** Show that for fixed clusters, $J$ can be written as a sum of within-cluster
variances.
> $\sum_{x\in C_k}\|x-\mu_k\|^2 = |C_k|\cdot\text{Var}(C_k)$. So
> $J = \sum_k |C_k|\text{Var}(C_k)$ — a size-weighted sum of within-cluster variances.

**Q28.** Points $(0,0),(1,0),(0,1),(1,1),(5,5)$. $K=2$. What's the likely result and why is it bad?
> The outlier $(5,5)$ will pull one centre almost entirely to itself, giving clusters
> $\{4 \text{ square points}\}$ and $\{(5,5)\}$. Statistically defensible for the
> objective, but it "wastes" a cluster on a single outlier.

**Q29.** Total variance decomposition: relate $J$ to total variance.
> $\text{Total SS} = \text{Within-cluster SS}(J) + \text{Between-cluster SS}$.
> Total SS is fixed, so **minimising $J$ ⟺ maximising between-cluster separation.**

**Q30.** Kernel K-Means with a linear kernel on centred data — what do you get?
> Exactly ordinary K-Means. The linear kernel's feature map is the identity.

### LEVEL 5 — MIXED (10)

**Q31.** Would running PCA before K-Means help or hurt?
> Usually **help** (noise reduction, speed, distances become meaningful). Risk: PCA
> may discard the low-variance direction that separates clusters.

**Q32.** Compare K-Means, GMM, and Kernel K-Means in one table.
> | | K-Means | GMM | Kernel K-Means |
> |---|---|---|---|
> | Assignment | hard | soft | hard |
> | Shape | spherical | elliptical | arbitrary |
> | Algorithm | Lloyd's | EM | Lloyd's in feature space |
> | Explicit centre | ✅ | ✅ | ❌ |

**Q33.** MSQ: Which need the full training set at prediction time?
> ✅ Kernel K-Means · ✅ KNN · ✅ Kernel regression · ❌ K-Means (just the centres) · ❌ Naive Bayes

**Q34.** Both KNN and K-Means use Euclidean distance. Name the two biggest differences.
> (1) Supervision — KNN uses labels, K-Means doesn't. (2) What "$k$" means — in KNN
> it's the number of *neighbours*; in K-Means it's the number of *clusters*.

**Q35.** In both KNN and K-Means, increasing $k$ makes the result "coarser". Explain.
> KNN: more neighbours averaged ⇒ smoother boundary. K-Means: more clusters ⇒ actually
> **finer** partition. ⚠️ **The direction is OPPOSITE** — this is a classic trap. In
> KNN, big $k$ = simpler model. In K-Means, big $K$ = more complex model.

**Q36.** Elbow method: why not just take the minimum $J$?
> $J$ is monotone decreasing in $K$; the minimum is always at $K=n$, which is useless.

**Q37.** Is K-Means a generative model?
> **No.** It has no probability model. GMM is the generative counterpart.

**Q38.** How many parameters does K-Means learn?
> $K\cdot d$ (the centres). Assignments aren't parameters — they're derived.

**Q39.** How many parameters does a GMM with full covariances learn (Week 4)?
> $\underbrace{(K-1)}_{\pi} + \underbrace{Kd}_{\mu} + \underbrace{K\frac{d(d+1)}{2}}_{\Sigma}$
> *(Note the parallel with the Naive Bayes parameter-counting formula in Week 8.)*

**Q40.** One-sentence exam value of this volume?
> K-Means itself is ~0 marks, but the **"$k$ direction" intuition transfers to KNN
> (Week 7, 17 questions)** and the **kernel machinery transfers to kernel regression
> (8 questions)**.

---

## 26. PREDICTED IITM QUESTIONS

| # | Prediction | Difficulty | Confidence |
|---|---|---|---|
| 1 | Conceptual MCQ: K-Means converges to a local minimum | ⭐⭐ | 12% |
| 2 | Run one iteration on 4–5 points | ⭐⭐ | 10% |
| 3 | MSQ: true statements about K-Means | ⭐⭐ | 10% |
| 4 | K-Means vs GMM (hard vs soft) | ⭐⭐ | 8% |
| 5 | Compute $J$ | ⭐⭐ | 8% |
| 6 | Kernel K-Means: no explicit centroid | ⭐⭐⭐ | 5% |

**Overall probability K-Means appears: ~10%. Expected marks: 0–3.**

---

## 27. VOLUME 4 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why · motivation · intuition · analogy | §1–3 |
| Objective function + every variable | §4 |
| Full algorithm | §5 |
| Convergence proof | §6 |
| Why the mean (derivation) | §7 |
| Full worked numerical | §8 |
| Choosing K · elbow · K-Means++ | §9–10 |
| Assumptions · limitations · edge cases | §11–12, §16 |
| Kernel K-Means (full) | §13 |
| Comparison tables (K-Means vs Kernel, vs GMM) | §14–15 |
| Flowchart | §17 |
| Memory tricks | §18 |
| Connections | §19 |
| Interview insights | §20 |
| IITM wording · mistakes · shortcuts | §21–23 |
| One-page summary | §24 |
| Practice L1–L5 (40 Qs) | §25 |
| Predicted questions | §26 |

---

**→ Continue to VOLUME 5: Week 4 — MLE, Bayesian Estimation, GMM, EM**
