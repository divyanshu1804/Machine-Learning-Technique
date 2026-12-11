# VOLUME 2 — WEEK 1
## Introduction · Representation Learning · Principal Component Analysis (PCA)

> **⚠️ PRIORITY WARNING — read this first**
> In all 8 PYQ papers (110 questions), **PCA appeared ZERO times**. This volume is
> **insurance**, not core. Budget **45 minutes**, aim for MCQ-level mastery, and
> then go straight to Volumes 6–9 where the marks actually live.
> If your exam is 40 marks with no PCA, you lose nothing. If PCA *does* appear, it
> will be 1 conceptual MCQ or 1 small numerical — and this volume covers both.

---

## 1. WHY THIS TOPIC EXISTS

Socho tumhare paas ek dataset hai jisme **1000 features** hain — har student ke
1000 attributes. Problem kya hai?

1. **Storage** — 1000 numbers per student × 1 lakh students = huge
2. **Computation** — har algorithm slow ho jaata hai
3. **Visualization** — 1000-D ko dekh nahi sakte
4. **Curse of dimensionality** — jitne zyada dimensions, utna data "spread out"
   ho jaata hai aur distances meaningless ho jaate hain
5. **Redundancy** — bahut saare features basically same information de rahe hain
   (height in cm and height in inches — 2 features, 1 piece of information)

**PCA ka kaam:** 1000 features ko 10 features mein squeeze karo, **without losing
much information**.

---

## 2. REAL-WORLD MOTIVATION

| Application | What PCA does |
|---|---|
| **Face recognition (Eigenfaces)** | A 100×100 face image = 10,000 features. PCA reduces it to ~50 "eigenfaces". Recognition still works. |
| **Genomics** | 20,000 genes → 20 components that explain population structure |
| **Finance** | 500 stock prices → 3–5 factors ("market", "sector", "size") |
| **Image compression** | Keep top-k components, throw away the rest |
| **Noise removal** | Small-eigenvalue directions are usually noise — drop them |
| **Visualisation** | Project any dataset to 2-D and plot it |

---

## 3. SIMPLE INTUITION

Data ka ek **cloud** socho. Us cloud ki koi **shape** hoti hai — kisi direction mein
wo zyada faila hua hai, kisi mein kam.

```
        x₂
         |          ●
         |       ●  ●  ●
         |    ●  ●  ●  ●        ← the cloud is stretched along
         |  ●  ●  ●  ●             this diagonal direction
         | ●  ●  ●
         |●  ●
    ─────┼──────────────── x₁
```

PCA kehta hai: **"Us direction ko dhoondo jisme data sabse zyada faila hua hai."**
Wo direction = **first principal component (PC1)**.

Phir uske **perpendicular** direction mein jo sabse zyada spread hai = **PC2**.
And so on.

**Key idea: spread = variance = information.** Jis direction mein variance zyada,
wahan information zyada.

---

## 4. REAL-LIFE ANALOGY

### 🎥 The Shadow Analogy (best one)

Ek 3-D object hai — maan lo ek **pencil**. Tum uski **2-D shadow** wall pe daal rahe ho.

- Agar tum pencil ke **length ke along** light daalo → shadow ek **dot** ban jaayega. **Sab information gayi.** ❌
- Agar tum **perpendicular** se light daalo → shadow **poori pencil** dikhaayega. **Maximum information bachi.** ✅

**PCA = wo angle dhoondhna jisme shadow maximum information rakhe.**
Aur "maximum information" ka matlab hai "maximum spread/variance in the shadow".

### 📸 The Group Photo Analogy

50 log line mein khade hain. Tum photo kahan se lo?
- Line ke **saamne** se → sab dikhenge (max spread) ✅ ← this is PC1
- Line ke **end** se → sirf pehla banda dikhega, baaki chhupe ✅❌ ← worst direction

---

## 5. MATHEMATICAL INTUITION

### Step A: Projection

Ek unit vector $w$ (direction) pe point $x$ ka projection:

$$\text{projection length} = w^Tx$$

```
              x
             ╱|
            ╱ |
           ╱  |
    ──────●───┴──────→  w  (unit vector, ‖w‖=1)
          0   ↑
            w^T x   ← the projected coordinate (a scalar)
```

### Step B: Variance of the projections

Agar data **centred** hai (mean = 0), toh projections ka variance:

$$\text{Var} = \frac{1}{n}\sum_{i=1}^n (w^Tx_i)^2 = \frac{1}{n}\sum_i w^Tx_ix_i^Tw = w^T\underbrace{\left(\frac{1}{n}\sum_i x_ix_i^T\right)}_{C \;=\; \text{covariance matrix}}w$$

$$\boxed{\text{Var}(w) = w^TCw}$$

### Step C: The optimisation problem

$$\max_{w} \; w^TCw \quad \text{subject to} \quad \|w\| = 1$$

**Why the constraint?** Warna $w$ ko infinitely bada karke variance infinite kar
sakte the. Constraint direction fix karta hai, magnitude nahi.

### Step D: The answer is an eigenvector

Lagrangian: $L = w^TCw - \lambda(w^Tw - 1)$

$$\frac{\partial L}{\partial w} = 2Cw - 2\lambda w = 0 \;\Longrightarrow\; \boxed{Cw = \lambda w}$$

**Yeh eigenvector equation hai!** So $w$ must be an eigenvector of $C$.

And the variance achieved is:
$$w^TCw = w^T(\lambda w) = \lambda(w^Tw) = \lambda$$

$$\boxed{\textbf{Variance along an eigenvector = its eigenvalue}}$$

**Isliye:** maximum variance chahiye → **largest eigenvalue** wala eigenvector lo.
That's PC1. Second largest = PC2. Aur so on.

---

## 6. THE FULL PCA ALGORITHM

```
┌─────────────────────────────────────────────────────────────────┐
│  INPUT: X ∈ ℝ^(d×n)   (d features, n data points, COLUMNS=points)│
│         k = desired number of components                        │
├─────────────────────────────────────────────────────────────────┤
│  STEP 1: CENTRE THE DATA          ← NEVER SKIP THIS             │
│      μ = (1/n) Σᵢ xᵢ                                            │
│      x̃ᵢ = xᵢ − μ        (now the mean is 0)                     │
│                                                                 │
│  STEP 2: COVARIANCE MATRIX                                      │
│      C = (1/n) X̃X̃ᵀ         ∈ ℝ^(d×d)                           │
│      (symmetric, PSD, so eigenvalues are real and ≥ 0)          │
│                                                                 │
│  STEP 3: EIGEN-DECOMPOSITION                                    │
│      C wⱼ = λⱼ wⱼ                                               │
│      Sort so that λ₁ ≥ λ₂ ≥ ... ≥ λ_d ≥ 0                       │
│                                                                 │
│  STEP 4: PICK TOP k                                             │
│      W = [w₁ w₂ ... w_k]  ∈ ℝ^(d×k)                             │
│                                                                 │
│  STEP 5: PROJECT (encode)                                       │
│      zᵢ = Wᵀ x̃ᵢ  ∈ ℝ^k       ← the new low-dim representation   │
│                                                                 │
│  STEP 6: RECONSTRUCT (decode)                                   │
│      x̂ᵢ = W zᵢ + μ  ∈ ℝ^d                                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 7. FULL DERIVATION (every step, nothing skipped)

**Goal:** find the unit vector $w$ that maximises the variance of the projections.

**Setup.** Data is centred: $\sum_i x_i = 0$.

**Line 1.** Projection of $x_i$ onto $w$ is the scalar $w^Tx_i$.

**Line 2.** Mean of the projections:
$$\frac1n\sum_i w^Tx_i = w^T\left(\frac1n\sum_i x_i\right) = w^T \cdot 0 = 0$$
*(This is why centring matters — it makes the projection mean zero, so variance is
just the mean of squares.)*

**Line 3.** Variance of the projections:
$$V(w) = \frac1n\sum_i (w^Tx_i - 0)^2 = \frac1n\sum_i (w^Tx_i)^2$$

**Line 4.** A scalar equals its own transpose, so $(w^Tx_i)^2 = (w^Tx_i)(x_i^Tw)$:
$$V(w) = \frac1n\sum_i w^Tx_ix_i^Tw = w^T\left(\frac1n\sum_i x_ix_i^T\right)w = w^TCw$$

**Line 5.** Constrained optimisation with a Lagrange multiplier:
$$L(w,\lambda) = w^TCw - \lambda(w^Tw - 1)$$

**Line 6.** Differentiate. Using $\frac{\partial}{\partial w}(w^TAw) = 2Aw$ for symmetric $A$:
$$\frac{\partial L}{\partial w} = 2Cw - 2\lambda w$$

**Line 7.** Set to zero:
$$Cw = \lambda w$$
So $(\lambda, w)$ must be an **eigenpair** of $C$.

**Line 8.** Substitute back to find the value of the objective:
$$V(w) = w^TCw = w^T(\lambda w) = \lambda \|w\|^2 = \lambda$$

**Line 9.** To maximise $V$, take the **largest** eigenvalue.
$$\boxed{w_1 = \text{eigenvector of the largest eigenvalue } \lambda_1}$$

**Line 10 (PC2).** Add the constraint $w_2 \perp w_1$. The same argument gives the
eigenvector of the **second-largest** eigenvalue. (Eigenvectors of a symmetric
matrix are automatically orthogonal, so this is consistent.) ∎

---

## 8. EVERY FORMULA — WITH MEANING OF EVERY VARIABLE

| # | Formula | Every symbol explained |
|---|---|---|
| 1 | $\mu = \frac1n\sum_{i=1}^n x_i$ | $\mu\in\mathbb{R}^d$ = mean vector; $n$ = number of points; $x_i\in\mathbb{R}^d$ = $i$-th point |
| 2 | $\tilde x_i = x_i - \mu$ | $\tilde x_i$ = centred point |
| 3 | $C = \frac1n\tilde X\tilde X^T = \frac1n\sum_i \tilde x_i\tilde x_i^T$ | $C\in\mathbb{R}^{d\times d}$ = covariance matrix; $C_{jk}$ = covariance of feature $j$ with feature $k$ |
| 4 | $Cw_j = \lambda_j w_j$ | $w_j\in\mathbb{R}^d$ = $j$-th principal direction (unit vector); $\lambda_j\ge0$ = variance along it |
| 5 | $\text{Var along } w_j = \lambda_j$ | eigenvalue **is** the variance |
| 6 | $z_i = W^T\tilde x_i$ | $W = [w_1..w_k]\in\mathbb{R}^{d\times k}$; $z_i\in\mathbb{R}^k$ = compressed representation |
| 7 | $\hat x_i = Wz_i + \mu = WW^T\tilde x_i + \mu$ | $\hat x_i$ = reconstruction back in $\mathbb{R}^d$ |
| 8 | **Variance explained by top $k$** $= \dfrac{\sum_{j=1}^k\lambda_j}{\sum_{j=1}^d\lambda_j}$ | fraction of total spread retained |
| 9 | **Reconstruction error** $= \sum_{j=k+1}^d \lambda_j$ | exactly the **discarded** eigenvalues |
| 10 | $\text{trace}(C) = \sum_j\lambda_j = $ total variance | trace = sum of diagonal = sum of eigenvalues |

---

## 9. WHY THE FORMULAS WORK — INTERPRETATIONS

### $C = \frac1n XX^T$ — the covariance matrix

| Interpretation | Meaning |
|---|---|
| **Geometric** | Describes the shape of the data ellipsoid. Eigenvectors = axes; eigenvalues = squared semi-axis lengths (× n). |
| **Statistical** | $C_{jj}$ = variance of feature $j$; $C_{jk}$ = covariance between $j$ and $k$. |
| **Units** | If $x$ is in metres, $C$ is in metres². Eigenvalues are in metres². |
| **When it's diagonal** | Features are already uncorrelated → PCA does nothing but reorder. |

### Reconstruction error = sum of discarded eigenvalues

Total variance $= \sum_{j=1}^d\lambda_j$. You keep $\sum_{j=1}^k\lambda_j$.
Whatever you didn't keep is what you lost:
$$\text{error} = \sum_{j=k+1}^d\lambda_j$$

**This is a beautiful, exam-friendly fact.** Reconstruction error requires **no
reconstruction** — just add up the eigenvalues you threw away.

---

## 10. ASSUMPTIONS

| # | Assumption | What breaks if it's false |
|---|---|---|
| 1 | Data is **centred** | Without centring, PC1 just points at the mean — meaningless |
| 2 | **Variance = information** | If the signal is low-variance and the noise is high-variance, PCA keeps the noise |
| 3 | Structure is **linear** | PCA cannot capture a spiral/circle — that's what Kernel PCA is for |
| 4 | Features are on **comparable scales** | Feature in millimetres will dominate one in kilometres. **Standardise first** if units differ |
| 5 | The directions of interest are **orthogonal** | PCA forces orthogonality; real factors may not be |

---

## 11. LIMITATIONS

1. **Unsupervised** — ignores labels entirely. The direction of maximum variance may
   be useless for classification. (LDA is the supervised alternative.)
2. **Linear only** — cannot unfold non-linear manifolds.
3. **Not interpretable** — PC1 is a mixture of *all* original features; you can't say
   "PC1 = age".
4. **Scale-sensitive** — change the units and you change the answer.
5. **Outlier-sensitive** — variance is a squared quantity, so one far point dominates.
6. **Assumes variance is what matters** — sometimes the *low*-variance direction
   carries the signal.

---

## 12. EDGE CASES (classic MCQ material)

| Case | What happens |
|---|---|
| All eigenvalues equal | Data is spherical. **PCA is meaningless** — every direction is equally good. |
| One eigenvalue $\gg$ others | Data lies almost on a line. $k=1$ suffices. |
| Some eigenvalues are **0** | Data lies exactly in a lower-dim subspace. Those directions are pure redundancy. |
| $n < d$ (fewer points than features) | $C$ has rank $\le n-1$ ⇒ **at most $n-1$ non-zero eigenvalues**. Common exam fact! |
| $k = d$ | No compression; reconstruction is **exact**; error = 0. |
| Data not centred | PC1 aligns with $\mu$ — completely wrong result. |
| $C$ is diagonal | Eigenvectors are the standard basis vectors; PCA just sorts features by variance. |

---

## 13. VISUALISATION

```
   BEFORE PCA (original axes)          AFTER PCA (rotated to PC axes)

     x₂                                    z₂
      |         ●●                          |
      |      ●●●●●                          |   ●  ●  ●  ●  ●  ●
      |   ●●●●●                             |  ●● ●●●●●●●●● ●●
      | ●●●●                                |   ●  ●  ●  ●  ●
      |●●                                   |
   ───┼──────────── x₁                   ───┼──────────────── z₁
                                                (PC1 = long axis)

   Covariance is NON-zero:               Covariance is ZERO:
   features are correlated               components are UNCORRELATED
```

### The eigenvalue "scree plot" — how to choose $k$

```
   λ
   │ ●
   │
   │    ●
   │
   │        ●
   │             ●  ← "elbow" — keep components before this
   │                ●   ●   ●   ●   ●
   └────────────────────────────────────→ component index
     1   2   3   4   5   6   7   8   9

   Rule of thumb: keep k such that cumulative variance ≥ 90-95%
```

---

## 14. FLOWCHART — SOLVING ANY PCA QUESTION

```
                    ┌─────────────────────┐
                    │  PCA question       │
                    └──────────┬──────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Is the data centred? │
                    └─────┬──────────┬─────┘
                       NO │          │ YES
                          ↓          ↓
                   ┌──────────┐      │
                   │ subtract │      │
                   │   mean   │──────┤
                   └──────────┘      ↓
                          ┌──────────────────────────┐
                          │ What is being asked?     │
                          └───┬───┬───┬───┬──────────┘
             ┌────────────────┘   │   │   └──────────────┐
             ↓                    ↓   ↓                  ↓
     ┌───────────────┐   ┌────────────────┐   ┌──────────────────┐
     │ PRINCIPAL     │   │ PROJECTION of  │   │ VARIANCE         │
     │ DIRECTION     │   │ a point        │   │ EXPLAINED        │
     ├───────────────┤   ├────────────────┤   ├──────────────────┤
     │ C = (1/n)XXᵀ  │   │ z = Wᵀ(x − μ)  │   │ Σᵏλⱼ / Σᵈλⱼ      │
     │ solve Cw = λw │   │                │   │                  │
     │ take largest λ│   │ scalar if k=1: │   │ RECONSTRUCTION   │
     └───────────────┘   │   z = wᵀ(x−μ)  │   │ ERROR = Σ_{j>k}λⱼ│
                         └────────────────┘   └──────────────────┘
```

---

## 15. WORKED NUMERICAL — THE ONLY PCA CALCULATION YOU NEED

**Problem.** Data points: $(2,1), (4,3), (6,5)$. Find PC1 and the variance along it.

**Step 1 — Centre.**
$\mu = \left(\frac{2+4+6}{3}, \frac{1+3+5}{3}\right) = (4, 3)$

Centred: $(-2,-2), (0,0), (2,2)$

**Step 2 — Covariance matrix.**
$$C = \frac13\sum \tilde x\tilde x^T = \frac13\left(\begin{bmatrix}4&4\\4&4\end{bmatrix} + \begin{bmatrix}0&0\\0&0\end{bmatrix} + \begin{bmatrix}4&4\\4&4\end{bmatrix}\right) = \frac13\begin{bmatrix}8&8\\8&8\end{bmatrix} = \begin{bmatrix}8/3&8/3\\8/3&8/3\end{bmatrix}$$

**Step 3 — Eigenvalues.**
$\det(C - \lambda I) = (8/3 - \lambda)^2 - (8/3)^2 = \lambda^2 - \frac{16}{3}\lambda = \lambda(\lambda - 16/3)$
$$\lambda_1 = 16/3 \approx 5.33, \qquad \lambda_2 = 0$$

**Step 4 — Eigenvector for $\lambda_1$.**
$(C - \frac{16}{3}I)w = 0 \Rightarrow \begin{bmatrix}-8/3 & 8/3\\8/3&-8/3\end{bmatrix}w = 0 \Rightarrow w_1 = w_2$
$$w = \frac{1}{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix}$$

**Step 5 — Interpret.**
- Variance along PC1 = $\lambda_1 = 16/3$
- $\lambda_2 = 0$ ⇒ the data lies **exactly on a line** — perfect 1-D compression
- Variance explained by PC1 = $\frac{16/3}{16/3 + 0} = 100\%$
- Reconstruction error with $k=1$ = $\lambda_2 = \mathbf{0}$

---

### ⚡ 2×2 EIGENVALUE SHORTCUT (memorise — saves 3 minutes)

For $C = \begin{bmatrix}a & b\\ b& d\end{bmatrix}$:

$$\lambda_{1,2} = \frac{(a+d) \pm \sqrt{(a-d)^2 + 4b^2}}{2}$$

**Sanity checks that catch 90% of errors:**
- $\lambda_1 + \lambda_2 = a + d$ (**trace**)
- $\lambda_1\lambda_2 = ad - b^2$ (**determinant**)

**Special cases you should recognise instantly:**

| $C$ | Eigenvalues | Eigenvectors |
|---|---|---|
| $\begin{bmatrix}a&b\\b&a\end{bmatrix}$ | $a+b$, $a-b$ | $\frac{1}{\sqrt2}(1,1)$, $\frac{1}{\sqrt2}(1,-1)$ |
| $\begin{bmatrix}a&0\\0&d\end{bmatrix}$ | $a$, $d$ | $(1,0)$, $(0,1)$ |
| $\begin{bmatrix}c&c\\c&c\end{bmatrix}$ | $2c$, $0$ | $\frac{1}{\sqrt2}(1,1)$, $\frac{1}{\sqrt2}(1,-1)$ |

**The "equal diagonal" case $\begin{bmatrix}a&b\\b&a\end{bmatrix}$ is what IITM uses
90% of the time.** Its eigenvectors are ALWAYS $(1,1)$ and $(1,-1)$ normalised. If
you spot this pattern you can skip the characteristic polynomial entirely.

---

## 16. MEMORY TRICKS & MNEMONICS

### 🧠 "**C**entre, **C**ovariance, **C**haracteristic, **C**hoose, **C**onvert" — the 5 C's
1. **C**entre the data
2. **C**ovariance matrix $C$
3. **C**haracteristic equation → eigenvalues
4. **C**hoose the top $k$
5. **C**onvert (project) $z = W^T\tilde x$

### 🧠 "**EIGENVALUE = VARIANCE**"
The single most useful identity. Say it out loud 5 times.
- Biggest eigenvalue = biggest variance = PC1
- Sum of eigenvalues = total variance
- Discarded eigenvalues = reconstruction error

### 🧠 "**PCA rotates, it doesn't move**"
PCA is an orthogonal rotation of the axes. Distances between points are **preserved**
(before truncation). It doesn't distort the cloud — it just looks at it from a
better angle.

### 🧠 "**Shadow of a pencil**" (see §4) — for the geometric meaning

---

## 17. CONNECTIONS

### ← Connections with PREVIOUS topics
- **Linear algebra**: eigenvalues, eigenvectors, orthogonal matrices, projections
- **Statistics**: variance, covariance, correlation
- **Representation learning** (same week): PCA is the *simplest* representation
  learner — a linear encoder $z = W^Tx$ and linear decoder $\hat x = Wz$

### → Connections with FUTURE topics
- **Kernel PCA (Week 2)**: PCA in a feature space, using $k(x,x')$ instead of $x^Tx'$
- **K-Means (Week 3)**: often run PCA first to reduce dimensions, then cluster
- **Regression (Week 5)**: Principal Component Regression = PCA then regress. Note the
  deep parallel — **least squares also computes a projection** (of $y$ onto span of
  features). PCA projects $x$; least squares projects $y$.
- **Ridge (Week 6)**: Ridge shrinks along low-variance directions the most — it
  is PCA-flavoured shrinkage in disguise
- **Autoencoders**: a linear autoencoder with squared loss provably learns the PCA
  subspace

---

## 18. INTERVIEW INSIGHTS

| Question | Answer |
|---|---|
| "Why centre before PCA?" | Otherwise PC1 points toward the mean, not toward the direction of spread. |
| "Should you standardise?" | Yes, if features have different units. Otherwise the largest-unit feature dominates. |
| "PCA vs LDA?" | PCA is unsupervised (max variance). LDA is supervised (max class separation). |
| "Are PCs unique?" | Up to sign, yes — unless eigenvalues tie, in which case any orthonormal basis of that eigenspace works. |
| "How to choose $k$?" | Scree-plot elbow, or cumulative variance ≥ 90–95%. |
| "Does PCA remove noise?" | Often yes — noise typically spreads across many small-eigenvalue directions. |
| "Max number of PCs?" | $\min(d, n-1)$. The $-1$ is because centring removes one degree of freedom. |
| "Is PCA lossy?" | Yes, unless $k = \text{rank}(C)$. |

---

## 19. TYPICAL IITM WORDING & RECOGNITION RULES

| If the question says… | You need… |
|---|---|
| "direction of maximum variance" | top eigenvector of $C$ |
| "how much variance is explained" | $\frac{\sum_{j\le k}\lambda_j}{\sum_j\lambda_j}$ |
| "reconstruction error" | $\sum_{j>k}\lambda_j$ |
| "project the point onto the first PC" | $z = w_1^T(x - \mu)$ — **subtract the mean!** |
| "the data lies on a line/plane" | some eigenvalues are exactly 0 |
| "which direction should be discarded" | smallest eigenvalue |
| "total variance" | $\text{trace}(C) = \sum\lambda_j$ |
| "how many non-zero eigenvalues" | $\text{rank}(C) \le \min(d, n-1)$ |

---

## 20. COMMON MISTAKES

| # | Mistake | Fix |
|---|---|---|
| 1 | **Not centring** the data | Always subtract $\mu$ first |
| 2 | Using $X^TX$ instead of $XX^T$ | In IITM's $d\times n$ convention, $C = \frac1n XX^T$ ($d\times d$) |
| 3 | Forgetting the $\frac1n$ | Doesn't change eigen*vectors*, but scales eigen*values* |
| 4 | Not **normalising** the eigenvector | $w$ must be a unit vector, else the projection is scaled wrong |
| 5 | Forgetting to subtract $\mu$ when projecting a **new** point | $z = w^T(x_{new} - \mu)$ |
| 6 | Picking the **smallest** eigenvalue | Largest = most variance = PC1 |
| 7 | Thinking PCA uses labels | It's **unsupervised** |
| 8 | Thinking PCA always improves accuracy | It can throw away the discriminative direction |
| 9 | Sign confusion | $w$ and $-w$ are both valid PCs. Don't panic if your sign differs from the key. |
| 10 | Confusing eigen*value* with eigen*vector* in "variance" questions | Variance = eigenvalue (a scalar) |

---

## 21. SHORTCUTS & FAST-SOLVING

| Situation | Shortcut |
|---|---|
| 2×2 covariance with equal diagonals $\begin{bmatrix}a&b\\b&a\end{bmatrix}$ | Eigenvectors are instantly $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$; eigenvalues $a\pm b$ |
| Need only the **eigenvalues** | Use trace and determinant: $\lambda_1+\lambda_2 = \text{tr}$, $\lambda_1\lambda_2 = \det$ |
| Need **reconstruction error** | Don't reconstruct! It's $\sum_{j>k}\lambda_j$ |
| Need **variance explained** | Ratio of eigenvalue sums — no eigenvectors needed at all |
| Points lie on a line | You already know $\lambda_2 = 0$ without computing |
| Data is symmetric about the origin | It's already centred, skip Step 1 |
| Verify your eigenvector | Check $Cw$ is a scalar multiple of $w$ — 5 seconds |

---

## 22. REPRESENTATION LEARNING (the other Week-1 topic)

**One-paragraph version, exam-ready.**

**Representation learning** = automatically finding a good *encoding* $z = f(x)$ of
the raw input, so that downstream tasks become easy.

```
   raw x  ──encoder f──►  z  ──decoder g──►  x̂
   (d-dim)              (k-dim)             (d-dim)
                      "representation"

   Goal: k << d,  yet  x̂ ≈ x
```

| Property of a good representation | Meaning |
|---|---|
| **Compact** | $k \ll d$ |
| **Informative** | can reconstruct $x$ well |
| **Disentangled** | different coordinates capture different factors |
| **Useful** | downstream task (classification etc.) performs well |

**PCA is the canonical linear representation learner:**
- encoder $f(x) = W^T(x-\mu)$ — linear
- decoder $g(z) = Wz + \mu$ — linear
- objective: minimise reconstruction error $\sum_i\|x_i - \hat x_i\|^2$

> **KEY EXAM FACT:** minimising reconstruction error and maximising retained variance
> are **the same optimisation problem**. PCA solves both simultaneously. This
> equivalence is a favourite conceptual MCQ.

**Proof sketch (2 lines):**
$\|x\|^2 = \|\hat x\|^2 + \|x - \hat x\|^2$ (Pythagoras, since $\hat x$ is an orthogonal projection).
Total $\|x\|^2$ is fixed ⇒ maximising $\|\hat x\|^2$ (retained variance) = minimising $\|x-\hat x\|^2$ (error). ∎

---

## 23. INTRODUCTION TOPICS (Week 1, exam-relevant bits only)

### Supervised vs Unsupervised

| | Supervised | Unsupervised |
|---|---|---|
| Data | $(x_i, y_i)$ | $x_i$ only |
| Goal | predict $y$ | find structure |
| Examples in syllabus | Regression, KNN, DT, Naive Bayes | PCA, K-Means, GMM |

### Generative vs Discriminative ⚠️ **THIS ONE IS ACTUALLY TESTED** ([A·164])

| | Generative | Discriminative |
|---|---|---|
| Models | $p(x,y)$ | $p(y\mid x)$ |
| Question | "how was the data generated?" | "which side of the boundary?" |
| Examples | **Naive Bayes**, GMM, LDA | Logistic Regression, SVM, Decision Tree |
| Can sample new data? | ✅ | ❌ |
| Needs more data? | usually yes | usually no |

### Regression vs Classification

| | Regression | Classification |
|---|---|---|
| Output | continuous $y\in\mathbb{R}$ | discrete label |
| Typical loss | squared error | 0-1 loss / cross-entropy |
| KNN version | **average** the neighbours | **majority vote** |

---

## 24. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║                    PCA — EVERYTHING ON ONE PAGE                  ║
╠══════════════════════════════════════════════════════════════════╣
║ GOAL: find k orthogonal directions of maximum variance           ║
║                                                                  ║
║ ALGORITHM                                                        ║
║   1. μ = (1/n)Σxᵢ ;  x̃ᵢ = xᵢ − μ                                 ║
║   2. C = (1/n) X̃X̃ᵀ           (d×d, symmetric, PSD)              ║
║   3. Cwⱼ = λⱼwⱼ ;  sort λ₁ ≥ λ₂ ≥ ...                            ║
║   4. W = [w₁ ... w_k]                                            ║
║   5. z = Wᵀ(x − μ)            (encode)                           ║
║   6. x̂ = Wz + μ               (decode)                           ║
║                                                                  ║
║ KEY IDENTITIES                                                   ║
║   Variance along wⱼ            = λⱼ                              ║
║   Total variance               = Σλⱼ = trace(C)                  ║
║   Variance explained by top k  = Σ_{j≤k}λⱼ / Σ_all λⱼ            ║
║   Reconstruction error         = Σ_{j>k} λⱼ                      ║
║   Max # of non-zero PCs        = min(d, n−1)                     ║
║                                                                  ║
║ 2×2 SHORTCUT:  [a b; b a] → λ = a±b, w = (1,1)/√2, (1,−1)/√2     ║
║                λ₁+λ₂ = trace,  λ₁λ₂ = det                        ║
║                                                                  ║
║ MUST-REMEMBER                                                    ║
║   • CENTRE FIRST, always                                         ║
║   • Eigenvalue = variance                                        ║
║   • Unsupervised — ignores labels                                ║
║   • Linear only — use Kernel PCA for curves                      ║
║   • Max variance ⟺ min reconstruction error (same problem)       ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 25. ONE-PAGE FORMULA SHEET

| Quantity | Formula |
|---|---|
| Mean | $\mu = \frac1n\sum_i x_i$ |
| Centred data | $\tilde x_i = x_i - \mu$ |
| Covariance | $C = \frac1n\tilde X\tilde X^T$ |
| Eigen equation | $Cw = \lambda w$ |
| Variance along $w$ | $w^TCw = \lambda$ |
| Projection (1 PC) | $z = w^T(x-\mu)$ |
| Projection ($k$ PCs) | $z = W^T(x-\mu)$ |
| Reconstruction | $\hat x = Wz + \mu$ |
| Variance explained | $\frac{\sum_{j=1}^k\lambda_j}{\sum_{j=1}^d\lambda_j}$ |
| Reconstruction error | $\sum_{j=k+1}^d\lambda_j$ |
| Total variance | $\text{trace}(C) = \sum_j\lambda_j$ |
| 2×2 eigenvalues | $\frac{(a+d)\pm\sqrt{(a-d)^2+4b^2}}{2}$ |
| Max PCs | $\min(d, n-1)$ |

---

## 26. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5 questions)

**Q1.** $C = \begin{bmatrix}4&0\\0&1\end{bmatrix}$. What is PC1 and the variance along it?
> **Solution.** $C$ is diagonal ⇒ eigenvalues are the diagonal entries: 4 and 1.
> Largest = 4 ⇒ PC1 = $(1,0)^T$, variance = **4**.
> *Time: 20 sec. Shortcut: diagonal matrix ⇒ eigenvectors are the standard basis.*

**Q2.** Eigenvalues are 10, 6, 3, 1. Variance explained by the top 2 PCs?
> **Solution.** $\frac{10+6}{10+6+3+1} = \frac{16}{20} = \mathbf{80\%}$. *Time: 15 sec.*

**Q3.** Same eigenvalues. Reconstruction error if $k = 2$?
> **Solution.** $3 + 1 = \mathbf{4}$. *No reconstruction needed — sum the discarded eigenvalues.*

**Q4.** Data has $d = 50$ features and $n = 20$ points. Maximum number of non-zero eigenvalues?
> **Solution.** $\min(d, n-1) = \min(50, 19) = \mathbf{19}$.
> *Common mistake: answering 50 or 20. Centring costs one degree of freedom.*

**Q5.** True/False: PCA uses the labels $y$ to find directions.
> **FALSE.** PCA is unsupervised. (LDA is the supervised version.)

---

### LEVEL 2 — TYPICAL IITM (10 questions)

**Q6.** Points $(1,1),(2,2),(3,3)$. Find $C$ and its eigenvalues.
> **Solution.** $\mu = (2,2)$. Centred: $(-1,-1),(0,0),(1,1)$.
> $C = \frac13\left(\begin{bmatrix}1&1\\1&1\end{bmatrix}+0+\begin{bmatrix}1&1\\1&1\end{bmatrix}\right) = \begin{bmatrix}2/3&2/3\\2/3&2/3\end{bmatrix}$
> Pattern $[a\;b; b\;a]$ with $a=b=2/3$ ⇒ $\lambda = a\pm b = \mathbf{4/3, 0}$.
> $\lambda_2 = 0$ confirms the points are collinear. *Time: 2 min.*

**Q7.** Project $(5,5)$ onto PC1 from Q6.
> **Solution.** $w_1 = \frac{1}{\sqrt2}(1,1)$. Centre: $(5,5)-(2,2) = (3,3)$.
> $z = \frac{1}{\sqrt2}(1)(3) + \frac{1}{\sqrt2}(1)(3) = \frac{6}{\sqrt2} = 3\sqrt2 \approx \mathbf{4.24}$.
> *Trap: forgetting to subtract $\mu$ gives $10/\sqrt2 = 7.07$ — wrong.*

**Q8.** $C = \begin{bmatrix}5&2\\2&5\end{bmatrix}$. Eigenvalues and eigenvectors?
> **Solution.** Equal-diagonal pattern: $\lambda = 5\pm2 = \mathbf{7, 3}$;
> $w_1 = \frac{1}{\sqrt2}(1,1)$, $w_2 = \frac{1}{\sqrt2}(1,-1)$.
> *Check: $7+3 = 10 = $ trace ✅; $7\times3 = 21 = 25-4 = \det$ ✅.* *Time: 30 sec.*

**Q9.** For Q8, what fraction of variance does PC1 explain?
> $\frac{7}{7+3} = \mathbf{70\%}$.

**Q10.** $C = \begin{bmatrix}3&1\\1&3\end{bmatrix}$. What is the variance along $(1,-1)/\sqrt2$?
> **Solution.** That's $w_2$ with $\lambda = 3-1 = \mathbf{2}$.
> *Or directly: $w^TCw = \frac12[1,-1]\begin{bmatrix}3&1\\1&3\end{bmatrix}\begin{bmatrix}1\\-1\end{bmatrix} = \frac12[1,-1]\begin{bmatrix}2\\-2\end{bmatrix} = \frac12(4) = 2$ ✅*

**Q11.** All eigenvalues of $C$ are equal to 5 in $\mathbb{R}^3$. What does the data look like?
> **Solution.** **Spherical** — equal spread in every direction. PCA is useless here;
> no direction is preferred; any orthonormal basis is a valid set of PCs.

**Q12.** After PCA to $k$ dimensions, are the new features correlated?
> **Solution.** **No.** The covariance of the projected data is $\text{diag}(\lambda_1..\lambda_k)$
> — off-diagonals are zero. **Decorrelation is a defining property of PCA.**

**Q13.** True/False: PCA always improves classification accuracy.
> **FALSE.** PCA maximises variance, not class separation. It can delete exactly the
> direction that distinguishes the classes.

**Q14.** Data $x$ in metres. You convert to centimetres. Do the PCs change?
> **Solution.** The *directions* don't change if **all** features are scaled by the
> same factor (100), but the *eigenvalues* scale by $100^2$. If only *some* features
> are rescaled, the directions **do** change. **That's why standardisation matters.**

**Q15.** $d=3$, eigenvalues $\lambda = 6, 3, 1$. How many PCs to retain ≥ 85% variance?
> **Solution.** Total = 10. $k=1$: 60%. $k=2$: 90% ≥ 85% ✅. Answer: $\mathbf{k=2}$.

---

### LEVEL 3 — CONCEPT TWIST (10 questions)

**Q16.** You forget to centre the data. What does PC1 approximately become?
> The direction of the **mean vector** $\mu$, because $\frac1n\sum xx^T = C + \mu\mu^T$
> and if $\|\mu\|$ is large it dominates.

**Q17.** Prove that maximising retained variance = minimising reconstruction error.
> Since $\hat x$ is an orthogonal projection of $\tilde x$, Pythagoras gives
> $\|\tilde x\|^2 = \|\hat x\|^2 + \|\tilde x - \hat x\|^2$. Summing over $i$: total
> variance = retained + error. Total is fixed ⇒ max retained ⟺ min error. ∎

**Q18.** Can an eigenvalue of a covariance matrix be negative?
> **No.** $C$ is positive semi-definite: $w^TCw = \text{Var} \ge 0$. So all $\lambda \ge 0$.

**Q19.** You have 1000 points in $\mathbb{R}^2$. Max number of PCs?
> $\min(2, 999) = \mathbf{2}$. The number of PCs is capped by the **feature** dimension here.

**Q20.** Two eigenvalues are exactly equal. Are the PCs unique?
> **No.** Any orthonormal pair in that 2-D eigenspace works. The *subspace* is unique;
> the *basis* is not.

**Q21.** If $C = I$ (identity), what is the reconstruction error for $k=1$ in $\mathbb{R}^3$?
> All $\lambda = 1$. Error $= \lambda_2 + \lambda_3 = \mathbf{2}$. (You keep 1/3 of the variance.)

**Q22.** Does PCA preserve Euclidean distances between points?
> **Before truncation, yes** (it's a rotation). **After keeping only $k < d$ PCs, no** —
> distances shrink (or stay equal), never grow.

**Q23.** One extreme outlier is added far from the cloud. Effect on PC1?
> PC1 will **rotate toward the outlier**, because variance is a squared quantity and
> the outlier's contribution dominates. **PCA is not robust.**

**Q24.** Feature 1 is a perfect copy of Feature 2. What happens?
> $C$ becomes singular in that pair ⇒ one eigenvalue is **0** ⇒ that direction carries
> no information ⇒ PCA correctly detects and removes the redundancy.

**Q25.** Why do we require $\|w\| = 1$ in the PCA optimisation?
> Without it, $V(cw) = c^2V(w) \to\infty$ as $c\to\infty$. The problem would be
> unbounded. The constraint isolates *direction* from *magnitude*.

---

### LEVEL 4 — HARD (5 questions)

**Q26.** $C = \begin{bmatrix}2&1&0\\1&2&0\\0&0&3\end{bmatrix}$. Find all eigenvalues.
> **Solution.** Block-diagonal! The bottom-right $1\times1$ block gives $\lambda = 3$.
> The top-left $\begin{bmatrix}2&1\\1&2\end{bmatrix}$ is the equal-diagonal pattern ⇒
> $\lambda = 2\pm1 = 3, 1$.
> **Eigenvalues: $\mathbf{3, 3, 1}$.** Note the repeated 3 ⇒ that eigenspace is 2-D.
> *Check: sum $= 7 = $ trace ✅.*

**Q27.** Show that the projected data has covariance $\text{diag}(\lambda_1,\dots,\lambda_k)$.
> $\text{Cov}(z) = \frac1n\sum z_iz_i^T = \frac1n\sum W^T\tilde x_i\tilde x_i^TW = W^TCW$.
> Since $CW = W\Lambda$ (definition of eigenvectors) and $W^TW = I$ (orthonormal),
> $W^TCW = W^TW\Lambda = \Lambda$. ∎

**Q28.** You run PCA and keep $k$ components. Then you run PCA **again** on the
projected data. What happens?
> **Nothing changes.** The projected data already has a diagonal covariance with
> sorted eigenvalues. PCA is **idempotent** on its own output.

**Q29.** Data lies on a circle of radius $r$ centred at the origin in $\mathbb{R}^2$,
uniformly distributed. Find $C$ and its eigenvalues.
> By symmetry, $\text{Var}(x_1) = \text{Var}(x_2) = r^2/2$ and $\text{Cov} = 0$.
> $C = \frac{r^2}{2}I$ ⇒ $\lambda_1 = \lambda_2 = r^2/2$.
> **PCA completely fails here** — the data is perfectly 1-D (a circle is a 1-D manifold)
> but PCA sees a 2-D sphere. **This is exactly why Kernel PCA exists.**

**Q30.** Why is $\min(d, n-1)$ the max number of non-zero eigenvalues, not $\min(d,n)$?
> $C = \frac1n\sum\tilde x_i\tilde x_i^T$ is a sum of $n$ rank-1 matrices ⇒ rank $\le n$.
> But the centred vectors satisfy $\sum\tilde x_i = 0$ — one linear dependency —
> so they span at most $n-1$ dimensions. Hence rank $\le \min(d, n-1)$. ∎

---

### LEVEL 5 — MIXED CONCEPTS (10 questions)

**Q31.** PCA + Regression: you do PCA then regress $y$ on the top-1 PC. What could go wrong?
> The direction of max variance in $x$ may be **unrelated** to $y$. PCA is blind to $y$.
> You might discard the only predictive direction. (Partial Least Squares fixes this.)

**Q32.** How is PCA's projection related to least squares' projection (Week 5)?
> Both compute **orthogonal projections onto a subspace**.
> PCA: projects $x$ onto the top-$k$ eigenspace of $C$ (chosen to maximise variance).
> Least squares: projects $y$ onto span(features) (subspace given, not chosen).
> **Same linear-algebra machinery, different purpose.**

**Q33.** How does Ridge regression relate to PCA?
> Writing $X$'s SVD, Ridge shrinks each direction by $\frac{\sigma_j^2}{\sigma_j^2+\lambda}$.
> Directions with **small variance** (small $\sigma_j$) get shrunk **most**.
> **Ridge = variance-weighted shrinkage — PCA's eigen-structure in disguise.**

**Q34.** PCA before K-Means (Week 3) — good or bad?
> Usually **good**: reduces noise, speeds up distance computation, and K-Means uses
> Euclidean distance which PCA (approximately) preserves. Risk: you may destroy the
> cluster-separating direction if it's low-variance.

**Q35.** PCA before KNN (Week 7) — good or bad?
> Usually **good**: KNN suffers badly from the curse of dimensionality. Reducing $d$
> makes distances meaningful again. Same risk as above.

**Q36.** PCA vs Kernel PCA in one sentence?
> PCA finds linear directions of max variance; Kernel PCA does the same **in a
> non-linear feature space** via $k(x,x')$, so it can unfold curved structure.

**Q37.** Can PCA be viewed as an autoencoder?
> Yes. Encoder $z = W^Tx$, decoder $\hat x = Wz$, loss $\|x-\hat x\|^2$. A **linear**
> autoencoder with squared loss learns exactly the PCA subspace.

**Q38.** Eigenvalues 100, 1, 1, 1, 1. Comment on the data.
> Essentially **1-dimensional** — one direction carries $100/104 = 96\%$ of the variance.
> Excellent compression candidate: $k=1$.

**Q39.** MSQ: Which are true about PCA?
> (a) It's unsupervised ✅
> (b) It requires the data to be centred ✅
> (c) The principal components are orthogonal ✅
> (d) It always improves downstream accuracy ❌ (*"always"* — see trap factory 1)
> (e) Eigenvalues can be negative ❌ (C is PSD)

**Q40.** Given eigenvalues $\lambda_1 \ge ... \ge \lambda_d$, write the reconstruction
error as a **fraction**.
> $\dfrac{\sum_{j>k}\lambda_j}{\sum_{j=1}^d\lambda_j} = 1 - \text{(variance explained)}$

---

## 27. PREDICTED IITM QUESTIONS FOR PCA (if it appears at all)

| # | Predicted question | Difficulty | Confidence it appears |
|---|---|---|---|
| 1 | Variance explained by top-$k$ given eigenvalues | ⭐ | 30% |
| 2 | Reconstruction error = sum of discarded eigenvalues | ⭐⭐ | 25% |
| 3 | 2×2 covariance → find PC1 | ⭐⭐ | 25% |
| 4 | Max number of non-zero PCs when $n < d$ | ⭐⭐ | 15% |
| 5 | MSQ: true statements about PCA (unsupervised, orthogonal, centring) | ⭐⭐ | 20% |
| 6 | Project a point onto PC1 (remember to centre!) | ⭐⭐ | 15% |
| 7 | Why centring matters | ⭐⭐ | 10% |

**Overall probability PCA appears in your Quiz 2: ~10–15%.**
**Expected marks from PCA: 0–3.**
Which is exactly why this volume took 45 minutes and not 6 hours.

---

## 28. VOLUME 2 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why the topic exists · motivation · intuition · analogy | §1–4 |
| Mathematical intuition · theory · full derivation | §5–7 |
| Every formula + every variable explained | §8–9 |
| Assumptions · limitations · edge cases | §10–12 |
| Visualisation · ASCII diagrams · flowchart | §13–14 |
| Memory tricks · mnemonics | §16 |
| Connections (past + future) | §17 |
| Interview insights | §18 |
| Typical IITM wording · recognition rules | §19 |
| Common mistakes | §20 |
| Shortcuts · fast solving | §15, §21 |
| Representation learning covered | §22 |
| Introduction topics covered | §23 |
| One-page summary · formula sheet | §24–25 |
| Practice: L1(5) L2(10) L3(10) L4(5) L5(10) = 40 Qs | §26 |
| Predicted IITM questions | §27 |

---

**→ Continue to VOLUME 3: Week 2 — Kernel PCA**
