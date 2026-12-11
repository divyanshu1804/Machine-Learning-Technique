# VOLUME 3 — WEEK 2
## Kernel PCA

> **⚠️ PRIORITY: ⭐ (insurance only).** Kernel PCA appeared **0 times** in 110 PYQ
> questions. Budget **30 minutes**.
> **BUT** — read §5 (kernel functions) and §6 (the kernel trick) **carefully**, because
> **kernel *regression* IS tested (8 questions across 5 papers)** and it uses exactly
> the same kernel machinery. Those two sections are genuinely high-yield.

---

## 1. WHY THIS TOPIC EXISTS

PCA ka ek bada problem hai: **wo sirf straight lines dhoondh sakta hai.**

Agar tumhara data ek **circle** pe hai, ya **spiral** pe, ya **two concentric rings**
mein hai — PCA fail ho jaayega.

```
        PCA WORKS                    PCA FAILS
                                   (concentric circles)
     x₂  ●●●                          x₂    ●●●●●
      | ●●●●●                          |  ●●     ●●
      |●●●●                            | ●   ○○○   ●
      |●●●                             | ●  ○   ○  ●
   ───┼───────► x₁                   ──┼──●  ○   ○ ●──► x₁
                                        | ●   ○○○   ●
   Linear structure ✅                   |  ●●     ●●
   One direction has                     |    ●●●●●
   clearly more variance
                                    NO single direction separates
                                    the rings. PCA is useless here.
                                    Variance is equal in all directions!
```

**Kernel PCA ka solution:** data ko ek **higher-dimensional space** mein bhejo jahan
wo structure **linear** ban jaaye — phir wahan normal PCA karo.

---

## 2. SIMPLE INTUITION — THE "LIFT AND SLICE" IDEA

Do concentric circles hain 2-D mein. Ab ek naya feature add karo: $z = x_1^2 + x_2^2$
(distance from origin, squared).

```
   2-D (before)                   3-D (after adding z = x₁²+x₂²)

     ●●●●●                              z ↑
   ●●     ●●                              |        ●●●●●●●●   ← outer ring
  ●   ○○○   ●                             |                     lifted HIGH
  ●  ○   ○  ●                             |
  ●  ○   ○  ●                             |    ○○○○○○         ← inner ring
  ●   ○○○   ●                             |                     stays LOW
   ●●     ●●                              |
     ●●●●●                                └─────────────► x₁

   Not linearly separable              NOW a horizontal PLANE separates them!
```

**Yeh hi kernel ka jaadu hai.** Higher dimension mein jaakar problem linear ban jaati hai.

**Problem:** higher dimension mein explicitly jaana **bahut mehnga** hai. Degree-3
polynomial features on 100 original features = ~176,000 new features. 😱

**Solution: THE KERNEL TRICK.**

---

## 3. REAL-LIFE ANALOGY

### 🥐 The Croissant Analogy
Ek flat dough hai jisme do colours ka pattern hai jo straight cut se separate nahi ho
sakta. Agar tum dough ko **fold aur lift** karo (higher dimension), toh ek seedha
knife-cut dono colours ko alag kar dega.

### 🎈 The Balloon Analogy
Ek deflated balloon pe circle bana hai. Flat balloon pe circle ke andar/bahar ko
seedhi line se separate nahi kar sakte. **Balloon ko phulao** (3-D mein le jaao) —
ab circle ek "ring" ban jaata hai jise ek horizontal plane cut kar sakta hai.

---

## 4. THE KERNEL TRICK — THE CENTRAL IDEA (⭐ HIGH YIELD)

**Observation:** In PCA (and least squares, and SVM, and everything else), the data
only ever appears through **inner products** $x_i^Tx_j$.

So if we map $x \to \phi(x)$, we'd need $\phi(x_i)^T\phi(x_j)$.

**The trick:** find a function $k$ such that
$$\boxed{k(x_i, x_j) = \phi(x_i)^T\phi(x_j)}$$
**without ever computing $\phi$.**

```
┌──────────────────────────────────────────────────────────────────┐
│  ❌ THE SLOW WAY                    ✅ THE KERNEL TRICK          │
│                                                                  │
│   x = [1, 2]                         x = [1, 2],  x' = [3, 4]    │
│     ↓ φ                                                          │
│   φ(x) = [1, √2, 2√2, 1, 2√2, 4]     k(x,x') = (xᵀx' + 1)²       │
│         (6 dimensions)                       = (3 + 8 + 1)²      │
│     ↓                                        = 144               │
│   compute φ(x)ᵀφ(x')                                             │
│     ↓                                DONE. 5 seconds.            │
│   = 144                                                          │
│                                                                  │
│   ~2 minutes, error-prone            Never touched φ at all.     │
└──────────────────────────────────────────────────────────────────┘
```

> 🚨 **THIS IS THE #1 EXAM POINT OF THE WHOLE KERNEL SYLLABUS.**
> Every kernel question in the PYQs ([B·148], [C·198], [D·120], [E·114], [E·115],
> [G·Q14]) is solved by computing $k$ directly. Students who try to expand $\phi$
> waste 8 minutes and usually get it wrong.

---

## 5. THE KERNEL FUNCTIONS (⭐⭐⭐⭐ — THIS IS TESTED)

| Kernel | Formula | Feature space | Notes |
|---|---|---|---|
| **Linear** | $k(x,x') = x^Tx'$ | same as original | Kernel PCA = ordinary PCA |
| **Polynomial** ⭐ | $k(x,x') = (x^Tx' + c)^d$ | all monomials up to degree $d$ | **IITM uses $c=1$ almost always** |
| **Polynomial (homogeneous)** | $k(x,x') = (x^Tx')^d$ | monomials of exactly degree $d$ | less common |
| **RBF / Gaussian** | $k(x,x') = \exp\left(-\frac{\|x-x'\|^2}{2\sigma^2}\right)$ | **infinite**-dimensional | most popular in practice |
| **Sigmoid** | $\tanh(\alpha x^Tx' + c)$ | — | not always a valid kernel |

### 🔴 THE ONE YOU MUST KNOW COLD

$$\boxed{k(x, x') = (x^Tx' + 1)^d}$$

**This exact kernel appears in 5 of the 8 PYQ papers.** Usually $d = 2$, sometimes $d=3$.

**Worked example.** $x = [1,2]^T$, $x' = [2,2]^T$, $d = 2$:
$$x^Tx' = 1(2) + 2(2) = 6 \;\Rightarrow\; k = (6+1)^2 = 49$$

### Dimension of the polynomial feature space
For $d$-degree polynomial kernel on $p$ original features: $\binom{p+d}{d}$ features.
- $p=2, d=2$: $\binom{4}{2} = 6$
- $p=100, d=3$: $\binom{103}{3} = 176,851$ ← **why we never compute φ**

---

## 6. VALID KERNELS — MERCER'S CONDITION

A function $k$ is a valid kernel ⟺ for **any** finite set of points, the matrix
$K$ with $K_{ij} = k(x_i,x_j)$ is:

1. **Symmetric**: $K = K^T$
2. **Positive Semi-Definite (PSD)**: $v^TKv \ge 0$ for all $v$ (all eigenvalues $\ge 0$)

### ⚡ Elimination shortcut (used in [E·114])
If an option for "compute $K$" is **not symmetric**, it is **instantly wrong**.
In [E·114], three of the four options were non-symmetric — you could answer in
5 seconds without any arithmetic.

### Kernel closure properties (occasionally an MCQ)
If $k_1, k_2$ are valid kernels, then so are:
- $k_1 + k_2$
- $c \cdot k_1$ for $c > 0$
- $k_1 \cdot k_2$
- $f(x)k_1(x,x')f(x')$ for any function $f$
- $\exp(k_1)$

**Not** generally valid: $k_1 - k_2$, $k_1/k_2$.

---

## 7. THE KERNEL MATRIX (GRAM MATRIX)

$$K \in \mathbb{R}^{n\times n}, \qquad K_{ij} = k(x_i, x_j)$$

| Property | Value | Why it matters in exams |
|---|---|---|
| Size | $n\times n$ (**number of points**, not features!) | Very common MCQ trap |
| Symmetric | ✅ always | Elimination shortcut |
| PSD | ✅ always | eigenvalues $\ge 0$ |
| Diagonal | $K_{ii} = k(x_i,x_i)$ | For poly kernel: $(\|x_i\|^2+1)^d$ |
| Depends on | only $X$, never on $y$ | |

### Worked example (this is PYQ [E·114], 3 marks)

$X = \begin{bmatrix}1&0&0\\0&1&0\end{bmatrix}$ (so $x_1=(1,0)$, $x_2=(0,1)$, $x_3=(0,0)$), $k(a,b) = (1+a^Tb)^2$.

| | $x_1$ | $x_2$ | $x_3$ |
|---|---|---|---|
| $x_1$ | $(1+1)^2=4$ | $(1+0)^2=1$ | $(1+0)^2=1$ |
| $x_2$ | 1 | $(1+1)^2=4$ | 1 |
| $x_3$ | 1 | 1 | $(1+0)^2=1$ |

$$K = \begin{bmatrix}4&1&1\\1&4&1\\1&1&1\end{bmatrix}$$ ✅

---

## 8. THE KERNEL PCA ALGORITHM

```
┌─────────────────────────────────────────────────────────────────┐
│  INPUT: data x₁..x_n, kernel k, number of components k_c        │
├─────────────────────────────────────────────────────────────────┤
│  STEP 1: KERNEL MATRIX                                          │
│      Kᵢⱼ = k(xᵢ, xⱼ)          ∈ ℝ^(n×n)                        │
│                                                                 │
│  STEP 2: CENTRE IN FEATURE SPACE   ← the tricky step            │
│      K̃ = K − 1ₙK − K1ₙ + 1ₙK1ₙ                                 │
│      where 1ₙ is the n×n matrix with every entry = 1/n          │
│      (we cannot subtract a mean we cannot compute, so we        │
│       centre the KERNEL MATRIX instead)                         │
│                                                                 │
│  STEP 3: EIGEN-DECOMPOSE K̃                                      │
│      K̃ βⱼ = nλⱼ βⱼ                                              │
│      (β are eigenvectors of the n×n matrix, NOT of a d×d one)   │
│                                                                 │
│  STEP 4: NORMALISE                                              │
│      require  βⱼᵀβⱼ = 1/(nλⱼ)                                   │
│                                                                 │
│  STEP 5: PROJECT a point x onto component j                     │
│      zⱼ(x) = Σᵢ βⱼᵢ · k(xᵢ, x)                                  │
│      ← again: only kernel evaluations, never φ                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 9. WHY WE EIGEN-DECOMPOSE $K$ AND NOT $C$ — THE KEY DERIVATION

In ordinary PCA we solve $Cw = \lambda w$ with $C = \frac1n\sum\phi(x_i)\phi(x_i)^T$.

**Problem:** in feature space, $C$ is $D\times D$ where $D$ could be infinite (RBF kernel).
We literally cannot write it down.

**Rescue.** From $Cw = \lambda w$:
$$\frac1n\sum_i \phi(x_i)\underbrace{\phi(x_i)^Tw}_{\text{a scalar}} = \lambda w$$
$$\Rightarrow \; w = \frac{1}{n\lambda}\sum_i \left(\phi(x_i)^Tw\right)\phi(x_i) = \sum_i \beta_i\phi(x_i)$$

$$\boxed{w \text{ lies in the span of the mapped data points}}$$

So instead of finding the $D$-dimensional $w$, we only need the $n$ coefficients $\beta_i$!

Substituting $w = \sum_j\beta_j\phi(x_j)$ back and taking inner products with each
$\phi(x_l)$ turns the whole equation into
$$K^2\beta = n\lambda K\beta \;\;\Longrightarrow\;\; K\beta = n\lambda\beta$$

**We now eigen-decompose an $n\times n$ matrix instead of a $D\times D$ one.** ∎

> 🔑 **THE DEEP CONNECTION TO WEEK 5:**
> "$w$ lies in the span of the data points" is **exactly** the fact tested in
> **[A·163]** for ordinary least squares, and it's exactly why $w^* = X\alpha$ in
> kernel regression. **This one representer-theorem idea runs through Weeks 2, 5, and 6.**

---

## 10. THE CENTRING PROBLEM

In ordinary PCA we centre by $\tilde x = x - \mu$. In feature space we'd need
$\tilde\phi(x) = \phi(x) - \frac1n\sum_j\phi(x_j)$ — but we can't compute $\phi$!

**Solution:** centre the *kernel matrix* directly.

$$\tilde K_{ij} = K_{ij} - \frac1n\sum_l K_{lj} - \frac1n\sum_l K_{il} + \frac{1}{n^2}\sum_{l,m}K_{lm}$$

In matrix form: $\tilde K = K - \mathbf{1}_nK - K\mathbf{1}_n + \mathbf{1}_nK\mathbf{1}_n$
where $\mathbf{1}_n$ is the $n\times n$ matrix of all $1/n$.

**In plain words:** from each entry, subtract its row mean and its column mean, then
add back the grand mean. (Exactly like double-centring in statistics.)

---

## 11. PCA vs KERNEL PCA — THE COMPARISON TABLE

| Aspect | PCA | Kernel PCA |
|---|---|---|
| Structure captured | **Linear** only | **Non-linear** |
| Matrix eigen-decomposed | $C$, size $d\times d$ | $K$, size $n\times n$ |
| Complexity | $O(d^3)$ | $O(n^3)$ |
| Better when | $n \gg d$ (many points, few features) | $d \gg n$ or infinite $D$ |
| Explicit $\phi$? | N/A | **Never computed** |
| Store after training | $W$ ($d\times k$) — small | **The entire training set** (needed for $k(x_i, x)$) |
| Reconstruction $\hat x$ | Easy: $\hat x = Wz+\mu$ | **Very hard** ("pre-image problem", no closed form) |
| Interpretable components | Somewhat (a weighting of features) | **No** |
| Hyperparameters | $k$ only | $k$, kernel type, kernel params ($d$ or $\sigma$) |
| Centring | subtract $\mu$ | double-centre $K$ |
| With linear kernel | — | **reduces exactly to PCA** |

### 🧠 Memory hook
> **"PCA eats FEATURES ($d\times d$). Kernel PCA eats POINTS ($n\times n$)."**

---

## 12. LIMITATIONS OF KERNEL PCA

1. **$O(n^3)$** — infeasible for large $n$
2. **Must store all training data** — same lazy-learner burden as KNN
3. **Pre-image problem** — you can project, but reconstructing $x$ from $z$ has no
   closed form
4. **Kernel choice is a black art** — wrong kernel = worse than plain PCA
5. **Not interpretable at all**
6. **Extra hyperparameters** to tune ($\sigma$ or $d$)

---

## 13. EDGE CASES

| Case | Result |
|---|---|
| Linear kernel $k(x,x')=x^Tx'$ | Kernel PCA **≡** ordinary PCA exactly |
| $n < $ number of components requested | Impossible — at most $n$ (really $n-1$ after centring) components |
| All points identical | $K$ is a constant matrix; $\tilde K = 0$; no components |
| RBF with $\sigma\to 0$ | $K \to I$; every point is its own cluster; useless |
| RBF with $\sigma\to\infty$ | $K \to$ all-ones; everything collapses; useless |
| Data already linearly structured | Kernel PCA ≈ PCA; no benefit, extra cost |

---

## 14. FLOWCHART

```
              ┌─────────────────────────────┐
              │  Kernel / Kernel PCA        │
              │  question                   │
              └──────────────┬──────────────┘
                             ↓
              ┌──────────────────────────────┐
              │ What's asked?                │
              └──┬────────┬────────┬─────────┘
     ┌───────────┘        │        └───────────────┐
     ↓                    ↓                        ↓
┌──────────────┐  ┌────────────────┐   ┌──────────────────────┐
│ Compute K    │  │ Is a function  │   │ Project / predict    │
├──────────────┤  │ a valid kernel?│   ├──────────────────────┤
│ Kᵢⱼ=k(xᵢ,xⱼ) │  ├────────────────┤   │ Never compute φ!     │
│ n×n          │  │ Symmetric? ✓   │   │                      │
│ symmetric    │  │ PSD? ✓         │   │ z = Σᵢ βᵢ k(xᵢ, x)   │
│              │  │ (eigen ≥ 0)    │   │  or (kernel regr.)   │
│ SHORTCUT:    │  └────────────────┘   │ ŷ = Σᵢ αᵢ k(xᵢ, x)   │
│ eliminate    │                       └──────────────────────┘
│ non-symmetric│
│ options!     │
└──────────────┘
```

---

## 15. MEMORY TRICKS

### 🧠 "**KERNEL = SIMILARITY**"
$k(x,x')$ is big when $x$ and $x'$ are similar, small when different.
- RBF: $k=1$ when $x=x'$, decays to 0 as they separate
- Poly: grows with alignment $x^Tx'$

### 🧠 "**Never touch φ**"
The single most important operational rule. Tattoo it.

### 🧠 "**$n\times n$, not $d\times d$**"
Kernel matrix size = number of **points**.

### 🧠 "**w lives in the span of the data**"
The representer theorem. Same idea in Kernel PCA ($w=\sum\beta_i\phi(x_i)$), least
squares ($w^*=X\alpha$), and kernel regression.

### 🧠 The polynomial kernel: "**dot, add one, power**"
$k = (\underbrace{x^Tx'}_{\text{dot}} + \underbrace{1}_{\text{add one}})^{\underbrace{d}_{\text{power}}}$

---

## 16. CONNECTIONS

### ← Previous
- **PCA (Week 1)**: Kernel PCA = PCA in feature space
- **Linear algebra**: eigen-decomposition, PSD matrices

### → Future (⭐ these matter for the exam)
- **Kernel K-Means (Week 3)**: same trick, applied to clustering
- **Kernel Regression (Weeks 5–6)** ⭐⭐⭐⭐: **THIS IS WHAT'S ACTUALLY TESTED.**
  $w^* = X\alpha$, $\hat y = \sum\alpha_ik(x_i,x_{test})$, $\alpha = K^{-1}y$
- **Ridge**: kernel ridge regression $\alpha = (K+\lambda I)^{-1}y$
- **SVM**: the most famous kernel method

---

## 17. ⭐⭐⭐⭐ KERNEL REGRESSION — THE PART THAT IS ACTUALLY TESTED

This is technically Week 5/6 material, but it uses everything above. **8 PYQ questions.**
I'm putting the full treatment in Volume 6, but here is the core so this volume is
self-contained.

### The three facts

**Fact 1 — the representer theorem.** The least-squares solution lies in the span of
the data:
$$w^* = X\alpha = \sum_i \alpha_i x_i \quad\text{(or } \sum_i\alpha_i\phi(x_i)\text{ in feature space)}$$

**Fact 2 — prediction.**
$$\hat y(x_{test}) = (w^*)^T\phi(x_{test}) = \sum_i\alpha_i\phi(x_i)^T\phi(x_{test}) = \boxed{\sum_{i=1}^n \alpha_i\, k(x_i, x_{test})}$$

**Fact 3 — finding α.**
$$\alpha = K^{-1}y \quad\text{(plain)}\qquad \alpha = (K+\lambda I)^{-1}y \quad\text{(ridge)}$$

### Worked PYQ [D·120] (4 marks) — the template

$x_1=[1,2]^T$, $x_2=[2,3]^T$, $x_3=[3,4]^T$; $K(x,x') = (1+x^Tx')^2$; $\alpha = [0.5, 1.0, 1.5]^T$.
Predict for $x_{test} = [2,2]^T$.

| $i$ | $x_i^Tx_{test}$ | $1+\cdot$ | $K_i = (\cdot)^2$ | $\alpha_i$ | $\alpha_iK_i$ |
|---|---|---|---|---|---|
| 1 | $2+4=6$ | 7 | 49 | 0.5 | 24.5 |
| 2 | $4+6=10$ | 11 | 121 | 1.0 | 121 |
| 3 | $6+8=14$ | 15 | 225 | 1.5 | 337.5 |
| | | | | **Σ** | **483** ✅ |

**Three-step recipe: dot → kernel → weighted sum. That's the entire question type.**

---

## 18. TYPICAL IITM WORDING

| Phrase | What to do |
|---|---|
| "Compute $K$" | Build the $n\times n$ table of $k(x_i,x_j)$. Check symmetry to eliminate options. |
| "polynomial kernel of degree two" | $k = (x^Tx'+1)^2$ |
| "What role does $K(x,x')$ play?" | Similarity in transformed space; enables non-linearity. **Not** "keeps the model linear". |
| "$\alpha$ is given by $K^{-1}y$" | Solve the linear system $K\alpha = y$ |
| "prediction for the data point ___" | $\sum\alpha_ik(x_i,x_{test})$ |
| "$w = \phi(X)\alpha$" | The representer theorem; $\phi(X)$'s $i$-th column is $\phi(x_i)$ |

---

## 19. COMMON MISTAKES

| # | Mistake | Fix |
|---|---|---|
| 1 | **Computing $\phi(x)$ explicitly** | Never. Use $k$. |
| 2 | Thinking $K$ is $d\times d$ | It's $n\times n$ |
| 3 | Forgetting the "+1" in $(x^Tx'+1)^d$ | Read the kernel definition given |
| 4 | Forgetting to centre $K$ (in Kernel PCA) | Double-centring formula |
| 5 | Believing Kernel PCA can reconstruct $x$ easily | Pre-image problem — it can't |
| 6 | Thinking kernel methods are always better | With $n$ huge, $O(n^3)$ kills you |
| 7 | Using $\sum k(x_i,x_t)$ without the $\alpha_i$ | The α weights are essential |
| 8 | Assuming any symmetric function is a kernel | Also needs PSD |

---

## 20. SHORTCUTS

| Situation | Shortcut |
|---|---|
| "Which is $K$?" MCQ | **Eliminate non-symmetric options** — often leaves exactly one |
| $x_{test} = \mathbf{0}$ | Every $k(x_i,0) = (0+1)^d = 1$ ⇒ $\hat y = \sum\alpha_i$ ([C·198]) |
| Some $\alpha_i$ unknown | Compute the kernel values first — the unknowns usually multiply 0 ([B·148]) |
| $K$ is 3×3 with a simple pattern | Solve $K\alpha=y$ by **subtracting equations**, not by inverting |
| Linear kernel | Kernel PCA ≡ PCA; kernel regression ≡ ordinary regression |
| $k(x_i,x_i)$ for poly kernel | $(\|x_i\|^2+1)^d$ — the diagonal is always the largest in a row (usually) |

---

## 21. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║              KERNEL PCA & THE KERNEL TRICK                       ║
╠══════════════════════════════════════════════════════════════════╣
║ WHY: PCA is linear. Real structure is often curved.              ║
║ HOW: map x → φ(x) into a high-dim space, do PCA there.           ║
║ TRICK: never compute φ. Use k(x,x') = φ(x)ᵀφ(x').                ║
║                                                                  ║
║ KERNELS                                                          ║
║   Linear      k = xᵀx'                                           ║
║   Polynomial  k = (xᵀx' + 1)^d       ← IITM'S FAVOURITE          ║
║   RBF         k = exp(−‖x−x'‖²/2σ²)  ← infinite dimensional      ║
║                                                                  ║
║ KERNEL MATRIX K ∈ ℝ^(n×n)                                        ║
║   Kᵢⱼ = k(xᵢ,xⱼ)  ·  symmetric  ·  PSD  ·  depends only on X     ║
║                                                                  ║
║ ALGORITHM                                                        ║
║   1. K                                                           ║
║   2. centre: K̃ = K − 1ₙK − K1ₙ + 1ₙK1ₙ                          ║
║   3. K̃β = nλβ                                                    ║
║   4. normalise βᵀβ = 1/(nλ)                                      ║
║   5. project: zⱼ(x) = Σᵢ βⱼᵢ k(xᵢ, x)                            ║
║                                                                  ║
║ REPRESENTER THEOREM (the big idea, reused in Weeks 5-6)          ║
║   w = Σᵢ βᵢ φ(xᵢ)   —  w lies in the span of the data            ║
║                                                                  ║
║ ⭐ KERNEL REGRESSION (what's actually tested)                     ║
║   w* = Xα ;  α = K⁻¹y  (or (K+λI)⁻¹y)                            ║
║   ŷ(x_test) = Σᵢ αᵢ k(xᵢ, x_test)                                ║
║                                                                  ║
║ PCA vs KPCA:  d×d vs n×n  ·  linear vs non-linear                ║
║               easy vs hard reconstruction                        ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 22. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** $x = [1,1]^T$, $x' = [2,0]^T$, $k(x,x')=(x^Tx'+1)^2$. Compute $k$.
> $x^Tx' = 2+0 = 2$; $k = 3^2 = \mathbf{9}$. *15 sec.*

**Q2.** How many rows does the kernel matrix have for 50 data points in $\mathbb{R}^{10}$?
> **50.** $K$ is $n\times n$, not $d\times d$. *Classic trap.*

**Q3.** Is $K$ symmetric?
> **Yes, always** — because $k(x_i,x_j) = k(x_j,x_i)$.

**Q4.** With a linear kernel, Kernel PCA equals ___?
> **Ordinary PCA.**

**Q5.** $x_{test} = \mathbf{0}$, poly kernel degree 3, $\alpha = [1, -2, 3]^T$. Prediction?
> All $k(x_i,\mathbf{0}) = (0+1)^3 = 1$ ⇒ $\hat y = 1-2+3 = \mathbf{2}$. *20 sec.*

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** $x_1=(1,0)$, $x_2=(0,1)$, $k = (1+x^Tx')^2$. Compute $K$.
> $K_{11}=(1+1)^2=4$; $K_{12}=(1+0)^2=1$; $K_{22}=4$.
> $K = \begin{bmatrix}4&1\\1&4\end{bmatrix}$

**Q7.** For Q6 with $y = [2,3]^T$, find $\alpha = K^{-1}y$.
> $4a+b=2$, $a+4b=3$. Multiply first by 4: $16a+4b=8$; subtract: $15a=5 \Rightarrow a=1/3$.
> Then $b = (3 - 1/3)/4 = (8/3)/4 = 2/3$. $\alpha = \mathbf{[1/3, 2/3]^T}$.

**Q8.** For Q7, predict at $x_{test}=(1,1)$.
> $k(x_1,t) = (1 + 1)^2 = 4$; $k(x_2,t) = (1+1)^2 = 4$.
> $\hat y = \frac13(4) + \frac23(4) = 4$. **Answer: 4.**

**Q9.** RBF kernel: what is $k(x,x)$?
> $\exp(0) = \mathbf{1}$. The RBF diagonal is always 1.

**Q10.** Feature-space dimension of a degree-2 polynomial kernel on 3 features?
> $\binom{3+2}{2} = \binom52 = \mathbf{10}$.

**Q11.** MSQ: What does $K(x,x')$ do in kernel regression? *(This is PYQ [D·118])*
> ✅ Computes similarity in a transformed feature space
> ✅ Captures non-linear relationships by implicit mapping to higher dimensions
> ❌ Ensures the model remains linear
> ❌ Reduces variance
> ❌ Minimises the loss function

**Q12.** Kernel PCA eigen-decomposes a matrix of what size?
> $n\times n$ (the centred kernel matrix).

**Q13.** Which is more expensive when $n = 10^6$, $d = 10$: PCA or Kernel PCA?
> **Kernel PCA** — $O(n^3) = 10^{18}$ vs PCA's $O(d^3) = 1000$.

**Q14.** True/False: Kernel PCA can easily reconstruct the original $x$.
> **FALSE.** The pre-image problem has no closed-form solution.

**Q15.** Poly kernel $d=2$, $x=[2,1]$, $x'=[1,3]$. Find $k$.
> $x^Tx' = 2+3=5$; $k = 6^2 = \mathbf{36}$.

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** Why is $K$ positive semi-definite?
> $v^TKv = v^T\Phi^T\Phi v = \|\Phi v\|^2 \ge 0$ where $\Phi$ has $\phi(x_i)$ as columns.

**Q17.** Can $k(x,x') = x^Tx' - 1$ be a valid kernel?
> **No.** Take $x = 0$: $k(0,0) = -1 < 0$, but $k(x,x) = \|\phi(x)\|^2 \ge 0$ always. ⇒ not PSD.

**Q18.** If all points are identical, what is $\tilde K$ after centring?
> $K$ is a constant matrix $c\mathbf{J}$; double-centring gives $\tilde K = \mathbf{0}$ ⇒ no components.

**Q19.** Why does the representer theorem matter computationally?
> It reduces an infinite-dimensional search for $w$ to a finite $n$-dimensional search
> for $\alpha$. **Without it, kernel methods would be impossible.**

**Q20.** RBF with $\sigma \to 0$. What is $K$?
> $K \to I$. Every point is only similar to itself ⇒ maximum overfitting.

**Q21.** RBF with $\sigma\to\infty$. What is $K$?
> $K \to$ all-ones matrix. Everything is identical ⇒ maximum underfitting.

**Q22.** How is "$w$ lies in the span of the data" (Kernel PCA) related to PYQ [A·163]?
> **They are the same theorem.** [A·163] states $w^*$ lies in the span of the data
> points for ordinary least squares; here it's $w=\sum\beta_i\phi(x_i)$ in feature
> space. **Both come from the normal equations.**

**Q23.** Why does the kernel trick require the algorithm to depend only on inner products?
> Because $k$ replaces only $\phi(x)^T\phi(x')$. If the algorithm needed $\phi(x)$
> individually (e.g. to compute a coordinate), the trick wouldn't apply.

**Q24.** Two concentric circles. Which kernel would you pick?
> **RBF**, or a polynomial kernel of degree 2 (since $\|x\|^2$ is a degree-2 monomial,
> which is exactly the separating feature).

**Q25.** Is $k_1 - k_2$ a valid kernel if both $k_1,k_2$ are?
> **Not in general** — the difference of two PSD matrices need not be PSD.

### LEVEL 4 — HARD (5)

**Q26.** Show that $k(x,x') = (x^Tx')^2$ in $\mathbb{R}^2$ corresponds to
$\phi(x) = [x_1^2, \sqrt2x_1x_2, x_2^2]^T$.
> $\phi(x)^T\phi(x') = x_1^2x_1'^2 + 2x_1x_2x_1'x_2' + x_2^2x_2'^2 = (x_1x_1'+x_2x_2')^2 = (x^Tx')^2$ ✅

**Q27.** What is the maximum number of non-zero eigenvalues of $\tilde K$?
> $n - 1$ (centring removes one degree of freedom — exactly as in PCA).

**Q28.** In kernel ridge regression, $\alpha = (K+\lambda I)^{-1}y$. What happens as $\lambda\to\infty$?
> $\alpha \to 0$ ⇒ $\hat y \to 0$ everywhere. Total shrinkage, same as ordinary Ridge.

**Q29.** Why is centring in feature space harder than in input space?
> Because $\mu_\phi = \frac1n\sum\phi(x_i)$ lives in a space we never construct. We
> must express the centred inner products purely in terms of $K$ — hence the
> double-centring formula.

**Q30.** Prove $k_1k_2$ is a valid kernel.
> If $k_1 = \phi_1^T\phi_1$ and $k_2 = \phi_2^T\phi_2$, then the tensor product feature
> map $\phi(x) = \phi_1(x)\otimes\phi_2(x)$ gives
> $\phi(x)^T\phi(x') = (\phi_1^T\phi_1')(\phi_2^T\phi_2') = k_1k_2$ ✅

### LEVEL 5 — MIXED (10)

**Q31.** *(PYQ [B·148] style)* $X = \begin{bmatrix}1&0&-1&0\\0&1&0&-1\end{bmatrix}$,
$\alpha = [\alpha_1, -0.625, \alpha_3, \alpha_4]$, poly kernel $d=2$. Prediction at $(1,1)$ is 0. Find $\alpha_1$.
> $k$'s: $(1+1)^2=4$, $(1+1)^2=4$, $(1-1)^2=0$, $(1-1)^2=0$.
> $0 = 4\alpha_1 - 2.5 + 0 + 0 \Rightarrow \alpha_1 = \mathbf{0.625}$ ✅

**Q32.** Compare Kernel PCA and Kernel K-Means in one line each.
> KPCA: non-linear **dimensionality reduction**. Kernel K-Means: non-linear **clustering**.
> Both replace $x^Tx'$ with $k(x,x')$ and both need the $n\times n$ matrix.

**Q33.** Kernel regression + Ridge: write the α formula.
> $\alpha = (K + \lambda I)^{-1}y$. The $\lambda I$ also guarantees invertibility.

**Q34.** Why does adding $\lambda I$ guarantee $K+\lambda I$ is invertible?
> $K$ is PSD with $\lambda_j \ge 0$; adding $\lambda I$ shifts every eigenvalue to
> $\lambda_j + \lambda > 0$ ⇒ non-singular.

**Q35.** MSQ — which are true about the kernel matrix?
> ✅ symmetric · ✅ PSD · ✅ $n\times n$ · ❌ depends on labels $y$ · ❌ always invertible

**Q36.** Data in $\mathbb{R}^{1000}$, only 20 points. PCA or Kernel PCA?
> **Kernel PCA is cheaper** ($20^3$ vs $1000^3$) — and with a linear kernel it gives
> the identical answer. This is the "kernel trick as a computational trick" case.

**Q37.** Connect the kernel trick to the KNN "lazy learner" idea (Week 7).
> Both must **store the entire training set** at prediction time. Kernel methods need
> $k(x_i, x_{test})$ for every $i$; KNN needs $d(x_i,x_{test})$ for every $i$. Same
> $O(n)$ prediction cost, same memory burden.

**Q38.** $k(x,x') = \exp(x^Tx')$. Valid?
> **Yes** — $\exp$ of a valid kernel is a valid kernel (closure property).

**Q39.** In [E·114], three of four options for $K$ were non-symmetric. Time to answer?
> **~5 seconds.** Scan for symmetry, pick the only symmetric option. **Use this.**

**Q40.** Summarise the exam value of this entire volume in one sentence.
> Kernel PCA itself is ~0 marks, but the kernel machinery (compute $k$, build $K$,
> $\hat y=\sum\alpha_ik$) is worth **~26 marks** across the PYQ set via kernel regression.

---

## 23. PREDICTED IITM QUESTIONS

| # | Prediction | Difficulty | Confidence |
|---|---|---|---|
| 1 | Compute $K$ for 3 points with poly kernel | ⭐⭐ | 45% *(as kernel regression)* |
| 2 | $\hat y = \sum\alpha_ik(x_i,x_{test})$ numeric | ⭐⭐⭐ | **80%** |
| 3 | MSQ: role of the kernel function | ⭐⭐ | 40% |
| 4 | Solve $K\alpha = y$ for a 2×2 or 3×3 system | ⭐⭐⭐ | 35% |
| 5 | "Kernel PCA vs PCA" conceptual MCQ | ⭐⭐ | 10% |
| 6 | Valid kernel / Mercer condition | ⭐⭐⭐ | 8% |

**Kernel PCA specifically: ~8% chance. Kernel regression: ~80% chance.**

---

## 24. VOLUME 3 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why it exists · motivation · intuition · analogy | §1–3 |
| Kernel trick explained | §4 |
| All kernel functions + the IITM favourite | §5 |
| Valid kernels · Mercer · closure | §6 |
| Kernel matrix + worked PYQ | §7 |
| Full algorithm | §8 |
| Full derivation (why $K$, not $C$) | §9 |
| Centring problem | §10 |
| PCA vs KPCA comparison table | §11 |
| Limitations · edge cases | §12–13 |
| Flowchart | §14 |
| Memory tricks | §15 |
| Connections | §16 |
| **Kernel regression (the tested part)** | §17 |
| IITM wording · common mistakes · shortcuts | §18–20 |
| One-page summary | §21 |
| Practice L1–L5 (40 Qs) | §22 |
| Predicted questions | §23 |

---

**→ Continue to VOLUME 4: Week 3 — K-Means & Kernel K-Means**
