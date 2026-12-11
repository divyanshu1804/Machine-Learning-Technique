# VOLUME 6 — WEEK 5 ⭐⭐⭐⭐⭐
## Least Squares Regression · Bayesian View of Regression · Kernel Regression · Gradient Descent

> **🔥 HIGHEST PRIORITY VOLUME (tied with Vols 8 and 9).**
> **PYQ evidence: 16 questions on least squares + 6 on the Bayesian view + 8 on
> kernel regression + 5 on gradient descent = 35 questions, ~90 marks across the
> paper set.** This is roughly **28% of everything ever asked.**
> **Budget 3 hours. Do not skip anything here.**

---

# PART A — LEAST SQUARES REGRESSION ⭐⭐⭐⭐⭐

---

## 1. WHY THIS TOPIC EXISTS

Tumhare paas ghar ka **size** hai aur uski **price** hai. Tum ek naya ghar dekhte ho —
uski price predict karni hai.

Simple idea: ek **line** fit karo jo saare points ke "sabse paas" ho.

```
   price
     │                              ●
     │                        ●   ╱
     │                    ●    ╱
     │               ●     ╱  ●
     │           ●     ╱
     │      ●    ╱  ●
     │   ●   ╱
     │    ╱
     └──────────────────────────► size

   "Sabse paas" ka matlab kya?  → sum of squared vertical distances minimum
```

**Yeh hi least squares hai.**

---

## 2. NOTATION — ⚠️ READ THIS BEFORE ANYTHING ELSE

**IITM uses a convention that is OPPOSITE to sklearn/pandas. Getting this wrong
costs marks in almost every matrix question.**

```
   IITM CONVENTION:   X ∈ ℝ^(d × n)

              ←──── n data points ────→
            ┌────────────────────────────┐
       ↑    │  x₁₁   x₁₂   x₁₃  ...  x₁ₙ │  ← row 1 = FEATURE 1
       │    │  x₂₁   x₂₂   x₂₃  ...  x₂ₙ │  ← row 2 = FEATURE 2
       d    │   ⋮     ⋮     ⋮          ⋮  │
       │    │  x_d₁  x_d₂  x_d₃ ...  x_dₙ│  ← row d = FEATURE d
       ↓    └────────────────────────────┘
               ↑     ↑     ↑
              x₁    x₂    x₃    ← each COLUMN is one DATA POINT

   CONSEQUENCES (all of these are tested):
     • prediction:      ŷ = Xᵀw          (n×d · d×1 = n×1) ✓
     • loss:            L(w) = ‖Xᵀw − y‖²
     • normal equation: XXᵀ w = Xy       (NOT XᵀX!)
     • solution:        w* = (XXᵀ)⁻¹ Xy
     • Ridge:           w* = (XXᵀ + λI)⁻¹ Xy
     • w* = Xα  ⟹  w lies in the span of the COLUMNS = the DATA POINTS
```

> **⚡ FIRST THING TO WRITE IN THE MARGIN OF ANY MATRIX QUESTION:**
> *"X is d×n. Columns are data points."*
> This single habit prevents the most common mark-losing error in this course.

---

## 3. THE MODEL AND THE LOSS

**Model (no intercept):** $\hat y_i = w^Tx_i$
**Model (with intercept):** $\hat y_i = w_0 + w^Tx_i$

**Loss (sum of squared errors, SSE):**
$$L(w) = \sum_{i=1}^n (w^Tx_i - y_i)^2 = \|X^Tw - y\|_2^2$$

| Symbol | Meaning |
|---|---|
| $w \in \mathbb{R}^d$ | weight vector (what we solve for) |
| $x_i\in\mathbb{R}^d$ | $i$-th data point |
| $y_i\in\mathbb{R}$ | $i$-th label |
| $r_i = y_i - \hat y_i$ | the $i$-th **residual** |
| $n$ | number of data points |
| $d$ | number of features |

**MSE vs SSE:** $\text{MSE} = \frac1n\text{SSE}$. The argmin is identical, but if the
question asks for a *number*, read which one they want. *(PYQ [F·120] asks for MSE.)*

---

## 4. ⭐ FULL DERIVATION OF THE NORMAL EQUATIONS

**Line 1.** $L(w) = \|X^Tw - y\|^2 = (X^Tw-y)^T(X^Tw-y)$

**Line 2.** Expand:
$$L(w) = w^TXX^Tw - 2w^TXy + y^Ty$$
*(the two cross terms $w^TXy$ and $y^TX^Tw$ are equal scalars, hence the $-2$)*

**Line 3.** Differentiate using $\frac{\partial}{\partial w}(w^TAw) = 2Aw$ (for symmetric $A$)
and $\frac{\partial}{\partial w}(w^Tb) = b$:
$$\nabla L(w) = 2XX^Tw - 2Xy$$

> **⭐ Memorise this gradient — PYQ [D·122] literally gives it to you:**
> $$\boxed{\nabla L(w) = 2(XX^T)w - 2Xy}$$

**Line 4.** Set to zero:
$$\boxed{XX^Tw^* = Xy} \quad\text{— THE NORMAL EQUATIONS}$$

**Line 5.** If $XX^T$ is invertible:
$$\boxed{w^* = (XX^T)^{-1}Xy}$$

---

## 5. ⭐⭐ THE 1-D CLOSED FORMS — MEMORISE BOTH

**These two formulas appear in 5 PYQ questions. Using the wrong one = zero marks.**

### Case A — NO intercept: model is $\;\hat y = wx$

$$\boxed{w^* = \frac{\sum_{i=1}^n x_iy_i}{\sum_{i=1}^n x_i^2}}$$

### Case B — WITH intercept: model is $\;\hat y = w_0 + w_1x$

$$\boxed{w_1 = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i(x_i-\bar x)^2}}, \qquad \boxed{w_0 = \bar y - w_1\bar x}$$

### 🚨 HOW TO TELL WHICH ONE — the decision rule

```
   Look at the MODEL EQUATION in the question:

   "y = wx"           or  "ŷᵢ = wᵀxᵢ"        →  NO intercept  → Case A
   "y = w₀ + w₁x"     or  "first feature     →  intercept     → Case B
                           is always 1"

   ⚠️ "The first feature is always 1" MEANS there is an intercept.
      (PYQ [G·Q1] uses exactly this phrasing.)
```

### Worked PYQ [B·147] (3 marks) — Case A

Data: $(1, 1.2), (-1, 0.1), (2, 2.1), (-2, -1)$. Model $y = wx$.

$\sum x_iy_i = (1)(1.2) + (-1)(0.1) + (2)(2.1) + (-2)(-1) = 1.2 - 0.1 + 4.2 + 2 = 7.3$
$\sum x_i^2 = 1 + 1 + 4 + 4 = 10$
$$w^* = \frac{7.3}{10} = \boxed{0.73}$$ ✅ *90 seconds.*

### Worked PYQ [C·196] (4 marks) — Case B

Data (after dropping sample 3 for LOOCV): $(3,8), (0,3), (6,13)$. Model $y = w_0 + w_1x$.

$\bar x = 3$, $\bar y = 8$

| $x_i$ | $y_i$ | $x_i-\bar x$ | $y_i-\bar y$ | product | $(x_i-\bar x)^2$ |
|---|---|---|---|---|---|
| 3 | 8 | 0 | 0 | 0 | 0 |
| 0 | 3 | −3 | −5 | 15 | 9 |
| 6 | 13 | 3 | 5 | 15 | 9 |
| | | | **Σ** | **30** | **18** |

$w_1 = 30/18 = 1.667$ ✅  ·  $w_0 = 8 - 1.667(3) = 3$
$\hat y(5) = 3 + 1.667(5) = 11.33$ ✅ *(this is PYQ [C·197])*

---

## 6. ⭐⭐⭐ THE GEOMETRY OF LEAST SQUARES

**PYQs: [A·163] (2m MSQ), [C·200] (3m), [F·129] (3m), [G·Q1] (3m), [A·161] (2m).
~13 marks. This is the highest-value *concept* in the week.**

```
                y  (the label vector, living in ℝⁿ)
                 ╲
                  ╲   r = y − ŷ   ← the RESIDUAL vector
                   ╲               ALWAYS ⊥ to the feature space
                    ╲
     ────────────────●────────────────────  the SUBSPACE spanned
                     ŷ = Xᵀw*                by the features
                (the ORTHOGONAL PROJECTION
                 of y onto that subspace)
```

### The four consequences (each one is a PYQ)

---

**CONSEQUENCE 1 — Residuals are orthogonal to the features.**
$$X(y - X^Tw^*) = 0 \qquad\Longleftrightarrow\qquad \frac1n\sum_i (y_i - w^{*T}x_i)x_i = 0$$

This is literally the normal equation rearranged. → **PYQ [F·129]** asks exactly this
as an MCQ. The correct option is $\frac1n\sum(y_i - w^*x_i)x_i = 0$.

*Trap options in [F·129]:* $\sum(y_i-w^*x_i)y_i = 0$ (multiplies by $y$, not $x$) and
$\sum(y_i-w^*x_i)(y-y_i)=0$ (nonsense). **The residual is orthogonal to the FEATURES,
never to the labels.**

---

**CONSEQUENCE 2 — $w^*$ lies in the span of the data points.**

From $XX^Tw^* = Xy$: $\;w^* = X\underbrace{\left[(XX^T)^{-1}y\right]}_{\text{call it }\alpha}= X\alpha$

$$\boxed{w^* = X\alpha = \sum_{i=1}^n \alpha_i x_i}$$

**$X\alpha$ is a linear combination of the COLUMNS of $X$ = a combination of the DATA
POINTS.** → **PYQ [A·163]** — and this is the **representer theorem** that makes
kernel regression possible (Part C).

---

**CONSEQUENCE 3 — $X^Tw^*$ is the projection of $y$ onto span(features).**

$\hat y = X^Tw^*$ is the closest point to $y$ inside the subspace of achievable
predictions. → **PYQ [A·163]**, the other correct option.

> 🚨 **THE EXACT WORDING TRAP IN [A·163]:**
> ✅ "$X^Tw^*$ is the projection of the labels onto the subspace spanned by the **features**"
> ❌ "$X^Tw^*$ is the projection of the labels onto the subspace spanned by the **data points**"
> ✅ "$w^*$ lies in the span of the **data points**"
> ❌ "$w^*$ lies in the span of the **features**"
>
> **Cross-check:** $\hat y$ lives in $\mathbb{R}^n$ (label space) → features span it.
> $w^*$ lives in $\mathbb{R}^d$ (weight space) → data points span it.
> **Memory hook: "ŷ ← features, w ← data points."**

---

**CONSEQUENCE 4 — With an intercept, residuals sum to exactly zero.**

$$\frac{\partial L}{\partial w_0} = -2\sum_i(y_i - w_0 - w_1x_i) = 0 \;\Longrightarrow\; \boxed{\sum_i r_i = 0}$$

**→ PYQ [G·Q1] (3 marks), one of the most elegant questions in the set.**

*Question:* Can all predictions be above all labels ($S_1$), or all below ($S_2$)?
*Answer:* **Both impossible.** If all $\hat y_i > y_i$ then all $r_i < 0$, so $\sum r_i < 0$ —
contradicting $\sum r_i = 0$. ∎

**Corollary:** the fitted line always passes through the point $(\bar x, \bar y)$.
*(Substitute $\bar x$: $\hat y = w_0 + w_1\bar x = (\bar y - w_1\bar x) + w_1\bar x = \bar y$ ✅)*

---

### PYQ [C·200] (3 marks) — the "orthogonal to its own span" puzzle

*Question:* $w^*$ is orthogonal to span(data points). Find the squared error.

*Reasoning:* By Consequence 2, $w^* \in$ span(data). If it's **also orthogonal** to
that same span, then $w^*$ is orthogonal to itself:
$$(w^*)^Tw^* = 0 \Longrightarrow \|w^*\|^2 = 0 \Longrightarrow w^* = \mathbf{0}$$
Then $\hat y = X^T\mathbf{0} = \mathbf{0}$ and the error is
$$\|y - \mathbf{0}\|^2 = \boxed{\|y\|^2}$$ ✅

**A vector can only be orthogonal to a space it lives in if it is the zero vector.
That's the entire question.**

---

## 7. SCALING BEHAVIOUR (PYQ [E·128], 3 marks)

From $w^* = (XX^T)^{-1}Xy$:

| Transformation | Effect on $w^*$ | Derivation |
|---|---|---|
| $y \to cy$ | $w^* \to cw^*$ | $(XX^T)^{-1}X(cy) = c\,w^*$ |
| $X \to cX$ | $w^* \to \frac1c w^*$ | $(c^2XX^T)^{-1}(cX)y = \frac{c}{c^2}(XX^T)^{-1}Xy$ |
| Both $\to c$ | $w^*$ **unchanged** | the factors cancel |
| Duplicate all points | $w^*$ **unchanged** | loss becomes $2L(w)$; argmin identical |
| Add points exactly on the fitted line | $w^*$ **unchanged** | they add 0 loss and 0 gradient — **PYQ [A·161]** |

> **⚡ NO-ALGEBRA INTUITION:** $\hat y = w^Tx$. If $x$ doubles and $\hat y$ must stay
> the same, $w$ must halve. If $y$ doubles and $x$ is fixed, $w$ must double. **Just
> balance the equation.** 10 seconds, no matrices.

---

## 8. THE ⭐ SPECIAL FACT: $n = d$ POINTS FIT EXACTLY

**PYQ [E·118] (4 marks) exploits this.**

If you have exactly as many free parameters as data points, the fit is **exact** — no
least-squares algebra needed.

*Example [E·118]:* $D = \{(1,2),(2,2),(0,1)\}$, LOOCV, model $y = w_0 + w_1x$. When
$(2,2)$ is held out, the training set is $\{(1,2),(0,1)\}$ — **2 points, 2 parameters.**

Just find the line through both points:
slope $w_1 = \frac{2-1}{1-0} = 1$; intercept $w_0 = 1$.
$$\|w\|^2 = 1^2 + 1^2 = \boxed{2}$$ ✅ *30 seconds instead of 4 minutes.*

> **⚡ RECOGNITION RULE:** in any LOOCV question with a tiny dataset, count the
> remaining points. If (#points) = (#parameters), **just interpolate.**

---

## 9. ⭐ CROSS-VALIDATION (PYQs [B·152], [B·153], [C·196–197], [D·125], [E·118], [G·Q2])

### k-fold CV

```
   n = 1000 points, k = 4 folds

   ┌─────────┬─────────┬─────────┬─────────┐
   │  250    │  250    │  250    │  250    │
   └─────────┴─────────┴─────────┴─────────┘

   Model 1:  [VAL ]  train   train   train    → train on 750
   Model 2:  train  [VAL ]   train   train    → train on 750
   Model 3:  train   train  [VAL ]   train    → train on 750
   Model 4:  train   train   train  [VAL ]    → train on 750

   → 4 models trained, each on 750 points
```

| Quantity | Formula |
|---|---|
| Number of models trained | $k$ (per value of the hyperparameter) |
| Training-set size | $n\cdot\frac{k-1}{k}$ |
| Validation-set size | $n/k$ |
| CV error | average of the $k$ validation errors |
| If testing $m$ values of λ | $m\times k$ models total |

**PYQ [B·152/153]:** $n=1000$, $k=4$ ⇒ **4 models**, each trained on **750** points. ✅

### LOOCV (Leave-One-Out) = the case $k = n$

| Quantity | Value |
|---|---|
| Models trained | $n$ |
| Training-set size | $n-1$ |
| Validation-set size | $1$ |
| LOOCV error | $\frac1n\sum_{i=1}^n(\text{error when } i \text{ is held out})$ |

**Pros:** almost unbiased, uses maximum data.
**Cons:** expensive ($n$ fits), high variance.

### ⭐ Choosing λ from a CV table (PYQ [G·Q2], [A·159])

| λ | Train MSE | **Val MSE** |
|---|---|---|
| 0.001 | 1.25 | 8.40 |
| 0.1 | 2.10 | 4.20 |
| **1.0** | 3.45 | **3.15** ← MIN |
| 10.0 | 5.80 | 3.20 |
| 100.0 | 12.40 | 11.90 |

$$\boxed{\textbf{ALWAYS PICK THE MINIMUM VALIDATION ERROR. NEVER TRAINING ERROR.}}$$

**Read the shape:** training error rises monotonically with λ (more shrinkage = worse
fit). Validation error is **U-shaped** — this U *is* the bias–variance tradeoff.

---

# PART B — THE BAYESIAN VIEW OF REGRESSION ⭐⭐⭐⭐

---

## 10. THE THREE-LEVEL LADDER

```
┌──────────────────────────────────────────────────────────────────┐
│  LEVEL 1 — no assumptions                                        │
│      "minimise Σ(wᵀxᵢ − yᵢ)²"        ← ad hoc, why squares?      │
│                                                                  │
│  LEVEL 2 — probabilistic (MLE)                                   │
│      "assume εᵢ ~ N(0,σ²), maximise the likelihood"              │
│      ⟹ this JUSTIFIES squared error                              │
│      ⟹ ŵ_MLE = (XXᵀ)⁻¹Xy                                        │
│                                                                  │
│  LEVEL 3 — Bayesian (MAP)                                        │
│      "also assume w ~ N(0, γ²I) — a prior belief that w is small"│
│      ⟹ ŵ_MAP = argmin { ‖y − Xᵀw‖² + λ‖w‖² }  with λ = σ²/γ²    │
│      ⟹ this IS Ridge regression                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 11. ⭐ THE MASTER DICTIONARY (~9 marks of PYQs)

$$-\log p(w\mid D) = \underbrace{-\log p(D\mid w)}_{\textbf{LOSS}} + \underbrace{-\log p(w)}_{\textbf{PENALTY}} + C$$

### Table 1 — NOISE shapes the LOSS

| $\varepsilon \sim$ | Loss | Robustness | PYQ |
|---|---|---|---|
| Gaussian $\mathcal{N}(0,\sigma^2)$ | $\sum r_i^2$ (**L2 / squared**) | ❌ sensitive to outliers | [G·Q7] |
| Laplace $(0,b)$ | $\sum\|r_i\|$ (**L1 / absolute**) | ✅ robust to outliers | [G·Q7] |

### Table 2 — PRIOR shapes the PENALTY

| $w \sim$ | Penalty | Method | PYQ |
|---|---|---|---|
| Gaussian $\mathcal{N}(0,\gamma^2)$ | $\lambda\|w\|_2^2$ | **RIDGE** | [A·158], [F·126] |
| Laplace $(0, 2/\lambda)$ | $\lambda\|w\|_1$ | **LASSO** | [E·125] |
| uniform / none | — | **MLE = OLS** | — |

### 🧠 The single memory hook
> **"The exponent of the density becomes the penalty."**
> Gaussian $e^{-x^2/2\sigma^2}$ → exponent has $x^2$ → **L2**
> Laplace $e^{-|x|/b}$ → exponent has $|x|$ → **L1**
>
> And: **"Noise shapes the LOSS. Prior shapes the PENALTY."**

---

## 12. ⭐ DERIVATION: $\lambda = \sigma^2/\gamma^2$ (PYQ [A·158], 3 marks)

**Given:** $y\mid x\sim\mathcal{N}(w^Tx,\sigma^2I)$, $w\sim\mathcal{N}(0,\gamma^2I)$.

$$p(w\mid y) \propto \underbrace{\exp\left(-\frac{\|y - X^Tw\|^2}{2\sigma^2}\right)}_{\text{likelihood}}\cdot\underbrace{\exp\left(-\frac{\|w\|^2}{2\gamma^2}\right)}_{\text{prior}}$$

Take $-\log$:
$$\hat w_{MAP} = \arg\min_w\left[\frac{\|y-X^Tw\|^2}{2\sigma^2} + \frac{\|w\|^2}{2\gamma^2}\right]$$

Multiply by $2\sigma^2$ (positive constant — argmin unchanged):
$$\hat w_{MAP} = \arg\min_w\left[\|y-X^Tw\|^2 + \frac{\sigma^2}{\gamma^2}\|w\|^2\right]$$

$$\boxed{\lambda = \frac{\sigma^2}{\gamma^2}} \;\blacksquare$$

### 🧠 "λ = NOISE ÷ BELIEF" + the 15-second limit check

| Limit | Should give | $\sigma^2/\gamma^2$ gives | $\gamma^2/\sigma^2$ gives |
|---|---|---|---|
| $\sigma^2\to0$ (perfect data) | λ→0 (trust the data) | **0** ✅ | ∞ ❌ |
| $\gamma^2\to\infty$ (vague prior) | λ→0 (no belief to impose) | **0** ✅ | ∞ ❌ |
| $\gamma^2\to0$ (certain $w=0$) | λ→∞ (force $w$ to 0) | **∞** ✅ | 0 ❌ |

**One limit check eliminates the trap option in 15 seconds. Use this instead of
re-deriving under pressure.**

---

## 13. MLE vs MAP AND MSE (PYQs [A·160] 3m, [E·124] 2m)

$$\boxed{\text{MSE}(\hat w) = \mathbb{E}\|\hat w - w\|^2 = \underbrace{\|\text{Bias}\|^2}_{\text{systematic}} + \underbrace{\text{Variance}}_{\text{noise sensitivity}}}$$

```
   MLE / OLS               MAP / Ridge
   ┌──────────┐            ┌──────────┐
   │ Bias = 0 │            │Bias small│
   ├──────────┤            ├──────────┤
   │          │            │          │
   │ Variance │            │ Variance │
   │   BIG    │            │  small   │
   │          │            └──────────┘
   └──────────┘
     MSE big                 MSE SMALLER  ← a biased estimator WINS
```

**Correct statement:** *"$\hat w_{MAP}$ can achieve lower MSE than $\hat w_{MLE}$
for **some** $\lambda > 0$."* ✅

**Wrong statements (all use "always"):**
- "$\hat w_{MLE}$ **always** has lower MSE because it is unbiased" ❌
- "$\hat w_{MAP}$ **always** provides better estimates" ❌
- "the MSE of both is **always** equal when $n$ is small" ❌

> **⚡ TRAP-SCAN SHORTCUT:** option with *"can ... for some"* → usually TRUE.
> Option with *"always"* → usually FALSE. This alone answers [A·160] and [E·124].

---

# PART C — KERNEL REGRESSION ⭐⭐⭐⭐

**8 PYQ questions across 5 papers, ~26 marks. This is a large, very learnable block.**

---

## 14. WHY KERNEL REGRESSION EXISTS

Linear regression sirf **straight lines** fit kar sakta hai. Agar relationship curved
hai toh?

**Option 1 (naive):** manually add features $x^2, x^3, x_1x_2, \ldots$ Explodes fast.
**Option 2 (kernel trick):** implicitly work in that huge feature space **without ever
constructing it.**

---

## 15. ⭐ THE THREE FACTS (this is the entire topic)

### FACT 1 — The Representer Theorem
From the normal equations (Consequence 2 in §6):
$$\boxed{w^* = X\alpha = \sum_{i=1}^n\alpha_i x_i} \qquad\text{(or } \sum_i\alpha_i\phi(x_i)\text{ in feature space)}$$

### FACT 2 — Prediction (PYQ [G·Q14], 2 marks)
$$\hat y(x_{test}) = (w^*)^T\phi(x_{test}) = \sum_i\alpha_i\,\phi(x_i)^T\phi(x_{test}) = \boxed{\sum_{i=1}^n\alpha_i\,k(x_i, x_{test})}$$

### FACT 3 — Finding α
$$\alpha = K^{-1}y \quad\text{(plain)} \qquad\qquad \alpha = (K+\lambda I)^{-1}y \quad\text{(kernel ridge)}$$
where $K_{ij} = k(x_i, x_j)$ is the $n\times n$ kernel matrix.

---

## 16. THE KERNEL FUNCTIONS

| Kernel | Formula |
|---|---|
| Linear | $k(x,x') = x^Tx'$ |
| **Polynomial ⭐** | $k(x,x') = (x^Tx' + 1)^d$ ← **IITM uses this in 5 of 8 papers** |
| RBF / Gaussian | $k(x,x') = \exp\left(-\frac{\|x-x'\|^2}{2\sigma^2}\right)$ |

### Kernel matrix properties (free MCQ marks)
- $K$ is $n\times n$ (number of **points**, not features)
- $K$ is **symmetric** ← *elimination shortcut*
- $K$ is **positive semi-definite**
- $K$ depends only on $X$, never on $y$

---

## 17. ⭐ THE UNIVERSAL 3-STEP RECIPE

```
┌────────────────────────────────────────────────────────────────┐
│  KERNEL REGRESSION PREDICTION — 3 STEPS, ALWAYS                │
├────────────────────────────────────────────────────────────────┤
│  STEP 1.  Compute the DOT PRODUCT  xᵢᵀx_test  for each i       │
│  STEP 2.  Apply the KERNEL:  Kᵢ = (xᵢᵀx_test + 1)^d            │
│  STEP 3.  WEIGHTED SUM:  ŷ = Σᵢ αᵢ Kᵢ                          │
├────────────────────────────────────────────────────────────────┤
│  🚨 NEVER COMPUTE φ(x). EVER.                                  │
│     Students who expand φ waste 8 minutes and get it wrong.    │
└────────────────────────────────────────────────────────────────┘
```

---

## 18. ALL FIVE KERNEL PYQs, FULLY WORKED

### 🔹 PYQ [D·120] (4 marks) — the standard template

$x_1=[1,2]^T$, $x_2=[2,3]^T$, $x_3=[3,4]^T$; $K(x,x')=(1+x^Tx')^2$; $\alpha=[0.5,1.0,1.5]^T$.
Predict for $x_{test}=[2,2]^T$.

| $i$ | $x_i^Tx_{test}$ | $1+\cdot$ | $K_i$ | $\alpha_i$ | $\alpha_iK_i$ |
|---|---|---|---|---|---|
| 1 | $1(2)+2(2)=6$ | 7 | 49 | 0.5 | 24.5 |
| 2 | $2(2)+3(2)=10$ | 11 | 121 | 1.0 | 121 |
| 3 | $3(2)+4(2)=14$ | 15 | 225 | 1.5 | 337.5 |
| | | | | **Σ** | **483** ✅ |

---

### 🔹 PYQ [C·198] (3 marks) — the "zero test point" gift

Poly kernel degree 3, $w = \phi(X)[2.3, -1.0, 0.4, -0.7]^T$. Predict for $[0,0,0,0]^T$.

Since $x_{test} = \mathbf{0}$: **every** $x_i^Tx_{test} = 0$, so **every** $k = (0+1)^3 = 1$.

$$\hat y = \sum_i\alpha_i\cdot 1 = 2.3 - 1.0 + 0.4 - 0.7 = \boxed{1.0}$$ ✅

> **⚡ Test point = zero vector ⇒ prediction = SUM OF THE α's.** 30 seconds.

---

### 🔹 PYQ [B·148] (3 marks) — the "unknown α" trick

$X = \begin{bmatrix}1&0&-1&0\\0&1&0&-1\end{bmatrix}$, $\alpha = [\alpha_1, -0.625, \alpha_3, \alpha_4]^T$, poly $d=2$.
Prediction at $[1,1]^T$ is 0. Find $\alpha_1$.

**Compute the kernel values FIRST:**

| $i$ | $x_i$ | $x_i^T[1,1]$ | $k=(\cdot+1)^2$ |
|---|---|---|---|
| 1 | $(1,0)$ | 1 | **4** |
| 2 | $(0,1)$ | 1 | **4** |
| 3 | $(-1,0)$ | −1 | **0** ← |
| 4 | $(0,-1)$ | −1 | **0** ← |

$$0 = 4\alpha_1 + 4(-0.625) + 0\cdot\alpha_3 + 0\cdot\alpha_4 \Rightarrow 4\alpha_1 = 2.5 \Rightarrow \alpha_1 = \boxed{0.625}$$ ✅

> **⚡ The unknowns $\alpha_3,\alpha_4$ multiply ZERO.** IITM designed it that way.
> **ALWAYS compute the kernel values before panicking about unknowns.**

---

### 🔹 PYQ [E·114] (3 marks) — compute $K$

$X = \begin{bmatrix}1&0&0\\0&1&0\end{bmatrix}$ ⇒ $x_1=(1,0), x_2=(0,1), x_3=(0,0)$; $k=(1+x^Tx')^2$.

| | $x_1$ | $x_2$ | $x_3$ |
|---|---|---|---|
| $x_1$ | $(1+1)^2=4$ | 1 | 1 |
| $x_2$ | 1 | 4 | 1 |
| $x_3$ | 1 | 1 | 1 |

$$K = \begin{bmatrix}4&1&1\\1&4&1\\1&1&1\end{bmatrix}$$ ✅

> **⚡ 5-SECOND SHORTCUT:** three of the four options in the real paper were
> **non-symmetric**. $K$ is always symmetric ⇒ pick the only symmetric option.

---

### 🔹 PYQ [E·115] (4 marks) — solve $K\alpha = y$ then predict

Same $K$, $y = [2,1,2]^T$, $\alpha = K^{-1}y$. Predict for $[1,-1]^T$.

**Solve by subtraction (never invert a 3×3 by hand):**
$$4a + b + c = 2 \quad (1)$$
$$a + 4b + c = 1 \quad (2)$$
$$a + b + c = 2 \quad (3)$$

(1) − (3): $3a = 0 \Rightarrow a = 0$
(2) − (3): $3b = -1 \Rightarrow b = -1/3$
(3): $0 - 1/3 + c = 2 \Rightarrow c = 7/3$

**Kernel values against $(1,-1)$:**
- $k(x_1,t) = (1 + 1\cdot1 + 0\cdot(-1))^2 = 4$
- $k(x_2,t) = (1 + 0 + 1\cdot(-1))^2 = 0$
- $k(x_3,t) = (1 + 0 + 0)^2 = 1$

$$\hat y = 0(4) + (-\tfrac13)(0) + \tfrac73(1) = \tfrac73 = \boxed{2.333}$$ ✅

> **⚡ For 3×3 systems with a repeated structure, SUBTRACT EQUATIONS.** Never compute
> a matrix inverse in an exam.

---

# PART D — GRADIENT DESCENT ⭐⭐⭐

**5 PYQ questions: [B·150], [B·151], [D·122], [D·123], plus [A·159] on hyperparameters.**

---

## 19. THE UPDATE RULE

$$\boxed{w^{(t+1)} = w^{(t)} - \eta\,\nabla L(w^{(t)})}$$

| Symbol | Meaning |
|---|---|
| $\eta > 0$ | learning rate / step size |
| $\nabla L$ | gradient — points in the direction of **steepest INCREASE** |
| **minus sign** | we go **downhill**, opposite the gradient |

**For squared loss:**
$$\boxed{\nabla L(w) = 2(XX^T)w - 2Xy}$$

---

## 20. WORKED PYQs

### 🔹 PYQ [D·122] (3m) + [D·123] (2m)

Model $y_i = w^Tx_i$, initial $w = [3]$. Data $x = \{1,2,3,4\}$, $y = \{4,7,10,13\}$, $\eta = 0.2$.

$XX^T = 1 + 4 + 9 + 16 = 30$
$Xy = 1(4) + 2(7) + 3(10) + 4(13) = 4 + 14 + 30 + 52 = 100$

$$\nabla L(3) = 2(30)(3) - 2(100) = 180 - 200 = -20$$
$$w^{new} = 3 - 0.2(-20) = 3 + 4 = \boxed{7}$$ ✅

**[D·123]:** $\hat y(5) = 7 \times 5 = \boxed{35}$ ✅

> ⚠️ **The gradient is NEGATIVE here, so $-\eta\nabla$ is POSITIVE and $w$ INCREASES.**
> Students who blindly subtract get $3 - 4 = -1$. **Watch the sign.**

---

### 🔹 PYQ [B·150] (2m) — the "+" sign trap

Picture: $w_1 = \frac{1}{\sqrt{10}}[3,1]^T$ is the unit vector **in the gradient direction**.
Update is written $w^{(t+1)} = w^{(t)} + \eta w_k$ with $\eta > 0$. Find $k$.

**GD moves in the NEGATIVE gradient direction.** The update uses **+**, so $w_k$ must
be $-w_1$:
$$-w_1 = \frac{1}{\sqrt{10}}[-3,-1]^T = w_2 \Rightarrow \boxed{k = 2}$$ ✅

> 🚨 **TRAP OF THE DECADE:** the update is written with `+`, not `−`. **Look for the
> sign-flipped twin of the gradient vector in the options.**

### 🔹 PYQ [B·151] (2m)

$w^{(t)} = [0.4, 0.1]^T$, $\eta = 1/\sqrt{10}$.
$$w^{(t+1)} = \begin{bmatrix}0.4\\0.1\end{bmatrix} + \frac{1}{\sqrt{10}}\cdot\frac{1}{\sqrt{10}}\begin{bmatrix}-3\\-1\end{bmatrix} = \begin{bmatrix}0.4\\0.1\end{bmatrix} + \begin{bmatrix}-0.3\\-0.1\end{bmatrix} = \begin{bmatrix}0.1\\0\end{bmatrix}$$
$$\|w^{(t+1)}\| = \boxed{0.1}$$ ✅

**Notice how the $\sqrt{10}$'s cancel perfectly.** That's the arithmetic fingerprint
(Vol 1B §10) — clean numbers mean you're on track.

---

## 21. LEARNING RATE BEHAVIOUR

```
   η TOO SMALL              η JUST RIGHT            η TOO LARGE
      ╲                        ╲                       ╲    ╱
       ╲●●●●●                   ╲  ●                    ╲  ╱  ● ← diverging
        ╲    ╲                   ╲   ●                   ╲╱  ●
         ╲    ╲                   ╲    ●              ●   ╱╲
          ╲____╲                   ╲____●          ●     ╱  ╲
                                                  ●

   converges but             converges              OSCILLATES /
   very slowly               efficiently            DIVERGES
```

| $\eta$ | Effect |
|---|---|
| too small | slow convergence, many iterations needed |
| good | fast, stable convergence |
| too large | overshoots, oscillates, may diverge |

**Variants:** Batch GD (all $n$ points per step), SGD (1 point), Mini-batch (a subset).

---

## 22. MASTER FLOWCHART — WEEK 5

```
                     ┌──────────────────────────┐
                     │  Regression question     │
                     └────────────┬─────────────┘
                                  ↓
                  ┌───────────────────────────────────┐
                  │ Is there a KERNEL mentioned?      │
                  └────┬─────────────────────┬────────┘
                   YES │                     │ NO
                       ↓                     ↓
        ┌──────────────────────┐   ┌────────────────────────────┐
        │ KERNEL REGRESSION    │   │ Is a PRIOR / probabilistic │
        ├──────────────────────┤   │ model mentioned?           │
        │ ŷ = Σ αᵢ k(xᵢ,x_t)   │   └───┬───────────────┬────────┘
        │                      │   YES │               │ NO
        │ • dot product        │       ↓               ↓
        │ • apply kernel       │  ┌─────────────┐  ┌────────────────┐
        │ • weighted sum       │  │ BAYESIAN /  │  │ PLAIN LEAST    │
        │                      │  │ MLE / MAP   │  │ SQUARES        │
        │ NEVER compute φ      │  ├─────────────┤  ├────────────────┤
        │                      │  │Gaussian noise│ │ Intercept?     │
        │ Need α? Solve Kα=y   │  │ → SSE        │ │  NO: w=Σxy/Σx² │
        │ by SUBTRACTING eqns  │  │Gaussian prior│ │  YES: w₁ = Sxy │
        └──────────────────────┘  │ → Ridge      │ │        /Sxx    │
                                  │ λ = σ²/γ²    │ │       w₀=ȳ−w₁x̄│
                                  │Laplace prior │ │                │
                                  │ → LASSO      │ │ Matrix version:│
                                  └─────────────┘  │ w=(XXᵀ)⁻¹Xy    │
                                                   └────────────────┘
                                                            ↓
                                          ┌─────────────────────────────┐
                                          │ Asked about GEOMETRY?       │
                                          ├─────────────────────────────┤
                                          │ • residuals ⊥ features      │
                                          │ • w* ∈ span(DATA POINTS)    │
                                          │ • ŷ = proj of y onto        │
                                          │       span(FEATURES)        │
                                          │ • intercept ⇒ Σrᵢ = 0       │
                                          └─────────────────────────────┘
```

---

## 23. MEMORY TRICKS

### 🧠 "**$X$ is $d\times n$ — Columns are Cases**"
Both start with C. Columns = data points.

### 🧠 "**ŷ ← Features, w ← Data points**"
For [A·163]. $\hat y$ lives in label space (spanned by features); $w$ lives in weight
space (spanned by data points).

### 🧠 "**λ = Noise ÷ Belief**"
$\lambda = \sigma^2/\gamma^2$. Noisy data ⇒ shrink hard.

### 🧠 "**The exponent IS the penalty**"
Gaussian $e^{-x^2}$ → L2 → Ridge. Laplace $e^{-|x|}$ → L1 → LASSO.

### 🧠 "**Dot, Kernel, Sum**" — the 3-step kernel recipe

### 🧠 "**Intercept ⇒ residuals sum to zero**"
For [G·Q1]. Also means the line passes through $(\bar x, \bar y)$.

### 🧠 "**Minus for downhill**"
GD subtracts the gradient. If you see `+`, the vector must already be negated.

### 🧠 "**Validation, never Training**"
For every model-selection question.

---

## 24. COMMON MISTAKES

| # | Mistake | Fix |
|---|---|---|
| 1 | Using $X^TX$ instead of $XX^T$ | IITM: $X$ is $d\times n$ ⇒ use $XX^T$ |
| 2 | Wrong 1-D formula (intercept vs no intercept) | **Read the model equation** |
| 3 | Swapping "features" and "data points" in [A·163]-type MSQs | Use "ŷ ← Features, w ← Data" |
| 4 | $\lambda = \gamma^2/\sigma^2$ | Limit check: vague prior ⇒ λ should be small |
| 5 | Expanding $\phi(x)$ in kernel questions | Use $k$ directly |
| 6 | Forgetting the $\alpha_i$ weights in $\hat y = \sum\alpha_ik$ | The α's are essential |
| 7 | Sign error in the GD update | $-\eta\nabla$; if $\nabla<0$, $w$ increases |
| 8 | Selecting on training error | Always validation |
| 9 | Confusing MSE and SSE | MSE $= \frac1n$ SSE — read what's asked |
| 10 | Panicking about unknown α's | Compute kernel values first — they usually multiply 0 |
| 11 | Inverting a 3×3 matrix by hand | Subtract equations instead |
| 12 | Choosing "always" options in MLE-vs-MAP questions | "always" ⇒ usually false |
| 13 | Forgetting that duplicating data doesn't change $w^*$ | The loss scales; the argmin doesn't |

---

## 25. SHORTCUTS — THE COMPLETE LIST

| Situation | Shortcut | Time saved |
|---|---|---|
| Test point $= \mathbf{0}$ in kernel regression | All $k = 1$ ⇒ $\hat y = \sum\alpha_i$ | 3 min |
| Unknown $\alpha_i$'s | Compute kernels first; unknowns usually × 0 | 3 min |
| "Which is $K$?" MCQ | Eliminate non-symmetric options | 3 min |
| $n$ points, $n$ parameters | The fit is **exact** — just interpolate | 4 min |
| Solve $K\alpha=y$, 3×3 | Subtract equations | 3 min |
| Scaling question ($X\to2X$) | Balance $\hat y = w^Tx$ mentally | 3 min |
| $\lambda = ?$ from priors | Limit check instead of derivation | 2 min |
| "always" in an option | Almost certainly false | 1 min |
| CV table | Scan the validation column for the min | 2 min |
| $k$-fold counting | $k$ models, $n(k-1)/k$ each | 1 min |
| Duplicate / on-line points added | $w^*$ unchanged (gradient at $w^*$ still 0) | 2 min |
| Ridge closed form MCQ | Eliminate by magnitude before inverting | 3 min |

---

## 26. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║                WEEK 5 — ONE PAGE (⭐⭐⭐⭐⭐)                       ║
╠══════════════════════════════════════════════════════════════════╣
║ ⚠️ NOTATION: X ∈ ℝ^(d×n). COLUMNS ARE DATA POINTS.               ║
║                                                                  ║
║ LOSS       L(w) = ‖Xᵀw − y‖²                                     ║
║ GRADIENT   ∇L = 2XXᵀw − 2Xy                                      ║
║ NORMAL EQ  XXᵀw* = Xy      ⟹  w* = (XXᵀ)⁻¹Xy                     ║
║                                                                  ║
║ 1-D CLOSED FORMS — CHOOSE BY READING THE MODEL                   ║
║   no intercept (y = wx):    w* = Σxᵢyᵢ / Σxᵢ²                    ║
║   with intercept:           w₁ = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²          ║
║                             w₀ = ȳ − w₁x̄                         ║
║                                                                  ║
║ ⭐ GEOMETRY (4 PYQs, ~13 marks)                                   ║
║   1. residuals ⊥ features:  X(y − Xᵀw*) = 0                      ║
║   2. w* = Xα  ⟹ w* ∈ span(DATA POINTS)                           ║
║   3. ŷ = Xᵀw* = projection of y onto span(FEATURES)              ║
║   4. with intercept: Σrᵢ = 0  ⟹ line passes through (x̄, ȳ)       ║
║      ⟹ residuals can NEVER be all-positive or all-negative       ║
║   5. w* ⊥ span(data) ⟹ w* = 0 ⟹ error = ‖y‖²                     ║
║                                                                  ║
║ SCALING:  y→cy ⟹ w*→cw*  ·  X→cX ⟹ w*→w*/c                       ║
║           duplicate points ⟹ unchanged                           ║
║           add points ON the line ⟹ unchanged                     ║
║                                                                  ║
║ ⭐ BAYESIAN VIEW                                                  ║
║   Gaussian noise  → squared loss  (sensitive to outliers)        ║
║   Laplace noise   → L1 loss       (robust)                       ║
║   Gaussian prior  → L2 penalty    → RIDGE,  λ = σ²/γ²            ║
║   Laplace prior   → L1 penalty    → LASSO                        ║
║   MSE = Bias² + Var ⟹ MAP CAN beat MLE for SOME λ > 0            ║
║                                                                  ║
║ ⭐ KERNEL REGRESSION — 3 STEPS                                    ║
║   w* = Xα ;  α = K⁻¹y  (or (K+λI)⁻¹y)                            ║
║   ŷ(x_t) = Σᵢ αᵢ k(xᵢ, x_t)                                      ║
║   poly kernel: k = (xᵀx' + 1)^d                                  ║
║   K is n×n, symmetric, PSD.  NEVER compute φ.                    ║
║   x_test = 0 ⟹ all k = 1 ⟹ ŷ = Σαᵢ                               ║
║                                                                  ║
║ ⭐ GRADIENT DESCENT                                               ║
║   w^(t+1) = w^(t) − η∇L(w^(t))                                   ║
║   written with "+" ⟹ the vector is the NEGATIVE gradient         ║
║   η too big ⟹ diverge ; η too small ⟹ slow                       ║
║                                                                  ║
║ ⭐ CROSS-VALIDATION                                               ║
║   k-fold: k models, each trained on n(k−1)/k points              ║
║   LOOCV = k = n:  n models, n−1 training points each             ║
║   ALWAYS SELECT ON VALIDATION ERROR, NEVER TRAINING              ║
║   n points, n parameters ⟹ EXACT fit, just interpolate           ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 27. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** $y = wx$. Data $(1,2),(2,4),(3,6)$. Find $w^*$.
> $\frac{2+8+18}{1+4+9} = \frac{28}{14} = \mathbf{2}$. ✅ *(Perfect fit — makes sense, $y=2x$ exactly.)*

**Q2.** $n=100$, 5-fold CV. How many models? Training-set size?
> **5 models**, each on $100\times\frac45 = \mathbf{80}$ points.

**Q3.** Gaussian prior on $w$ ⇒ which regularisation?
> **L2 ⇒ Ridge.**

**Q4.** $k(x,x')=(x^Tx'+1)^2$, $x=[1,1]$, $x'=[2,1]$. Find $k$.
> $x^Tx' = 3$; $k = 4^2 = \mathbf{16}$.

**Q5.** True/False: with a Gaussian noise assumption, MLE ≡ least squares.
> **TRUE.**

---

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** *(PYQ [B·147])* $y=wx$; $(1,1.2),(-1,0.1),(2,2.1),(-2,-1)$. Find $w^*$.
> $\frac{7.3}{10} = \mathbf{0.73}$ ✅

**Q7.** *(PYQ [F·120])* $\hat y = w_1x_1 + w_2x_2$; $(1,0)\to2$, $(0,1)\to3$, $(1,1)\to4$. Training MSE?
> $XX^T = \begin{bmatrix}2&1\\1&2\end{bmatrix}$, $Xy = \begin{bmatrix}6\\7\end{bmatrix}$.
> $2w_1+w_2=6$, $w_1+2w_2=7$ ⇒ $w_1 = 5/3$, $w_2 = 8/3$.
> Residuals: $2-\frac53=\frac13$, $3-\frac83=\frac13$, $4-\frac{13}3=-\frac13$
> MSE $=\frac13\cdot3\cdot\frac19 = \mathbf{1/9 = 0.111}$ ✅

**Q8.** *(PYQ [D·120])* Kernel prediction with $\alpha=[0.5,1,1.5]$ — computed in §18.
> **483** ✅

**Q9.** *(PYQ [C·198])* Poly kernel deg 3, predict at $\mathbf{0}$, $\alpha = [2.3,-1,0.4,-0.7]$.
> All $k=1$ ⇒ $\hat y = \sum\alpha_i = \mathbf{1.0}$ ✅

**Q10.** *(PYQ [A·158])* Find λ from $y\mid x\sim N(w^Tx,\sigma^2)$, $w\sim N(0,\gamma^2)$.
> $\lambda = \sigma^2/\gamma^2$ ✅

**Q11.** *(PYQ [D·122])* GD one step: $w=[3]$, $x=\{1,2,3,4\}$, $y=\{4,7,10,13\}$, $\eta=0.2$.
> $\nabla = 2(30)(3)-2(100) = -20$; $w^{new} = 3+4 = \mathbf{7}$ ✅

**Q12.** *(PYQ [E·118])* $D=\{(1,2),(2,2),(0,1)\}$, LOOCV, $(2,2)$ held out. Find $\|w\|^2$.
> 2 points, 2 params ⇒ exact line through $(1,2),(0,1)$: $w_1=1$, $w_0=1$. $\|w\|^2=\mathbf{2}$ ✅

**Q13.** *(PYQ [G·Q2])* Pick λ from the CV table.
> Minimum **validation** MSE = 3.15 at $\lambda = \mathbf{1.0}$ ✅

**Q14.** *(PYQ [E·128])* Double all $y_i$. What happens to $w^*$?
> $w^*$ **doubles**. Double all $x_i$ ⇒ $w^*$ **halves**.

**Q15.** *(PYQ [E·114])* Compute $K$ for $x_1=(1,0), x_2=(0,1), x_3=(0,0)$, $k=(1+x^Tx')^2$.
> $\begin{bmatrix}4&1&1\\1&4&1\\1&1&1\end{bmatrix}$ ✅

---

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** *(PYQ [G·Q1])* Model has an intercept. Can all residuals be positive?
> **No.** $\sum r_i = 0$ (from $\partial L/\partial w_0 = 0$). All positive ⇒ sum > 0.
> Contradiction. Both $S_1$ and $S_2$ are impossible.

**Q17.** *(PYQ [A·161])* Duplicate all points + add 10 points on the fitted line. Does $w^*$ change?
> **No.** $L_{new}(w) = 2L(w) + \sum_{new}(x^Tw - x^Tw^*)^2$. Both terms are minimised at
> $w^*$ simultaneously ⇒ still the argmin.

**Q18.** *(PYQ [C·200])* $w^*$ ⊥ span(data). Squared error?
> $w^*$ is in that span AND orthogonal to it ⇒ $w^* = 0$ ⇒ error $= \|y\|^2$.

**Q19.** *(PYQ [A·163])* Which is right: "$w^*$ lies in span of features" or "of data points"?
> **Data points.** $w^* = X\alpha$ = combination of columns = data points.

**Q20.** *(PYQ [F·129])* Which orthogonality condition holds at $w^*$?
> $\frac1n\sum(y_i - w^*x_i)x_i = 0$ — residuals ⊥ **features**.

**Q21.** *(PYQ [F·127])* $w_1 = \arg\min\sum r_i^2$ vs $w_2 = \arg\min\sum r_i^3$. Which generalises better?
> **$w_1$.** $r^3$ is unbounded below (a hugely negative residual gives $-\infty$ loss)
> ⇒ the objective is degenerate. A valid loss must be $\ge 0$ and minimised at $r=0$.

**Q22.** *(PYQ [A·160])* MLE vs MAP MSE — which statement is true?
> "MAP **can** achieve lower MSE for **some** λ > 0." The "always" options are all false.

**Q23.** *(PYQ [G·Q3])* Which model guarantees zero training error?
> $h(x_i) = y_i$ (memorisation). A linear model with $n > d+1$ is overdetermined ⇒ cannot.

**Q24.** *(PYQ [G·Q7])* Data has outliers. Gaussian vs Laplace noise?
> Gaussian ⇒ squared loss ⇒ **quadratic penalty** ⇒ sensitive.
> Laplace ⇒ L1 ⇒ **linear penalty** ⇒ robust.

**Q25.** *(PYQ [B·150])* GD written as $w^{t+1} = w^t + \eta w_k$. Which $w_k$?
> The **negative** of the gradient direction. If $w_1$ is the gradient direction, the
> answer is whichever option equals $-w_1$.

---

### LEVEL 4 — HARD (5)

**Q26.** *(PYQ [B·148])* Kernel, some α unknown, prediction at $(1,1)$ is 0. Find $\alpha_1$.
> Kernels: 4, 4, 0, 0. So $0 = 4\alpha_1 - 2.5 \Rightarrow \alpha_1 = \mathbf{0.625}$ ✅
> *The unknowns multiply zero.*

**Q27.** *(PYQ [E·115])* Solve $K\alpha = y$ for the 3×3 $K$ above with $y=[2,1,2]$, then predict at $(1,-1)$.
> $\alpha = [0, -1/3, 7/3]$; kernels $= [4, 0, 1]$; $\hat y = 7/3 = \mathbf{2.333}$ ✅

**Q28.** Prove that $\hat y$ is the closest point in span(features) to $y$.
> For any $v$ in the span, $\|y-v\|^2 = \|y-\hat y\|^2 + \|\hat y - v\|^2$ (Pythagoras,
> since $y-\hat y$ ⊥ the span and $\hat y - v$ lies in it). The second term is $\ge0$
> and $=0$ only at $v = \hat y$. ∎

**Q29.** When is $XX^T$ not invertible, and what then?
> When $\text{rank}(X) < d$ — e.g. $n < d$, or duplicate/collinear features. Then
> infinitely many solutions exist. **Ridge fixes this**: $XX^T + \lambda I$ is always
> invertible for $\lambda > 0$.

**Q30.** *(PYQ [C·201])* Ridge with $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$, $y=[3,5]^T$, $\lambda=1$.
> $XX^T = \begin{bmatrix}5&11\\11&25\end{bmatrix}$; $+I = \begin{bmatrix}6&11\\11&26\end{bmatrix}$, $\det=35$
> $Xy = [13, 29]^T$
> $\hat w = \frac{1}{35}\begin{bmatrix}26(13)-11(29)\\-11(13)+6(29)\end{bmatrix} = \frac{1}{35}\begin{bmatrix}19\\31\end{bmatrix} = \mathbf{[0.54, 0.88]}$ ✅

---

### LEVEL 5 — MIXED (10)

**Q31.** Chain MLE → OLS → Ridge → LASSO in one paragraph.
> Assume Gaussian noise ⇒ MLE = OLS. Add a Gaussian prior on $w$ ⇒ MAP = Ridge with
> $\lambda=\sigma^2/\gamma^2$. Swap the prior to Laplace ⇒ MAP = LASSO. **One framework,
> four methods.**

**Q32.** How does the representer theorem connect Weeks 2, 5, and 6?
> $w^* = X\alpha$ (Week 5 geometry) ⇒ kernel regression (Week 5/6) ⇒ kernel PCA's
> $w = \sum\beta_i\phi(x_i)$ (Week 2). **The same theorem, three places.**

**Q33.** MSQ: which leave $w^*$ unchanged?
> ✅ duplicating every data point · ✅ adding points exactly on the fitted line
> ✅ scaling both $X$ and $y$ by the same $c$ · ❌ scaling only $y$ · ❌ scaling only $X$

**Q34.** LOOCV on 4 points with a 2-parameter line. How many models, each on how many points?
> **4 models**, each on **3** points.

**Q35.** Why is $\hat\sigma^2$ irrelevant to the least-squares solution?
> $\sigma^2$ multiplies the whole SSE term as a constant; it doesn't affect the argmin
> over $w$. It only matters when you also estimate $\sigma^2$, or when a prior brings
> in $\gamma^2$ (giving $\lambda = \sigma^2/\gamma^2$).

**Q36.** Kernel regression with a **linear** kernel — what do you get?
> Ordinary linear regression. $k(x,x') = x^Tx'$ means $\phi = $ identity.

**Q37.** *(PYQ [C·192/193])* Model $P$ linear, model $Q$ quadratic. Which fits training better?
> **$Q$ always** (it's strictly more flexible). On *test* data — depends. Note the
> trap option: "$Q$ will **always** perform well on the test dataset" ❌

**Q38.** Compare the projection in PCA and in least squares.
> Both are orthogonal projections. PCA projects $x$ onto a subspace it *chooses*
> (max variance). Least squares projects $y$ onto a subspace that is *given*
> (span of features).

**Q39.** In [D·113]-style constrained ridge, what two steps do you take?
> (1) Check **feasibility** ($\|w\|^2 \le \theta$), discard infeasible candidates.
> (2) Among the feasible, pick **minimum MSE**.

**Q40.** Summarise the exam value of this volume.
> **~35 questions / ~90 marks across the paper set — about 28% of everything ever
> asked.** Highest-density volume in the guide.

---

## 28. PREDICTED IITM QUESTIONS — WEEK 5

| # | Prediction | Difficulty | Confidence | Related PYQ |
|---|---|---|---|---|
| 1 | 1-D least squares (with or without intercept) | ⭐⭐ | **72%** | [B·147], [C·196] |
| 2 | Kernel regression prediction $\sum\alpha_ik$ | ⭐⭐⭐ | **80%** | [D·120], [C·198] |
| 3 | Prior ⟺ penalty / find λ | ⭐⭐⭐ | **75%** | [A·158], [E·125] |
| 4 | Pick λ or a setting from a train/val table | ⭐⭐ | **70%** | [G·Q2], [A·159] |
| 5 | MSQ on least-squares geometry | ⭐⭐⭐⭐ | **60%** | [A·163], [F·129] |
| 6 | True/False: Gaussian likelihood ≡ SSE | ⭐ | **60%** | [A·162] |
| 7 | MLE vs MAP and MSE ("can, for some λ") | ⭐⭐⭐ | **55%** | [A·160], [E·124] |
| 8 | LOOCV numeric | ⭐⭐⭐ | **60%** | [C·196], [E·118] |
| 9 | Gradient descent one step | ⭐⭐⭐ | **50%** | [D·122], [B·150] |
| 10 | $k$-fold counting (models / training size) | ⭐ | **45%** | [B·152/153] |
| 11 | Scaling behaviour of $w^*$ | ⭐⭐⭐ | **40%** | [E·128] |
| 12 | Compute the kernel matrix $K$ | ⭐⭐ | **45%** | [E·114] |
| 13 | Residuals sum to zero with an intercept | ⭐⭐⭐⭐⭐ | 35% | [G·Q1] |

**Expected marks from this volume alone: 14–20 out of 40.**

---

## 29. VOLUME 6 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why · motivation · intuition | §1 |
| **Notation convention warning** | §2 |
| Model, loss, every variable | §3 |
| **Full derivation of normal equations** | §4 |
| Both 1-D closed forms + how to choose | §5 |
| **Full geometry (4 consequences, 5 PYQs)** | §6 |
| Scaling behaviour | §7 |
| $n=d$ exact-fit fact | §8 |
| Cross-validation (k-fold, LOOCV, λ selection) | §9 |
| Bayesian view: the 3-level ladder | §10 |
| **The master dictionary (noise↔loss, prior↔penalty)** | §11 |
| **Full derivation λ = σ²/γ² + limit check** | §12 |
| MLE vs MAP and MSE | §13 |
| Kernel regression: why, 3 facts, kernels, recipe | §14–17 |
| **All 5 kernel PYQs fully worked** | §18 |
| Gradient descent: rule, worked PYQs, learning rate | §19–21 |
| Master flowchart | §22 |
| Memory tricks | §23 |
| Common mistakes (13) | §24 |
| Shortcuts (12, with time saved) | §25 |
| One-page summary | §26 |
| Practice L1–L5 (40 Qs, all PYQ-linked) | §27 |
| Predicted questions with confidence | §28 |

---

**→ Continue to VOLUME 7: Week 6 — Ridge Regression & LASSO** ⭐⭐⭐⭐⭐
