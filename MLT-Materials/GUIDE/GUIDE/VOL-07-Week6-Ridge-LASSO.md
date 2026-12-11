# VOLUME 7 — WEEK 6 ⭐⭐⭐⭐⭐
## Ridge Regression & LASSO

> **🔥 HIGH PRIORITY. PYQ evidence: 13 questions, ~34 marks (10% of everything asked).**
> Ridge/LASSO appeared in **6 of 8 papers**.
> **Budget 2 hours.** This chapter has the best marks-per-minute ratio in the entire
> syllabus — several questions here are answerable in 30 seconds if you know 5 facts.

---

## 1. WHY THIS TOPIC EXISTS

Least squares ka ek serious problem hai: **overfitting**.

```
   UNDERFIT (too simple)      GOOD FIT              OVERFIT (too complex)
      y│                        y│                     y│    ╱╲
       │      ●  ●               │      ●  ●            │  ●╱ ●╲●
       │   ●─────────            │   ●╱‾‾‾╲●            │ ╱ ╲╱ ╲╱╲
       │ ●    ●                  │ ●╱      ╲            │╱●   ●   ╲●
       └──────────► x            └──────────► x         └──────────► x

   train err: HIGH             train err: low         train err: ~ZERO
   test err:  HIGH             test err:  LOW         test err:  HIGH ❌
```

**Overfitting ka symptom kya hai?** Weights **bahut bade** ho jaate hain.
Model wildly oscillate karta hai taaki har training point ko exactly hit kare.

**Regularisation ka idea:** loss mein ek **penalty** add karo jo bade weights ko
punish kare.

$$\text{new objective} = \underbrace{\text{fit the data}}_{\text{SSE}} + \lambda\cdot\underbrace{\text{keep }w\text{ small}}_{\text{penalty}}$$

---

## 2. THE THREE SITUATIONS WHERE YOU NEED REGULARISATION

| Situation | Why plain OLS fails | Fix |
|---|---|---|
| **$n < d$** (fewer points than features) | $XX^T$ is singular ⇒ infinitely many solutions | Ridge: $XX^T+\lambda I$ is **always** invertible |
| **Multicollinearity** (correlated features) | $XX^T$ nearly singular ⇒ huge, unstable weights | Ridge shrinks them together |
| **Too many irrelevant features** | model fits noise | LASSO **zeroes** the useless ones |

---

## 3. THE TWO OBJECTIVES

### RIDGE (L2 regularisation)
$$\boxed{\hat w_{Ridge} = \arg\min_w \left[\|X^Tw - y\|_2^2 + \lambda\|w\|_2^2\right]}, \qquad \|w\|_2^2 = \sum_{j=1}^d w_j^2$$

### LASSO (L1 regularisation)
$$\boxed{\hat w_{LASSO} = \arg\min_w\left[\|X^Tw - y\|_2^2 + \lambda\|w\|_1\right]}, \qquad \|w\|_1 = \sum_{j=1}^d |w_j|$$

| Symbol | Meaning |
|---|---|
| $\lambda \ge 0$ | regularisation strength — a **hyperparameter**, chosen by CV |
| $\|w\|_2^2$ | sum of **squares** of weights |
| $\|w\|_1$ | sum of **absolute values** of weights |

---

## 4. ⭐ THE RIDGE CLOSED FORM (PYQ [C·201] 4m, [G·Q2] 3m)

**Derivation.**
$$L(w) = \|X^Tw-y\|^2 + \lambda\|w\|^2$$
$$\nabla L = 2XX^Tw - 2Xy + 2\lambda w = 0$$
$$(XX^T + \lambda I)w = Xy$$

$$\boxed{\hat w_{Ridge} = (XX^T + \lambda I)^{-1}Xy}$$

> ⚠️ **IITM convention ($X$ is $d\times n$) ⇒ use $XX^T$.** With sklearn's $n\times d$
> convention it would be $(X^TX+\lambda I)^{-1}X^Ty$. **Both PYQs [C·201] and [G·Q2]
> state the formula as $(XX^T+\lambda I)^{-1}Xy$.**

### ⭐ Why $XX^T + \lambda I$ is ALWAYS invertible (a great conceptual MCQ)

$XX^T$ is PSD ⇒ all eigenvalues $\mu_j \ge 0$.
Adding $\lambda I$ shifts every eigenvalue to $\mu_j + \lambda > 0$ for $\lambda > 0$.
All eigenvalues positive ⇒ **positive definite** ⇒ invertible. ∎

**This is why Ridge works even when $n < d$ and plain OLS has no unique solution.**

---

## 5. WORKED PYQ [C·201] (4 marks) — full matrix arithmetic

$X = \begin{bmatrix}1&2\\3&4\end{bmatrix}$, $y = \begin{bmatrix}3\\5\end{bmatrix}$, $\lambda = 1$.

**Step 1.** $XX^T = \begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}1&3\\2&4\end{bmatrix} = \begin{bmatrix}1+4 & 3+8\\3+8 & 9+16\end{bmatrix} = \begin{bmatrix}5&11\\11&25\end{bmatrix}$

**Step 2.** $XX^T + I = \begin{bmatrix}6&11\\11&26\end{bmatrix}$, $\det = 6(26) - 11^2 = 156 - 121 = 35$

**Step 3.** $(XX^T+I)^{-1} = \frac{1}{35}\begin{bmatrix}26&-11\\-11&6\end{bmatrix}$
*(2×2 inverse: swap the diagonal, negate the off-diagonal, divide by det)*

**Step 4.** $Xy = \begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}3\\5\end{bmatrix} = \begin{bmatrix}3+10\\9+20\end{bmatrix} = \begin{bmatrix}13\\29\end{bmatrix}$

**Step 5.**
$$\hat w = \frac{1}{35}\begin{bmatrix}26(13)-11(29)\\-11(13)+6(29)\end{bmatrix} = \frac{1}{35}\begin{bmatrix}338-319\\-143+174\end{bmatrix} = \frac{1}{35}\begin{bmatrix}19\\31\end{bmatrix} = \boxed{\begin{bmatrix}0.543\\0.886\end{bmatrix}}$$ ✅

### ⚡ THE 60-SECOND ELIMINATION ALTERNATIVE

Options were $[0.5,0.5]$, $[1,0.5]$, $[0.54,0.88]$, $[0.67,0.33]$, "None".

Compute just the **OLS** solution first (easier — no $+I$):
$XX^T = \begin{bmatrix}5&11\\11&25\end{bmatrix}$, $\det = 125-121 = 4$
$w_{OLS} = \frac14\begin{bmatrix}25&-11\\-11&5\end{bmatrix}\begin{bmatrix}13\\29\end{bmatrix} = \frac14\begin{bmatrix}325-319\\-143+145\end{bmatrix} = \frac14\begin{bmatrix}6\\2\end{bmatrix} = \begin{bmatrix}1.5\\0.5\end{bmatrix}$

Ridge must **shrink** this... but note $\|w_{OLS}\|^2 = 2.5$ and
$\|[0.54,0.88]\|^2 = 1.07$ ✅ (shrunk), while $\|[1,0.5]\|^2 = 1.25$ and
$\|[0.67,0.33]\|^2 = 0.56$. Combined with the fact that Ridge shrinks the *large*
component more, $[0.54, 0.88]$ is the only plausible answer.

**⚡ Even faster: check the RATIO $w_2/w_1$.** Ridge shrinks along the low-variance
direction most, which typically *increases* $w_2/w_1$ relative to OLS ($0.5/1.5 = 0.33$).
Only $[0.54, 0.88]$ has $w_2/w_1 = 1.63 > 0.33$. **All other options are eliminated.**

---

## 6. ⭐⭐⭐ THE GEOMETRIC PICTURE — DIAMOND vs CIRCLE

**PYQs [B·154–158] (4.5 marks, 5 sub-questions). This one picture answers all of them.**

### The constrained form

Every penalised problem has an equivalent constrained form:

| Penalised | Constrained | Shape of the feasible region |
|---|---|---|
| $\min \text{SSE} + \lambda\|w\|_2^2$ | $\min\text{SSE}$ s.t. $\|w\|_2^2\le\theta$ | **CIRCLE / SPHERE** |
| $\min\text{SSE} + \lambda\|w\|_1$ | $\min\text{SSE}$ s.t. $\|w\|_1\le\theta$ | **DIAMOND** |

**Larger λ ⟺ smaller θ.** Both mean "shrink more".

### The picture

```
        RIDGE (L2)                            LASSO (L1)
     constraint: w₁² + w₂² ≤ θ            constraint: |w₁| + |w₂| ≤ θ

       w₂                                     w₂
        │      ╱‾‾‾╲                           │      ╱‾‾‾╲
        │    ╱   ●  ╲ ← ŵ_OLS                  │    ╱   ●  ╲ ← ŵ_OLS
        │   │  ╱‾╲   │                         │   │  ╱‾╲   │
        │   │ │   │  │  SSE contours           │   │ │   │  │
     ╭──┼──╮│ │   │  │                       ╱╲  │ │   │  │
    ╱   │   ╲╲ ╲_╱  ╱                       ╱  ╲ │ ╲ ╲_╱  ╱
   │    │    │╲___╱                        ╱    ╲│  ╲___╱
   │    ●────┼─────────► w₁          ─────●──────┼──────────► w₁
   │  touch  │                          TOUCHES  │
    ╲   here╱                           AT THE   │
     ╰─────╯                            CORNER  ╱ ╲
                                              ╱     ╲
                                             ╱       ╲

   Circle has NO corners.               Diamond has SHARP CORNERS
   Contact point is generic:            exactly on the axes.
   BOTH w₁ and w₂ non-zero.             Contact at a corner ⇒ w₂ = 0 EXACTLY.

   ⇒ RIDGE SHRINKS                      ⇒ LASSO ZEROES OUT
```

### 🔑 Why the corner matters — the real reason in plain words

A corner is a **large target**. Ellipses approaching from a wide *range* of directions
all hit the corner first. On a circle every boundary point is equivalent, so contact
happens at a "generic" point where no coordinate is zero.

$$\boxed{\textbf{THE CORNER IS THE GEOMETRIC SOURCE OF SPARSITY}}$$

### ⚡ THE INSTANT RECOGNITION RULE (worth 1–3 free marks)

```
   ┌───────────────────────────────────────────┐
   │  See a DIAMOND in the picture  ⟹  LASSO   │
   │  See a CIRCLE in the picture   ⟹  RIDGE   │
   └───────────────────────────────────────────┘
```

---

## 7. THE FULL [B·154–158] COMPREHENSION, SOLVED

**Setup:** ellipse contours $f(w) = c_1$ (outer, orange) and $f(w) = c_2$ (inner, green);
a diamond $|w_1|+|w_2|\le1$ centred at the origin; the ellipse touches the diamond
at the vertex $(1, 0)$.

**[B·154] (1m)** What kind of regression? → **LASSO** *(diamond)*

**[B·155] (0.5m)** Optimal $w_1$? → **1** *(the vertex is at $(1,0)$)*

**[B·156] (0.5m)** Optimal $w_2$? → **0** *(that's the sparsity)*

**[B·157] (1m)** Which is true? → **"Feature-2 can be discarded."**
*Because $w_2 = 0$ means feature 2 contributes nothing to the prediction.*

**[B·158] (2m MSQ)** → **$c_1 > c_2$** and **total loss at the optimum $= c_1 + \lambda$**

*Reasoning for $c_1 > c_2$:* $c_1$ is the **OUTER** contour. SSE increases as you move
away from the unconstrained minimum ⇒ outer contours have **higher** loss.

*Reasoning for the total loss:* at $(1,0)$, the SSE equals $c_1$ (it lies on that
contour), and the penalty is $\lambda\|w\|_1 = \lambda(|1|+|0|) = \lambda$.
Total $= c_1 + \lambda$. ✅

> **⚠️ Contour-direction trap:** many students assume the *inner* contour has higher
> loss. **It doesn't.** The minimum of $f$ is at the centre of the ellipses; loss grows
> outward. **Inner = lower loss, outer = higher loss.**

---

## 8. ⭐⭐ THE λ LIMIT TABLE (free marks — PYQ [D·119], [F·128])

```
╔════════════════════════════════════════════════════════════════════╗
║  λ = 0        Ridge = OLS exactly.  No regularisation at all.      ║
║               ‖ŵ_R‖²/‖ŵ‖² = 1                                      ║
║                                                                    ║
║  λ small      slight shrinkage; still close to OLS                 ║
║                                                                    ║
║  λ large      strong shrinkage; weights small                      ║
║                                                                    ║
║  λ → ∞        ŵ_R → 0.  Model predicts a constant.                 ║
║               ‖ŵ_R‖²/‖ŵ‖² = 0                                      ║
╚════════════════════════════════════════════════════════════════════╝
```

### The monotone directions (memorise as a mechanism, not a sentence)

| As λ **increases** | |
|---|---|
| $\|\hat w\|$ | ↓ decreases |
| Bias | ↑ increases |
| Variance | ↓ decreases |
| Training error | ↑ increases (monotonically) |
| Validation/test error | **U-shaped** ← the bias-variance tradeoff made visible |
| Model complexity | ↓ decreases |
| Number of exact zeros (LASSO only) | ↑ increases |

**PYQ [D·119] (3m MSQ):** ✅ "For $\lambda=0$, $\frac{\|\hat w_R\|^2}{\|\hat w\|^2}=1$"
· ✅ "For $\lambda=\infty$, ratio $=0$" · ❌ the two reversed options.

---

## 9. ⭐ RIDGE vs LASSO — THE MASTER COMPARISON TABLE

| Aspect | **RIDGE (L2)** | **LASSO (L1)** |
|---|---|---|
| Penalty | $\lambda\sum w_j^2$ | $\lambda\sum\|w_j\|$ |
| Constraint region | **circle / sphere** | **diamond** |
| Closed form? | ✅ $(XX^T+\lambda I)^{-1}Xy$ | ❌ no closed form (iterative: coordinate descent, LARS) |
| Exact zeros? | ❌ **never** (until $\lambda=\infty$) | ✅ **yes** |
| Feature selection? | ❌ | ✅ |
| Sparse solution? | ❌ (all weights small but non-zero) | ✅ |
| Corresponding prior | **Gaussian** $\mathcal{N}(0,\gamma^2)$ | **Laplace** |
| Differentiable penalty? | ✅ everywhere | ❌ not at $w_j=0$ |
| Correlated features | shrinks them **together** (keeps all) | picks **one**, zeroes the rest |
| When $d > n$ | keeps all $d$ features | selects **at most $n$** features |
| Computation | fast (one matrix inverse) | slower (iterative) |
| Stability | more stable | less stable with correlated features |
| Best when | many features all somewhat useful | few features truly matter |
| Solution path | smooth shrinkage | piecewise linear, features drop out |

### 🧠 THE ONE-LINE MEMORY HOOK
> **"Ridge SHRINKS. LASSO SELECTS."**
> Or: **"L2 = smooth = small. L1 = sharp = zero."**

---

## 10. PYQ [F·128] (2 marks) — the matching question, solved by 2 anchors

**Models:** A. Ridge λ=0 · B. Ridge λ=5 · C. Lasso λ=5 · D. Ridge λ=10
**Effects:** 1. No regularisation (= OLS) · 2. Strong shrinkage, small but non-zero
· 3. Moderate shrinkage, reduced but not zero · 4. Some coefficients **exactly zero**

**Answer: A–1, B–3, C–4, D–2** ✅

### ⚡ THE 2-ANCHOR METHOD (30 seconds)

```
   ANCHOR 1:  "exactly zero / sparsity"  ⟹  MUST be the LASSO row.
              Only C is LASSO.           ⟹  C–4  ✅

   ANCHOR 2:  "λ = 0" ⟹ no regularisation. ⟹  A–1  ✅

   REMAINING: B (λ=5) and D (λ=10) both Ridge.
              Bigger λ ⟹ stronger shrinkage.
              D(10) → "strong" (2);  B(5) → "moderate" (3)  ✅
```

**Two anchors + one ordering = the whole question. No computation.**

---

## 11. ⭐ THE CONSTRAINED FORM (PYQ [D·113], 3 marks)

$$\min_w \sum_{i=1}^n (w^Tx_i - y_i)^2 \quad\text{subject to}\quad \|w\|^2 \le \theta$$

### The 2-step method

```
   STEP 1: FEASIBILITY — compute ‖w‖² for each candidate,
           DISCARD anything with ‖w‖² > θ
   STEP 2: Among the SURVIVORS, pick the MINIMUM MSE
```

### Worked [D·113] — $\theta = 10$

| $w$ | $\|w\|^2$ | Feasible? | MSE |
|---|---|---|---|
| $w_1 = [1,1,1,1]$ | $1+1+1+1 = 4$ | ✅ | 2 |
| $w_2 = [0,2,1,3]$ | $0+4+1+9 = 14$ | ❌ **> 10, discard** | 7 |
| $w_3 = [1,2,0,1]$ | $1+4+0+1 = 6$ | ✅ | **1** ← min |
| $w_4 = [2,1,1,2]$ | $4+1+1+4 = 10$ | ✅ (≤ is inclusive) | 8 |

**Answer: $w_3$** ✅

> ⚠️ **Boundary trap:** $\|w_4\|^2 = 10$ exactly. The constraint is $\le 10$, so
> $w_4$ **IS** feasible. (It loses on MSE anyway, but if the MSEs had been arranged
> differently this would decide the question.) **Always check whether the inequality
> is strict.**

### The equivalence
| Penalised | Constrained |
|---|---|
| larger $\lambda$ | smaller $\theta$ |
| $\lambda = 0$ | $\theta = \infty$ (no constraint) |
| $\lambda = \infty$ | $\theta = 0$ (forces $w = 0$) |

---

## 12. THE BAYESIAN CONNECTION (PYQs [A·158], [E·125], [F·126] — ~9 marks)

| Prior on $w$ | $-\log p(w)$ | Penalty | Method |
|---|---|---|---|
| $\mathcal{N}(0,\gamma^2 I)$ | $\frac{\|w\|_2^2}{2\gamma^2}$ | $\lambda\|w\|_2^2$ | **RIDGE** |
| $\text{Laplace}(0, 2/\lambda)$ | $\frac{\lambda\|w\|_1}{2}$ | $\lambda\|w\|_1$ | **LASSO** |

$$\boxed{\lambda = \frac{\sigma^2}{\gamma^2}} \qquad\text{("λ = noise ÷ belief")}$$

### 🧠 The memory hook
> **"The exponent of the prior IS the penalty."**
> Gaussian $e^{-w^2/2\gamma^2}$ → $w^2$ → **L2** → Ridge
> Laplace $e^{-|w|/b}$ → $|w|$ → **L1** → LASSO

### PYQ [E·125] (4 marks) — Laplace prior
Given $w \sim \text{Laplace}(0, 2/\lambda)$ with $f(x) = \frac{1}{2b}e^{-|x-\mu|/b}$:
$$-\log p(w) = \frac{|w|}{b} + C = \frac{|w|}{2/\lambda} + C = \frac{\lambda|w|}{2} + C$$
Summing over coordinates gives $\propto \lambda\|w\|_1$.
$$\hat w_{MAP} = \arg\min_w \sum(w^Tx_i-y_i)^2 + \lambda\|w\|_1$$ ✅ — **LASSO**

> ⚠️ **Trap:** two of the four options used `arg **max**` instead of `arg min`.
> **Maximising the posterior = MINIMISING the negative log-posterior.** Always `min`.

---

## 13. WHY LASSO GIVES SPARSITY — THREE EXPLANATIONS

### Explanation 1 — Geometric (the one to use in exams)
The diamond has corners on the axes. Ellipses hit corners first. Corner ⇒ a
coordinate is exactly 0. *(See §6.)*

### Explanation 2 — The derivative (the mechanism)
```
   L2 penalty: d/dw (w²) = 2w
      → as w → 0, the pull toward zero also → 0
      → the shrinkage force VANISHES near zero
      → w gets very small but never exactly 0

   L1 penalty: d/dw (|w|) = ±1
      → the pull toward zero stays at CONSTANT strength 1
      → even at w = 0.0001 the pull is still full strength
      → it PUSHES w all the way to exactly 0 and holds it there
```

$$\boxed{\textbf{L2's pull vanishes at 0. L1's pull does not. That's the whole story.}}$$

### Explanation 3 — Soft thresholding (the closed form, orthogonal case)
When $XX^T = I$, LASSO has a closed form:
$$\hat w_j^{LASSO} = \text{sign}(\hat w_j^{OLS})\max\left(|\hat w_j^{OLS}| - \tfrac{\lambda}{2},\; 0\right)$$

```
      ŵ_LASSO
         │        ╱
         │      ╱
         │    ╱
   ──────┼──●────●──────────► ŵ_OLS
       ╱  −λ/2  λ/2
     ╱    ←──────→
   ╱      this whole zone
           maps to EXACTLY ZERO
```

Compare Ridge (same orthogonal case):
$$\hat w_j^{Ridge} = \frac{\hat w_j^{OLS}}{1+\lambda}$$
— a pure **rescaling**. It shrinks everything proportionally, and **never hits zero**.

---

## 14. ASSUMPTIONS & LIMITATIONS

### Assumptions
| # | Assumption | Why it matters |
|---|---|---|
| 1 | Features are **standardised** | Otherwise the penalty punishes large-scale features unfairly |
| 2 | The **intercept is NOT penalised** | Penalising $w_0$ would bias the predictions toward zero |
| 3 | $\lambda$ chosen by **cross-validation** | It's a hyperparameter, not learnable from training error |
| 4 | The linear model is appropriate | Regularisation doesn't fix a wrong model class |

> 🚨 **Fact 2 is a common MCQ:** *"Should the intercept be regularised?"* → **No.**
> The intercept just centres the predictions; shrinking it introduces pure bias.

### Limitations
| Method | Limitation |
|---|---|
| **Ridge** | Never removes features — the model stays dense and hard to interpret |
| **LASSO** | Unstable with correlated features (arbitrarily picks one); selects at most $n$ features when $d > n$ |
| **Both** | Introduce bias; require tuning λ; assume linearity; sensitive to feature scaling |

### Elastic Net (the fix, occasionally an MCQ)
$$\min \|X^Tw-y\|^2 + \lambda_1\|w\|_1 + \lambda_2\|w\|_2^2$$
Gets LASSO's sparsity **and** Ridge's stability with correlated features.

---

## 15. EDGE CASES

| Case | Result |
|---|---|
| $\lambda = 0$ | Ridge = LASSO = **OLS** |
| $\lambda \to \infty$ | $\hat w \to \mathbf{0}$ for both |
| $n < d$ | OLS undefined; **Ridge still works**; LASSO picks $\le n$ features |
| Two identical features | Ridge splits the weight **equally** between them; LASSO picks **one** arbitrarily |
| Orthogonal features ($XX^T = I$) | Ridge: $\hat w_{OLS}/(1+\lambda)$; LASSO: soft-threshold |
| One feature is pure noise | LASSO usually zeroes it; Ridge merely shrinks it |
| Features not standardised | Both give wrong/arbitrary results |

---

## 16. FLOWCHART

```
                ┌───────────────────────────────┐
                │  Ridge / LASSO question       │
                └───────────────┬───────────────┘
                                ↓
     ┌──────────────────────────────────────────────────┐
     │  What kind of question is it?                    │
     └─┬───────┬────────┬────────┬────────┬─────────────┘
       │       │        │        │        │
       ↓       ↓        ↓        ↓        ↓
  ┌────────┐┌───────┐┌────────┐┌───────┐┌──────────────┐
  │PICTURE ││NUMERIC││CONSTR- ││λ FROM ││ CONCEPTUAL   │
  │        ││CLOSED ││AINED   ││CV     ││              │
  │        ││FORM   ││FORM    ││TABLE  ││              │
  ├────────┤├───────┤├────────┤├───────┤├──────────────┤
  │DIAMOND ││ŵ =    ││1.check ││pick   ││λ=0 → OLS     │
  │ ⇒LASSO ││(XXᵀ+  ││ ‖w‖²≤θ ││ MIN   ││λ=∞ → w=0     │
  │        ││ λI)⁻¹ ││2.among ││ VALID-││Ridge: no zeros│
  │CIRCLE  ││ Xy    ││ those, ││ ATION ││LASSO: zeros   │
  │ ⇒RIDGE ││       ││ min MSE││ ERROR ││Gauss prior→L2 │
  │        ││⚡ try  ││        ││       ││Laplace→L1     │
  │corner  ││elimin-││⚠ ≤ is  ││NEVER  ││λ=σ²/γ²        │
  │ ⇒ a    ││ation  ││inclusive│training││λ↑ ⇒ bias↑,   │
  │ coord  ││ first ││        ││error! ││    variance↓  │
  │ = 0    ││       ││        ││       ││               │
  └────────┘└───────┘└────────┘└───────┘└──────────────┘
```

---

## 17. MEMORY TRICKS

### 🧠 "**Ridge SHRINKS, LASSO SELECTS**"
The single most useful sentence in this chapter.

### 🧠 "**L1 = 1 corner = 1 zero**" / "**L2 = 2 = squared = smooth = no zeros**"

### 🧠 "**DIAMOND = LASSO**"
D and L: **D**iamon**d** for L1's shape. Circle (round, smooth) for Ridge.

### 🧠 "**The exponent IS the penalty**"
Gaussian $e^{-w^2}$ → L2. Laplace $e^{-|w|}$ → L1.

### 🧠 "**λ = Noise ÷ Belief**"
$\lambda = \sigma^2/\gamma^2$.

### 🧠 "**Zero lambda, zero regularisation**"
Both start with "zero". $\lambda = 0$ ⇒ plain OLS.

### 🧠 "**L1's pull never quits**"
$\frac{d|w|}{dw} = \pm1$ always. $\frac{d w^2}{dw} = 2w \to 0$. That's why only L1 hits zero.

### 🧠 "**λI makes it invertible**"
Ridge's superpower: works even when $n < d$.

---

## 18. CONNECTIONS

### ← Previous
- **Least Squares (W5)**: Ridge/LASSO = OLS + penalty
- **MLE / MAP (W4)**: Ridge = MAP with a Gaussian prior; LASSO = MAP with a Laplace prior
- **Bias–variance (W4/5)**: regularisation trades bias for variance
- **PCA (W1)**: via the SVD, Ridge shrinks low-variance directions the most — it is
  eigen-structure-weighted shrinkage

### → Future
- **Cross-validation**: how λ is actually chosen
- **Decision trees (W7)**: pruning / max-depth are the tree analogue of regularisation
- **KNN (W7)**: larger $k$ is the KNN analogue of larger λ (both smooth the model)
- **Naive Bayes (W8)**: **Laplace smoothing is regularisation for probabilities**

> 🔑 **THE UNIFYING IDEA:** every model in this course has a "complexity knob" and you
> tune it by cross-validation:
> | Model | Knob | More regularised direction |
> |---|---|---|
> | Ridge/LASSO | λ | λ ↑ |
> | KNN | $k$ | $k$ ↑ |
> | Decision Tree | max depth | depth ↓ |
> | Naive Bayes | smoothing α | α ↑ |

---

## 19. INTERVIEW INSIGHTS

| Question | Answer |
|---|---|
| Why does Ridge have a closed form but LASSO doesn't? | $\|w\|_2^2$ is differentiable everywhere; $\|w\|_1$ is not differentiable at 0. |
| Why does LASSO produce zeros? | The diamond's corners lie on the axes; also, L1's gradient magnitude doesn't vanish at 0. |
| When would you choose Ridge over LASSO? | When you believe **all** features contribute somewhat, or features are highly correlated. |
| When LASSO over Ridge? | When you want **feature selection** / an interpretable sparse model. |
| Should you regularise the intercept? | **No.** |
| Should you standardise features first? | **Yes** — the penalty is scale-dependent. |
| Does Ridge reduce variance? | Yes, at the cost of increased bias. |
| Can regularisation *hurt*? | Yes — if λ is too large you underfit. |
| Why is $XX^T + \lambda I$ invertible? | All its eigenvalues are $\ge \lambda > 0$. |
| What's Elastic Net for? | LASSO's sparsity + Ridge's stability on correlated features. |

---

## 20. TYPICAL IITM WORDING & RECOGNITION RULES

| Phrase | Meaning / what to do |
|---|---|
| "diamond-shaped constraint region" | **LASSO** |
| "circular constraint region" | **RIDGE** |
| "some coefficients are exactly zero" | **LASSO** |
| "coefficients are small but non-zero" | **RIDGE** |
| "which feature can be discarded" | the one with $w_j = 0$ ⇒ LASSO |
| "subject to $\|w\|^2 \le \theta$" | constrained Ridge — check feasibility first |
| "for $\lambda = 0$" | Ridge $=$ OLS; ratio $=1$ |
| "for $\lambda = \infty$" | $\hat w = 0$; ratio $=0$ |
| "regularization parameter is determined using $k$-fold CV" | pick minimum **validation** error |
| "prior for $w$ is Laplace" | ⇒ **LASSO / L1** |
| "prior for $w$ is Normal" | ⇒ **RIDGE / L2** |
| "MSE of $\hat w_{ML}$ > MSE of $\hat w_{Ridge}$ for some λ" | **TRUE** |
| "total loss at the optimal point" | SSE at that contour **+** $\lambda\times$(penalty value there) |

---

## 21. COMMON MISTAKES

| # | Mistake | Fix |
|---|---|---|
| 1 | Thinking **Ridge** gives exact zeros | It doesn't. Only LASSO. |
| 2 | $\lambda = \gamma^2/\sigma^2$ | Limit check: vague prior ⇒ λ small ⇒ $\sigma^2/\gamma^2$ |
| 3 | Using $X^TX$ instead of $XX^T$ | IITM: $X$ is $d\times n$ |
| 4 | Selecting λ by **training** error | Always validation |
| 5 | Thinking the **inner** contour has higher loss | Outer = higher. $c_1 > c_2$. |
| 6 | Forgetting the feasibility check in constrained form | Check $\|w\|^2 \le \theta$ **first** |
| 7 | Treating $\le \theta$ as $< \theta$ | Boundary is included |
| 8 | Regularising the intercept | Don't |
| 9 | Forgetting to standardise | The penalty is scale-dependent |
| 10 | `arg max` instead of `arg min` in MAP options | MAP minimises the negative log-posterior |
| 11 | Thinking larger λ always improves test error | It's U-shaped — too large underfits |
| 12 | Confusing $\|w\|_1$ and $\|w\|_2^2$ in the "total loss" computation | LASSO penalty is $\lambda\sum\|w_j\|$, no square |

---

## 22. SHORTCUTS

| Situation | Shortcut | Time saved |
|---|---|---|
| Picture with a diamond | LASSO, instantly | 2 min |
| Matching λ values to effects | 2 anchors: "exactly zero"→LASSO, "λ=0"→OLS | 2 min |
| Ridge closed form MCQ | Compute OLS (easier), then check which option is a shrunk version | 3 min |
| Constrained ridge | Discard infeasible, then min MSE | 2 min |
| "Ratio at λ=0 / λ=∞" | 1 and 0. No computation. | 2 min |
| λ from a CV table | Scan the validation column | 2 min |
| Total loss at the optimum | (contour value) + λ·(penalty at that point) | 2 min |
| "Which feature can be discarded?" | The one whose $w_j = 0$ | 1 min |
| Prior→penalty | The exponent is the penalty | 2 min |
| 2×2 inverse | swap diagonal, negate off-diagonal, ÷ det | 1 min |

---

## 23. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║                 WEEK 6 — RIDGE & LASSO (⭐⭐⭐⭐⭐)                  ║
╠══════════════════════════════════════════════════════════════════╣
║ OBJECTIVES                                                       ║
║   Ridge:  min ‖Xᵀw − y‖² + λ‖w‖₂²      (‖w‖₂² = Σwⱼ²)             ║
║   LASSO:  min ‖Xᵀw − y‖² + λ‖w‖₁       (‖w‖₁  = Σ|wⱼ|)           ║
║                                                                  ║
║ RIDGE CLOSED FORM   ŵ = (XXᵀ + λI)⁻¹ Xy                          ║
║   • ALWAYS invertible (eigenvalues ≥ λ > 0)                      ║
║   • works even when n < d                                        ║
║ LASSO: NO closed form (L1 not differentiable at 0)               ║
║                                                                  ║
║ ⭐ GEOMETRY                                                       ║
║   CIRCLE ⇒ Ridge  ·  DIAMOND ⇒ LASSO                             ║
║   corner on the axis ⇒ a coefficient becomes EXACTLY ZERO        ║
║   ⇒ RIDGE SHRINKS · LASSO SELECTS                                ║
║   contours: OUTER = HIGHER loss  ⇒  c₁ > c₂                      ║
║   total loss at optimum = (contour value) + λ·(penalty there)    ║
║                                                                  ║
║ ⭐ λ LIMITS (free marks)                                          ║
║   λ = 0  ⇒ Ridge = OLS,  ‖ŵ_R‖²/‖ŵ‖² = 1                         ║
║   λ = ∞  ⇒ ŵ_R = 0,      ‖ŵ_R‖²/‖ŵ‖² = 0                         ║
║   λ ↑ ⇒ bias↑, variance↓, ‖w‖↓, train err↑, val err U-shaped     ║
║                                                                  ║
║ ⭐ CONSTRAINED FORM                                               ║
║   min SSE s.t. ‖w‖² ≤ θ                                          ║
║   STEP 1 discard infeasible (‖w‖² > θ)  ⚠ "≤" includes equality  ║
║   STEP 2 among survivors take min MSE                            ║
║   larger λ ⟺ smaller θ                                           ║
║                                                                  ║
║ ⭐ BAYESIAN                                                       ║
║   Gaussian prior N(0,γ²) → L2 → RIDGE ,  λ = σ²/γ²               ║
║   Laplace prior          → L1 → LASSO                            ║
║   "the exponent of the prior IS the penalty"                     ║
║   MSE = Bias² + Var ⇒ Ridge CAN beat OLS for some λ > 0          ║
║                                                                  ║
║ ⭐ WHY LASSO ZEROES                                               ║
║   d(w²)/dw = 2w → 0   (pull vanishes near 0 ⇒ never reaches it)  ║
║   d(|w|)/dw = ±1      (pull stays constant ⇒ pushes to exactly 0)║
║   soft threshold: ŵ = sign(ŵ_OLS)·max(|ŵ_OLS| − λ/2, 0)          ║
║                                                                  ║
║ ALSO: don't penalise the intercept · standardise features first  ║
║       λ chosen by CV on VALIDATION error, never training         ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 24. FORMULA SHEET — WEEK 6

| Quantity | Formula |
|---|---|
| Ridge objective | $\|X^Tw-y\|^2 + \lambda\|w\|_2^2$ |
| Ridge solution | $(XX^T+\lambda I)^{-1}Xy$ |
| LASSO objective | $\|X^Tw-y\|^2 + \lambda\|w\|_1$ |
| L2 norm squared | $\|w\|_2^2 = \sum_j w_j^2$ |
| L1 norm | $\|w\|_1 = \sum_j\|w_j\|$ |
| Constrained Ridge | $\min$ SSE s.t. $\|w\|^2\le\theta$ |
| λ from priors | $\lambda = \sigma^2/\gamma^2$ |
| Ridge (orthogonal case) | $\hat w_j = \hat w_j^{OLS}/(1+\lambda)$ |
| LASSO (orthogonal case) | $\hat w_j = \text{sign}(\hat w_j^{OLS})\max(\|\hat w_j^{OLS}\|-\tfrac\lambda2, 0)$ |
| Elastic Net | $\|X^Tw-y\|^2 + \lambda_1\|w\|_1+\lambda_2\|w\|_2^2$ |
| 2×2 inverse | $\begin{bmatrix}a&b\\c&d\end{bmatrix}^{-1} = \frac{1}{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}$ |
| MSE decomposition | Bias² + Variance |

---

## 25. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** Which method produces exactly-zero coefficients?
> **LASSO.** *10 sec.*

**Q2.** At $\lambda = 0$, Ridge equals what?
> **OLS.**

**Q3.** A picture shows a diamond constraint. Which regression?
> **LASSO.**

**Q4.** As $\lambda\to\infty$, what does $\hat w_{Ridge}$ approach?
> $\mathbf{0}$.

**Q5.** A Gaussian prior on $w$ gives which penalty?
> **L2 ⇒ Ridge.**

---

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** *(PYQ [D·119])* MSQ: which hold for $\frac{\|\hat w_R\|^2}{\|\hat w\|^2}$?
> ✅ $=1$ at $\lambda=0$ · ✅ $=0$ at $\lambda=\infty$ · ❌ the two reversed options.

**Q7.** *(PYQ [D·113])* $\theta=10$; candidates $w_1=[1,1,1,1]$ (MSE 2), $w_2=[0,2,1,3]$ (MSE 7), $w_3=[1,2,0,1]$ (MSE 1), $w_4=[2,1,1,2]$ (MSE 8). Which is chosen?
> Norms: 4, **14 ✗**, 6, 10. Feasible: $w_1, w_3, w_4$. Min MSE among them = 1 ⇒ $\mathbf{w_3}$ ✅

**Q8.** *(PYQ [C·201])* Ridge with $X = \begin{bmatrix}1&2\\3&4\end{bmatrix}$, $y = [3,5]^T$, $\lambda=1$.
> $\mathbf{[0.54, 0.88]}$ ✅ *(full working in §5)*

**Q9.** *(PYQ [B·154])* Ellipse + diamond picture. Which regression?
> **LASSO.**

**Q10.** *(PYQ [B·155/156])* The ellipse touches the diamond at $(1,0)$. Find $w_1^*, w_2^*$.
> $w_1 = \mathbf{1}$, $w_2 = \mathbf{0}$.

**Q11.** *(PYQ [B·157])* Which feature can be discarded?
> **Feature 2** (because $w_2 = 0$).

**Q12.** *(PYQ [B·158])* MSQ on the contours.
> ✅ $c_1 > c_2$ (outer = higher loss) · ✅ total loss $= c_1 + \lambda$

**Q13.** *(PYQ [F·128])* Match A(Ridge λ=0), B(Ridge λ=5), C(Lasso λ=5), D(Ridge λ=10) to effects 1–4.
> **A–1, B–3, C–4, D–2** ✅ *(2-anchor method, §10)*

**Q14.** *(PYQ [E·125])* Laplace prior $w\sim\text{Laplace}(0,2/\lambda)$. Which MAP?
> $\arg\min\sum(w^Tx_i-y_i)^2 + \lambda\|w\|_1$ ⇒ **LASSO**. *(`arg min`, not max.)*

**Q15.** *(PYQ [E·124])* True/False: for some $\lambda>0$, MSE($\hat w_{ML}$) > MSE($\hat w_{Ridge}$).
> **TRUE.** MSE = Bias² + Var; Ridge trades a little bias for a lot of variance.

---

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** Why is $XX^T+\lambda I$ always invertible for $\lambda > 0$?
> $XX^T$ is PSD (eigenvalues $\ge 0$); adding $\lambda I$ makes every eigenvalue
> $\ge\lambda > 0$ ⇒ positive definite ⇒ invertible.

**Q17.** Two features are identical. What do Ridge and LASSO do?
> **Ridge:** splits the weight **equally** between them (the L2 penalty is minimised
> by spreading: $2(w/2)^2 < w^2$).
> **LASSO:** picks **one** arbitrarily and zeroes the other (L1 is indifferent:
> $|w/2|+|w/2| = |w|$, so any split is equally penalised — the solver breaks the tie).

**Q18.** Why can't LASSO have a closed form?
> $\|w\|_1$ is not differentiable at $w_j = 0$ ⇒ you cannot simply set the gradient to
> zero. It needs subgradients / iterative methods.

**Q19.** Should the intercept be penalised?
> **No.** Shrinking $w_0$ biases all predictions toward zero for no benefit.

**Q20.** Why must features be standardised before regularising?
> The penalty is scale-dependent. A feature measured in millimetres would get a tiny
> weight and be barely penalised; the same feature in kilometres would be heavily
> penalised. The result would depend on arbitrary units.

**Q21.** In the "soft threshold" formula, what is the zero zone?
> $|\hat w_j^{OLS}| \le \lambda/2$. Any OLS coefficient inside this band is mapped to
> exactly zero.

**Q22.** Explain the L1-vs-L2 derivative argument in one sentence.
> L2's shrinkage force $2w$ vanishes as $w\to0$ so it never arrives; L1's force $\pm1$
> is constant so it pushes all the way to exactly zero.

**Q23.** Larger λ always improves test error — true or false?
> **FALSE.** Test error is **U-shaped** in λ. Too large ⇒ underfitting.

**Q24.** With $d > n$, at most how many features can LASSO select?
> At most $\mathbf{n}$.

**Q25.** What does the constrained parameter θ correspond to in the penalised form?
> An inverse relationship: **larger λ ⟺ smaller θ.** $\lambda=0\Leftrightarrow\theta=\infty$;
> $\lambda=\infty\Leftrightarrow\theta=0$.

---

### LEVEL 4 — HARD (5)

**Q26.** Derive the Ridge solution in the orthogonal case $XX^T = I$.
> $(I+\lambda I)^{-1}Xy = \frac{1}{1+\lambda}Xy = \frac{1}{1+\lambda}\hat w_{OLS}$.
> **Pure proportional rescaling — never exactly zero.** ∎

**Q27.** Show that Ridge's total loss at the optimum is $\text{SSE}(\hat w) + \lambda\|\hat w\|^2$
and explain why it exceeds the OLS SSE.
> By definition. And since $\hat w_{Ridge}\ne\hat w_{OLS}$ (for $\lambda>0$) and
> $\hat w_{OLS}$ is the unique SSE minimiser, $\text{SSE}(\hat w_{Ridge}) > \text{SSE}(\hat w_{OLS})$.
> **Regularisation always worsens training fit — that's the point.**

**Q28.** Prove that Ridge shrinks low-variance directions the most.
> With the SVD $X = U\Sigma V^T$, the Ridge estimate in the $j$-th singular direction is
> scaled by $\frac{\sigma_j^2}{\sigma_j^2 + \lambda}$. When $\sigma_j$ is small (a
> low-variance direction), this factor is close to 0 ⇒ heavy shrinkage. When
> $\sigma_j$ is large, the factor $\approx 1$ ⇒ little shrinkage. ∎
> *(This is the deep connection to PCA.)*

**Q29.** Explain the bias-variance mechanism of Ridge quantitatively (orthogonal case).
> $\hat w_R = \frac{\hat w_{OLS}}{1+\lambda}$.
> Bias $= \mathbb{E}\hat w_R - w = \frac{w}{1+\lambda} - w = \frac{-\lambda w}{1+\lambda}$ — grows with λ.
> Var $= \frac{\text{Var}(\hat w_{OLS})}{(1+\lambda)^2}$ — shrinks **quadratically** with λ.
> Since variance falls faster than bias² rises (initially), **MSE decreases at first.**
> That's exactly why "Ridge can beat OLS for some λ > 0". ∎

**Q30.** *(PYQ [G·Q2] extended)* From the CV table, why is validation error U-shaped
but training error monotone?
> Training error only measures fit; more shrinkage always fits worse ⇒ monotone increase.
> Validation error = bias² + variance + noise. Small λ: variance dominates (overfit).
> Large λ: bias dominates (underfit). The minimum sits between ⇒ **U-shape.**

---

### LEVEL 5 — MIXED (10)

**Q31.** Chain MLE → OLS → Ridge → LASSO.
> Gaussian noise ⇒ MLE = OLS. Add Gaussian prior ⇒ MAP = Ridge, $\lambda=\sigma^2/\gamma^2$.
> Swap to Laplace prior ⇒ MAP = LASSO.

**Q32.** MSQ: which need cross-validation to set?
> ✅ λ in Ridge · ✅ λ in LASSO · ✅ $k$ in KNN · ✅ max depth in a decision tree
> ❌ $w$ in linear regression (that's a *parameter*, learned from training)

**Q33.** Compare the "complexity knobs" across the whole syllabus.
> | Model | Knob | More regularised |
> |---|---|---|
> | Ridge/LASSO | λ | λ ↑ |
> | KNN | $k$ | $k$ ↑ |
> | Decision Tree | max depth | depth ↓ |
> | Naive Bayes | Laplace α | α ↑ |

**Q34.** How is Laplace smoothing (Week 8) analogous to Ridge?
> Both add a prior-driven term that pulls estimates away from extremes toward a neutral
> value. Ridge pulls $w$ toward 0; Laplace smoothing pulls $\hat p$ toward 0.5. Both are
> MAP estimates. **Both prevent the model from making over-confident claims from thin data.**

**Q35.** *(PYQ [G·Q4])* What geometry does Ridge/LASSO's decision boundary have?
> **(B) Linear hyperplane.** Regularisation shrinks the coefficients but does not change
> the functional form — the model is still linear.

**Q36.** MSQ: which are true about Ridge?
> ✅ has a closed form · ✅ works when $n<d$ · ✅ corresponds to a Gaussian prior
> ✅ shrinks all coefficients · ❌ produces exact zeros · ❌ performs feature selection

**Q37.** MSQ: which are true about LASSO?
> ✅ produces exact zeros · ✅ performs feature selection · ✅ corresponds to a Laplace prior
> ❌ has a closed form · ❌ is stable with correlated features

**Q38.** A dataset has 5 relevant features and 995 irrelevant ones. Ridge or LASSO?
> **LASSO** — it can zero out the 995 and give an interpretable 5-feature model.

**Q39.** A dataset has 50 features, all weakly and equally predictive, and highly correlated.
> **Ridge** — it keeps all of them and shrinks them together, which is more stable than
> LASSO's arbitrary selection among correlated features. (Or **Elastic Net.**)

**Q40.** Exam value of this volume, one sentence?
> **13 PYQ questions / ~34 marks**, of which **at least half are 30-second questions**
> once you know the diamond-vs-circle rule and the λ limit table. **Best
> marks-per-minute chapter in the syllabus.**

---

## 26. PREDICTED IITM QUESTIONS — WEEK 6

| # | Prediction | Difficulty | Confidence | Related PYQ |
|---|---|---|---|---|
| 1 | λ limits (λ=0 ⇒ OLS; λ=∞ ⇒ 0) | ⭐ | **70%** | [D·119] |
| 2 | Ridge vs LASSO: which gives exact zeros | ⭐⭐ | **75%** | [F·128], [B·157] |
| 3 | Prior ⟺ penalty (Gaussian→Ridge, Laplace→LASSO) | ⭐⭐⭐ | **72%** | [E·125], [F·126] |
| 4 | Pick λ from a CV table | ⭐⭐ | **68%** | [G·Q2] |
| 5 | Diamond/circle picture → identify the method | ⭐⭐ | **55%** | [B·154] |
| 6 | Constrained form: feasibility + min MSE | ⭐⭐⭐ | **50%** | [D·113] |
| 7 | Ridge closed form numeric (2×2) | ⭐⭐⭐⭐ | **45%** | [C·201] |
| 8 | MSE: Ridge can beat OLS for some λ | ⭐⭐⭐ | **50%** | [E·124], [A·160] |
| 9 | Matching λ values to shrinkage descriptions | ⭐⭐ | **45%** | [F·128] |
| 10 | Total loss at the optimum $= c + \lambda\|w\|$ | ⭐⭐⭐⭐ | 35% | [B·158] |
| 11 | MSQ: true statements about Ridge or LASSO | ⭐⭐⭐ | **50%** | — |
| 12 | Find λ given $\sigma^2$ and $\gamma^2$ | ⭐⭐⭐ | **50%** | [A·158] |

**Expected marks from this volume: 8–14 out of 40.**

---

## 27. VOLUME 7 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why · motivation · overfitting picture | §1–2 |
| Both objectives + every variable | §3 |
| **Ridge closed form + derivation + invertibility proof** | §4 |
| **Full worked PYQ [C·201] + elimination shortcut** | §5 |
| **Geometry: diamond vs circle, full explanation** | §6 |
| **The complete [B·154–158] comprehension solved** | §7 |
| λ limit table | §8 |
| **Master comparison table (16 rows)** | §9 |
| [F·128] matching + the 2-anchor method | §10 |
| Constrained form + [D·113] worked | §11 |
| Bayesian connection + [E·125] worked | §12 |
| **Three explanations of sparsity (geometric, derivative, soft-threshold)** | §13 |
| Assumptions · limitations · Elastic Net | §14 |
| Edge cases | §15 |
| Flowchart | §16 |
| Memory tricks (8) | §17 |
| Connections + the "complexity knob" unifier | §18 |
| Interview insights | §19 |
| IITM wording · recognition rules | §20 |
| Common mistakes (12) | §21 |
| Shortcuts (10, with time saved) | §22 |
| One-page summary + formula sheet | §23–24 |
| Practice L1–L5 (40 Qs, PYQ-linked) | §25 |
| Predicted questions with confidence | §26 |

---

**→ Continue to VOLUME 8: Week 7 — K-NN & Decision Trees** ⭐⭐⭐⭐⭐
