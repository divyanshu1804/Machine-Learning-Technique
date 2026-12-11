# VOLUME 1B — REVERSE ENGINEERING THE IITM EXAMINER
### How the professor thinks · How traps are built · How to see them coming
### (Step 2 of the Ultimate Guide)

---

## 1. THE CORE PSYCHOLOGY: WHAT IS THIS EXAM ACTUALLY MEASURING?

Yeh samajh lo, phir sab kuch aasan ho jayega.

IIT Madras MLT ka professor **yeh nahi** dekh raha ki tumhe formula yaad hai.
Wo yeh dekh raha hai ki tum **formula ke andar ka mechanism** samajhte ho ya nahi.

Har question ke peeche exactly ek **specific misunderstanding** hai jo professor
test kar raha hai. Agar tum us misunderstanding ko pehchan lo, question 30 second
mein ho jaata hai.

### The professor's design loop

```
┌──────────────────────────────────────────────────────────────┐
│  STEP 1: "Which sentence do students recite without          │
│           understanding?"                                    │
│           e.g. "Regularisation prevents overfitting"         │
│                                                              │
│  STEP 2: "Build a situation where reciting that sentence     │
│           gives the WRONG answer."                           │
│           e.g. λ = 0 → Ridge = OLS, no regularisation at all │
│                                                              │
│  STEP 3: "Make the reciting-answer one of the options."      │
│           ← this is the trap option                          │
│                                                              │
│  STEP 4: "Make the correct answer require ONE extra step     │
│           of reasoning."                                     │
└──────────────────────────────────────────────────────────────┘
```

**Har trap is loop se bana hai.** Ab main tumhe har loop dikhata hoon.

---

## 2. THE 10 CONCEPTS THE PROFESSOR IS OBSESSED WITH

Ranked by how often the professor returns to them.

---

### 💎 OBSESSION #1: "Unbiased is not the same as best"

**Appears in:** [A·160], [E·124], [D·119], [A·158]

The professor *loves* this. Students learn "MLE is unbiased ⇒ MLE is good."
The professor keeps constructing situations where a **biased** estimator wins.

```
        MSE = Bias² + Variance
        ────────────────────────
  MLE:   0     +   BIG        = BIG
  Ridge: small +   small      = SMALLER   ← wins!
```

**Every time you see MLE vs MAP, MLE vs Ridge, or "which has lower MSE",
the answer involves "biased can be better".**

**Recognition phrase in the paper:** *"...can achieve lower MSE... for some λ > 0"*

---

### 💎 OBSESSION #2: "Which error do you select on?"

**Appears in:** [A·159], [G·Q2], [C·192], [D·125]

The professor puts a **training error column** and a **validation error column**
side by side, and makes the training-optimal choice different from the
validation-optimal choice.

```
   Setting/λ    Train ↓    Validation
   ─────────────────────────────────────
   A            1.25       8.40      ← lowest train,  TRAP
   B            3.45       3.15      ← lowest val,    ANSWER
```

**Rule with no exceptions: SELECT ON VALIDATION. ALWAYS.**

Training error is a *diagnostic*, never a *selector*. The moment you use training
error to pick a model, you have no way to detect overfitting.

---

### 💎 OBSESSION #3: The direction of $\lambda$ and $k$

**Appears in:** [C·191], [E·123], [D·119], [G·Q2], [F·128]

The professor asks the same monotonic relationship **repeatedly, with the direction
flipped**, to catch students who memorised a sentence instead of a mechanism.

| Knob | ↑ increase | ↓ decrease |
|---|---|---|
| **λ** (Ridge/LASSO) | bias↑, variance↓, $\|w\|$↓, train err↑, smoother | bias↓, variance↑, → OLS |
| **k** (KNN) | bias↑, variance↓, boundary **smoother**, robust to noise | bias↓, variance↑, boundary **jagged**, k=1 memorises |
| **tree depth** | bias↓, variance↑, **overfit** | bias↑, variance↓, **underfit** |
| **model complexity** | train err↓ always, test err U-shaped | train err↑ |

> **[C·191] and [E·123] are literally the same fact with "increasing" swapped
> for "decreasing".** One is TRUE, the other is FALSE. If you memorise a *sentence*
> you will get one of them wrong. If you memorise the **mechanism** (more neighbours
> = more averaging = smoother), you get both right.

**Defence drill:** every time you see $k$ or $\lambda$, physically underline the
direction word before reading the options.

---

### 💎 OBSESSION #4: Probabilistic assumption ⟷ optimisation objective

**Appears in:** [A·158], [A·162], [E·125], [F·116], [F·126], [G·Q7]

This is the professor's **favourite unifying idea in the whole course**. It appears
in some form in **every single paper**.

```
╔═══════════════════════════════════════════════════════════════════╗
║              THE GRAND UNIFICATION TABLE                          ║
╠═══════════════════════════════════════════════════════════════════╣
║  ASSUMPTION ON NOISE ε        →   DATA-FIT LOSS                   ║
║  ─────────────────────────────────────────────────────────────    ║
║  ε ~ Gaussian(0, σ²)          →   Σ(y − ŷ)²      (squared / L2)   ║
║  ε ~ Laplace(0, b)            →   Σ|y − ŷ|       (absolute / L1)  ║
║                                                                   ║
║  ASSUMPTION ON PRIOR p(w)     →   PENALTY / REGULARISER           ║
║  ─────────────────────────────────────────────────────────────    ║
║  w ~ Gaussian(0, γ²)          →   λ‖w‖²₂    →   RIDGE             ║
║  w ~ Laplace(0, 2/λ)          →   λ‖w‖₁     →   LASSO             ║
║  no prior / uniform           →   nothing   →   MLE = OLS         ║
║                                                                   ║
║  AND: λ = σ² / γ²                                                 ║
╚═══════════════════════════════════════════════════════════════════╝
```

**Why the professor loves this:** it collapses Weeks 4, 5, and 6 into one idea. A
student who understands it can answer 15 marks of questions from a single insight.
A student who memorised Ridge and LASSO separately cannot.

**The mechanism in one line:**
$$-\log p(w\mid D) = \underbrace{-\log p(D\mid w)}_{\text{LOSS}} \;+\; \underbrace{-\log p(w)}_{\text{PENALTY}} + C$$

Minimising the negative log-posterior = minimising (loss + penalty). **That's it.
That's the whole Bayesian view of regression.**

- Gaussian has $e^{-x^2}$ → $-\log$ gives $x^2$ → **squared**
- Laplace has $e^{-|x|}$ → $-\log$ gives $|x|$ → **absolute**

**The exponent literally becomes the penalty.**

---

### 💎 OBSESSION #5: The geometry of least squares

**Appears in:** [A·161], [A·163], [C·200], [F·129], [G·Q1], [E·128]

The professor keeps returning to: **what does the optimum actually look like
geometrically?**

```
        y  (the label vector, in ℝⁿ)
         \
          \  residual r = y − ŷ    ← ALWAYS ⊥ to the feature space
           \
            \
   ──────────●──────────────────  span of features (reachable predictions)
             ŷ = X^T w*
             (the ORTHOGONAL PROJECTION of y)
```

**Four consequences the professor tests:**

1. **$w^* \in$ span(data points)** — because $w^* = X\alpha$ from the normal equations.
   → tested in [A·163], and it's the entire foundation of kernel regression.
2. **Residuals ⊥ features:** $X(y - X^Tw^*) = 0$
   → tested in [F·129].
3. **If there's an intercept, residuals sum to 0**
   → tested in [G·Q1] — *the most elegant question in the set*.
4. **If $w^*$ is orthogonal to span(data) it must be 0**, so error $= \|y\|^2$
   → tested in [C·200].

**All four come from one equation: $XX^Tw^* = Xy$.**

---

### 💎 OBSESSION #6: Parameter counting

**Appears in:** [B·167], [B·168], [C·199], [D·114], [E·120], [G·Q13] — **6 times!**

Why does the professor love this so much? Because it tests whether you understand
**what conditional independence actually buys you**.

```
   WITHOUT the naive assumption:  K·(2^d − 1) + (K−1)     ← EXPONENTIAL in d
   WITH the naive assumption:     K·d + (K−1)             ← LINEAR in d

   d = 4:   47   vs   14
   d = 10:  2047·K vs  10K       ← the gap explodes
```

**The lesson the professor wants you to feel:** the "naive" assumption is almost
certainly *false*, but it turns an impossible estimation problem into an easy one.
That trade — accepting a wrong assumption to buy statistical tractability — is the
soul of Naive Bayes.

**The professor will vary the surface:** binary features, Gaussian features, shared
vs unshared variance, $k$ classes symbolically, "how many do we need to *classify*"
vs "how many to *specify the model*". **The underlying formula never changes.**

---

### 💎 OBSESSION #7: Which models can memorise?

**Appears in:** [B·146], [G·Q3], [C·204], [E·121]

```
   ┌────────────────────┬─────────────────────────────────┐
   │ CAN achieve 0      │ CANNOT (in general)             │
   │ training error     │                                 │
   ├────────────────────┼─────────────────────────────────┤
   │ Decision Tree      │ KNN with k ≥ 2                  │
   │   (grow to purity) │ Naive Bayes                     │
   │ KNN with k = 1     │ Linear/Ridge/LASSO (if n > d+1) │
   │ Lookup table h=y   │ Any constant predictor          │
   └────────────────────┴─────────────────────────────────┘
```

**The mechanism:** a model can hit zero training error iff its hypothesis class is
rich enough to **separate every training point individually**. Trees can keep
splitting. 1-NN literally returns the stored label. Everything else has a
structural constraint (a fixed functional form, or averaging over neighbours).

---

### 💎 OBSESSION #8: Ridge vs LASSO — the "exactly zero" distinction

**Appears in:** [B·154–158], [F·128], [E·125], [D·119]

The professor tests this with **pictures** (diamond vs circle) and with **matching
questions**.

```
        RIDGE (L2)                        LASSO (L1)
        ‖w‖² ≤ θ                          ‖w‖₁ ≤ θ

         w₂                                w₂
         │    ╭───╮                        │    ╱╲
         │   ╱     ╲    ellipse            │   ╱  ╲   ellipse
      ───┼──●───────●─── w₁             ───┼──╱────╲── w₁
         │   ╲     ╱                       │  ╲    ╱
         │    ╰───╯                        │   ╲  ╱
                                           │    ╲╱

    CIRCLE — smooth, no corners        DIAMOND — sharp CORNERS on the axes
    Ellipse touches at a generic       Ellipse very likely touches at a
    point → BOTH coords non-zero       CORNER → one coord EXACTLY ZERO
```

**Why the corner matters (the real reason, in plain words):**
A corner is a *large target*. Any ellipse approaching from a wide range of
directions will hit the corner first. On a circle there are no special points, so
you land generically — with all coordinates non-zero. **The corner is the geometric
source of sparsity.**

| | Ridge | LASSO |
|---|---|---|
| Penalty | $\lambda\sum w_j^2$ | $\lambda\sum\|w_j\|$ |
| Shape | Circle / sphere | Diamond / cross-polytope |
| Zeros? | **Never exactly zero** (until λ=∞) | **Yes, exactly zero** |
| Feature selection | ❌ | ✅ |
| Closed form? | ✅ $(XX^T+\lambda I)^{-1}Xy$ | ❌ (needs iterative solver) |
| Prior | Gaussian | Laplace |
| Handles correlated features | Shrinks them together | Picks one, zeroes the rest |

---

### 💎 OBSESSION #9: Reading the data matrix orientation

**Appears in:** [A·163], [C·194], [C·195], [B·164], [F·120], [C·201]

IITM uses $X \in \mathbb{R}^{d\times n}$ — **columns are data points**. This is the
opposite of sklearn, pandas, and most textbooks.

```
        IITM convention:  X ∈ ℝ^(d × n)

              ← n data points →
            ┌──────────────────┐
       ↑    │ x₁₁  x₁₂  x₁₃    │   row 1 = feature 1 across all points
       d    │ x₂₁  x₂₂  x₂₃    │   row 2 = feature 2 across all points
       ↓    │ x₃₁  x₃₂  x₃₃    │
            └──────────────────┘
              ↑    ↑    ↑
             x₁   x₂   x₃      each COLUMN is one data point

   Consequences:
     ŷ = X^T w        (n×d · d×1 = n×1  ✓)
     Normal eq: XX^T w = Xy    (NOT X^TX)
     Ridge: (XX^T + λI)^{-1} Xy
     w* = Xα  →  w lives in span of COLUMNS = span of DATA POINTS
```

**The professor uses this deliberately in [A·163]:** two options are word-for-word
identical except "features" ↔ "data points". Getting the convention wrong flips
your answer.

**Defence:** the very first thing you do in any matrix question is write down
"$X$ is $d\times n$; columns are points" in the margin.

---

### 💎 OBSESSION #10: The kernel trick — "never touch φ"

**Appears in:** [B·148], [C·198], [D·118], [D·120], [E·114], [E·115], [G·Q14]

The professor's message: **the whole point of a kernel is that you never compute
the feature map.**

```
   NAIVE (what a struggling student does):
       x = [1,2] → φ(x) = [1, √2·1, √2·2, 1², √2·1·2, 2²] = 6 dimensions
       ... compute all inner products in 6-D ...            ← 8 minutes, error-prone

   KERNEL TRICK (what the professor wants):
       k(x, x') = (x^T x' + 1)²                             ← 10 seconds
```

**The three things always tested:**
1. Compute $K$ ($n\times n$, symmetric, PSD)
2. $\hat y = \sum_i \alpha_i k(x_i, x_{test})$
3. Solve $K\alpha = y$ for α (small systems only)

**The professor's signature move:** make some $\alpha_i$ unknown, but arrange the
test point so those kernel values are **zero** (e.g. [B·148]) or all **one**
(e.g. [C·198]). **Always compute the kernel values FIRST — the algebra usually
collapses.**

---

## 3. WHICH DERIVATIONS ARE ASKED, AND WHICH ARE NOT

| Derivation | Asked? | Depth needed |
|---|---|---|
| MLE for Gaussian noise → least squares | ✅ 4× | **Full, line by line.** [F·117] is exactly this |
| MAP with Gaussian prior → Ridge, find λ | ✅ 2× | **Full.** Know $\lambda = \sigma^2/\gamma^2$ |
| MAP with Laplace prior → LASSO | ✅ 1× | Know the *result*; be able to sketch it |
| Normal equations $XX^Tw = Xy$ | ✅ 3× (indirectly) | Know the result + orthogonality meaning |
| $\hat y = \sum\alpha_ik(x_i,x_t)$ from $w=X\alpha$ | ✅ 1× | 2 lines, know it |
| Entropy formula derivation | ❌ | **Just memorise the formula** |
| Why LASSO gives sparsity (KKT/subgradient) | ❌ | **Geometric picture only** |
| Ridge closed form derivation | ❌ | **Memorise the result** |
| Bias-variance decomposition proof | ❌ | Know the *statement* MSE = Bias² + Var |
| KNN — anything | ❌ (no derivations exist) | Pure algorithm |
| Decision tree — greedy algorithm proof | ❌ | Pure algorithm |
| PCA eigen-decomposition | ❌ (never asked) | — |
| EM convergence proof | ❌ (never asked) | — |

**Translation: there are exactly TWO derivations you must be able to write.**
1. Gaussian likelihood → $\hat w_{ML} = \frac{\sum x_iy_i}{\sum x_i^2}$
2. Gaussian prior → $\lambda = \sigma^2/\gamma^2$

Everything else is *recognise the result*, not *derive it*.

---

## 4. WHICH CHAPTERS ARE EASY MARKS, WHICH ARE HARD

### 🟢 EASY-MARK CHAPTERS (high marks per minute)

| Chapter | Why easy | Typical time |
|---|---|---|
| **K-NN** | Pure arithmetic. Distances, sort, average or vote. Zero theory needed. | 2–3 min/Q |
| **Decision Trees (entropy/IG)** | One formula, mechanical application. log₂ values supplied. | 2–4 min/Q |
| **Naive Bayes prediction** | Table lookup → multiply → compare. Extremely mechanical. | 2–3 min/Q |
| **NB parameter counting** | One formula: $(K-1) + Kd$. | 1 min/Q |
| **CV counting** | $k$ models, $n(k-1)/k$ points. | 30 sec/Q |
| **CV table selection** | Read the validation column, find the min. | 45 sec/Q |
| **Tree tracing** | Push a point through if/else. | 30 sec/Q |
| **Ridge/LASSO limits** | $\lambda=0$→OLS; $\lambda=\infty$→0; diamond→LASSO. | 30 sec/Q |

**These 8 categories alone routinely make up 22–28 of the 40 marks.**

### 🔴 HARD-MARK CHAPTERS (low marks per minute)

| Chapter | Why hard | Advice |
|---|---|---|
| **Least-squares geometry** (projection, span, orthogonality) | Abstract, multi-select, easy to invert features↔points | Learn the 4 consequences in §2.6 as *facts*, don't re-derive |
| **KNN region/area questions** ([G·Q5]) | Requires spatial reasoning under time pressure | **Skip on first pass**, return at the end |
| **Ridge closed form with matrix inverse** ([C·201]) | 4 min of 2×2 inversion, high arithmetic-error risk | Try elimination by magnitude first |
| **LOOCV numeric** | Must refit $n$ times or do $n$ neighbour searches | Budget 4 min; do it *last* among numericals |
| **Tricky True/False** ([A·161]) | Looks like it needs computation; needs one insight | Ask "does the gradient at $w^*$ change?" |
| **Multi-select conceptual** | All-or-nothing; one wrong tick kills 3 marks | Evaluate each option **independently**, not comparatively |

---

## 5. WHICH TOPICS COMBINE TOGETHER (the professor's favourite pairings)

The professor builds **comprehension blocks** by chaining two topics. Knowing the
pairings lets you predict the sub-questions.

| Pairing | Where seen | Typical chain |
|---|---|---|
| **Decision Tree + Entropy + IG** | 6 papers | parent E → child E → IG → best split |
| **Naive Bayes + parameter counting** | 4 papers | build table → predict → count params |
| **KNN + LOOCV** | [D·124-126] | predict → LOOCV error → can we improve? |
| **Least squares + LOOCV** | [C·196-197], [E·118] | fit on n−1 → predict held-out |
| **Ridge + Cross-validation** | [G·Q2], [B·152-153] | CV table → pick λ → count models |
| **Kernel + linear regression** | [E·114-115] | compute K → solve Kα=y → predict |
| **MLE + Least squares** | [F·116-117] | write likelihood → show ≡ SSE → derive ŵ |
| **MAP + Ridge** | [A·158] | Gaussian prior → L2 → find λ |
| **LASSO + contour picture** | [B·154-158] | identify → read optimum → sparsity → loss value |
| **Gradient descent + prediction** | [D·122-123] | one step → use new w to predict |
| **Naive Bayes + Gaussian feature** | [A·168-169] | likelihood → posterior comparison |
| **Decision tree + decision boundary picture** | [A·166-167] | pick the region plot → trace a point |

**Strategic use:** the moment you identify the setup, you can **anticipate** the
sub-questions. If you see a decision tree with a dataset, expect: entropy of root →
entropy of children → IG → predicted label. Set up your table once and harvest all 4.

---

## 6. HOW THE PROFESSOR BUILDS TRAP QUESTIONS — THE 7 FACTORIES

### 🏭 FACTORY 1: The Absolute Quantifier

**Method:** take a true-but-conditional statement, insert "always" or "never".

| Trap option | Fixed version |
|---|---|
| "MLE **always** has lower MSE than MAP" | "MLE has lower **bias**" ✓ |
| "Model Q will **always** perform well on test" | "may perform better on **training**" ✓ |
| "MAP **always** provides better estimates" | "can be better for **some** λ" ✓ |
| "$f_k \le \theta$ **always** partitions into two non-empty sets" | "usually, but not if θ is out of range" ✓ |

**🔍 INSTANT DETECTION:** scan every option for `always / never / all / none / must`.
In this paper set, **such options are wrong ~85% of the time**. Conversely,
`can / may / for some / there exists` options are right ~75% of the time.

---

### 🏭 FACTORY 2: The Direction Flip

**Method:** state a correct monotonic relationship, then reverse the direction word.

| Paper | Statement | Truth |
|---|---|---|
| [C·191] | "boundary smoother with **increasing** k" | ✅ TRUE |
| [E·123] | "boundary smoother with **decreasing** k" | ❌ FALSE |
| [C·204] | "DT **overfits** if max depth too **low**" | ❌ FALSE |
| [E·121] | "DT **underfits** if max depth too **low**" | ✅ TRUE |
| [D·115] | "impurity **increases** as p goes 0→1" | ❌ FALSE (non-monotonic!) |

**🔍 DETECTION:** underline the direction word. Then re-derive the mechanism from
scratch — don't recall the sentence.

---

### 🏭 FACTORY 3: The Terminology Swap

**Method:** swap two technical terms that students treat as interchangeable.

| Swapped pair | Where |
|---|---|
| features ↔ data points | [A·163] |
| $P(x\mid y)$ ↔ $P(y\mid x)$ | [A·168], [F·124] |
| training error ↔ validation error | [A·159], [G·Q2] |
| generative ↔ discriminative | [A·164] |
| overfit ↔ underfit | [C·204], [E·121] |
| parameter ↔ hyperparameter | [F·123], [C·204] |
| Ridge ↔ LASSO | [B·154], [F·128] |
| arg max ↔ arg min | [F·116], [E·125] |

**🔍 DETECTION:** these pairs are *always* the axis of the trap. When you see any
of them, slow down and check which one the question actually used.

---

### 🏭 FACTORY 4: The Boundary Case

**Method:** put a data point exactly on the threshold.

| Where | The boundary case |
|---|---|
| [F·121] | $x = 2.5$ with split $x < 2.5$ → **NOT** taken (strict) |
| [D·113] | $\|w_4\|^2 = 10$ with constraint $\le 10$ → **IS** feasible (inclusive) |
| [A·166] | $f_1 \le 1.5$ vs $f_1 < 0$ — mixed strict/non-strict in one tree |
| [D·124] | Tie in KNN distances at $d^2 = 8$ |

**🔍 DETECTION:** circle every $<$, $\le$, $>$, $\ge$ in the question. Test the exact
boundary value.

---

### 🏭 FACTORY 5: The Irrelevant Number

**Method:** supply data that looks essential but cancels or vanishes.

| Where | The irrelevant thing |
|---|---|
| [B·148] | $\alpha_3, \alpha_4$ unknown — but their kernels are 0 |
| [C·198] | All kernel values are 1 → only the sum of α matters |
| [A·169] | $\frac{1}{\sqrt{2\pi}}$ appears in both classes → cancels |
| [E·126] | "60% / 40%" — the total count is never needed |
| [A·161] | "10 new points" — they contribute nothing |
| [C·190] | "80 points, 40 per class" — answer is 0 regardless |

**🔍 DETECTION:** before computing, ask **"which of these numbers actually enters
the final expression?"** Often half of them don't.

---

### 🏭 FACTORY 6: The Missing Condition

**Method:** the answer depends on a condition stated in one small phrase.

| Where | The load-bearing phrase |
|---|---|
| [E·120] | "variances are **equal** for both categories" → 6 params, not 7 |
| [D·121] | "assuming **no** Laplacian smoothing" → zeros are allowed to kill a class |
| [B·146] | "each data-point is **its own neighbour**" → k=1 gets 0 error |
| [G·Q3] | "given $n > d+1$" → linear model **cannot** interpolate |
| [A·168] | "**If a test point has label 0**" → it's a likelihood, not a posterior |
| [B·147] | model is $y = wx$ (no $w_0$) → different formula |

**🔍 DETECTION:** read the question **twice**. On the second read, hunt only for
conditions, assumptions, and negations.

---

### 🏭 FACTORY 7: The Plausible Formula

**Method:** offer formulas that are structurally similar but subtly wrong.

| Correct | Trap variants |
|---|---|
| $\lambda = \sigma^2/\gamma^2$ | $\gamma^2/\sigma^2$, $\sigma^2\gamma^2$, $\frac{1}{\sigma^2+\gamma^2}$ |
| $\hat w = \frac{\sum x_iy_i}{\sum x_i^2}$ | $\frac{\sum y_i}{\sum x_i}$, $\frac{\sum x_iy_i}{n\sum x_i^2}$ |
| $\hat w=\exp(\frac1n\sum(y_i - \log x_i))$ | $\exp(\frac1n\sum(x_iy_i - x_i\log x_i))$ |
| $\sum\alpha_ik(x_i,x_t)$ | $\sum k(x_i,x_t)$, $\sum\alpha_i$, $\sum\alpha_i^2k$ |
| $(K-1) + Kd$ | $Kd$, $K + Kd$, $(K-1)(d)$ |

**🔍 DETECTION:** **dimensional / sanity analysis.** Ask: does this formula have the
right units? Does it behave correctly in the limit? E.g. for $\lambda = \sigma^2/\gamma^2$:
if the prior is infinitely wide ($\gamma\to\infty$), we should get no regularisation
($\lambda\to0$). Only $\sigma^2/\gamma^2$ does that. ✅ **60 seconds of limit-checking
beats 5 minutes of derivation.**

---

## 7. HOW TO IDENTIFY A TRAP IN 10 SECONDS — THE CHECKLIST

Run this before answering **any** conceptual question:

```
┌─────────────────────────────────────────────────────────────┐
│  ⚡ THE 10-SECOND TRAP SCAN                                 │
├─────────────────────────────────────────────────────────────┤
│  1. Any option contain always/never/all?      → likely FALSE│
│  2. Any option contain can/may/for some?      → likely TRUE │
│  3. Is there a direction word (↑/↓)?          → re-derive   │
│  4. training vs validation mentioned?         → pick VAL    │
│  5. Are two options identical except 1 word?  → THAT's it   │
│  6. Any strict vs non-strict inequality?      → test bdry   │
│  7. Any phrase like "assume/given/no ..."?    → load-bearing│
│  8. Ridge or LASSO? "exactly zero"?           → LASSO only  │
│  9. Is X d×n? (it always is here)             → cols=points │
│ 10. Is a supplied number never used?          → suspicious  │
└─────────────────────────────────────────────────────────────┘
```

---

## 8. THE MSQ (MULTI-SELECT) STRATEGY — WORTH 8–12 MARKS

MSQs are **14 of 110 questions** and carry 2–4 marks each. Students lose the most
marks here.

### The rule: evaluate each option INDEPENDENTLY

```
   ❌ WRONG APPROACH                    ✅ RIGHT APPROACH
   "Which of these looks               For EACH option separately:
    most correct?"                       Is this statement,
   → comparative thinking                 on its own,
   → you tick 1 when 3 are true           TRUE or FALSE?
                                        → tick every TRUE one
```

### Observed pattern in these papers

| # correct options | Frequency |
|---|---|
| 1 | 7% |
| **2** | **57%** ← most common by far |
| 3 | 29% |
| 4+ | 7% |

**Heuristic: if you've found only 1 true option, look again — there's usually a
second.** If you've found 4 out of 5, you've probably mis-marked one.

### The "exactly two options are correct" gift

[B·158] literally says *"Exactly two options are correct."* When the paper tells you
the count, **use it as a constraint** — find the two you're most confident about and
stop.

### Zero negative marking changes MSQ tactics

With no negative marking, if you're **>50% sure** an option is true, **tick it**.
Expected value is positive. Only skip options you actively believe are false.

---

## 9. THE PROFESSOR'S SIGNATURE PHRASES — A DECODER RING

Learn to translate exam-speak instantly.

| Phrase in the paper | What it actually means | What to do |
|---|---|---|
| "Each data-point is its own neighbour" | Training error mode, not LOOCV | 1-NN gives 0 error |
| "Leave-one-out cross validation" | A point is NOT its own neighbour | Exclude self |
| "The first feature is always 1" | There is an intercept $w_0$ | Residuals sum to 0 |
| "Assume no smoothing" | Zero probabilities are allowed | Scan for zeros first |
| "Enter the answer correct to two decimal places" | Answer is a **range**; approximation OK | Don't over-polish |
| "Use the following values if required" | Round your $p$ to match those values | Use exactly those logs |
| "Hint: plotting the dataset helps" | It's a geometric pattern (often XOR) | **Actually plot it** |
| "which one should you choose" | Compare via IG or validation error | Minimise weighted child entropy |
| "certainly capable of" | Guaranteed, in the worst case | Only DT and 1-NN |
| "minimum number of misclassifications" | Best-case arrangement exists | Usually 0 |
| "is/are true" | It's an MSQ — multiple answers | Check each independently |
| "Select all true statements" | MSQ, typically 2–3 correct | Independent evaluation |
| "for some λ > 0" | An existence claim | Usually TRUE |
| "$\hat p_i^y$" | $P(f_i = 1 \mid y)$ | count(f=1 in class y) / |class y| |
| "free / independent parameters" | Subtract the sum-to-1 constraints | $(K-1)$, not $K$ |
| "Assume that the variances are equal" | Shared σ² | One fewer parameter |
| "Calculator: None" | Arithmetic is clean by design | Ugly number ⇒ recheck |

---

## 10. THE PROFESSOR'S ARITHMETIC FINGERPRINT

Once you notice this, it becomes a built-in error detector.

**Every single numerical answer in all 8 papers is "clean":**

| Answer | Comes from |
|---|---|
| 0.73 | 7.3 / 10 |
| 0.625 | 2.5 / 4 |
| 4.2 | 12.6 / 3 |
| 4.5 | 13.5 / 3 |
| 483 | 24.5 + 121 + 337.5 |
| 0.1 | $\sqrt{0.01}$ |
| 750 | $1000 \times 3/4$ |
| 7 | $3 + 0.2\times20$ |
| 35 | $7 \times 5$ |
| 2 | $1^2 + 1^2$ |
| 1.25, 1.5 | sums of quarters |
| 0.972, 0.971 | entropy at $p = 0.4$ or $0.6$ |
| 47, 14, 19, 9, 6 | parameter counts |
| $7\pi$ | $16\pi - 9\pi$ |

**THE RULE:** *if your answer is something like 3.7194 or 0.08333333, you almost
certainly made an arithmetic error.* Stop and recheck. The professor designs every
problem so it resolves cleanly without a calculator (papers literally say
`Calculator : None`).

**Corollary — the reverse-engineering trick:** if you're stuck near the end of a
numerical, ask "what clean number is near my mess?" Sometimes you can spot that you
dropped a factor of 2 or a minus sign.

---

## 11. IF I WERE THE IITM PROFESSOR — THE 12 QUESTIONS I'D SET THIS TIME

Based purely on the observed generation process, here's what I'd write. (Full
predictions with confidence levels are in Volume 11.)

| # | Question I'd set | Why I'd set it | Confidence it appears |
|---|---|---|---|
| 1 | Naive Bayes prediction from a 5–8 row binary table | Present in 8/8 papers. My most reliable discriminator. | **95%** |
| 2 | Entropy of a node + IG of a split | 9 appearances. Tests one formula plus the *weighting* step, which half the class forgets. | **93%** |
| 3 | NB parameter count with a twist (Gaussian feature, or symbolic $k$) | 6 appearances. Tests whether they understand conditional independence, not memorise a number. | **88%** |
| 4 | 3-NN prediction (classification or regression) | 8 appearances. Free marks that separate "did the work" from "didn't". | **90%** |
| 5 | Kernel regression prediction with a poly kernel + given α | 5 appearances. Tests whether they compute φ (bad) or use k (good). | **80%** |
| 6 | λ or hyperparameter selection from a train/val table | 3 appearances. The training-error trap catches 30% of students every time. | **75%** |
| 7 | Prior ⟺ penalty (Gaussian→Ridge or Laplace→LASSO) | 4 appearances. The unifying idea of the course. | **78%** |
| 8 | A True/False on the $k$ or λ direction | 5 appearances. Cheapest, most reliable trap I own. | **80%** |
| 9 | 1-D least squares, with or without intercept | 5 appearances. Tests reading the model equation. | **72%** |
| 10 | An MSQ on least-squares geometry (span / projection) | 3 appearances. Separates the top 20%. | **60%** |
| 11 | LOOCV numeric (regression or KNN) | 4 appearances. Tests process, not insight. | **65%** |
| 12 | Ridge closed form or the constrained ($\|w\|^2 \le \theta$) version | 3 appearances. Rewards knowing $(XX^T + \lambda I)^{-1}Xy$. | **60%** |

**Expected mark coverage of these 12 predictions: 33–38 out of 40.**

---

## 12. THE MENTAL MODEL: WHAT SEPARATES A 40 FROM A 75 FROM A 90

```
┌──────────────────────────────────────────────────────────────────────┐
│  SCORE 30-45  —  "I memorised formulas"                              │
│    • Can compute entropy but forgets the n_L/n weights               │
│    • Knows Ridge shrinks, can't say what λ=0 does                    │
│    • Picks the training-error option                                 │
│    • Leaves blanks (despite zero negative marking!)                  │
│                                                                      │
│  SCORE 60-75  —  "I know the recipes"                                │
│    • Executes all standard numericals correctly                      │
│    • Reads direction words carefully                                 │
│    • Uses validation error to select                                 │
│    • Fills every blank                                               │
│    • Loses marks on: MSQs, geometry, boundary cases, time            │
│                                                                      │
│  SCORE 80-95  —  "I know the mechanisms"                             │
│    • Sees Gaussian prior and instantly writes λ = σ²/γ²              │
│    • Computes kernel values BEFORE touching unknown α's              │
│    • Spots that "always" makes an option false                       │
│    • Knows residuals sum to 0 when there's an intercept              │
│    • Uses "minimise weighted child entropy" instead of full IG       │
│    • Recognises the paper's arithmetic fingerprint as an error check │
└──────────────────────────────────────────────────────────────────────┘
```

**Your target of 70–80 sits right at the boundary.** To cross it reliably you need:
1. **100% reliability on the mechanical numericals** (NB, entropy/IG, KNN, LS) — this is ~24 marks
2. **The trap checklist internalised** so conceptual MCQs stop being coin flips — this is ~10 marks
3. **Zero blanks** — this is ~3–6 marks of pure free expected value

That's 37–40 out of 40 on the achievable portion. **You do not need the ⭐⭐⭐⭐⭐
questions at all.**

---

## 13. VOLUME 1B QUALITY AUDIT

| Requirement | Status |
|---|---|
| Which concepts professors love testing | ✅ §2 (10 obsessions, ranked) |
| Which formulas repeatedly appear | ✅ §2 + Vol 1 §3.3 |
| Which derivations are rarely asked | ✅ §3 (full table) |
| Which numerical patterns repeat | ✅ Vol 1 §3.7 |
| Which conceptual confusions are intentionally tested | ✅ §6 (7 trap factories) |
| Which chapters produce easy marks | ✅ §4 |
| Which chapters produce hard questions | ✅ §4 |
| Which topics combine together | ✅ §5 (12 pairings) |
| How professors create trap questions | ✅ §6 |
| How to identify traps instantly | ✅ §7 (10-second scan) |
| Psychology behind IITM question setting | ✅ §1, §11, §12 |
| Signature phrase decoder | ✅ §9 |
| Arithmetic fingerprint / error detection | ✅ §10 |
| MSQ strategy | ✅ §8 |

---

**→ Continue to VOLUME 2: Week 1 — Introduction, Representation Learning, PCA**
