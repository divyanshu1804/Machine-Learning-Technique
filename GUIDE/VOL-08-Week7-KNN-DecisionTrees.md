# VOLUME 8 — WEEK 7 ⭐⭐⭐⭐⭐
## K-Nearest Neighbours & Decision Trees

> **🔥 THE BIGGEST BLOCK IN THE ENTIRE SYLLABUS.**
> **PYQ evidence: 17 questions on KNN + 20 on Decision Trees = 37 questions, ~103 marks
> (32% of everything ever asked).** Decision Trees appeared in **7 of 8 papers**;
> KNN in **7 of 8**.
> **Budget 3 hours.** Nothing here is hard — it is all mechanical. Which means
> **you should be scoring 100% on this chapter.**

---

# PART A — K-NEAREST NEIGHBOURS ⭐⭐⭐⭐⭐

---

## 1. WHY THIS TOPIC EXISTS

Sabse simple ML idea duniya mein: **"Tumhare padosi jaisa hi tum ho."**

Naya point aaya? Uske **$k$ sabse paas ke training points** dhoondo, aur:
- **Classification:** unka **majority label** de do
- **Regression:** unke labels ka **average** de do

Bas. Koi training nahi, koi optimisation nahi, koi formula nahi.

```
                    ●        ○
              ○         ★         ●
                  ●   ╱   ╲   ○
                    ╱   ?   ╲          ★ = test point
                  ╱  ●   ●    ╲        ● = class 1
                 │   ○    ●    │       ○ = class 0
                  ╲           ╱
                    ╲_______╱
                    k = 5 circle

   Inside the circle: 3 filled (●) + 2 hollow (○)
   → majority = ●  → predict class 1
```

---

## 2. REAL-LIFE ANALOGY

### 🏠 The House Price Analogy
Tumhe apne ghar ki price pata karni hai. Kya karoge? **Aas-paas ke 3 gharon ki price
dekh loge aur average nikaal loge.** Yehi 3-NN regression hai.

### 🍽️ The Restaurant Analogy
Naye sheher mein ho, kaunsa restaurant achha hai? **Paas ke 5 logon se pooch lo, jo
majority bole wahi jao.** Yehi 5-NN classification hai.

---

## 3. THE ALGORITHM

```
┌──────────────────────────────────────────────────────────────┐
│  TRAINING PHASE:                                             │
│      store the entire dataset.  That's it.  O(1) "training". │
│                                                              │
│  PREDICTION for x_test:                                      │
│      1. compute d(x_test, xᵢ) for ALL i = 1..n               │
│      2. sort and take the k smallest                         │
│      3. CLASSIFICATION → majority vote of their labels       │
│         REGRESSION     → mean of their labels                │
└──────────────────────────────────────────────────────────────┘
```

### ⚡ THE #1 SHORTCUT: NEVER TAKE SQUARE ROOTS

$$d(a,b) = \sqrt{\sum_j (a_j - b_j)^2} \qquad\text{vs}\qquad d^2(a,b) = \sum_j (a_j-b_j)^2$$

$\sqrt{\cdot}$ is **monotone increasing**, so ranking by $d$ and ranking by $d^2$ gives
**identical** neighbours.

$$\boxed{\textbf{ALWAYS USE } d^2. \textbf{ NEVER SQUARE-ROOT.}}$$

This alone saves 60–90 seconds per KNN question and eliminates arithmetic errors.

---

## 4. ⭐⭐⭐ THE STANDARD KNN NUMERICAL — 3 FULLY WORKED PYQs

**This exact question type appears in 5 of 8 papers. Drill it until it's automatic.**

---

### 🔹 PYQ [A·165] / [H·Q10] (3 marks) — 3-NN **REGRESSION**

Data: $(1,2)\to3.5$, $(2,1)\to2.8$, $(3,3)\to5.1$, $(4,2)\to4.7$, $(5,3)\to6.2$, $(6,1)\to5.9$
Test: $[3, 2]^T$

| point | $(x_1-3)^2$ | $(x_2-2)^2$ | $d^2$ | $y$ | rank |
|---|---|---|---|---|---|
| (1,2) | 4 | 0 | 4 | 3.5 | 4 |
| (2,1) | 1 | 1 | **2** | 2.8 | **3** ✔ |
| (3,3) | 0 | 1 | **1** | 5.1 | **1** ✔ |
| (4,2) | 1 | 0 | **1** | 4.7 | **2** ✔ |
| (5,3) | 4 | 1 | 5 | 6.2 | 5 |
| (6,1) | 9 | 1 | 10 | 5.9 | 6 |

$$\hat y = \frac{5.1 + 4.7 + 2.8}{3} = \frac{12.6}{3} = \boxed{4.2}$$ ✅

---

### 🔹 PYQ [G·Q15] (3 marks) — 3-NN regression again

Data: $(2,3)\to4.1$, $(1,4)\to3.2$, $(4,2)\to5.5$, $(3,5)\to6.8$, $(5,2)\to7.1$, $(2,1)\to3.9$
Test: $[2,2]^T$

| point | $d^2$ | $y$ |
|---|---|---|
| (2,3) | $0+1 = \mathbf{1}$ ✔ | 4.1 |
| (1,4) | $1+4 = 5$ | 3.2 |
| (4,2) | $4+0 = \mathbf{4}$ ✔ | 5.5 |
| (3,5) | $1+9 = 10$ | 6.8 |
| (5,2) | $9+0 = 9$ | 7.1 |
| (2,1) | $0+1 = \mathbf{1}$ ✔ | 3.9 |

$$\hat y = \frac{4.1 + 3.9 + 5.5}{3} = \frac{13.5}{3} = \boxed{4.5}$$ ✅

---

### 🔹 PYQ [E·119] (4 marks) — 3-NN **CLASSIFICATION** in $\mathbb{R}^3$

$x_1=(1,2,3)\to0$, $x_2=(-1,-2,0)\to1$, $x_3=(3,0,1)\to1$, $x_4=(0,1,4)\to0$, $x_5=(2,-1,-3)\to1$
Test: $(1,1,2)$

| point | computation | $d^2$ | label |
|---|---|---|---|
| $x_1$ | $0+1+1$ | **2** ✔ | **0** |
| $x_2$ | $4+9+4$ | 17 | 1 |
| $x_3$ | $4+1+1$ | **6** ✔ | **1** |
| $x_4$ | $1+0+4$ | **5** ✔ | **0** |
| $x_5$ | $1+4+25$ | 30 | 1 |

3 nearest labels: $\{0, 0, 1\}$ ⇒ majority = $\boxed{0}$ ✅

---

### 🔹 PYQ [D·124] (2 marks) — with a tie

Data: $(1,1)\to1$, $(1,-1)\to1$, $(2,1)\to1$, $(2,2)\to1$, $(2,-2)\to0$, $(3,-3)\to0$, $(4,-1)\to1$
Test: $[4,0]^T$

| point | $d^2$ | label |
|---|---|---|
| (4,−1) | $0+1 = \mathbf{1}$ ✔ | 1 |
| (2,1) | $4+1 = \mathbf{5}$ ✔ | 1 |
| (2,2) | $4+4 = 8$ | 1 } **TIE** |
| (2,−2) | $4+4 = 8$ | 0 } **TIE** |
| (1,1) | $9+1 = 10$ | 1 |
| (1,−1) | $9+1 = 10$ | 1 |
| (3,−3) | $1+9 = 10$ | 0 |

3rd neighbour is a tie at $d^2 = 8$. Either way the 3 labels are $\{1,1,1\}$ or
$\{1,1,0\}$ — **majority is 1 in both cases.** $\boxed{1}$ ✅

> **⚡ TIE-HANDLING RULE:** when there's a tie for the $k$-th neighbour, **check whether
> it changes the answer**. Usually IITM designs it so it doesn't. If it does, standard
> conventions are: (a) take the lower index, or (b) take all tied points.

---

## 5. ⭐ THE k TRADE-OFF (PYQs [C·191], [E·123] — the direction trap)

```
   k = 1                    k = moderate              k = n
   ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
   │ ●╱╲ ○  ╱╲●  │          │  ●●●╱‾‾╲    │          │             │
   │╱  ╲╱╲╱  ╲   │          │ ●●●╱  ○○○   │          │   ALL ONE   │
   │○   ●  ╲  ●  │          │●●●╱   ○○○   │          │    CLASS    │
   │ ╲╱╲  ╱╲╱ ╲  │          │●●╱    ○○○○  │          │  (majority) │
   └─────────────┘          └─────────────┘          └─────────────┘
   JAGGED boundary          SMOOTH boundary          NO boundary
   0 training error         balanced                 useless
   OVERFIT                  GOOD                     UNDERFIT
   variance HIGH            balanced                 bias HIGH
```

### 🚨 THE DIRECTION TABLE — memorise the MECHANISM, not the sentence

| As $k$ **INCREASES** | As $k$ **DECREASES** |
|---|---|
| boundary gets **SMOOTHER** | boundary gets **JAGGED** |
| bias ↑ | bias ↓ |
| variance ↓ | variance ↑ |
| more robust to noise/outliers | more sensitive to noise/outliers |
| risk of **UNDERFIT** | risk of **OVERFIT** |
| training error ↑ | training error ↓ (at $k=1$ it's 0) |

**The mechanism to remember:** more neighbours = **more averaging** = smoother.
*(Just like a moving average with a bigger window.)*

### The PYQ pair — the same fact, flipped

| PYQ | Statement | Answer |
|---|---|---|
| **[C·191]** | "with outliers, the boundary becomes smoother with **increasing** $k$" | **TRUE (1)** ✅ |
| **[E·123]** | "with outliers, the boundary becomes smoother with **decreasing** $k$" | **FALSE** ✅ |

> 🚨 **IITM literally reuses this option and toggles one word.** If you memorised the
> *sentence* you will get one of the two wrong. **Underline the direction word,
> re-derive the mechanism, then answer.**

---

## 6. ⭐ TRAINING ERROR vs LOOCV — THE CRITICAL DISTINCTION

**This distinction is worth ~10 marks across the papers and is the most subtle idea
in KNN.**

```
┌────────────────────────────────────────────────────────────────────┐
│  TRAINING ERROR MODE                                               │
│    "each data-point is its own neighbour"                          │
│    → when evaluating point i, point i IS in the candidate set      │
│    → k=1 : nearest neighbour of xᵢ is xᵢ itself ⇒ ZERO ERROR       │
│                                                                    │
│  LOOCV MODE                                                        │
│    "leave-one-out cross validation"                                │
│    → when evaluating point i, point i is REMOVED                   │
│    → k=1 : must use a genuinely different point ⇒ error > 0        │
└────────────────────────────────────────────────────────────────────┘
```

### 🔍 How to spot which mode the question means

| Phrase in the question | Mode |
|---|---|
| "each point is considered its own neighbour" | **Training error** |
| "minimum number of misclassifications in the training dataset" | **Training error** |
| "leave-one-out cross validation (LOOCV)" | **LOOCV** |
| "LOOCV error" | **LOOCV** |

---

### 🔹 PYQ [C·190] (3m) and [E·122] (3m) — the "minimum misclassifications" trick

*Question:* 80 points (or 100), evenly split between 2 classes, $k=3$, **each point is
its own neighbour**. Minimum possible number of training misclassifications?

**Answer: 0** ✅ (both papers)

**Reasoning — and there is nothing to compute:**
The word **"minimum"** means: *over all possible arrangements of the data, what is the
best case?* If the two classes form two well-separated clusters, then for every point,
its 3 nearest neighbours (including itself) are all from its own class ⇒ correct.

$$\boxed{\textbf{"Minimum misclassifications" with balanced separable-in-principle data} = \mathbf{0}}$$

> **Trap:** students start computing distances. **There are no coordinates given.**
> The question is "does a zero-error configuration exist?" — and it does.

---

### 🔹 PYQ [D·125] (3 marks) — LOOCV error for 3-NN

Data (7 points): $(1,1)\to1$, $(1,-1)\to1$, $(2,1)\to1$, $(2,2)\to1$, $(2,-2)\to0$, $(3,-3)\to0$, $(4,-1)\to1$
**Answer: 0.41 – 0.45**, i.e. $3/7 = 0.4286$

**Method — build the distance matrix ONCE, then read it 7 times excluding the diagonal:**

```
   For each point i:
     1. remove point i
     2. find the 3 nearest among the remaining 6
     3. majority vote
     4. compare with the true label of i

   LOOCV error = (number wrong) / n = 3/7 = 0.4286  ✅
```

> **⚡ The big time-saver: you do NOT recompute distances.** The $7\times7$ distance
> matrix is fixed. LOOCV just means "ignore the diagonal entry".

---

### 🔹 PYQ [D·126] (2 marks) — can we reduce the CV error by relabelling?

**Answer: Yes.**

The current labels are geometrically inconsistent — some points sit inside a
neighbourhood dominated by the other class. Relabelling those to match their
neighbourhood makes the data locally consistent and drops the LOOCV error.

> **General principle:** LOOCV error for KNN measures **local label consistency**.
> If you're allowed to change labels, you can always make the data locally consistent
> ⇒ error 0.

---

## 7. KNN AS A LAZY LEARNER (PYQ [F·123], [C·204])

| Property | KNN |
|---|---|
| **Training time** | $O(1)$ — just store the data |
| **Prediction time** | $O(nd)$ per query — distance to every point |
| **Memory** | $O(nd)$ — **the ENTIRE training set, always** |
| **Parameters learned** | **NONE.** KNN is non-parametric. |
| **$k$** | a **hyperparameter**, not a parameter |
| **Is the training data needed at test time?** | ✅ **YES, all of it** |

### PYQ [F·123] (2m MSQ) — 1000 points, KNN
> ✅ "If $k=5$, we need to store the **entire** dataset"
> ✅ "The number of points to store is **independent of $k$**"
> ❌ "If $k=5$, it's enough to store any 5 points"
> ❌ "The number of points to store increases as $k$ increases"

**The key realisation:** $k$ affects *how many neighbours you consult*, not *how many
points you must keep*. You can't know in advance which 5 points will be nearest to a
future query, so **you must keep them all.**

### PYQ [C·204] / [E·121] — the same statement, flipped
> **[C·204]:** "The training dataset **IS** required while predicting the label of a
> test-point in k-NN" → **TRUE** ✅
> **[E·121]:** "The training dataset is **NOT** required..." → **FALSE** ✅

**Again the direction/negation flip. Read the word "not".**

---

## 8. WHICH MODELS ACHIEVE ZERO TRAINING ERROR (PYQ [B·146], [G·Q3])

### PYQ [B·146] (3m MSQ)
*Which classifiers are **certainly** capable of zero training error on any binary
problem in $\mathbb{R}^2$? (Each data-point is its own neighbour.)*

| Model | Zero training error? | Why |
|---|---|---|
| **Decision tree** | ✅ **YES** | Keep splitting until every leaf is pure |
| **KNN, $k = 1$** | ✅ **YES** | Nearest neighbour of $x_i$ is $x_i$ ⇒ its own label |
| KNN, $k = 5$ | ❌ NO | The other 4 neighbours may outvote it |
| Naive Bayes | ❌ NO | Parametric, restricted boundary shape |

$$\boxed{\textbf{Zero training error guaranteed} \iff \textbf{the model can MEMORISE}}$$
$$\textbf{Only Decision Trees and 1-NN memorise.}$$

### PYQ [G·Q3] (3m) — the same idea, dressed differently
> ✅ $h(x_i) = y_i$ — the lookup table (memorisation)
> ❌ $h(x) = \frac1n\sum y_j$ (constant mean)
> ❌ $h(x) = 0$
> ❌ $h(x) = w^Tx + b$ with $n > d+1$ — **overdetermined**, cannot interpolate in general

---

## 9. PYQ [G·Q5] (3 marks) — the hardest KNN question in the set

*Setup:* 4 training points, test point at the origin, dotted circles of radii 1,2,3,4.
KNN with $k=3$. A new **+1** point is added inside the radius-4 circle such that the
test prediction is **unchanged**. Find the area of the valid region $S$.

**Answer: $7\pi$**

**Reasoning:**
1. The current 3 nearest neighbours give a certain majority. The 3rd-nearest neighbour
   sits at radius **3**.
2. If the new point lands at radius **< 3**, it becomes one of the 3 nearest, **displacing**
   the old 3rd — and since it carries label +1, it could flip the vote.
3. If it lands at radius **between 3 and 4**, it is **not** among the 3 nearest ⇒ the
   neighbour set is unchanged ⇒ the prediction is unchanged. ✅

$$\text{Area} = \pi(4)^2 - \pi(3)^2 = 16\pi - 9\pi = \boxed{7\pi}$$ ✅

> **⚡ THE RECOGNITION RULE for any "region" question:**
> **Find the radius of the current $k$-th nearest neighbour.** Anything strictly beyond
> that radius cannot enter the neighbour set, so it cannot change the prediction. The
> answer is the area of the region outside that radius (within whatever bound is given).
>
> **⏱️ Difficulty ⭐⭐⭐⭐⭐, time ~5 min. On a tight paper, SKIP this and come back.**

---

## 10. KNN — ASSUMPTIONS, LIMITATIONS, EDGE CASES

### Assumptions
1. **Nearby points have similar labels** (the "smoothness" assumption) — this is the whole basis
2. Euclidean distance is meaningful for the features
3. Features are on **comparable scales** ⇒ **standardise!**
4. The data is dense enough that the $k$ nearest are actually "near"

### Limitations
| Limitation | Explanation |
|---|---|
| **Curse of dimensionality** | In high $d$, all points become roughly equidistant; "nearest" loses meaning |
| **Slow prediction** | $O(nd)$ per query |
| **High memory** | must store everything |
| **Scale-sensitive** | a large-unit feature dominates the distance |
| **Sensitive to irrelevant features** | they add noise to the distance |
| **Class imbalance** | the majority class dominates every vote |
| **No interpretable model** | there's nothing to look at |

### Edge cases
| Case | Result |
|---|---|
| $k=1$ | zero training error, max overfit, Voronoi boundary |
| $k=n$ | always predicts the global majority class |
| $k$ even, binary classes | ties possible — prefer odd $k$ |
| All points equidistant | arbitrary; distance is uninformative |
| Duplicate points with different labels | irreducible error |

---

## 11. KNN DECISION FLOWCHART

```
                   ┌────────────────────────┐
                   │  KNN question          │
                   └───────────┬────────────┘
                               ↓
              ┌────────────────────────────────────┐
              │ Regression or Classification?      │
              └────┬──────────────────────┬────────┘
              REGR │                      │ CLASS
                   ↓                      ↓
          ┌────────────────┐     ┌──────────────────┐
          │ ŷ = MEAN of    │     │ ŷ = MAJORITY of  │
          │ the k nearest  │     │ the k nearest    │
          │ labels         │     │ labels           │
          └────────────────┘     └──────────────────┘
                   │                      │
                   └──────────┬───────────┘
                              ↓
              ┌──────────────────────────────────────┐
              │ ⚡ ALWAYS: use d², never √            │
              │ ⚡ Check for TIES at the k-th place   │
              └──────────────────────────────────────┘

   ─────────────── OTHER QUESTION TYPES ───────────────

   "each point is its own neighbour"  → TRAINING ERROR mode
                                        k=1 ⇒ 0 error
                                        "minimum misclassifications" ⇒ 0

   "LOOCV"                            → exclude the point itself
                                        error = (#wrong)/n

   "as k increases..."                → SMOOTHER, bias↑, variance↓

   "how many points to store?"        → ALL of them, independent of k

   "region / area where a new point   → find the radius of the k-th
    doesn't change the prediction"      neighbour; outside it is safe
```

---

# PART B — DECISION TREES ⭐⭐⭐⭐⭐

---

## 12. WHY THIS TOPIC EXISTS

Decision tree = ek **flowchart of yes/no questions**.

```
                    ┌──────────────┐
                    │  f₁ ≤ 1.5 ?  │
                    └──┬────────┬──┘
                  Yes  │        │  No
                       ↓        ↓
              ┌──────────┐   ┌──────────┐
              │ f₂ < 0 ? │   │ f₂ < 0 ? │
              └─┬─────┬──┘   └─┬─────┬──┘
            Yes │     │ No  Yes│     │ No
                ↓     ↓        ↓     ↓
               [1]   [0]      [1]   [0]
```

**Kyun useful hai?**
- **Interpretable** — you can literally read the rules
- Handles **numeric and categorical** features
- **No scaling needed** (unlike KNN)
- Captures **non-linear** relationships
- Fast prediction: $O(\text{depth})$

**Kaise banate hain?** Greedily: at each node, pick the question that **best separates
the classes**. "Best" is measured by **information gain**.

---

## 13. ⭐⭐⭐ ENTROPY — THE CORE FORMULA

$$\boxed{E(p) = -p\log_2 p - (1-p)\log_2(1-p)}$$

where $p$ = fraction of **positive** (label 1) points in the node.

| Symbol | Meaning |
|---|---|
| $p$ | proportion of the positive class |
| $\log_2$ | **base 2** — always. Units are **bits**. |
| $E$ | entropy = impurity = "how mixed is this node?" |

### The entropy curve — MEMORISE THIS SHAPE

```
   E(p)
   1.0 │            ╭──────╮
       │         ╭──╯      ╰──╮
       │       ╭─╯            ╰─╮
   0.5 │     ╭─╯                ╰─╮
       │   ╭─╯                    ╰─╮
       │ ╭─╯                        ╰─╮
   0.0 └─┴────────────┴────────────────┴──► p
       0            0.5              1.0

   MAXIMUM at p = 0.5  →  E = 1  (total confusion, 50-50)
   MINIMUM at p = 0 or 1 → E = 0  (PURE node)
   SYMMETRIC:  E(p) = E(1−p)
   CONCAVE (∩ shape) — NOT monotonic!
```

### ⭐ PYQ [D·115] (2 marks)
*$p$ is the proportion of label-1 points in a node. Which is true?*
> ✅ **"$p = 0.5$ corresponds to maximum impurity"**
> ❌ "impurity increases as $p$ goes 0→1" (**entropy is NOT monotonic!**)
> ❌ "impurity decreases as $p$ goes 0→1"
> ❌ "impurity doesn't depend on $p$"

### 🔢 Entropy values worth memorising

| $p$ | $E(p)$ |
|---|---|
| 0 or 1 | **0** (pure) |
| 0.5 | **1.000** (max) |
| 0.4 or 0.6 | **0.971** |
| 0.25 or 0.75 | **0.811** |
| 0.2 or 0.8 | **0.722** |
| 0.1 or 0.9 | **0.469** |
| 1/3 or 2/3 | **0.918** |

**Log₂ values worth memorising:**
$\log_2 2 = 1$ · $\log_2 3 = 1.585$ · $\log_2 4 = 2$ · $\log_2 5 = 2.322$ · $\log_2 10 = 3.322$
$\log_2 0.5 = -1$ · $\log_2 0.25 = -2$ · $\log_2 0.75 = -0.415$ · $\log_2(2/3) = -0.585$

> **⚡ IITM usually SUPPLIES the log values in the question.** That's a huge hint about
> which fractions you're expected to compute. **Use exactly the values they give** —
> that's why the answer is a range.

---

## 14. ⭐⭐⭐ INFORMATION GAIN

$$\boxed{IG = E(\text{parent}) - \left[\frac{n_L}{n}E(\text{left}) + \frac{n_R}{n}E(\text{right})\right]}$$

| Term | Meaning |
|---|---|
| $E(\text{parent})$ | entropy before the split |
| $n_L, n_R$ | number of points going left / right |
| $n = n_L + n_R$ | total in the parent |
| $\frac{n_L}{n}, \frac{n_R}{n}$ | **the WEIGHTS — the #1 most-forgotten step** |

### 🚨 THE #1 MISTAKE IN THIS ENTIRE COURSE

$$\text{WRONG: } IG = E_{parent} - E_L - E_R$$
$$\text{RIGHT: } IG = E_{parent} - \frac{n_L}{n}E_L - \frac{n_R}{n}E_R$$

**You MUST weight the child entropies by their sizes.** A child with 1 point should not
count as much as a child with 999.

---

### ⚡⚡ THE 3-MINUTE SHORTCUT (use this on every "which split is better" question)

When comparing two candidate splits at the **same node**, $E(\text{parent})$ is identical
for both. So:

$$\boxed{\textbf{MAXIMISE } IG \iff \textbf{MINIMISE the weighted child entropy}}$$

**You never need to compute the parent entropy at all.** This saves 3 minutes on
[D·117]-type questions.

---

## 15. ALL SEVEN ENTROPY/IG PYQs, FULLY WORKED

---

### 🔹 PYQ [A·170] (3m) + [A·171] (4m) — the disease/headache question

1000 patients. **Headache present:** 300 positive, 50 negative. **Headache absent:**
100 positive, 550 negative.

**[A·170] Entropy of the ROOT:**
Total positives $= 300 + 100 = 400$; negatives $= 50+550 = 600$; $n = 1000$
$$p = 400/1000 = 0.4$$
$$E = -0.4\log_2 0.4 - 0.6\log_2 0.6 = -0.4(-1.32) - 0.6(-0.74) = 0.528 + 0.444 = \boxed{0.972}$$ ✅

**[A·171] Information gain of "headache":**

*Left child (headache present):* $n_L = 350$, positives $= 300$, $p_L = 300/350 = 0.857 \approx 0.86$
$$E_L = -0.86(-0.22) - 0.14(-2.84) = 0.1892 + 0.3976 = 0.587$$

*Right child (no headache):* $n_R = 650$, positives $= 100$, $p_R = 100/650 = 0.1538 \approx 0.15$
$$E_R = -0.15(-2.74) - 0.85(-0.23) = 0.411 + 0.1955 = 0.6065$$

*Weighted:*
$$\frac{350}{1000}(0.587) + \frac{650}{1000}(0.6065) = 0.2055 + 0.3942 = 0.5997$$

$$IG = 0.972 - 0.600 = \boxed{0.372}$$ ✅

---

### 🔹 PYQ [G·Q8/Q9/Q10] (2m each) — the 5-point chain

Node: $(4,-1), (10,1), (13,1), (25,1), (38,-1)$. Split: $x \le 7$.

**[G·Q8] Parent entropy:** positives = 3 (at $x = 10, 13, 25$), $n = 5$, $p = 0.6$
$$E = -0.6\log_2 0.6 - 0.4\log_2 0.4 = 0.6(0.737) + 0.4(1.322) = 0.442 + 0.529 = \boxed{0.971}$$ ✅

**[G·Q9] Right child entropy:**
Left = $\{x \le 7\}$ = $\{4\}$ ⇒ 1 point, label −1 ⇒ **pure** ⇒ $E_L = 0$
Right = $\{10,13,25,38\}$ ⇒ 4 points, positives = 3, $p_R = 0.75$
$$E_R = -0.75\log_2 0.75 - 0.25\log_2 0.25 = 0.75(0.415) + 0.25(2) = 0.311 + 0.5 = \boxed{0.811}$$ ✅

**[G·Q10] Information gain:**
$$IG = 0.971 - \left[\tfrac15(0) + \tfrac45(0.811)\right] = 0.971 - 0.649 = \boxed{0.322}$$ ✅

---

### 🔹 PYQ [D·117] (4 marks) — which split to choose

Data: $x = \{1,-1,2,-2,3,4\}$, $y = \{1,1,1,0,0,1\}$
Candidates: (a) $x \le -2$ · (b) $x \le -1$

**⚡ Use the shortcut: compare only the weighted child entropies.**

**Split (a): $x \le -2$**
- Yes: $\{-2\}$ → $y=\{0\}$, 1 point, **pure**, $E = 0$
- No: $\{1,-1,2,3,4\}$ → $y=\{1,1,1,0,1\}$, 5 points, $p = 4/5$
  $E = -0.8(-0.32) - 0.2(-2.32) = 0.256 + 0.464 = 0.720$
- **Weighted: $\frac16(0) + \frac56(0.720) = 0.600$**

**Split (b): $x \le -1$**
- Yes: $\{-1,-2\}$ → $y=\{1,0\}$, 2 points, $p = 0.5$, $E = 1$
- No: $\{1,2,3,4\}$ → $y=\{1,1,0,1\}$, 4 points, $p = 0.75$
  $E = -0.75(-0.41) - 0.25(-2) = 0.3075 + 0.5 = 0.808$
- **Weighted: $\frac26(1) + \frac46(0.808) = 0.333 + 0.539 = 0.872$**

$$0.600 < 0.872 \Rightarrow \textbf{split (a) has HIGHER IG} \Rightarrow \boxed{\textbf{(a)}}$$ ✅

> **You never computed the root entropy.** That's the shortcut. ⏱️ 2 min instead of 5.

---

### 🔹 PYQ [B·161] + [B·162] (1m + 2m) — the "zero training error" gift

Dataset (XOR pattern, 8 points, 4 ones and 4 zeros), tree achieves **zero training error**.

**[B·161] Root entropy:** $p = 4/8 = 0.5$ ⇒ $E = \boxed{1}$ ✅

**[B·162] $E_R - E_L$** where $E_L$ = weighted entropy of all the leaves:

$$\boxed{\textbf{Zero training error} \Rightarrow \textbf{all leaves are PURE} \Rightarrow E_L = 0}$$

$$E_R - E_L = 1 - 0 = \boxed{1}$$ ✅

> **⚡ THE BEST SHORTCUT IN DECISION TREES:**
> "The tree achieves zero training error" ⇒ **weighted leaf entropy = 0** ⇒
> **total IG = root entropy**. **A 5-minute calculation becomes 5 seconds.**

---

### 🔹 PYQ [E·126] + [E·127] (2m + 4m) — 60/40 node

*"In a node, 60% belong to class A and 40% to class B."*

**[E·126] Do you have enough information for the entropy?** → **Yes** ✅

> **Why?** Entropy depends **only on the proportions**, never on the absolute counts.
> 60/40 of 10 points and 60/40 of 10 million points have identical entropy.

**[E·127] Compute it:**
$$E = -0.6\log_20.6 - 0.4\log_20.4 = 0.442 + 0.529 = \boxed{0.971}$$ ✅ (range 0.94–1.01)

---

## 16. ⭐ TREE TRACING (free marks — PYQ [A·167], [B·163], [F·121])

**Given a tree and a point, just follow the branches. 30 seconds each.**

### 🔹 PYQ [A·167] (2m)
Tree: root $f_1 \le 1.5$ → (Yes) $f_1 < 0$ → ... ; (No) $f_2 < 0$ → Yes:[1], No:[0]
Point $(2,2)$:
- $f_1 = 2$. Is $2 \le 1.5$? **No** → right branch
- Is $f_2 < 0$? $f_2 = 2$, **No** → leaf = $\boxed{0}$ ✅

### 🔹 PYQ [B·163] (1m)
Tree: $x_1 < 0$ → (Yes) $x_2<0$: 0/1 ; (No) $x_2<0$: 1/0. Point $[3,-4]^T$:
- $x_1 = 3$. Is $3 < 0$? **No** → right
- $x_2 = -4$. Is $-4 < 0$? **Yes** → leaf = $\boxed{1}$ ✅

### 🔹 PYQ [F·121] (3m) — training error, with a boundary trap

Data: $x = \{0.5, 1.5, 2.5, 2.7, 3.5\}$, $y = \{0,0,1,0,1\}$
Tree: $x < 2.5$ → $y{=}0$; else $x < 3$ → $y{=}1$ else $y{=}0$

| $x$ | true | $x<2.5$? | $x<3$? | predicted | ✓/✗ |
|---|---|---|---|---|---|
| 0.5 | 0 | Yes | — | 0 | ✅ |
| 1.5 | 0 | Yes | — | 0 | ✅ |
| **2.5** | 1 | **No** ⚠️ | Yes | 1 | ✅ |
| 2.7 | 0 | No | Yes | 1 | ❌ |
| 3.5 | 1 | No | No | 0 | ❌ |

$$\text{Training error} = 2/5 = \boxed{0.4}$$ ✅

> 🚨 **BOUNDARY TRAP:** $x = 2.5$ and the split is $x < 2.5$ (**strict**). $2.5 < 2.5$ is
> **FALSE** ⇒ it goes right. If you'd read it as $\le$, you'd get a different answer.
> **ALWAYS circle every $<$, $\le$, $>$, $\ge$ and test the exact boundary point.**

---

## 17. ⭐ DECISION BOUNDARY PICTURES (PYQ [A·166], 3 marks)

*Given a tree, pick which region plot it produces.*

### THE METHOD (fastest reliable approach)

```
   1. Pick 3 EASY, UNAMBIGUOUS test points — corners work best
   2. Push each through the tree to get its predicted label
   3. Check each option picture at those coordinates
   4. Eliminate
```

### Worked [A·166]
Tree: $f_1 \le 1.5$ → Yes: ($f_1<0$ → Yes: ($f_2>1.5$ → 1 / 0) / No: 0)
                     → No: ($f_2<0$ → Yes: 1 / No: 0)

| Test point | Trace | Label |
|---|---|---|
| $(-2, 2.5)$ | $\le1.5$✓ → $<0$✓ → $f_2>1.5$✓ | **1** (top-LEFT is green) |
| $(2.5, -1)$ | $\le1.5$✗ → $f_2<0$✓ | **1** (bottom-RIGHT is green) |
| $(0.5, 0.5)$ | $\le1.5$✓ → $<0$✗ | **0** (middle is red) |

⇒ The correct picture has **green at top-left AND green at bottom-right, red in the
middle**. Only one option matches. ✅

### ⭐ THE KEY STRUCTURAL FACT (PYQ [G·Q4])
$$\boxed{\textbf{Decision trees produce AXIS-ALIGNED RECTANGULAR regions. Always.}}$$

Every split is $f_k \le \theta$ — a cut **perpendicular to one axis**. A tree can never
produce a diagonal boundary in one split (it approximates one with a staircase).

```
   DECISION TREE boundary        LINEAR MODEL boundary
   ┌─────┬───────────┐           ┌───────────────────┐
   │  +  │     −     │           │      +      ╱     │
   ├─────┼─────┬─────┤           │          ╱        │
   │  −  │  +  │  −  │           │       ╱      −    │
   ├─────┴─────┼─────┤           │    ╱              │
   │     +     │  +  │           │ ╱                 │
   └───────────┴─────┘           └───────────────────┘
   axis-aligned rectangles       a single slanted hyperplane
```

---

## 18. ⭐ TREE DEPTH & STRUCTURE FACTS

### 🔹 PYQ [B·149] (3 marks) — minimum depth for a box in $\mathbb{R}^3$

*Green points (label 1) are INSIDE a box; red points (label 0) are OUTSIDE.*
**Answer: 6**

**Reasoning:** an axis-aligned box in 3-D is defined by **6 constraints**:
$$a \le x \le b, \quad c \le y \le d, \quad e \le z \le f$$
Each constraint requires one split. The path from the root to the "inside" leaf must
pass through all 6.

$$\boxed{\textbf{Axis-aligned box in } \mathbb{R}^d \Rightarrow \textbf{minimum depth} = 2d}$$

> **Trap:** answering 3 (one per dimension). Each dimension needs **both** a lower and
> an upper bound.

### 🔹 PYQ [F·125] (3 marks) — maximum leaf nodes with 2 binary features

**Official key: 2.** ⚠️ *(see the honest flag below)*

**The mathematically defensible general facts:**

| Setting | Maximum leaves |
|---|---|
| $d$ **binary** features | $2^d$ (there are only $2^d$ distinct points) |
| Tree of depth $D$ | $2^D$ |
| $n$ training points | $n$ (one per point) |
| Combined | $\min(2^d, 2^D, n)$ |

For $d = 2$ binary features: $2^2 = \mathbf{4}$.

> **🚩 HONEST FLAG:** the official key for [F·125] records **2**, and "4" was marked
> wrong. Mathematically 4 is correct for 2 binary features. This is most likely a key
> typo or a PDF rendering issue (e.g. an option "$2^d$" collapsing to "2"). **Know the
> general formula $2^d$; don't lose sleep over this one question's key.**

### Other structural facts

| Fact | Statement |
|---|---|
| Depth ↑ | more complex, **overfit** risk |
| Depth ↓ | simpler, **underfit** risk |
| Max depth is a **hyperparameter** | chosen by cross-validation |
| Question $f_k \le \theta$ | does **NOT** always produce two non-empty sets |
| A greedy tree | is not guaranteed globally optimal |

### 🔹 PYQ [C·204] / [E·121] — the MSQ pair

| Statement | [C·204] | [E·121] |
|---|---|---|
| "If $Q_1$ is better than $Q_2$, then $IG(Q_1) > IG(Q_2)$ always" | ✅ TRUE | ✅ TRUE |
| "The training dataset **is** required at prediction in k-NN" | ✅ TRUE | — |
| "The training dataset is **not** required..." | — | ❌ FALSE |
| "$f_k\le\theta$ **always** partitions into two non-empty sets" | ❌ FALSE | ❌ FALSE |
| "Tree depth is a hyperparameter chosen by CV" | ✅ TRUE | ✅ TRUE |
| "DT is prone to **overfit** if max depth is too **LOW**" | ❌ FALSE | — |
| "DT is prone to **underfit** if max depth is too **LOW**" | — | ✅ TRUE |

> 🚨 **These two questions are the SAME question with words toggled.** This is IITM's
> signature move. **Read every word of every option.**
>
> **Why "$f_k \le \theta$ always partitions into two non-empty sets" is FALSE:**
> if $\theta$ is smaller than every value of $f_k$ in the node, the "yes" side is **empty**.

---

## 19. OTHER IMPURITY MEASURES

| Measure | Formula (binary) | Range | Notes |
|---|---|---|---|
| **Entropy** | $-p\log_2p - (1-p)\log_2(1-p)$ | $[0,1]$ | **IITM uses this** |
| **Gini** | $2p(1-p)$, or $1-\sum p_k^2$ | $[0, 0.5]$ | faster (no logs), used by CART |
| **Misclassification** | $1 - \max(p, 1-p)$ | $[0,0.5]$ | not smooth; rarely used for splitting |

```
   All three peak at p = 0.5 and are zero at p = 0 and p = 1

   1.0 │   Entropy  ╭───╮
       │          ╭─╯   ╰─╮
   0.5 │   Gini ╭──────────╮
       │      ╭─╯          ╰─╮
       │  Misclass ╱‾‾‾╲
   0.0 └──┴────────┴────────┴──► p
       0         0.5        1
```

**Same shape, different scale.** For the exam: **use entropy with $\log_2$ unless told
otherwise.** IITM always says "Use $\log_2$".

---

## 20. DECISION TREE FLOWCHART

```
                  ┌────────────────────────────┐
                  │  Decision Tree question    │
                  └─────────────┬──────────────┘
                                ↓
     ┌──────────────────────────────────────────────────────┐
     │  What is being asked?                                │
     └─┬────────┬─────────┬─────────┬────────┬──────────────┘
       │        │         │         │        │
       ↓        ↓         ↓         ↓        ↓
  ┌────────┐┌────────┐┌────────┐┌───────┐┌──────────────┐
  │ENTROPY ││INFO    ││TRACE A ││DEPTH /││ CONCEPTUAL   │
  │        ││GAIN    ││POINT   ││LEAVES ││              │
  ├────────┤├────────┤├────────┤├───────┤├──────────────┤
  │count + ││E_par − ││follow  ││box in ││p=0.5 ⇒ MAX   │
  │and −   ││Σ(nc/n) ││Yes/No  ││ℝᵈ:    ││  impurity    │
  │        ││ ·E_c   ││        ││ 2d    ││              │
  │p = +/n ││        ││⚠ check ││       ││axis-aligned  │
  │        ││⚠ WEIGHT││ strict ││d bin. ││  rectangles  │
  │E=−plgp ││ the    ││ vs non-││feats: ││              │
  │ −(1−p) ││ children│ strict ││ 2^d   ││depth↑ ⇒ over-│
  │  lg(1−p)││        ││ ineq.  ││       ││  fit         │
  │        ││⚡ to    ││        ││depth D││depth↓ ⇒ under│
  │⚡ only  ││ COMPARE││30 sec  ││ 2^D   ││  fit         │
  │ needs  ││ splits:││free    ││       ││              │
  │ PROPOR-││ minimise│marks   ││n pts: ││DT CAN reach 0│
  │ TIONS  ││ weighted│        ││ n     ││ training err │
  │        ││ child E││        ││       ││              │
  │        ││        ││        ││       ││depth is a    │
  │        ││⚡ zero  ││        ││       ││ HYPERPARAM   │
  │        ││ train  ││        ││       ││              │
  │        ││ err ⇒  ││        ││       ││"always" in an│
  │        ││ E_leaf ││        ││       ││ option ⇒     │
  │        ││ = 0 ⇒  ││        ││       ││ suspicious   │
  │        ││ IG=E_rt││        ││       ││              │
  └────────┘└────────┘└────────┘└───────┘└──────────────┘
```

---

## 21. KNN vs DECISION TREE — COMPARISON TABLE

| Aspect | **K-NN** | **Decision Tree** |
|---|---|---|
| Type | lazy, non-parametric | eager, non-parametric |
| Training time | $O(1)$ | $O(nd\log n)$ |
| Prediction time | $O(nd)$ — **slow** | $O(\text{depth})$ — **fast** |
| Memory at test time | **entire dataset** | just the tree |
| Boundary geometry | **curved / Voronoi** | **axis-aligned rectangles** |
| Feature scaling needed? | ✅ **YES** (distance-based) | ❌ **NO** (splits are per-feature) |
| Handles categorical features? | awkward | ✅ naturally |
| Interpretable? | ❌ | ✅ **very** |
| Zero training error possible? | only $k=1$ | ✅ **yes** |
| Complexity knob | $k$ (bigger = simpler) | max depth (bigger = complex) |
| Handles irrelevant features? | ❌ badly (pollutes distance) | ✅ well (just never splits on them) |
| Curse of dimensionality | ❌ severe | ✅ more robust |
| Missing values | ❌ hard | ✅ can be handled |
| Overfits when | $k$ too small | depth too large |
| Underfits when | $k$ too large | depth too small |

> **⚡ THE ONE-LINE VERSION:** *"KNN: no training, slow prediction, curved boundary,
> needs scaling. Tree: fast prediction, axis-aligned boxes, no scaling, interpretable."*

---

## 22. MEMORY TRICKS

### KNN
- 🧠 **"Squared distance only — no roots allowed"**
- 🧠 **"Regression = Mean, Classification = Mode"** (both start with M... but *mean*
  for numbers, *mode* for labels)
- 🧠 **"Big k = Blurry"** (smoother, more bias)
- 🧠 **"Lazy learner: stores everything, learns nothing"**
- 🧠 **"Own neighbour ⇒ training error. LOOCV ⇒ kick yourself out."**
- 🧠 **"k=1 memorises; k=n is a democracy that always elects the majority"**

### Decision Trees
- 🧠 **"p = 0.5 is peak confusion"** (entropy = 1)
- 🧠 **"IG = parent minus WEIGHTED children"** — say **WEIGHTED** out loud every time
- 🧠 **"To compare splits, just minimise the weighted child entropy"**
- 🧠 **"Zero training error ⇒ pure leaves ⇒ leaf entropy 0 ⇒ IG = root entropy"**
- 🧠 **"Trees cut boxes, never diagonals"**
- 🧠 **"Box in $\mathbb{R}^d$ needs $2d$ cuts"** (up and down per dimension)
- 🧠 **"Deep tree = overfit; shallow tree = underfit"**

---

## 23. CONNECTIONS

### ← Previous
- **K-Means (W3)**: also uses Euclidean distance — but **unsupervised**. In KNN, $k$ =
  neighbours (bigger = simpler). In K-Means, $K$ = clusters (bigger = **more complex**).
  **⚠️ The direction of "$k$ bigger" is OPPOSITE in the two algorithms.**
- **Ridge/LASSO (W6)**: $k$ in KNN and max-depth in trees are the same kind of
  complexity knob as $\lambda$
- **Cross-validation (W5/6)**: how you choose $k$ and max depth

### → Future
- **Naive Bayes (W8)**: the parametric contrast — NB learns parameters and then throws
  the data away; KNN keeps everything
- **Ensembles**: Random Forests / Gradient Boosting are built from trees
- **Kernel methods**: like KNN, they need the whole training set at prediction time

### 🔑 The unifying "complexity knob" table

| Model | Knob | Simpler direction | Overfit direction |
|---|---|---|---|
| Ridge/LASSO | λ | λ ↑ | λ ↓ |
| **KNN** | $k$ | **$k$ ↑** | **$k$ ↓** |
| **Decision Tree** | max depth | **depth ↓** | **depth ↑** |
| Naive Bayes | smoothing α | α ↑ | α ↓ |

---

## 24. INTERVIEW INSIGHTS

| Question | Answer |
|---|---|
| Why is KNN "lazy"? | It does no work at training time; all computation is deferred to prediction. |
| Why must you standardise for KNN but not for trees? | KNN uses Euclidean distance (scale-sensitive); trees split each feature independently (scale-invariant). |
| Why prefer odd $k$ for binary classification? | Avoids ties in the majority vote. |
| Curse of dimensionality for KNN? | In high $d$, all pairwise distances concentrate — "nearest" becomes meaningless. |
| Why is a greedy tree not optimal? | Finding the globally optimal tree is NP-hard; greedy picks the locally best split at each node. |
| Why does entropy peak at $p=0.5$? | Maximum uncertainty — a fair coin needs 1 full bit to describe. |
| Entropy vs Gini? | Same shape, similar splits. Gini is faster (no logarithms). |
| How do you prevent tree overfitting? | Limit depth, require a minimum samples per leaf, prune, or ensemble. |
| Can a tree represent a diagonal boundary? | Only approximately, as a staircase of axis-aligned cuts. |

---

## 25. TYPICAL IITM WORDING & RECOGNITION RULES

| Phrase | What to do |
|---|---|
| "each data-point is its own neighbour" | **Training-error mode**; $k=1$ ⇒ 0 error |
| "minimum number of misclassifications" | Best-case arrangement ⇒ usually **0** |
| "leave-one-out cross validation" | Exclude the point; error = (#wrong)/n |
| "perform a 3-NN regressor" | **Average** the 3 nearest labels |
| "predicted label" (KNN) | **Majority vote** |
| "as $k$ increases, the boundary..." | **SMOOTHER** |
| "how many points do we need to store?" | **All $n$**, independent of $k$ |
| "Find the entropy of the root node" | count +/−, get $p$, apply the formula |
| "Use $\log_2$" | base 2, always |
| "Use the following values if required" | round $p$ to match those supplied logs |
| "information gain for choosing feature ___" | parent E − **weighted** child E |
| "achieves zero training error" | ⇒ leaves are pure ⇒ leaf entropy 0 |
| "minimum depth of this tree" | box in $\mathbb{R}^d$ ⇒ $2d$ |
| "maximum number of leaf nodes" | $\min(2^d, 2^{\text{depth}}, n)$ |
| "which represents the correct decision boundary" | trace 3 corner points, eliminate |
| "Hint: plotting the dataset helps" | **Actually plot it** — usually XOR |
| "$p$ = proportion of label-1 points" | entropy is **non-monotonic** in $p$ |

---

## 26. COMMON MISTAKES

### KNN
| # | Mistake | Fix |
|---|---|---|
| 1 | Taking square roots | Use $d^2$ |
| 2 | Majority vote for a **regression** question | Regression = **mean** |
| 3 | Mean for a **classification** question | Classification = **majority** |
| 4 | Including/excluding the point itself wrongly | Read: "own neighbour" vs "LOOCV" |
| 5 | Mishandling ties | Check if the tie changes the majority |
| 6 | Thinking $k=5$ lets you store fewer points | Always store all $n$ |
| 7 | Getting the $k$-direction backwards | More neighbours = more averaging = smoother |
| 8 | Forgetting to standardise (conceptual Qs) | KNN is scale-sensitive |
| 9 | Computing when "minimum misclassifications" is asked | The answer is 0 |

### Decision Trees
| # | Mistake | Fix |
|---|---|---|
| 10 | **Forgetting the $\frac{n_c}{n}$ weights in IG** | 🚨 **THE #1 ERROR** |
| 11 | Using $\ln$ instead of $\log_2$ | IITM always says $\log_2$ |
| 12 | Wrong side at a strict inequality boundary | Test the exact boundary value |
| 13 | Thinking entropy is monotonic in $p$ | It peaks at 0.5 and is symmetric |
| 14 | Answering $d$ instead of $2d$ for a box | Each dimension needs 2 cuts |
| 15 | "Low depth ⇒ overfit" | Low depth ⇒ **UNDER**fit |
| 16 | Thinking a tree can make diagonal cuts | Axis-aligned only |
| 17 | Computing the parent entropy when comparing 2 splits | Not needed — just minimise weighted child entropy |
| 18 | Not exploiting "zero training error ⇒ pure leaves" | Huge time saver |
| 19 | Confusing "impurity" with "accuracy" | Impurity high = node is mixed |

---

## 27. SHORTCUTS — THE COMPLETE LIST

| # | Situation | Shortcut | Time saved |
|---|---|---|---|
| 1 | Any KNN distance | Use $d^2$, never $\sqrt{}$ | 90 sec |
| 2 | "Minimum misclassifications" | Answer is **0** | 3 min |
| 3 | "Each point is its own neighbour", $k=1$ | Training error = **0** | 2 min |
| 4 | KNN tie at the $k$-th place | Check if it flips the majority; usually it doesn't | 1 min |
| 5 | "How many points to store?" | **All $n$**, always | 1 min |
| 6 | Comparing two splits | **Minimise weighted child entropy** (skip the parent) | 3 min |
| 7 | "Tree achieves zero training error" | Leaf entropy $=0$ ⇒ $IG = E_{root}$ | 4 min |
| 8 | Pure node (all one class) | $E = 0$ immediately | 30 sec |
| 9 | 50-50 node | $E = 1$ immediately | 30 sec |
| 10 | Entropy from percentages | Only proportions matter, ignore the counts | 1 min |
| 11 | Log values supplied in the question | Round your $p$ to match them | 2 min |
| 12 | Decision boundary picture | Trace 3 **corner** points, eliminate | 3 min |
| 13 | Tree tracing | Just follow yes/no — 30 seconds of free marks | — |
| 14 | Box in $\mathbb{R}^d$ | depth $= 2d$ | 3 min |
| 15 | XOR-looking data | Plot it — the structure becomes obvious | 3 min |
| 16 | LOOCV for KNN | Reuse the distance matrix; just ignore the diagonal | 4 min |
| 17 | "Region where prediction is unchanged" | Beyond the $k$-th neighbour's radius | 4 min |

---

## 28. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║             WEEK 7 — K-NN & DECISION TREES (⭐⭐⭐⭐⭐)              ║
╠══════════════════════════════════════════════════════════════════╣
║ ══════════════════════ K-NN ═══════════════════════════════      ║
║ ALGORITHM: distance to all n points → k smallest →               ║
║            CLASSIFICATION: majority   REGRESSION: mean           ║
║ ⚡ ALWAYS use d² = Σ(aⱼ−bⱼ)² — NEVER take √                       ║
║                                                                  ║
║ k ↑ ⇒ SMOOTHER boundary, bias↑, variance↓, robust, underfit risk ║
║ k ↓ ⇒ JAGGED, bias↓, variance↑, overfit; k=1 ⇒ 0 training error  ║
║ k = n ⇒ always the global majority                               ║
║                                                                  ║
║ "own neighbour"  ⇒ TRAINING error mode  ⇒ k=1 gives 0            ║
║ "LOOCV"          ⇒ exclude the point    ⇒ error = #wrong / n     ║
║ "minimum misclassifications" ⇒ answer is 0 (best case exists)    ║
║                                                                  ║
║ LAZY LEARNER: O(1) train · O(nd) predict · stores ALL n points   ║
║               (independent of k) · needs the data at test time   ║
║ Needs feature STANDARDISATION.  Curse of dimensionality.         ║
║ Zero training error only for k = 1.                              ║
║                                                                  ║
║ ═════════════════ DECISION TREES ══════════════════════════      ║
║ ENTROPY   E(p) = −p log₂p − (1−p) log₂(1−p)                      ║
║   max at p = 0.5 (E = 1) · min at p = 0 or 1 (E = 0)             ║
║   SYMMETRIC · CONCAVE · NOT monotonic                            ║
║   depends ONLY on proportions, not counts                        ║
║   memorise: E(0.4)=E(0.6)=0.971 · E(0.75)=0.811 · E(2/3)=0.918   ║
║                                                                  ║
║ INFO GAIN  IG = E_parent − [ (n_L/n)E_L + (n_R/n)E_R ]           ║
║   🚨 THE WEIGHTS ARE THE #1 FORGOTTEN STEP                       ║
║   ⚡ comparing two splits ⇒ just MINIMISE weighted child entropy  ║
║   ⚡ zero training error ⇒ E_leaves = 0 ⇒ IG = E_root             ║
║                                                                  ║
║ STRUCTURE                                                        ║
║   boundary = AXIS-ALIGNED RECTANGLES (never diagonal)            ║
║   box in ℝᵈ ⇒ minimum depth = 2d                                 ║
║   max leaves = min(2^d for binary feats, 2^depth, n)             ║
║   depth ↑ ⇒ overfit · depth ↓ ⇒ underfit                         ║
║   depth is a HYPERPARAMETER chosen by CV                         ║
║   CAN always reach zero training error (grow to purity)          ║
║   greedy, not globally optimal                                   ║
║   "fₖ ≤ θ always gives two NON-EMPTY sets" ⇒ FALSE               ║
║   NO scaling needed · handles categorical features               ║
║                                                                  ║
║ ⚠️ BOUNDARY: test the exact threshold value.                     ║
║    x = 2.5 with split "x < 2.5" goes RIGHT (2.5 < 2.5 is false)  ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 29. FORMULA SHEET — WEEK 7

| Quantity | Formula |
|---|---|
| Squared Euclidean distance | $d^2(a,b) = \sum_j (a_j-b_j)^2$ |
| KNN regression | $\hat y = \frac1k\sum_{i\in N_k}y_i$ |
| KNN classification | $\hat y = \text{mode}\{y_i : i\in N_k\}$ |
| LOOCV error | $\frac1n\#\{i : \hat y_{-i} \ne y_i\}$ |
| Entropy | $-p\log_2p - (1-p)\log_2(1-p)$ |
| Entropy (multi-class) | $-\sum_k p_k\log_2 p_k$ |
| Information gain | $E_{par} - \sum_c \frac{n_c}{n}E_c$ |
| Gini impurity | $2p(1-p)$ or $1-\sum p_k^2$ |
| Misclassification impurity | $1-\max(p,1-p)$ |
| Training error | (# wrong) / n |
| Min depth for a box in $\mathbb{R}^d$ | $2d$ |
| Max leaves | $\min(2^d, 2^{depth}, n)$ |

---

## 30. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** 1-NN, data $(0,0)\to0$, $(3,4)\to1$. Test $(1,1)$. Prediction?
> $d^2$ to $(0,0) = 2$; to $(3,4) = 4+9 = 13$. Nearest is $(0,0)$ ⇒ $\mathbf{0}$. *20 sec.*

**Q2.** Entropy of a node with 4 positives and 4 negatives?
> $p = 0.5$ ⇒ $E = \mathbf{1}$.

**Q3.** Entropy of a pure node?
> $\mathbf{0}$.

**Q4.** As $k$ increases in KNN, the boundary becomes ___?
> **Smoother.**

**Q5.** Does a decision tree need feature scaling?
> **No.**

---

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** *(PYQ [A·165])* 3-NN regression, test $(3,2)$, data in §4.
> $\frac{5.1+4.7+2.8}{3} = \mathbf{4.2}$ ✅

**Q7.** *(PYQ [G·Q15])* 3-NN regression, test $(2,2)$.
> $\frac{4.1+3.9+5.5}{3} = \mathbf{4.5}$ ✅

**Q8.** *(PYQ [E·119])* 3-NN classification in $\mathbb{R}^3$, test $(1,1,2)$.
> $d^2 = 2, 17, 6, 5, 30$ ⇒ nearest 3 are labels $\{0,1,0\}$ ⇒ $\mathbf{0}$ ✅

**Q9.** *(PYQ [A·170])* 1000 patients, 400 positive. Root entropy?
> $p = 0.4$; $E = 0.4(1.32) + 0.6(0.74) = \mathbf{0.972}$ ✅

**Q10.** *(PYQ [A·171])* IG of "headache"?
> $E_L = 0.587$ (350 pts), $E_R = 0.6065$ (650 pts); weighted $= 0.600$;
> $IG = 0.972 - 0.600 = \mathbf{0.372}$ ✅

**Q11.** *(PYQ [G·Q8/9/10])* 5-point node, split $x\le7$. Parent E, right-child E, IG?
> $\mathbf{0.971}$, $\mathbf{0.811}$, $\mathbf{0.322}$ ✅

**Q12.** *(PYQ [D·117])* Which split: $x\le-2$ or $x\le-1$?
> Weighted child entropies: 0.600 vs 0.872 ⇒ pick **(a) $x\le-2$** ✅

**Q13.** *(PYQ [F·121])* Training error of the given tree.
> $\mathbf{0.4}$ ✅ *(watch $x=2.5$ with a strict $<$)*

**Q14.** *(PYQ [B·149])* Min depth for a box in $\mathbb{R}^3$?
> $2\times3 = \mathbf{6}$ ✅

**Q15.** *(PYQ [C·190])* 80 balanced points, $k=3$, own neighbour. Min misclassifications?
> $\mathbf{0}$ ✅

---

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** *(PYQ [C·191] vs [E·123])* "Boundary is smoother with **decreasing** $k$." T/F?
> **FALSE.** It's smoother with *increasing* $k$.

**Q17.** *(PYQ [B·146])* Which classifiers **certainly** achieve zero training error in $\mathbb{R}^2$?
> **Decision tree** and **KNN with $k=1$.** Not $k=5$, not Naive Bayes.

**Q18.** *(PYQ [F·123])* With $k=5$ and 1000 points, how many must you store?
> **All 1000.** The number stored is **independent of $k$.**

**Q19.** *(PYQ [D·115])* Is entropy monotonic in $p$?
> **No.** It rises from 0 to a peak at $p=0.5$, then falls back to 0.

**Q20.** *(PYQ [C·204])* "$f_k \le \theta$ always partitions into two non-empty sets." T/F?
> **FALSE.** If $\theta$ is below every value of $f_k$, one side is empty.

**Q21.** *(PYQ [E·121])* "DT is prone to **underfit** if max depth is too low." T/F?
> **TRUE.** (The [C·204] version says "overfit" and is FALSE.)

**Q22.** *(PYQ [B·162])* The tree achieves zero training error and the root entropy is 1. Find $E_R - E_L$.
> Pure leaves ⇒ $E_L = 0$ ⇒ answer $= \mathbf{1}$.

**Q23.** *(PYQ [E·126])* A node is 60% class A, 40% class B. Enough info for entropy?
> **Yes** — entropy depends only on proportions.

**Q24.** *(PYQ [G·Q4])* What geometry does a 1-NN boundary have?
> **Non-linear / curved** (Voronoi cells). A decision tree gives **axis-aligned**.

**Q25.** Why must you standardise for KNN but not for trees?
> KNN uses Euclidean distance across all features jointly (scale matters); trees split
> one feature at a time with a threshold (any monotone rescaling gives the same split).

---

### LEVEL 4 — HARD (5)

**Q26.** *(PYQ [G·Q5])* KNN region-area question. Find the area of $S$.
> The 3rd-nearest neighbour is at radius 3. A new point beyond radius 3 can't enter the
> neighbour set. Area $= \pi(16) - \pi(9) = \mathbf{7\pi}$ ✅

**Q27.** *(PYQ [D·125])* LOOCV error for 3-NN on the 7-point dataset.
> 3 of 7 are misclassified when held out ⇒ $3/7 = \mathbf{0.4286}$ ✅

**Q28.** *(PYQ [B·159–163])* XOR dataset. Find $a$, $b$, root entropy, $E_R - E_L$, and the label of $[3,-4]$.
> Plot it: labels 1 in quadrants (−,+) and (+,−) ⇒ XOR.
> $a = \mathbf{0}$, $b = \mathbf{0}$, root $E = \mathbf{1}$ (4 vs 4), $E_R - E_L = \mathbf{1}$
> (zero training error ⇒ pure leaves), label of $[3,-4]$: $3<0$? No → $-4<0$? Yes → $\mathbf{1}$ ✅

**Q29.** Prove that a decision tree can always achieve zero training error on data with
distinct feature vectors.
> Keep splitting: at any impure node, since the points are distinct, some feature differs
> between two points, so a threshold exists that separates them. Recurse. Eventually every
> leaf holds points with identical features (hence, for distinct points, a single point)
> ⇒ pure ⇒ zero error. ∎

**Q30.** For a 3-class problem with proportions $(0.5, 0.3, 0.2)$, compute the entropy.
> $E = -0.5\log_20.5 - 0.3\log_20.3 - 0.2\log_20.2$
> $= 0.5(1) + 0.3(1.737) + 0.2(2.322) = 0.5 + 0.521 + 0.464 = \mathbf{1.485}$ bits
> *(Note: max for 3 classes is $\log_2 3 = 1.585$.)*

---

### LEVEL 5 — MIXED (10)

**Q31.** *(PYQ [G·Q4])* Match models to boundary geometry.
> Decision Tree → **axis-aligned**; Ridge & Lasso → **linear hyperplane**;
> Gaussian NB & 1-NN → **non-linear / curved**.

**Q32.** MSQ: which models need the full training set at prediction time?
> ✅ KNN · ✅ kernel regression · ✅ kernel K-Means · ❌ Decision Tree · ❌ Naive Bayes · ❌ Ridge

**Q33.** Compare the complexity knobs of KNN, DT, Ridge, and NB.
> KNN: $k$↑ = simpler. DT: depth↓ = simpler. Ridge: λ↑ = simpler. NB: smoothing α↑ = simpler.
> **⚠️ Note KNN and DT go in opposite directions** — that's a classic trap.

**Q34.** In K-Means, larger $K$ means a **more** complex model; in KNN, larger $k$ means a
**less** complex model. Explain.
> $K$ in K-Means counts *clusters* (more clusters = finer partition = more complex).
> $k$ in KNN counts *neighbours averaged* (more averaging = smoother = simpler).
> Same letter, opposite roles.

**Q35.** *(PYQ [A·166])* How do you pick the right decision-boundary picture fast?
> Trace 3 unambiguous **corner** points through the tree and eliminate options.

**Q36.** *(PYQ [D·126])* Can changing labels reduce KNN's LOOCV error?
> **Yes** — LOOCV error measures local label consistency; relabelling inconsistent points
> to match their neighbourhoods reduces it.

**Q37.** MSQ: which are TRUE?
> ✅ DT boundary is axis-aligned · ✅ KNN needs scaling · ✅ tree depth is a hyperparameter
> ✅ 1-NN has zero training error · ❌ DT can make diagonal splits · ❌ KNN trains slowly

**Q38.** Why do trees handle irrelevant features better than KNN?
> A tree simply never splits on a useless feature (low IG). KNN sums squared differences
> over **all** features, so irrelevant ones inject noise into every distance.

**Q39.** A dataset has 10,000 features and 100 points. KNN or a decision tree?
> **Decision tree.** KNN suffers severe curse of dimensionality with $d \gg n$; a tree
> just picks the few informative features.

**Q40.** Exam value of this volume?
> **37 PYQ questions / ~103 marks — 32% of everything ever asked, and nearly all of it
> mechanical.** This is where your 70–80 target is won or lost.

---

## 31. PREDICTED IITM QUESTIONS — WEEK 7

| # | Prediction | Difficulty | Confidence | Related PYQ |
|---|---|---|---|---|
| 1 | Entropy of a node from counts | ⭐⭐ | **93%** | [A·170], [G·Q8], [E·127] |
| 2 | Information gain of a split | ⭐⭐⭐ | **90%** | [A·171], [G·Q10], [D·117] |
| 3 | $k$-NN prediction (classification or regression) | ⭐⭐ | **90%** | [A·165], [E·119], [G·Q15] |
| 4 | Trace a point through a given tree | ⭐ | **70%** | [A·167], [B·163] |
| 5 | True/False on the $k$ direction (smoother) | ⭐⭐ | **75%** | [C·191], [E·123] |
| 6 | MSQ on DT/KNN true statements | ⭐⭐⭐ | **70%** | [C·204], [E·121] |
| 7 | LOOCV error for KNN | ⭐⭐⭐⭐ | **60%** | [D·125] |
| 8 | Training error of a given tree | ⭐⭐ | **60%** | [F·121] |
| 9 | Which models achieve zero training error | ⭐⭐⭐ | **55%** | [B·146], [G·Q3] |
| 10 | "Minimum misclassifications" = 0 | ⭐⭐ | **50%** | [C·190], [E·122] |
| 11 | $p = 0.5$ ⇒ max impurity | ⭐⭐ | **50%** | [D·115] |
| 12 | How many points must KNN store | ⭐⭐ | **45%** | [F·123] |
| 13 | Decision boundary picture matching | ⭐⭐⭐ | **45%** | [A·166] |
| 14 | Min tree depth for a box / max leaf nodes | ⭐⭐⭐⭐ | **40%** | [B·149], [F·125] |
| 15 | KNN region/area question | ⭐⭐⭐⭐⭐ | 25% | [G·Q5] |

**Expected marks from this volume: 14–20 out of 40. The single biggest block.**

---

## 32. VOLUME 8 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| **KNN**: why · analogy · algorithm | §1–3 |
| **4 fully worked KNN PYQs (incl. ties)** | §4 |
| The $k$ trade-off + the direction trap | §5 |
| **Training error vs LOOCV distinction** | §6 |
| Lazy learner properties | §7 |
| Zero-training-error models | §8 |
| The hardest PYQ ([G·Q5]) solved | §9 |
| Assumptions · limitations · edge cases | §10 |
| KNN flowchart | §11 |
| **DT**: why · entropy formula + curve + values | §12–13 |
| **Information gain + the weighting warning + shortcut** | §14 |
| **All 7 entropy/IG PYQs fully worked** | §15 |
| Tree tracing (3 PYQs) + boundary trap | §16 |
| Decision boundary pictures + axis-aligned fact | §17 |
| Depth & structure facts (+ honest flag on [F·125]) | §18 |
| Gini / misclassification impurity | §19 |
| DT flowchart | §20 |
| KNN vs DT comparison table | §21 |
| Memory tricks | §22 |
| Connections + complexity-knob unifier | §23 |
| Interview insights | §24 |
| IITM wording · recognition rules | §25 |
| Common mistakes (19) | §26 |
| Shortcuts (17, with time saved) | §27 |
| One-page summary + formula sheet | §28–29 |
| Practice L1–L5 (40 Qs, PYQ-linked) | §30 |
| Predicted questions with confidence | §31 |

---

**→ Continue to VOLUME 9: Week 8 — Naive Bayes** ⭐⭐⭐⭐⭐ *(the single highest-yield topic)*
