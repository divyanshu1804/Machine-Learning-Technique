# VOLUME 5 — WEEK 4
## MLE ⭐⭐⭐⭐ · Bayesian Estimation ⭐ · GMM ⭐ · EM Algorithm ⭐

> **⚠️ SPLIT PRIORITY — read this carefully**
> This week is **half gold, half insurance**.
> - **MLE: ⭐⭐⭐⭐ — 8 PYQ questions, ~24 marks.** Study this section HARD (§1–§12).
> - **Bayesian Estimation, GMM, EM: ⭐ — 0 PYQ questions.** Skim §13–§20 in 20 minutes.
>
> **Time budget: 2 hours on MLE, 20 minutes on the rest.**

---

# PART A — MAXIMUM LIKELIHOOD ESTIMATION ⭐⭐⭐⭐

---

## 1. WHY THIS TOPIC EXISTS

Tumhare paas data hai. Tum maante ho ki wo data kisi **probability distribution**
se aaya hai — lekin us distribution ke **parameters** tumhe nahi pata.

**Example:** Ek coin 10 baar uchhaala, 7 baar heads aaya. Coin ka $p$ kya hai?

MLE ka answer: **"Wo $p$ chuno jo dekhe hue data ko sabse zyada likely banaye."**

Yani: $p = 0.7$.

**Formal:** parameter $\theta$ aisa dhoondo jo $P(\text{data} \mid \theta)$ maximise kare.

$$\boxed{\hat\theta_{MLE} = \arg\max_\theta \; P(\text{data}\mid\theta)}$$

---

## 2. REAL-LIFE ANALOGY — THE DETECTIVE

Ek crime scene hai. 5 suspects hain.

Detective poochta hai: **"Agar suspect A ne kiya hota, toh yeh evidence milne ki
probability kya hoti? Agar B ne kiya hota toh?"**

Jis suspect ke case mein evidence sabse zyada likely hai — **wo hi MLE ka answer hai.**

```
   Suspect A:  P(evidence | A) = 0.02
   Suspect B:  P(evidence | B) = 0.35   ← MAXIMUM ⇒ MLE picks B
   Suspect C:  P(evidence | C) = 0.11
   Suspect D:  P(evidence | D) = 0.008
```

> ⚠️ **Note MLE ignores prior beliefs.** Agar suspect B ek 90-year-old nun hai aur
> suspect A ek known criminal hai — MLE ko farq nahi padta. Wo sirf evidence dekhta hai.
> **Prior include karna = MAP estimation** (Part B).

---

## 3. THE MLE RECIPE — 5 STEPS, ALWAYS THE SAME

```
┌───────────────────────────────────────────────────────────────────┐
│  ⭐ THE UNIVERSAL MLE RECIPE                                      │
├───────────────────────────────────────────────────────────────────┤
│  STEP 1: WRITE THE LIKELIHOOD                                     │
│      L(θ) = ∏ᵢ p(xᵢ | θ)          (data is i.i.d.)                │
│                                                                   │
│  STEP 2: TAKE THE LOG                                             │
│      ℓ(θ) = log L(θ) = Σᵢ log p(xᵢ | θ)                           │
│      (products → sums; log is increasing so the argmax is same)   │
│                                                                   │
│  STEP 3: DIFFERENTIATE                                            │
│      dℓ/dθ                                                        │
│      (drop every term that does not contain θ — they're constants)│
│                                                                   │
│  STEP 4: SET TO ZERO AND SOLVE                                    │
│      dℓ/dθ = 0  ⟹  θ̂                                             │
│                                                                   │
│  STEP 5: (verify it's a max — d²ℓ/dθ² < 0)                        │
│      In the exam: usually skip. It always is.                     │
└───────────────────────────────────────────────────────────────────┘
```

### Why take the log? (three reasons — worth knowing)
1. **Products → sums.** Differentiating a sum is trivial; a product needs the product rule $n$ times.
2. **Numerical stability.** $\prod$ of 1000 small probabilities underflows to 0 in a computer.
3. **argmax unchanged.** $\log$ is strictly increasing, so $\arg\max L = \arg\max\log L$.

---

## 4. ⭐ DERIVATION 1: MLE FOR LINEAR REGRESSION (THE MOST IMPORTANT ONE)

**This is PYQ [F·117] (4 marks) and underlies [A·162], [F·116], [G·Q7].**

**Setup.** $y_i = wx_i + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0,\sigma^2)$ i.i.d.
Equivalently: $y_i \mid x_i \sim \mathcal{N}(wx_i, \sigma^2)$.

---

**Line 1 — the density of one point.**
$$p(y_i\mid x_i, w) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(y_i - wx_i)^2}{2\sigma^2}\right)$$

**Line 2 — the likelihood (product over i.i.d. points).**
$$L(w) = \prod_{i=1}^n \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(y_i - wx_i)^2}{2\sigma^2}\right)$$

**Line 3 — take the log.**
$$\ell(w) = \sum_{i=1}^n\left[\log\frac{1}{\sqrt{2\pi\sigma^2}} - \frac{(y_i-wx_i)^2}{2\sigma^2}\right]$$

**Line 4 — pull out constants.**
$$\ell(w) = \underbrace{-\frac{n}{2}\log(2\pi\sigma^2)}_{\text{constant in }w} - \frac{1}{2\sigma^2}\sum_{i=1}^n (y_i - wx_i)^2$$

**Line 5 — 🔑 THE KEY OBSERVATION.**
$$\arg\max_w \ell(w) = \arg\max_w \left[-\frac{1}{2\sigma^2}\sum(y_i-wx_i)^2\right] = \arg\min_w \sum_{i=1}^n(y_i - wx_i)^2$$

$$\boxed{\textbf{MAXIMISING GAUSSIAN LIKELIHOOD} \equiv \textbf{MINIMISING SUM OF SQUARED ERRORS}}$$

*(This single line is directly worth 1–3 marks in [A·162] and is the foundation of
everything in Week 5.)*

**Line 6 — differentiate.**
$$\frac{d\ell}{dw} = -\frac{1}{2\sigma^2}\sum_i 2(y_i - wx_i)\cdot(-x_i) = \frac{1}{\sigma^2}\sum_i x_i(y_i - wx_i)$$

**Line 7 — set to zero.**
$$\sum_i x_i y_i - w\sum_i x_i^2 = 0$$

**Line 8 — solve.**
$$\boxed{\hat w_{MLE} = \frac{\sum_{i=1}^n x_iy_i}{\sum_{i=1}^n x_i^2}} \;\blacksquare$$

**Line 9 — vector version (for $x_i \in \mathbb{R}^d$, IITM's $X$ is $d\times n$):**
$$\hat w_{MLE} = (XX^T)^{-1}Xy$$

---

### 🔍 The trap options in [F·117] and why each is wrong

| Option | Why wrong |
|---|---|
| $\frac{\sum y_i}{\sum x_i}$ | This is the ratio of means, not the least-squares solution. It ignores the weighting by $x_i$. |
| $\frac{\sum(x_i-\bar x)(y_i-\bar y)}{\sum(x_i-\bar x)^2}$ | This is correct for a model **with an intercept** ($y = w_0 + w_1x$). Our model has no intercept. |
| $\frac{\sum x_iy_i}{n\sum x_i^2}$ | Spurious $n$. Dimensional analysis kills it instantly. |

> **⚡ SANITY CHECK that catches all three:** if every $y_i = cx_i$ exactly, then
> $\hat w$ must equal $c$. Plug in: $\frac{\sum x_i(cx_i)}{\sum x_i^2} = c$ ✅. The
> other options fail this test.

---

## 5. ⭐ DERIVATION 2: MLE WITH A TRANSFORMED MEAN — THE [A·157] PATTERN

**This is a 4-mark PYQ that appeared in BOTH "Quiz 2" papers.** Learn it.

**Setup.** $y_i\mid x_i \sim \mathcal{N}(\log(wx_i), 1)$, with $x_i > 0$, $w > 0$.

---

**The naive approach (slow but correct):**

$$\ell(w) = C - \frac12\sum_i\left(y_i - \log(wx_i)\right)^2$$

Expand: $\log(wx_i) = \log w + \log x_i$

$$\ell(w) = C - \frac12\sum_i\left(y_i - \log w - \log x_i\right)^2$$

Let $u = \log w$. Then

$$\frac{d\ell}{du} = -\frac12\sum_i 2(y_i - u - \log x_i)(-1) = \sum_i(y_i - u - \log x_i)$$

Set to 0:
$$\sum_i y_i - nu - \sum_i\log x_i = 0 \;\Longrightarrow\; u = \frac1n\sum_i(y_i - \log x_i)$$

$$\boxed{\hat w_{MLE} = \exp\left(\frac1n\sum_{i=1}^n(y_i - \log x_i)\right)}$$ ✅

---

### ⚡ **THE 40-SECOND SHORTCUT** (this is how you should actually do it)

The moment you see $\mu_i = \log(wx_i)$, write $\log(wx_i) = \underbrace{\log w}_{\theta} + \log x_i$.

Now define $\tilde y_i = y_i - \log x_i$. The model becomes:
$$\tilde y_i \sim \mathcal{N}(\theta, 1)$$

**This is just "estimate the mean of a Gaussian"!** And you already know:
$$\hat\theta = \bar{\tilde y} = \frac1n\sum(y_i - \log x_i)$$
$$\hat w = e^{\hat\theta}$$

> **🔑 THE GENERAL PRINCIPLE — worth memorising**
> **MLE is invariant under reparameterisation.** If $\hat\theta$ is the MLE of $\theta$
> and $w = g(\theta)$ is a one-to-one function, then $\hat w = g(\hat\theta)$.
> **So: transform to the easiest parameterisation, solve, then transform back.**

**The trap options** ([A·157] options B and D) multiply by $x_i$ inside the sum —
that's the reflex from ordinary regression, where $x_i$ *is* a multiplier. Here $x_i$
enters as $\log x_i$ **additively**. Read the model.

---

## 6. MLE FOR THE STANDARD DISTRIBUTIONS — THE RESULTS TABLE

**Memorise this table. Derivations follow in §7 for the two that matter.**

| Distribution | Parameter | MLE | Intuition |
|---|---|---|---|
| **Bernoulli**($p$) | $p$ | $\hat p = \frac{\#\text{successes}}{n} = \bar x$ | sample proportion |
| **Categorical**($p_1..p_K$) | $p_k$ | $\hat p_k = \frac{n_k}{n}$ | relative frequency ← *PYQ [F·118]* |
| **Gaussian**($\mu,\sigma^2$) | $\mu$ | $\hat\mu = \bar x$ | sample mean |
| **Gaussian**($\mu,\sigma^2$) | $\sigma^2$ | $\hat\sigma^2 = \frac1n\sum(x_i-\bar x)^2$ | sample variance (**biased**, divides by $n$ not $n-1$) |
| **Poisson**($\lambda$) | $\lambda$ | $\hat\lambda = \bar x$ | sample mean |
| **Exponential**($\lambda$) | $\lambda$ | $\hat\lambda = \frac{1}{\bar x}$ | reciprocal of mean |
| **Uniform**$[0,\theta]$ | $\theta$ | $\hat\theta = \max_i x_i$ | ⚠️ **not** by differentiation! |
| **Linear regression** (Gaussian noise) | $w$ | $\hat w = \frac{\sum x_iy_i}{\sum x_i^2}$ | least squares |
| **Naive Bayes** | $p_i^y$ | $\frac{\#\{f_i=1, y\}}{\#\{y\}}$ | conditional frequency ← *Week 8!* |

> **🧠 THE PATTERN:** for most exponential-family distributions, **MLE = "count and
> divide" = the obvious sample statistic.** That's not a coincidence — it's a theorem
> about sufficient statistics.

---

## 7. TWO MORE DERIVATIONS (short, and both are testable)

### 7.1 Bernoulli MLE

$n$ trials, $k$ successes. $L(p) = p^k(1-p)^{n-k}$

$$\ell(p) = k\log p + (n-k)\log(1-p)$$
$$\frac{d\ell}{dp} = \frac{k}{p} - \frac{n-k}{1-p} = 0$$
$$k(1-p) = p(n-k) \;\Rightarrow\; k - kp = pn - pk \;\Rightarrow\; k = pn$$
$$\boxed{\hat p = \frac kn} \;\blacksquare$$

> **⭐ This is exactly how every Naive Bayes parameter $\hat p_i^y$ is computed in
> Week 8.** [B·164], [C·194], [D·121], [F·118] all use it.

### 7.2 Gaussian mean MLE

$$\ell(\mu) = C - \frac{1}{2\sigma^2}\sum(x_i - \mu)^2$$
$$\frac{d\ell}{d\mu} = \frac{1}{\sigma^2}\sum(x_i-\mu) = 0 \;\Rightarrow\; \sum x_i = n\mu$$
$$\boxed{\hat\mu = \bar x} \;\blacksquare$$

### 7.3 ⚠️ The Uniform edge case (a classic "gotcha" MCQ)

$X \sim \text{Uniform}[0,\theta]$. $L(\theta) = \frac{1}{\theta^n}$ **if $\theta \ge \max x_i$**, else $0$.

$\frac{1}{\theta^n}$ is **decreasing** in $\theta$ ⇒ make $\theta$ as small as possible
⇒ but it must be $\ge \max x_i$.
$$\boxed{\hat\theta = \max_i x_i}$$

> **THE LESSON:** differentiation is not always the answer. When the parameter appears
> in the **support** (the range) of the distribution, look at the boundary.

---

## 8. ⭐ THE NOISE MODEL ⟺ LOSS FUNCTION DICTIONARY

**PYQ [G·Q7], 3 marks. Also underlies [F·116].**

| Noise assumption on $\varepsilon$ | Log-likelihood contains | ⇒ Minimising | Robustness |
|---|---|---|---|
| $\varepsilon\sim\mathcal{N}(0,\sigma^2)$ | $-\frac{1}{2\sigma^2}\sum r_i^2$ | $\sum r_i^2$ — **squared / L2** | **Sensitive** to outliers |
| $\varepsilon\sim\text{Laplace}(0,b)$ | $-\frac1b\sum\|r_i\|$ | $\sum\|r_i\|$ — **absolute / L1** | **Robust** to outliers |

### Why L1 is robust — the one-line reason

$$\frac{d}{dr}r^2 = 2r \;\;\text{(UNBOUNDED)} \qquad\qquad \frac{d}{dr}|r| = \pm1 \;\;\text{(BOUNDED)}$$

An outlier with $r = 100$ exerts pull $200$ under L2 but only pull $1$ under L1.
**L2 lets a single far point dominate the entire fit.**

```
   LOSS SHAPES

   L2 (squared)              L1 (absolute)
        │  ╲    ╱                 │ ╲    ╱
        │   ╲  ╱                  │  ╲  ╱
        │    ╲╱                   │   ╲╱
   ─────┼──────────  r       ─────┼──────────  r
        0                         0

   Grows QUADRATICALLY        Grows LINEARLY
   → far points dominate      → far points bounded
```

> 🚨 **DO NOT CONFUSE WITH THE PRIOR⟺PENALTY DICTIONARY (§14).**
> **Noise shapes the LOSS. Prior shapes the PENALTY.**
> Same Gaussian↔L2 / Laplace↔L1 mapping, but applied to two different halves of the
> objective. IITM tests both, sometimes in the same paper.

---

## 9. PROPERTIES OF MLE

| Property | Statement | Exam relevance |
|---|---|---|
| **Consistency** | $\hat\theta_{MLE} \to \theta_{true}$ as $n\to\infty$ | ⭐⭐ |
| **Asymptotic normality** | $\hat\theta$ is approximately Gaussian for large $n$ | ⭐ |
| **Asymptotic efficiency** | achieves the Cramér–Rao lower bound asymptotically | ⭐ |
| **Invariance** | if $\hat\theta$ is the MLE of $\theta$, then $g(\hat\theta)$ is the MLE of $g(\theta)$ | ⭐⭐⭐ ← *this is [A·157]'s shortcut* |
| **NOT always unbiased** | e.g. $\hat\sigma^2_{MLE}$ divides by $n$, not $n-1$ | ⭐⭐⭐ |
| **Can overfit** | with little data, MLE fits noise; no regularisation | ⭐⭐⭐⭐ ← *this motivates MAP* |
| **Zero-probability problem** | if an event is unseen, MLE assigns it probability 0 | ⭐⭐⭐⭐ ← *this motivates Laplace smoothing, Week 8* |

### ⭐ The two "failures" of MLE that IITM cares about

**Failure 1 — Overfitting with small $n$.**
Coin flipped 3 times, 3 heads. MLE says $\hat p = 1.0$ — "this coin can never show
tails". Obviously wrong. **Fix: MAP with a prior.**

**Failure 2 — Zero probabilities.**
In Naive Bayes, if feature $f_3$ never equals 0 in class 0, then $\hat P(f_3=0\mid y=0) = 0$.
That single zero **annihilates the entire class score**, regardless of all other evidence.
This is exactly what happens in **PYQ [D·121]** and **[F·119]**.
**Fix: Laplace smoothing** (which is secretly MAP with a Beta prior — see §16).

---

## 10. FLOWCHART — SOLVING ANY MLE QUESTION

```
                 ┌───────────────────────────┐
                 │  MLE question             │
                 └─────────────┬─────────────┘
                               ↓
              ┌────────────────────────────────────┐
              │ What distribution is assumed?      │
              └─┬────────┬────────┬────────┬───────┘
    ┌───────────┘        │        │        └──────────────┐
    ↓                    ↓        ↓                       ↓
┌─────────────┐  ┌──────────────┐ ┌────────────┐  ┌────────────────┐
│ GAUSSIAN    │  │ BERNOULLI /  │ │ UNIFORM    │  │ SOMETHING ELSE │
│             │  │ CATEGORICAL  │ │            │  │                │
├─────────────┤  ├──────────────┤ ├────────────┤  ├────────────────┤
│ Is the mean │  │ COUNT AND    │ │ ⚠ DON'T    │  │ Use the        │
│ linear in   │  │ DIVIDE       │ │ differentiate│ │ 5-step recipe  │
│ the param?  │  │              │ │            │  │ log → d/dθ → 0 │
│             │  │ p̂ = k/n      │ │ θ̂ = max xᵢ │  │                │
│ YES ↓       │  │ p̂ₖ = nₖ/n    │ │            │  │                │
│ ŵ = Σxy/Σx² │  └──────────────┘ └────────────┘  └────────────────┘
│             │
│ NO ↓        │
│ Substitute  │
│ θ = g(w) to │
│ LINEARISE,  │
│ solve, then │
│ invert      │
│ (invariance)│
└─────────────┘
```

---

## 11. COMMON MISTAKES (MLE)

| # | Mistake | Fix |
|---|---|---|
| 1 | Forgetting to take the log | Products are painful; always log first |
| 2 | Keeping constants in the derivative | $-\frac n2\log(2\pi\sigma^2)$ has no $w$ — drop it |
| 3 | Sign error: `arg max` of a **positive** sum of squares | Max of $-\text{SSE}$ = **min** of SSE. *This is exactly trap option (c) in [F·116]* |
| 4 | Using the with-intercept formula when there's no intercept | Read the model equation |
| 5 | Differentiating the Uniform likelihood | Use the boundary/support argument |
| 6 | Multiplying by $x_i$ when the mean is $\log(wx_i)$ | Substitute $\theta = \log w$ first |
| 7 | Thinking MLE is always unbiased | $\hat\sigma^2_{MLE}$ is biased |
| 8 | Forgetting that $\hat\sigma^2$ divides by $n$ | MLE divides by $n$; the *unbiased* estimator divides by $n-1$ |

---

## 12. MLE SHORTCUTS

| Situation | Shortcut |
|---|---|
| Gaussian with linear mean $w^Tx$ | Answer is least squares — write it down directly |
| Gaussian with mean $g(w)$ | Substitute $\theta = g^{-1}$ to linearise, then invert (invariance) |
| Bernoulli / categorical | Count and divide. **No calculus.** |
| "Which formulation is the ML problem?" | Everything with the right sign is correct: $\arg\max\prod$, $\arg\max\sum\log$, $\arg\min\text{SSE}$ |
| Parameter in the support (Uniform) | Boundary, not derivative |
| Verify any MLE formula | Plug in a perfect-fit dataset and check you recover the truth |
| MLE of a *function* of a parameter | Apply the function to the MLE (invariance) |

---

# PART B — BAYESIAN ESTIMATION & MAP ⭐⭐ *(MAP is tested; full Bayesian is not)*

---

## 13. THE THREE ESTIMATORS

```
┌────────────────────────────────────────────────────────────────────┐
│  MLE:   θ̂ = argmax_θ  p(D | θ)                                     │
│         "which θ makes the data most likely?"                      │
│         ignores prior beliefs                                      │
│                                                                    │
│  MAP:   θ̂ = argmax_θ  p(D | θ) · p(θ)                              │
│         "which θ is most likely GIVEN the data AND my prior?"      │
│         a single point estimate, but regularised                   │
│                                                                    │
│  FULL BAYESIAN:  keep the entire posterior p(θ | D)                │
│         "don't pick one θ — average over all of them"              │
│         predict via  p(y|x,D) = ∫ p(y|x,θ) p(θ|D) dθ               │
└────────────────────────────────────────────────────────────────────┘
```

**Bayes' theorem, the engine of all this:**
$$p(\theta\mid D) = \frac{p(D\mid\theta)\,p(\theta)}{p(D)} \;\propto\; \underbrace{p(D\mid\theta)}_{\text{likelihood}}\cdot\underbrace{p(\theta)}_{\text{prior}}$$

---

## 14. ⭐⭐⭐⭐ THE PRIOR ⟺ PENALTY DICTIONARY (HEAVILY TESTED)

**PYQs: [A·158] (3m), [E·125] (4m), [F·126] (2m). Total ~9 marks.**

Taking $-\log$ of the posterior:

$$-\log p(\theta\mid D) = \underbrace{-\log p(D\mid\theta)}_{\text{LOSS}} \;+\; \underbrace{-\log p(\theta)}_{\text{PENALTY}} + \text{const}$$

$$\boxed{\textbf{MAP} = \arg\min_\theta \left[\text{LOSS} + \text{PENALTY}\right]}$$

### The dictionary

| Prior on $w$ | $-\log p(w)$ | Penalty | Method |
|---|---|---|---|
| **Gaussian** $\mathcal{N}(0,\gamma^2)$ | $\frac{\|w\|^2}{2\gamma^2}$ | $\lambda\|w\|_2^2$ | **RIDGE** |
| **Laplace** $(0, b)$ | $\frac{\|w\|_1}{b}$ | $\lambda\|w\|_1$ | **LASSO** |
| **Uniform / none** | constant | none | **MLE = OLS** |

### 🧠 The memory trick that never fails
> **The exponent of the prior IS the penalty.**
> Gaussian: $e^{-w^2/2\gamma^2}$ → exponent has $w^2$ → **L2** → Ridge
> Laplace: $e^{-|w|/b}$ → exponent has $|w|$ → **L1** → LASSO

---

## 15. ⭐ FULL DERIVATION: MAP WITH A GAUSSIAN PRIOR → RIDGE

**This is PYQ [A·158] (3 marks). Every line.**

**Given:** $y\mid x \sim \mathcal{N}(w^Tx, \sigma^2I)$ and $w \sim \mathcal{N}(0, \gamma^2I)$.

**Line 1 — the likelihood.**
$$p(y\mid X,w) \propto \exp\left(-\frac{\|y - X^Tw\|^2}{2\sigma^2}\right)$$

**Line 2 — the prior.**
$$p(w) \propto \exp\left(-\frac{\|w\|^2}{2\gamma^2}\right)$$

**Line 3 — the posterior (up to a constant).**
$$p(w\mid y) \propto \exp\left(-\frac{\|y-X^Tw\|^2}{2\sigma^2} - \frac{\|w\|^2}{2\gamma^2}\right)$$

**Line 4 — take $-\log$ (maximise posterior ⟺ minimise negative log-posterior).**
$$\hat w_{MAP} = \arg\min_w\left[\frac{\|y-X^Tw\|^2}{2\sigma^2} + \frac{\|w\|^2}{2\gamma^2}\right]$$

**Line 5 — multiply by $2\sigma^2$ (a positive constant; doesn't move the argmin).**
$$\hat w_{MAP} = \arg\min_w\left[\|y - X^Tw\|^2 + \frac{\sigma^2}{\gamma^2}\|w\|^2\right]$$

**Line 6 — compare with the given form $\arg\min\{\|y-X^Tw\|^2 + \lambda\|w\|^2\}$:**

$$\boxed{\lambda = \frac{\sigma^2}{\gamma^2}} \;\blacksquare$$ ✅

---

### 🧠 "λ = NOISE ÷ BELIEF" — and the limit check that proves it

| Scenario | Meaning | λ | Correct? |
|---|---|---|---|
| $\sigma^2$ large (noisy data) | data is unreliable | λ large ⇒ **trust the prior more, shrink hard** | ✅ makes sense |
| $\sigma^2 \to 0$ (perfect data) | data is exact | λ → 0 ⇒ **no shrinkage, pure OLS** | ✅ makes sense |
| $\gamma^2$ large (vague prior) | "I believe nothing" | λ → 0 ⇒ **no shrinkage** | ✅ makes sense |
| $\gamma^2 \to 0$ (sharp prior at 0) | "I'm sure $w = 0$" | λ → ∞ ⇒ **total shrinkage to 0** | ✅ makes sense |

**Now check the trap option $\lambda = \gamma^2/\sigma^2$:** vague prior ($\gamma^2$ big)
would give λ **big** = heavy shrinkage. That's backwards. ❌ **Eliminated in 15 seconds
without any derivation.**

> **⚡ USE THE LIMIT CHECK IN THE EXAM.** It's faster and more reliable than
> re-deriving under pressure.

---

## 16. MAP WITH A BETA PRIOR = LAPLACE SMOOTHING (the Week-8 connection)

Bernoulli likelihood + Beta$(\alpha,\beta)$ prior:

$$p(p\mid D) \propto \underbrace{p^k(1-p)^{n-k}}_{\text{likelihood}}\cdot\underbrace{p^{\alpha-1}(1-p)^{\beta-1}}_{\text{Beta prior}} = p^{k+\alpha-1}(1-p)^{n-k+\beta-1}$$

This is Beta$(k+\alpha, \; n-k+\beta)$ — **the same family as the prior.** That's what
*conjugate prior* means.

**MAP estimate** (the mode of a Beta):
$$\hat p_{MAP} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}$$

**With $\alpha = \beta = 2$:**
$$\hat p_{MAP} = \frac{k+1}{n+2}$$

$$\boxed{\textbf{THIS IS EXACTLY LAPLACE (ADD-1) SMOOTHING}}$$

> 🔑 **Laplace smoothing in Naive Bayes (Week 8, PYQ [D·116], [G·Q12]) is secretly
> Bayesian MAP estimation.** Adding "1 fake success and 1 fake failure" IS the
> Beta(2,2) prior. This connection is a great conceptual MCQ and it makes smoothing
> feel principled rather than arbitrary.

---

## 17. MLE vs MAP vs BAYESIAN — THE COMPARISON TABLE

| Aspect | MLE | MAP | Full Bayesian |
|---|---|---|---|
| Objective | $\max p(D\mid\theta)$ | $\max p(D\mid\theta)p(\theta)$ | keeps all of $p(\theta\mid D)$ |
| Uses a prior? | ❌ | ✅ | ✅ |
| Output | point estimate | point estimate | a **distribution** |
| Regularised? | ❌ | ✅ | ✅ (implicitly) |
| Overfits with small $n$? | ✅ badly | less | least |
| As $n\to\infty$ | — | **→ MLE** (data swamps the prior) | → concentrates at MLE |
| Uncertainty quantification | ❌ | ❌ | ✅ |
| Computation | easy | easy | usually **intractable** (needs MCMC/VI) |
| Regression example | OLS | **Ridge / LASSO** | Bayesian linear regression |
| NB example | $\hat p = k/n$ | **Laplace smoothing** | posterior predictive |
| Bias | unbiased (often) | **biased** | — |
| Variance | high | **lower** | lowest |
| MSE | can be worse! | **can be better** ← *PYQ [A·160], [E·124]* | — |

### ⭐ The MSE point (PYQ [A·160] 3m, [E·124] 2m)

$$\text{MSE} = \text{Bias}^2 + \text{Variance}$$

- MLE: Bias = 0, Variance = **high** ⇒ MSE can be large
- MAP/Ridge: Bias = small, Variance = **much lower** ⇒ **MSE can be SMALLER**

$$\boxed{\textbf{"MAP can achieve lower MSE than MLE for SOME } \lambda > 0\textbf{"} \;=\; \textbf{TRUE}}$$

Note the phrasing: **"can... for some"** = an existence claim = usually TRUE.
Options saying **"always"** = universal claim = usually FALSE. (See Vol 1B, Trap Factory 1.)

---

# PART C — GAUSSIAN MIXTURE MODELS ⭐ *(insurance only)*

---

## 18. GMM IN ONE PAGE

### The idea
K-Means says: "each point belongs to exactly one cluster."
GMM says: "each point is **60% cluster 1, 40% cluster 2**."

### The model
$$p(x) = \sum_{k=1}^K \pi_k\,\mathcal{N}(x\mid\mu_k,\Sigma_k)$$

| Symbol | Meaning | Constraint |
|---|---|---|
| $K$ | number of components | chosen |
| $\pi_k$ | mixing weight of component $k$ | $\pi_k \ge 0$, $\sum_k\pi_k = 1$ |
| $\mu_k$ | mean of component $k$ | $\in\mathbb{R}^d$ |
| $\Sigma_k$ | covariance of component $k$ | PSD |

### Generative story (why GMM is a *generative* model)
```
   To generate one data point:
     1. Roll a K-sided die with probabilities π₁..π_K  → pick component k
     2. Draw x ~ N(μ_k, Σ_k)
```

### Responsibilities (the "soft assignment")
$$\gamma_{ik} = P(z_i = k \mid x_i) = \frac{\pi_k\,\mathcal{N}(x_i\mid\mu_k,\Sigma_k)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)}$$

$\gamma_{ik} \in [0,1]$ and $\sum_k\gamma_{ik} = 1$.
**Compare with Naive Bayes' posterior formula — it's the same Bayes-rule structure!**

### Parameter count
$$\underbrace{(K-1)}_{\pi} + \underbrace{Kd}_{\mu} + \underbrace{K\frac{d(d+1)}{2}}_{\Sigma \text{ (full)}}$$
*(Note the $(K-1)$ — the same sum-to-one adjustment as Naive Bayes' class priors.)*

### GMM vs K-Means

| | K-Means | GMM |
|---|---|---|
| Assignment | hard (0/1) | **soft** ($\gamma_{ik}$) |
| Shape | spherical | **elliptical** (via $\Sigma_k$) |
| Cluster sizes | implicitly equal | modelled by $\pi_k$ |
| Algorithm | Lloyd's | **EM** |
| Objective | minimise WCSS | **maximise log-likelihood** |
| Generative? | ❌ | ✅ |
| **Relationship** | K-Means = GMM with $\Sigma_k = \sigma^2I$, $\sigma^2\to0$ | |

---

# PART D — THE EM ALGORITHM ⭐ *(insurance only)*

---

## 19. EM IN ONE PAGE

### The problem
We want $\max_\theta \log p(X\mid\theta) = \max_\theta \log\sum_k \pi_k\mathcal{N}(x\mid\mu_k,\Sigma_k)$.

**The $\log$ of a $\sum$ has no closed-form derivative.** Stuck.

### The solution
Pretend we *knew* which component generated each point (the "latent variable" $z_i$).
Then the log would be *inside* the sum and everything would be easy.
Since we don't know $z$, **we alternate between guessing $z$ and optimising $\theta$.**

### The algorithm

```
┌────────────────────────────────────────────────────────────────┐
│  INITIALISE π_k, μ_k, Σ_k                                      │
│                                                                │
│  REPEAT until the log-likelihood stops increasing:             │
│                                                                │
│    E-STEP (Expectation) — guess the responsibilities           │
│        γ_ik = π_k N(xᵢ|μ_k,Σ_k) / Σⱼ πⱼ N(xᵢ|μⱼ,Σⱼ)            │
│                                                                │
│    M-STEP (Maximisation) — update parameters using γ as weights│
│        N_k = Σᵢ γ_ik                    (effective # points)   │
│        π_k = N_k / n                                           │
│        μ_k = (1/N_k) Σᵢ γ_ik xᵢ         (weighted mean)        │
│        Σ_k = (1/N_k) Σᵢ γ_ik (xᵢ−μ_k)(xᵢ−μ_k)ᵀ                 │
└────────────────────────────────────────────────────────────────┘
```

### Key properties

| Property | Statement |
|---|---|
| **Monotonic** | The log-likelihood **never decreases**. Guaranteed. |
| **Convergence** | To a **local** maximum, not global |
| **Init-dependent** | Different starts → different answers (like K-Means) |
| **Can diverge** | If a component collapses onto one point, $\Sigma_k\to0$ and likelihood $\to\infty$ (a singularity) |

### EM vs Gradient Descent — the comparison table

| Aspect | EM | Gradient Descent |
|---|---|---|
| Step size / learning rate | **none needed** | must tune $\eta$ |
| Monotonic improvement | **guaranteed** | only if $\eta$ is small enough |
| Constraints ($\sum\pi_k=1$, $\Sigma$ PSD) | **automatically satisfied** | must be enforced manually |
| Per-iteration cost | often higher | lower |
| Convergence speed | fast initially, slow near the optimum | depends on $\eta$ |
| Applicability | latent-variable models only | anything differentiable |
| Local optima | yes | yes |

### 🔑 The K-Means ⟷ EM connection

| K-Means | EM for GMM |
|---|---|
| **Assignment step**: $z_i = \arg\min_k\|x_i-\mu_k\|^2$ | **E-step**: $\gamma_{ik}$ (soft) |
| **Update step**: $\mu_k$ = mean of $C_k$ | **M-step**: $\mu_k$ = **weighted** mean |
| Hard 0/1 | Soft $[0,1]$ |
| **K-Means IS "hard EM"** | |

---

## 20. ONE-PAGE SUMMARY — WEEK 4

```
╔══════════════════════════════════════════════════════════════════╗
║              WEEK 4 — ONE PAGE (MLE is the gold)                 ║
╠══════════════════════════════════════════════════════════════════╣
║ ⭐⭐⭐⭐ MLE — THE 5-STEP RECIPE                                    ║
║   L(θ)=∏p(xᵢ|θ) → ℓ=Σlog p → dℓ/dθ=0 → solve                     ║
║                                                                  ║
║ KEY RESULTS (memorise)                                           ║
║   Gaussian regression:  ŵ = Σxᵢyᵢ / Σxᵢ²   = (XXᵀ)⁻¹Xy           ║
║   Bernoulli:            p̂ = k/n                                  ║
║   Categorical:          p̂ₖ = nₖ/n                                ║
║   Gaussian mean:        μ̂ = x̄                                    ║
║   Gaussian variance:    σ̂² = (1/n)Σ(xᵢ−x̄)²   [BIASED]           ║
║   Uniform[0,θ]:         θ̂ = max xᵢ   [NOT by differentiation]    ║
║                                                                  ║
║ ⭐ THE BIG EQUIVALENCE                                            ║
║   max Gaussian log-likelihood  ⟺  min Σ(yᵢ − wᵀxᵢ)²              ║
║   (this is why least squares is "correct")                       ║
║                                                                  ║
║ ⭐ INVARIANCE: MLE of g(θ) = g(MLE of θ)                          ║
║   → for μ = log(wx): substitute θ=log w, solve, ŵ = e^θ̂          ║
║                                                                  ║
║ ⭐ NOISE ⟺ LOSS          |   ⭐ PRIOR ⟺ PENALTY                   ║
║   Gaussian → L2 (SSE)     |     Gaussian → L2 → RIDGE            ║
║   Laplace  → L1 (robust)  |     Laplace  → L1 → LASSO            ║
║                           |     none     → MLE = OLS             ║
║ ⭐ MAP with Gaussian prior:  λ = σ²/γ²   ("noise ÷ belief")       ║
║ ⭐ Laplace smoothing = MAP with a Beta(2,2) prior                 ║
║ ⭐ MSE = Bias² + Var  ⇒  MAP CAN beat MLE for some λ > 0          ║
║                                                                  ║
║ ⭐ MLE'S TWO FAILURES                                             ║
║   1. overfits with small n     → fix with MAP                    ║
║   2. gives probability EXACTLY 0 to unseen events                ║
║                                → fix with Laplace smoothing      ║
║                                                                  ║
║ ── insurance only below this line ───────────────────────────    ║
║ GMM: p(x)=Σπₖ N(x|μₖ,Σₖ) ; soft responsibilities γᵢₖ             ║
║ EM:  E-step γ ; M-step weighted μ,Σ,π ; monotonic, local max     ║
║ K-Means = hard EM = GMM with Σ=σ²I, σ²→0                         ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 21. FORMULA SHEET — WEEK 4

| Quantity | Formula |
|---|---|
| Likelihood | $L(\theta)=\prod_i p(x_i\mid\theta)$ |
| Log-likelihood | $\ell(\theta)=\sum_i\log p(x_i\mid\theta)$ |
| Gaussian pdf | $\frac{1}{\sqrt{2\pi}\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ |
| $\frac{1}{\sqrt{2\pi}}$ | $\approx \mathbf{0.3989}$ ← **memorise** |
| MLE linear regression | $\hat w = \frac{\sum x_iy_i}{\sum x_i^2}$ or $(XX^T)^{-1}Xy$ |
| MLE Bernoulli | $\hat p = k/n$ |
| MLE Gaussian mean/var | $\bar x$, $\frac1n\sum(x-\bar x)^2$ |
| Bayes rule | $p(\theta\mid D)\propto p(D\mid\theta)p(\theta)$ |
| MAP | $\arg\min[\text{LOSS} + \text{PENALTY}]$ |
| Ridge λ from priors | $\lambda = \sigma^2/\gamma^2$ |
| Laplace pdf | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ |
| Laplace smoothing | $\hat p = \frac{k+1}{n+2}$ (binary) |
| MSE decomposition | $\text{Bias}^2 + \text{Variance}$ |
| GMM density | $\sum_k\pi_k\mathcal{N}(x\mid\mu_k,\Sigma_k)$ |
| Responsibility | $\gamma_{ik}=\frac{\pi_k\mathcal{N}_k}{\sum_j\pi_j\mathcal{N}_j}$ |
| GMM params (full Σ) | $(K-1)+Kd+K\frac{d(d+1)}{2}$ |

---

## 22. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** Coin: 8 heads in 20 flips. MLE of $p$?
> $\hat p = 8/20 = \mathbf{0.4}$. *Count and divide. 10 sec.*

**Q2.** 6 samples with labels $\{0,0,+1,+1,-1,-1\}$. MLE of the three class priors? *(PYQ [F·118])*
> $\mathbf{1/3, 1/3, 1/3}$.

**Q3.** True/False: maximising Gaussian log-likelihood ≡ minimising SSE. *(PYQ [A·162])*
> **TRUE.**

**Q4.** Data $\{2,4,6,8\}$ from $\mathcal{N}(\mu,1)$. MLE of $\mu$?
> $\bar x = 20/4 = \mathbf{5}$.

**Q5.** A Gaussian prior on $w$ corresponds to which penalty? *(PYQ [F·126])*
> **L2 ⇒ Ridge.**

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** $y_i = wx_i + \varepsilon$, $\varepsilon\sim\mathcal{N}(0,\sigma^2)$. Data: $(1,2),(2,5),(3,7)$. Find $\hat w_{MLE}$.
> $\sum x_iy_i = 2 + 10 + 21 = 33$; $\sum x_i^2 = 1+4+9 = 14$
> $\hat w = 33/14 = \mathbf{2.357}$

**Q7.** *(PYQ [A·157])* $y_i\mid x_i\sim\mathcal{N}(\log(wx_i),1)$. Find $\hat w_{MLE}$.
> Substitute $\theta = \log w$: $\tilde y_i = y_i - \log x_i \sim \mathcal{N}(\theta,1)$.
> $\hat\theta = \frac1n\sum(y_i - \log x_i)$; $\hat w = \exp\left(\frac1n\sum(y_i-\log x_i)\right)$ ✅

**Q8.** *(PYQ [A·158])* $y\mid x\sim\mathcal{N}(w^Tx,\sigma^2I)$, $w\sim\mathcal{N}(0,\gamma^2I)$. Find λ.
> $\lambda = \sigma^2/\gamma^2$ ✅ *(limit check: $\gamma\to\infty$ ⇒ λ→0 ⇒ no shrinkage ✅)*

**Q9.** *(PYQ [E·125])* Laplace prior $w\sim\text{Laplace}(0, 2/\lambda)$. Which MAP?
> $\hat w_{MAP} = \arg\min\sum(w^Tx_i-y_i)^2 + \lambda\|w\|_1$ — i.e. **LASSO** ✅
> *(Note: `arg MIN`, not max — the max options are traps.)*

**Q10.** MLE of $\sigma^2$ for a Gaussian. Is it unbiased?
> $\hat\sigma^2 = \frac1n\sum(x_i-\bar x)^2$. **Biased** (it underestimates). The
> unbiased version divides by $n-1$.

**Q11.** $X\sim\text{Uniform}[0,\theta]$, data $\{1.2, 3.7, 2.1\}$. MLE of θ?
> $\hat\theta = \max = \mathbf{3.7}$. Not by differentiation.

**Q12.** *(PYQ [A·160])* MLE vs MAP on MSE — which statement is true?
> "MAP **can** achieve lower MSE than MLE for **some** λ > 0" ✅
> All "always" statements are false.

**Q13.** *(PYQ [G·Q7])* Data has extreme outliers. Gaussian vs Laplace noise?
> Gaussian ⇒ MSE ⇒ **quadratic penalty ⇒ sensitive** to outliers.
> Laplace ⇒ L1 ⇒ **linear penalty ⇒ robust**.

**Q14.** *(PYQ [F·116])* Which are valid ML formulations?
> ✅ $\arg\max\prod\frac{1}{\sqrt{2\pi\sigma^2}}e^{-r_i^2/2\sigma^2}$
> ✅ $\arg\max\prod e^{-r_i^2/2\sigma^2}$ (constants dropped)
> ✅ $\arg\min\frac{1}{2\sigma^2}\sum r_i^2$
> ❌ $\arg\max\frac{1}{2\sigma^2}\sum r_i^2$ ← **sign error, max↔min needs a flip**

**Q15.** Poisson data $\{2,3,1,4\}$. MLE of λ?
> $\bar x = 10/4 = \mathbf{2.5}$.

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** As $n\to\infty$, MAP converges to what?
> **MLE.** The likelihood term grows with $n$ while the prior term stays fixed — the
> data eventually swamps the prior.

**Q17.** 3 coin flips, all heads. MLE and MAP (Beta(2,2))?
> MLE: $3/3 = 1.0$ ("tails is impossible" — absurd).
> MAP: $\frac{3+1}{3+2} = 0.8$. **Far more sensible. This is why priors exist.**

**Q18.** Why is Laplace smoothing equivalent to MAP?
> Beta$(2,2)$ prior + Bernoulli likelihood gives MAP $= \frac{k+1}{n+2}$ — exactly
> add-1 smoothing.

**Q19.** Why does the log not change the argmax?
> $\log$ is strictly increasing ⇒ it preserves order ⇒ preserves the location of the maximum.

**Q20.** MLE says $P(f_3=0\mid y=0) = 0$. What happens in Naive Bayes?
> The **entire class-0 score becomes 0**, no matter how strong the other features are.
> One unseen value vetoes the class. *This is exactly PYQ [D·121] and [F·119].*

**Q21.** Explain "λ = noise ÷ belief" using limits.
> $\sigma^2\to0$ (perfect data) ⇒ λ→0 ⇒ pure OLS ✅
> $\gamma^2\to0$ (certain that $w=0$) ⇒ λ→∞ ⇒ $w\to0$ ✅
> Both behave correctly, confirming $\lambda = \sigma^2/\gamma^2$.

**Q22.** Can an MLE be biased?
> **Yes.** $\hat\sigma^2_{MLE}$ is the standard counterexample.

**Q23.** MLE invariance: if $\hat\mu = 4$ is the MLE of $\mu$, what's the MLE of $\mu^2$?
> $\mathbf{16}$. Apply the function to the MLE.

**Q24.** In [A·157], why is $\exp(\cdot)$ on the outside?
> Because we solved for $\theta = \log w$, so $w = e^\theta$. Invariance lets us just
> exponentiate the MLE of $\theta$.

**Q25.** MSQ: which are true?
> ✅ MLE is consistent · ✅ MLE can overfit with small $n$ · ✅ MAP adds a prior
> ❌ MLE is always unbiased · ❌ MAP always beats MLE

### LEVEL 4 — HARD (5)

**Q26.** Derive the MLE for an Exponential($\lambda$) distribution.
> $L = \prod\lambda e^{-\lambda x_i} = \lambda^ne^{-\lambda\sum x_i}$
> $\ell = n\log\lambda - \lambda\sum x_i$
> $\frac{d\ell}{d\lambda} = \frac n\lambda - \sum x_i = 0 \Rightarrow \hat\lambda = \frac{n}{\sum x_i} = \frac{1}{\bar x}$ ∎

**Q27.** $y_i\mid x_i\sim\mathcal{N}(w^2x_i, 1)$. Find $\hat w_{MLE}$. (Note the square.)
> Let $\theta = w^2$. Then it's ordinary regression: $\hat\theta = \frac{\sum x_iy_i}{\sum x_i^2}$.
> By invariance, $\hat w = \pm\sqrt{\hat\theta}$.
> ⚠️ **Not one-to-one!** If the problem states $w > 0$, take the positive root.

**Q28.** Show that MAP with an improper uniform prior equals MLE.
> $p(\theta) = $ const ⇒ $-\log p(\theta) = $ const ⇒ the penalty is a constant ⇒ it
> doesn't affect the argmin ⇒ MAP $=$ MLE. ∎

**Q29.** Why can EM's likelihood never decrease?
> EM maximises a lower bound $Q(\theta\mid\theta^{old})$ that touches the true
> log-likelihood at $\theta^{old}$. Maximising the bound gives $\ell(\theta^{new}) \ge
> Q(\theta^{new}) \ge Q(\theta^{old}) = \ell(\theta^{old})$. ∎

**Q30.** GMM: what happens if one component's $\Sigma_k \to 0$ on a single point?
> The density at that point $\to\infty$, so the likelihood $\to\infty$. This is a
> **singularity** — a degenerate solution. Fixes: variance floors, or a prior on $\Sigma$
> (i.e. MAP instead of MLE — **the same story again**).

### LEVEL 5 — MIXED (10)

**Q31.** Connect MLE (W4) → Least Squares (W5) → Ridge (W6) in one chain.
> Gaussian noise → MLE = OLS (W5). Add a Gaussian prior on $w$ → MAP = Ridge (W6)
> with $\lambda = \sigma^2/\gamma^2$. Change the prior to Laplace → LASSO.
> **One idea, three weeks.**

**Q32.** How does MLE appear in Naive Bayes (W8)?
> **Every** NB parameter is an MLE: $\hat p = \frac{n_y}{n}$ (Bernoulli/categorical MLE)
> and $\hat p_i^y = \frac{\#\{f_i=1,y\}}{n_y}$ (conditional Bernoulli MLE).

**Q33.** How does MAP appear in Naive Bayes?
> **Laplace smoothing** = MAP with a Beta prior.

**Q34.** Which of GMM / K-Means / Naive Bayes are generative?
> **All three.** GMM and NB explicitly model $p(x,y)$ or $p(x)$; K-Means is the
> hard-limit of GMM but isn't itself probabilistic — strictly, **GMM and NB are
> generative; K-Means is not a probabilistic model at all.**

**Q35.** MSQ: which are true about EM?
> ✅ log-likelihood is monotonically non-decreasing · ✅ converges to a local optimum
> · ✅ no learning rate needed · ❌ finds the global optimum · ❌ needs a step size

**Q36.** Compare EM and Gradient Descent in 3 points.
> (1) EM needs no learning rate; GD does. (2) EM guarantees monotonic improvement; GD
> only with a small enough $\eta$. (3) EM automatically respects constraints ($\sum\pi=1$,
> $\Sigma$ PSD); GD needs projection/reparameterisation.

**Q37.** MLE for a Gaussian with *known* variance vs *unknown* variance — does $\hat\mu$ change?
> **No.** $\hat\mu = \bar x$ either way; the $\sigma^2$ terms don't involve $\mu$ in the
> stationarity condition.

**Q38.** Why do we take $-\log$ of the posterior instead of maximising it directly?
> Turns products into sums, converts maximisation to minimisation, and reveals the
> "loss + penalty" structure that connects everything to optimisation.

**Q39.** [G·Q7] again: is "Both assumptions lead to the same $\hat\theta$" true?
> **No.** Gaussian ⇒ least squares; Laplace ⇒ least *absolute deviations*. Different
> objectives ⇒ different solutions, especially with outliers.

**Q40.** One sentence: what is this volume worth in the exam?
> **MLE ≈ 8 questions / ~24 marks** (via Weeks 5–8 as well as directly), plus the
> **prior⟺penalty dictionary ≈ 9 marks**. GMM/EM ≈ 0.

---

## 23. PREDICTED IITM QUESTIONS — WEEK 4

| # | Prediction | Difficulty | Confidence |
|---|---|---|---|
| 1 | MLE derivation for Gaussian regression (MCQ with formula options) | ⭐⭐⭐ | **70%** |
| 2 | Prior ⟺ penalty: Gaussian→Ridge or Laplace→LASSO | ⭐⭐⭐ | **75%** |
| 3 | $\lambda = \sigma^2/\gamma^2$ | ⭐⭐⭐ | **55%** |
| 4 | True/False: max Gaussian likelihood ≡ min SSE | ⭐ | **60%** |
| 5 | MLE with a transformed mean (the [A·157] pattern) | ⭐⭐⭐⭐ | 45% |
| 6 | MLE vs MAP and MSE ("can, for some λ") | ⭐⭐⭐ | 50% |
| 7 | Noise model → loss function (Gaussian vs Laplace robustness) | ⭐⭐⭐ | 40% |
| 8 | MLE of class priors / Bernoulli (count and divide) | ⭐ | 45% *(usually inside a NB question)* |
| 9 | Purpose of Laplace smoothing | ⭐⭐ | 45% |
| 10 | Anything on GMM / EM / conjugate priors | ⭐⭐ | **8%** |

---

## 24. VOLUME 5 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why · motivation · intuition · analogy | §1–2 |
| MLE recipe + why log | §3 |
| **Full derivation: MLE for regression** | §4 |
| **Full derivation: transformed mean ([A·157])** | §5 |
| MLE results table for all distributions | §6 |
| Bernoulli / Gaussian / Uniform derivations | §7 |
| Noise ⟺ loss dictionary | §8 |
| MLE properties + its two failures | §9 |
| Flowchart | §10 |
| Common mistakes · shortcuts | §11–12 |
| MLE vs MAP vs Bayesian | §13, §17 |
| **Prior ⟺ penalty dictionary** | §14 |
| **Full derivation: MAP → Ridge, λ = σ²/γ²** | §15 |
| Laplace smoothing = MAP (Beta prior) | §16 |
| GMM (model, responsibilities, params, vs K-Means) | §18 |
| EM (algorithm, properties, vs GD, vs K-Means) | §19 |
| One-page summary + formula sheet | §20–21 |
| Practice L1–L5 (40 Qs) | §22 |
| Predicted questions | §23 |

---

**→ Continue to VOLUME 6: Week 5 — Least Squares Regression, Bayesian View, Kernel Regression** ⭐⭐⭐⭐⭐
