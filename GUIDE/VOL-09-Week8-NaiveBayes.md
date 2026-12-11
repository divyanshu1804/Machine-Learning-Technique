# VOLUME 9 — WEEK 8 ⭐⭐⭐⭐⭐
## Naive Bayes

> **🔥 THE SINGLE HIGHEST-YIELD TOPIC IN THE ENTIRE SYLLABUS.**
> **PYQ evidence: 22 questions, ~62 marks (19% of everything ever asked).**
> **Naive Bayes appeared in ALL 8 OF 8 PAPERS. No other topic did.**
>
> **If you master exactly one chapter, make it this one.**
> **Budget 2.5 hours. Target: 100% accuracy.**

---

## 1. WHY THIS TOPIC EXISTS

Tum ek **spam filter** banana chahte ho. Email mein words hain. Tumhe batana hai spam
hai ya nahi.

**Sahi tareeka (Bayes' rule):**
$$P(\text{spam}\mid\text{words}) = \frac{P(\text{words}\mid\text{spam})\cdot P(\text{spam})}{P(\text{words})}$$

**Problem:** $P(\text{words}\mid\text{spam})$ ka matlab hai — **har possible word
combination** ki probability. 20 words ke liye $2^{20} \approx 10^6$ combinations.
1000 words ke liye... impossible. Itna data kisi ke paas nahi hai.

**Naive Bayes ka solution — ek bold (aur galat) assumption:**

$$\boxed{P(x_1, x_2, \ldots, x_d \mid y) = \prod_{i=1}^{d} P(x_i\mid y)}$$

Yani: **"Given the class, features are independent of each other."**

**Yeh assumption almost hamesha GALAT hai** (words "free" aur "money" spam mein
correlated hote hain). **Lekin phir bhi Naive Bayes bahut achha kaam karta hai.**
Isiliye ise "naive" kehte hain — bhola/simple.

---

## 2. WHAT THE ASSUMPTION BUYS YOU (the parameter explosion, visualised)

```
   WITHOUT conditional independence          WITH it (Naive Bayes)
   ────────────────────────────────          ─────────────────────
   Must estimate P(x₁,...,x_d | y)           Must estimate P(xᵢ | y)
   for EVERY combination                     for each feature separately

   d = 4 binary, K = 3 classes:              d = 4 binary, K = 3 classes:
     (K−1) + K(2^d − 1)                        (K−1) + K·d
   = 2 + 3(15) = 47 parameters               = 2 + 12 = 14 parameters

   d = 10, K = 2:                            d = 10, K = 2:
   = 1 + 2(1023) = 2047                      = 1 + 20 = 21

   d = 30, K = 2:                            d = 30, K = 2:
   ≈ 2 BILLION                               = 61
   ← IMPOSSIBLE                              ← trivially easy
```

$$\boxed{\textbf{EXPONENTIAL} \;\longrightarrow\; \textbf{LINEAR in } d}$$

**That trade — accepting a false assumption to buy statistical tractability — is the
soul of Naive Bayes, and it's what IITM tests over and over.**

---

## 3. REAL-LIFE ANALOGY

### 🩺 The Doctor Analogy
Ek doctor 3 symptoms dekhta hai: bukhaar, khaansi, sir dard.

- **Perfect approach:** "In teeno ka yeh exact combination kis bimaari mein kitna common
  hai?" — needs data on every combination.
- **Naive Bayes approach:** "Flu mein bukhaar kitna common hai? Alag se, flu mein
  khaansi kitna common? Alag se sir dard?" — **teeno ko independently multiply karo.**

Doctor jaanta hai ki bukhaar aur khaansi related hain. Lekin unhe independent maan
lena bhi **kaafi achha** answer deta hai — aur bahut kam data mein.

### 📮 The Spam Analogy
"Yeh email spam hai kyunki isme 'free' hai (spam mein 80% common), aur 'winner' hai
(spam mein 70% common), aur 'invoice' nahi hai (spam mein 90% absent). Sab multiply
karo."

---

## 4. ⭐⭐⭐ THE CLASSIFICATION RULE — THE MASTER FORMULA

$$\boxed{\hat y = \arg\max_{y}\; \underbrace{P(y)}_{\text{prior}}\prod_{i=1}^{d}\underbrace{P(x_i\mid y)}_{\text{likelihood}}}$$

### Why can we drop the denominator?

$$P(y\mid x) = \frac{P(y)\prod_i P(x_i\mid y)}{P(x)}$$

$P(x)$ is the **same for every class**, so it doesn't change which class wins the
argmax. **Drop it — unless the question asks for an actual probability**, in which case
you must normalise (see §12).

### ⭐ THE UNIVERSAL 5-STEP PROCEDURE

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1.  Split the data by CLASS                               │
│                                                                 │
│  STEP 2.  PRIORS:   P̂(y) = (# points in class y) / n            │
│                                                                 │
│  STEP 3.  BUILD THE PARAMETER TABLE                             │
│           for each feature i and each class y:                  │
│             p̂ᵢʸ = P(fᵢ = 1 | y)                                 │
│                 = (# points in class y with fᵢ = 1)             │
│                   ─────────────────────────────────             │
│                       (# points in class y)                     │
│                                                                 │
│  STEP 4.  SCORE EACH CLASS for x_test:                          │
│             score(y) = P̂(y) × ∏ᵢ [ p̂ᵢʸ  if x_i = 1              │
│                                    (1−p̂ᵢʸ) if x_i = 0 ]         │
│                                                                 │
│  STEP 5.  Predict argmax.  (Normalise ONLY if a probability     │
│           is requested.)                                        │
└─────────────────────────────────────────────────────────────────┘
```

### ⚡⚡ THE #1 SHORTCUT: SCAN FOR ZEROS FIRST

If any $p̂_i^y$ needed by the test point is **0**, that class's entire score is **0**
(one zero kills the whole product). **Look for zeros before doing any arithmetic** —
often you can answer in 15 seconds.

---

## 5. ⭐⭐⭐ THE PARAMETER-COUNTING MASTER FORMULA

**This appeared 6 times across 5 papers (~19 marks). It is the single most repeated
formula question in the entire paper set.**

```
╔═══════════════════════════════════════════════════════════════════╗
║  K = number of classes        d = number of features              ║
║  "free / independent parameters"                                  ║
╠═══════════════════════════════════════════════════════════════════╣
║  CLASS PRIOR                                                      ║
║      K − 1        (they sum to 1, so one is determined)           ║
║                                                                   ║
║  ALL BINARY FEATURES, WITH the naive assumption:                  ║
║      total = (K − 1) + K·d                                        ║
║                                                                   ║
║  ALL BINARY FEATURES, WITHOUT the naive assumption (full joint):  ║
║      total = (K − 1) + K·(2^d − 1)                                ║
║                                                                   ║
║  A GAUSSIAN feature, SEPARATE variance per class:                 ║
║      2 params per class  (μ_y, σ²_y)   ⇒  2K for that feature     ║
║                                                                   ║
║  A GAUSSIAN feature, SHARED variance across classes:              ║
║      K means  +  1 shared σ²           ⇒  K + 1 for that feature  ║
║                                                                   ║
║  A CATEGORICAL feature with c possible values:                    ║
║      (c − 1) per class                 ⇒  K(c−1) for that feature ║
╚═══════════════════════════════════════════════════════════════════╝
```

### ✅ THE FORMULA REPRODUCES EVERY OFFICIAL ANSWER

| PYQ | Setup | Computation | Answer | Key |
|---|---|---|---|---|
| **[B·167]** | $K=3$, $d=4$ binary, **no** CI | $2 + 3(2^4-1) = 2 + 45$ | **47** | ✅ 47 |
| **[B·168]** | $K=3$, $d=4$ binary, **with** CI | $2 + 3(4) = 2+12$ | **14** | ✅ 14 |
| **[C·199]** | $K=5$, $d=3$ binary, NB | $4 + 5(3) = 4+15$ | **19** | ✅ 19–20 |
| **[D·114]** | $K=k$, $d=5$ binary, NB | $(k-1) + 5k$ | **$6k-1$** | ✅ $6k-1$ |
| **[G·Q13]** | $K=2$, $d=4$ binary, NB | $1 + 2(4) = 1+8$ | **9** | ✅ 9 |
| **[E·120]** | $K=2$; 1 Gaussian (**shared** σ²) + 1 binary | $1 + \underbrace{2}_{\mu's} + \underbrace{1}_{\sigma^2} + \underbrace{2}_{p's}$ | **6** | ✅ 6 |

**Six for six. This is the highest-confidence formula in the entire guide.**

---

### 🔍 WORKED: [E·120] (4 marks) — the "shared variance" trap

*Setup:* Predict pass/fail from (i) **study hours** [Gaussian] and (ii) **attended review
sessions** [binary]. "Assume the **variances of the study-hours distributions are equal
for both categories**."

| Component | Count | Reason |
|---|---|---|
| Class prior $P(\text{pass})$ | **1** | $K-1 = 2-1$ |
| Gaussian means $\mu_{pass}, \mu_{fail}$ | **2** | one per class |
| Shared variance $\sigma^2$ | **1** | **shared** ⇒ only one, not two |
| $P(\text{attended}\mid\text{pass})$, $P(\text{attended}\mid\text{fail})$ | **2** | one Bernoulli per class |
| **TOTAL** | **6** ✅ |

> 🚨 **THE LOAD-BEARING PHRASE:** *"variances are equal for both categories"*.
> If they were **separate**, you'd need 2 variances ⇒ **7** parameters.
> **One sentence changes the answer.** (Trap Factory 6 — see Vol 1B.)

---

### 🔍 WORKED: [B·167] vs [B·168] (2 marks each) — the with/without pair

*Setup:* 3 classes, 4 binary features, generative model.

**WITHOUT conditional independence (the full joint):**
- Class prior: $K - 1 = 3 - 1 = 2$
- Per class, the full joint over 4 binary features has $2^4 = 16$ cells, which must sum
  to 1 ⇒ $16 - 1 = 15$ free parameters
- Across 3 classes: $3 \times 15 = 45$
- **Total $= 2 + 45 = \boxed{47}$** ✅

**WITH conditional independence (Naive Bayes):**
- Class prior: $2$
- Per class, per feature: one Bernoulli parameter ⇒ $3 \times 4 = 12$
- **Total $= 2 + 12 = \boxed{14}$** ✅

> **This pair is the professor's clearest statement of the whole idea: 47 → 14.**

---

### ⚠️ THE "$K$ vs $K-1$" AMBIGUITY

Some textbooks count the class prior as $K$ parameters (not $K-1$), ignoring the
sum-to-one constraint. That's why **[C·199]'s official answer is a range: "19 to 20"**
($4 + 15 = 19$ with $K-1$; $5+15 = 20$ with $K$).

**Rule:** prefer **$K-1$** — it's the mathematically correct count of *free/independent*
parameters, and the question usually says "**independent (free) parameters**". But know
that $K$ is sometimes accepted.

---

## 6. ⭐⭐⭐ THE PARAMETER TABLE METHOD — ALL BINARY-NB PYQs

**Every binary Naive Bayes question is solved by building one small table. Learn this
once and you own 9 PYQ questions.**

---

### 🔹 PYQ [B·164/165/166] (2m each, 6 marks total)

$X = \begin{bmatrix}1&0&1&1&0&1&0&0\\0&1&0&1&1&0&1&1\\1&1&0&1&1&0&0&1\end{bmatrix}$, $y = [1,1,1,1,0,0,0,0]$

*(Remember: **columns are data points**, rows are features.)*

Class $y{=}1$ = columns 1–4. Class $y{=}0$ = columns 5–8. Each has 4 points ⇒ priors $= 0.5$.

| feature | class-1 values (cols 1–4) | $\hat p_i^1$ | class-0 values (cols 5–8) | $\hat p_i^0$ |
|---|---|---|---|---|
| $f_1$ | 1, 0, 1, 1 | $b = 3/4$ | 0, 1, 0, 0 | $a = 1/4$ |
| $f_2$ | 0, 1, 0, 1 | $d = 2/4$ | 1, 0, 1, 1 | $c = 3/4$ |
| $f_3$ | 1, 1, 0, 1 | $f = 3/4$ | 1, 0, 0, 1 | $e = 2/4$ |

**[B·164]** $c + d = 0.75 + 0.50 = \boxed{1.25}$ ✅
**[B·165]** $a + c + e = 0.25 + 0.75 + 0.50 = \boxed{1.50}$ ✅
**[B·166]** Predict $[0,1,0]^T$:
- Class 1: $0.5 \times (1-\tfrac34)\times\tfrac24\times(1-\tfrac34) = 0.5\times0.25\times0.5\times0.25 = 0.0156$
- Class 0: $0.5 \times (1-\tfrac14)\times\tfrac34\times(1-\tfrac24) = 0.5\times0.75\times0.75\times0.5 = 0.1406$
- Class 0 wins ⇒ $\boxed{0}$ ✅

---

### 🔹 PYQ [G·Q11/Q12/Q13] (3m + 3m + 2m)

| ID | $X_1$ | $X_2$ | $X_3$ | $X_4$ | $Y$ |
|---|---|---|---|---|---|
| 1 | 1 | 0 | 1 | 1 | **1** |
| 2 | 0 | 1 | 1 | 0 | **0** |
| 3 | 1 | 1 | 0 | 1 | **1** |
| 4 | 0 | 0 | 1 | 1 | **1** |
| 5 | 1 | 0 | 0 | 0 | **0** |

Class 1 = {1, 3, 4} (3 points). Class 0 = {2, 5} (2 points). $P(Y{=}1) = 3/5 = 0.6$.

| feature | $P(X_i{=}1\mid Y{=}1)$ | $P(X_i{=}1\mid Y{=}0)$ |
|---|---|---|
| $X_1$ | 2/3 (rows 1, 3) | 1/2 (row 5) |
| $X_2$ | 1/3 (row 3) | 1/2 (row 2) |
| $X_3$ | 2/3 (rows 1, 4) | 1/2 (row 2) |
| $X_4$ | 3/3 = 1 | 0/2 = **0** |

**[G·Q11] Joint probability $P(X, Y{=}1)$ for $X = (1,0,1,1)$:**
$$0.6 \times \tfrac23 \times (1-\tfrac13) \times \tfrac23 \times 1 = 0.6\times\tfrac23\times\tfrac23\times\tfrac23 = 0.6\times\tfrac{8}{27} = \boxed{0.178}$$ ✅ (range 0.15–0.21)

> ⚠️ **"Joint probability $P(X, Y{=}1)$" means $P(Y{=}1)\prod P(X_i\mid Y{=}1)$ —
> INCLUDING the prior, and NOT normalised.** If it had asked for $P(Y{=}1\mid X)$ you'd
> have to normalise (see §12). **Read which one is asked.**

**[G·Q12] After adding 2 synthetic all-ones samples (one with $Y{=}1$, one with $Y{=}0$),
find $P(X_2{=}1\mid Y{=}1)$:**
New class 1 = {1, 3, 4, synthetic} = 4 points. $X_2 = 1$ in row 3 and the synthetic ⇒ 2.
$$P = 2/4 = \boxed{0.5}$$ ✅

> ⚠️ **Do NOT auto-apply $\frac{c+1}{n+2}$ here.** The question describes a *specific*
> augmentation. **Follow exactly what it says.** (Here only ONE synthetic sample joined
> class 1, so it's $\frac{1+1}{3+1} = 0.5$, not $\frac{1+1}{3+2} = 0.4$.)

**[G·Q13] Number of independent parameters ($K=2$, $d=4$ binary):**
$$(2-1) + 2(4) = 1 + 8 = \boxed{9}$$ ✅

---

### 🔹 PYQ [D·121] (4 marks) — the zero-probability kill

Data: $x_1(0,1,1)\to0$; $x_2(1,0,1)\to0$; $x_3(0,0,1)\to0$; $x_4(0,0,0)\to1$; $x_5(1,0,1)\to1$; $x_6(0,1,0)\to1$
Test: $[1,1,0]^T$, **no Laplace smoothing**.

Class 0 = $\{x_1,x_2,x_3\}$; class 1 = $\{x_4,x_5,x_6\}$. Priors $= 0.5$ each.

| feature | $\hat p_i^0$ | $\hat p_i^1$ |
|---|---|---|
| $f_1$ | 1/3 (only $x_2$) | 1/3 (only $x_5$) |
| $f_2$ | 1/3 (only $x_1$) | 1/3 (only $x_6$) |
| $f_3$ | **3/3 = 1** | 1/3 (only $x_5$) |

Test $[1,1,0]$ needs $P(f_3 = 0 \mid y)$:
- Class 0: $P(f_3{=}0\mid y{=}0) = 1 - 1 = \mathbf{0}$ ⇒ **entire score = 0** 💀
- Class 1: $0.5 \times \tfrac13\times\tfrac13\times(1-\tfrac13) = 0.5\times\tfrac13\times\tfrac13\times\tfrac23 = 0.037$

$$\boxed{1}$$ ✅

> **⚡ THE 15-SECOND VERSION:** scan for a zero. $f_3 = 1$ for **all** class-0 points, so
> $P(f_3{=}0\mid y{=}0) = 0$, so class 0 is annihilated. **Answer: class 1. Done.**

---

### 🔹 PYQ [F·119] (3 marks) — 3 classes, another zero kill

Data: $s_1(1,0,1,0)\to0$; $s_2(0,1,0,1)\to0$; $s_3(1,1,0,0)\to{+}1$; $s_4(1,1,1,0)\to{+}1$;
$s_5(0,0,1,1)\to{-}1$; $s_6(0,0,0,1)\to{-}1$. Test $[1,1,1,1]^T$, no smoothing.

Priors all $2/6 = 1/3$.

| feature | $y{=}0$ | $y{=}{+}1$ | $y{=}{-}1$ |
|---|---|---|---|
| $f_1$ | 1/2 | 2/2 = 1 | **0/2 = 0** |
| $f_2$ | 1/2 | 2/2 = 1 | **0/2 = 0** |
| $f_3$ | 1/2 | 1/2 | 1/2 |
| $f_4$ | 1/2 | **0/2 = 0** | 2/2 = 1 |

Test $(1,1,1,1)$:
- $y{=}0$: $\tfrac13\cdot\tfrac12\cdot\tfrac12\cdot\tfrac12\cdot\tfrac12 = \tfrac13\cdot\tfrac1{16} = 0.0208$
- $y{=}{+}1$: needs $P(f_4{=}1\mid{+}1) = \mathbf{0}$ ⇒ **score 0** 💀
- $y{=}{-}1$: needs $P(f_1{=}1\mid{-}1) = \mathbf{0}$ ⇒ **score 0** 💀

Only class 0 survives ⇒ $\boxed{0}$ ✅ *(20 seconds with the zero-scan.)*

---

### 🔹 PYQ [C·194/195] (3m each) — just read the matrix correctly

$X = \begin{bmatrix}1&0&0&0\\0&1&0&1\\0&1&1&0\end{bmatrix}$, $y = [1,0,1,1]^T$

Class $y{=}1$ = columns 1, 3, 4 (3 points).
- $f_1$ across those: $1, 0, 0$ ⇒ $\hat p_1^1 = 1/3 = \boxed{0.333}$ ✅ (range 0.30–0.35)
- $f_2$ across those: $0, 0, 1$ ⇒ $\hat p_2^1 = 1/3 = \boxed{0.333}$ ✅

> **The whole question is reading $X$ correctly. Rows = features, columns = data points.**

---

### 🔹 PYQ [E·116/117] (4m + 3m) — parameters given directly

$\hat p = P(y{=}1) = 0.4$; $p_1^0 = 0.25$, $p_2^0 = 0.35$, $p_1^1 = 0.15$, $p_2^1 = 0.05$.

**[E·116]** $P(f_2 = 0\mid y{=}1) = 1 - 0.05 = \boxed{0.95}$ ✅
> **4 marks for one subtraction. Take them.**

**[E·117]** Predict $[1, 0]$:
- Class 1: $0.4 \times 0.15 \times (1-0.05) = 0.4\times0.15\times0.95 = 0.057$
- Class 0: $0.6 \times 0.25 \times (1-0.35) = 0.6\times0.25\times0.65 = 0.0975$
- Class 0 wins ⇒ $\boxed{0}$ ✅

---

### 🔹 PYQ [F·118] (2 marks) — MLE of the class priors

6 samples with labels $\{0, 0, +1, +1, -1, -1\}$.
$$\hat p_1 = \hat p_2 = \hat p_3 = \tfrac26 = \boxed{1/3}$$ ✅

**MLE of a categorical distribution = simple relative frequency. 20 seconds.**

---

## 7. ⭐⭐ GAUSSIAN NAIVE BAYES (PYQs [A·168], [A·169], [E·120])

When a feature is **continuous**, we model $P(x_i\mid y)$ with a **Gaussian density**
instead of a Bernoulli probability.

$$p(x_i\mid y) = \frac{1}{\sqrt{2\pi}\,\sigma_y}\exp\left(-\frac{(x_i - \mu_y)^2}{2\sigma_y^2}\right)$$

### 🔢 Numbers you must memorise

$$\frac{1}{\sqrt{2\pi}} = \mathbf{0.3989} \approx 0.4$$

| $z$ | $e^{-z^2/2}$ | $\phi(z) = 0.3989 e^{-z^2/2}$ |
|---|---|---|
| 0 | 1.000 | **0.3989** |
| 0.5 | 0.8825 | 0.3521 |
| 1.0 | 0.6065 | 0.2420 |
| 1.5 | 0.3247 | 0.1295 |
| 2.0 | 0.1353 | 0.0540 |

---

### 🔹 PYQ [A·168] (2 marks) — likelihood, NOT posterior

*Setup:* $f_1$ binary, $f_2$ Gaussian. $\hat p = P(Y{=}1)=0.4$; $p_1^0 = 0.4$; $p_1^1 = 0.5$;
$(f_2\mid y{=}0)\sim\mathcal{N}(0,1)$; $(f_2\mid y{=}1)\sim\mathcal{N}(1,1)$.

*Question:* "If a test point has label 0, what will be the probability that the point is
$x_{test} = [0,0]^T$?"

$$P(x\mid y{=}0) = \underbrace{P(f_1{=}0\mid y{=}0)}_{1 - 0.4 = 0.6}\times\underbrace{p(f_2{=}0\mid y{=}0)}_{\mathcal{N}(0,1) \text{ at } 0}$$
$$= 0.6 \times \frac{1}{\sqrt{2\pi}}e^{0} = 0.6 \times 0.3989 = \boxed{0.239}$$ ✅ (range 0.22–0.26)

> 🚨 **"If a test point HAS label 0" ⇒ we are CONDITIONING on $y=0$ ⇒ this is the
> class-conditional LIKELIHOOD $P(x\mid y{=}0)$. DO NOT multiply by the prior.**
> Multiplying by $P(y{=}0)=0.6$ gives 0.144 — **outside the accepted range.**

---

### 🔹 PYQ [A·169] (3 marks) — prediction with a Gaussian feature

Same setup. Predict for $x_{test} = [0, 1.5]^T$.

**Class 0:**
$$0.6 \times \underbrace{0.6}_{P(f_1=0\mid 0)} \times \underbrace{\tfrac{1}{\sqrt{2\pi}}e^{-(1.5-0)^2/2}}_{\mathcal{N}(0,1)\text{ at }1.5}$$
$e^{-1.125} = 0.3247$ ⇒ $= 0.36 \times 0.3989 \times 0.3247 = 0.36\times0.1295 = 0.0466$

**Class 1:**
$$0.4 \times \underbrace{0.5}_{P(f_1=0\mid 1) = 1-0.5} \times \underbrace{\tfrac{1}{\sqrt{2\pi}}e^{-(1.5-1)^2/2}}_{\mathcal{N}(1,1)\text{ at }1.5}$$
$e^{-0.125} = 0.8825$ ⇒ $= 0.20 \times 0.3989 \times 0.8825 = 0.20\times0.3520 = 0.0704$

$0.0704 > 0.0466$ ⇒ $\boxed{1}$ ✅

### ⚡⚡ THE 60-SECOND SHORTCUT

$\frac{1}{\sqrt{2\pi}}$ appears in **both** scores ⇒ **cancel it entirely.**
Also, both Gaussians here have $\sigma = 1$, so just compare:

| | Class 0 | Class 1 |
|---|---|---|
| prior | 0.6 | 0.4 |
| binary term | 0.6 | 0.5 |
| exponent | $e^{-1.125}$ | $e^{-0.125}$ |
| product | $0.36 \times 0.3247 = 0.117$ | $0.20\times0.8825 = 0.177$ |

**Class 1 wins.** *No need to touch 0.3989 at all.*

> **⚡ GENERAL RULE: when comparing Gaussian NB scores with the SAME $\sigma$, cancel
> the $\frac{1}{\sqrt{2\pi}\sigma}$ from both sides.** If the $\sigma$'s differ, you
> must keep them.

---

## 8. ⭐⭐ LAPLACE SMOOTHING (PYQs [D·116], [G·Q12])

### The problem it solves

If a feature value never co-occurs with a class in training, MLE gives $\hat p = 0$.
Then the **entire product** $\prod_i P(x_i\mid y)$ becomes 0 — **one unseen value
vetoes the whole class**, no matter how overwhelming the other evidence.

```
   Class 0 score = 0.5 × 0.99 × 0.98 × 0.97 × 0.00 = 0
                                            ↑
                        one unseen value destroys everything
```

### The fix

$$\boxed{\hat p = \frac{\text{count} + \alpha}{N + \alpha c}}$$

| Symbol | Meaning |
|---|---|
| count | # times the feature took that value in this class |
| $N$ | class size |
| $\alpha$ | smoothing parameter ($\alpha=1$ ⇒ "add-one" / Laplace) |
| $c$ | number of possible values ($c=2$ for binary) |

**For binary features with $\alpha = 1$:**
$$\hat p = \frac{\text{count}+1}{N+2}$$

### 🔹 PYQ [D·116] (2 marks) — the purpose
> ✅ **"To ensure that unseen categorical feature values receive small but nonzero
> probabilities."**
> ❌ "To prevent numerical errors when calculating the variance of Gaussian features"
> ❌ "To strengthen the model's predictions by increasing the weight of certain features"
> ❌ "To balance the likelihood values of all features"

### 🔗 THE DEEP CONNECTION (Week 4)
$$\boxed{\textbf{Laplace smoothing} = \textbf{MAP estimation with a Beta}(2,2)\textbf{ prior}}$$

Beta$(\alpha,\beta)$ prior + Bernoulli likelihood ⇒ posterior Beta$(k+\alpha, n-k+\beta)$
⇒ MAP mode $= \frac{k+\alpha-1}{n+\alpha+\beta-2}$. With $\alpha=\beta=2$: $\frac{k+1}{n+2}$. ✅

**So smoothing isn't a hack — it's principled Bayesian regularisation. Adding "1 fake
success and 1 fake failure" IS the prior.**

### Effect of $\alpha$

| $\alpha$ | Effect |
|---|---|
| $\alpha = 0$ | pure MLE; zeros possible |
| $\alpha = 1$ | Laplace / add-one; standard |
| $\alpha$ large | all $\hat p \to 1/c$ (uniform); heavy regularisation, underfit |

**Note the parallel:** $\alpha$ in NB is exactly like $\lambda$ in Ridge — a
regularisation knob pulling estimates toward a neutral value.

---

## 9. ⭐ THE DECISION BOUNDARY OF NAIVE BAYES

### PYQ [F·124] (2m MSQ) — where is the boundary?

> ✅ $\{x : P(Y{=}1\mid X) = P(Y{=}0\mid X)\}$
> ✅ $\{x : P(Y{=}1)\prod_i P(X_i\mid Y{=}1) = P(Y{=}0)\prod_i P(X_i\mid Y{=}0)\}$
> ❌ $\{x : P(Y{=}1\mid X) = 0\}$
> ❌ $\{x : P(Y{=}0\mid X) = 0\}$

**The boundary is where the two classes TIE, not where a probability is zero.**
Since the denominator $P(X)$ is common, comparing posteriors ⟺ comparing the
numerators — hence both correct options say the same thing.

### ⭐ The GEOMETRY of the boundary (PYQ [G·Q4])

| Feature type | Boundary shape |
|---|---|
| **Binary / Bernoulli** features | **LINEAR** |
| Gaussian with **SHARED** variance across classes | **LINEAR** |
| Gaussian with **DIFFERENT** variance per class | **QUADRATIC / CURVED** |

**In [G·Q4], "Gaussian Naive Bayes" was matched to (C) Non-Linear/Curved** — because
the default GNB estimates a separate variance per class.

**Why binary NB is linear (2-line proof):**
$$\log\frac{P(y{=}1\mid x)}{P(y{=}0\mid x)} = \log\frac{P(y{=}1)}{P(y{=}0)} + \sum_i\left[x_i\log\frac{p_i^1}{p_i^0} + (1-x_i)\log\frac{1-p_i^1}{1-p_i^0}\right]$$
This is **linear in $x$** ⇒ the boundary $\{$log-odds $= 0\}$ is a **hyperplane**. ∎

---

## 10. ⭐ GENERATIVE vs DISCRIMINATIVE (PYQ [A·164], 2 marks)

| | **GENERATIVE** | **DISCRIMINATIVE** |
|---|---|---|
| Models | $p(x, y)$ or $p(x\mid y)p(y)$ | $p(y\mid x)$ directly |
| Question it answers | "**How were the features generated?**" | "**Which side of the boundary?**" |
| Examples | **Naive Bayes**, GMM, LDA | Logistic Regression, SVM, Decision Tree |
| Can generate new data? | ✅ | ❌ |
| Data efficiency | better with **little** data | better with **lots** of data |
| Handles missing features? | ✅ more naturally | ❌ |

### PYQ [A·164] — the exact options
> ✅ "In a **generative** model, we are interested in how the features are generated."
> ✅ "In a **discriminative** model, we are interested in modelling $p(y\mid x)$."
> ❌ "In a discriminative model, we are interested in how the features are generated."
> ❌ "In a generative model, we are interested in modelling $p(y\mid x)$."
> ❌ **"Gaussian Naive Bayes is a discriminative model."** ← **NB IS ALWAYS GENERATIVE**

### Naive Bayes vs Logistic Regression

| | Naive Bayes | Logistic Regression |
|---|---|---|
| Type | generative | discriminative |
| Models | $p(x,y)$ | $p(y\mid x)$ |
| Training | closed-form counting | iterative optimisation |
| Speed | **very fast** | slower |
| Feature independence assumed? | ✅ (strongly) | ❌ |
| Small data | **better** | worse (overfits) |
| Large data | worse (the assumption bites) | **better** |
| Boundary (binary features) | linear | linear |
| Calibrated probabilities? | ❌ (often over-confident) | ✅ |

> **The classic result (Ng & Jordan):** NB converges to its (higher) asymptotic error
> **faster**; LR has lower asymptotic error but needs more data. **They cross over.**

---

## 11. ⭐ THE BAYES POSTERIOR WITH NORMALISATION (PYQ [F·122], 4 marks)

**When the question asks for an actual PROBABILITY (a number in $[0,1]$), you MUST
normalise.**

$$P(y\mid x) = \frac{P(y)\prod_iP(x_i\mid y)}{\sum_{y'}P(y')\prod_iP(x_i\mid y')}$$

### Worked [F·122] — the spam filter

$P(\Theta{=}1) = 0.4$ (spam). $P(X_i{=}1\mid\Theta{=}1) = 0.8, 0.7, 0.6$;
$P(X_i{=}1\mid\Theta{=}2) = 0.1, 0.2, 0.3$.
Email contains $u_1$ and $u_3$ but **not** $u_2$ ⇒ $X = (1, 0, 1)$.

**Step 1 — likelihoods:**
$P(X\mid\Theta{=}1) = 0.8 \times (1-0.7) \times 0.6 = 0.8\times0.3\times0.6 = 0.144$
$P(X\mid\Theta{=}2) = 0.1 \times (1-0.2)\times 0.3 = 0.1\times0.8\times0.3 = 0.024$

**Step 2 — numerators (prior × likelihood):**
Spam: $0.4 \times 0.144 = 0.0576$
Ham: $0.6\times0.024 = 0.0144$

**Step 3 — normalise:**
$$P(\Theta{=}1\mid X) = \frac{0.0576}{0.0576 + 0.0144} = \frac{0.0576}{0.0720} = \boxed{0.80}$$ ✅ (range 0.77–0.83)

> **🚨 THE #1 MISTAKE HERE:** stopping at 0.0576. **A probability must be in $[0,1]$ and
> the classes must sum to 1.** If your answer is 0.0576, you forgot the denominator.

---

### 🔍 THE THREE THINGS A QUESTION CAN ASK — know which is which

| Question wording | What to compute | Normalise? |
|---|---|---|
| "**What is the predicted label / class?**" | argmax of the scores | ❌ no |
| "**joint probability $P(X, Y{=}1)$**" | $P(y)\prod P(x_i\mid y)$ | ❌ no |
| "**If the point has label 0, what's the probability of $x$?**" | $\prod P(x_i\mid y{=}0)$ only — **no prior!** | ❌ no |
| "**What is $P(Y{=}1\mid X)$ / the posterior?**" | numerator ÷ sum of all numerators | ✅ **YES** |

**These four appear as [B·166], [G·Q11], [A·168], [F·122] respectively. Read the
wording carefully — it decides whether you include the prior and whether you normalise.**

---

## 12. NAIVE BAYES FLOWCHART

```
                    ┌───────────────────────────┐
                    │  Naive Bayes question     │
                    └─────────────┬─────────────┘
                                  ↓
              ┌───────────────────────────────────────────┐
              │  What is being asked?                     │
              └──┬─────────┬────────┬─────────┬───────────┘
                 │         │        │         │
                 ↓         ↓        ↓         ↓
     ┌──────────────┐┌──────────┐┌────────┐┌────────────────┐
     │ PREDICT the  ││ COUNT    ││ A      ││ CONCEPTUAL     │
     │ label        ││ PARAMS   ││ SPECIFIC││               │
     ├──────────────┤├──────────┤│ PROB-  │├────────────────┤
     │1. split by   ││ binary + ││ ABILITY││ generative ✓   │
     │   class      ││ NB:      │├────────┤│ boundary =     │
     │2. priors     ││ (K−1)+Kd ││ read   ││   where they   │
     │3. table of   ││          ││ WHICH: ││   TIE          │
     │   p̂ᵢʸ        ││ no NB:   ││        ││ binary feats   │
     │4. score each ││ (K−1)+   ││ likeli-││   ⇒ LINEAR     │
     │   class      ││ K(2^d−1) ││ hood?  ││ Gaussian,      │
     │5. argmax     ││          ││  → no  ││  diff σ² ⇒     │
     │              ││ Gaussian ││ prior  ││   QUADRATIC    │
     │⚡ SCAN FOR   ││ shared σ²││        ││ Laplace smooth-│
     │  A ZERO      ││ : K μ's  ││ joint? ││  ing = MAP w/  │
     │  FIRST —     ││  + 1 σ²  ││  → ×   ││  Beta prior    │
     │  it kills    ││          ││ prior  ││                │
     │  the class   ││ Gaussian ││        ││ Assumption is  │
     │              ││ separate ││ post-  ││  usually FALSE │
     │⚡ cancel     ││ σ²: 2K   ││ erior? ││  but works     │
     │  common      ││          ││  → ×   ││                │
     │  1/√(2π)     ││ categor- ││ prior  ││                │
     │              ││ ical c:  ││  AND   ││                │
     │              ││ K(c−1)   ││ NORM-  ││                │
     │              ││          ││ ALISE  ││                │
     └──────────────┘└──────────┘└────────┘└────────────────┘
```

---

## 13. ASSUMPTIONS, LIMITATIONS, EDGE CASES

### Assumptions
1. **Conditional independence** given the class — usually **false**, but useful
2. Features are informative about the class
3. The chosen likelihood family fits (Bernoulli for binary, Gaussian for continuous)
4. Training data is representative

### Limitations
| Limitation | Explanation |
|---|---|
| The independence assumption is wrong | correlated features get "double counted" |
| **Zero probabilities** | fixed by Laplace smoothing |
| **Poorly calibrated probabilities** | outputs are pushed toward 0 or 1 (over-confident) because of the false independence |
| Continuous features need a distributional assumption | Gaussian may not fit |
| Can't learn feature interactions | e.g. XOR is invisible to NB |

### Edge cases
| Case | Result |
|---|---|
| A feature value unseen in a class | $\hat p = 0$ ⇒ that class's score is 0 (unless smoothed) |
| All features independent **in truth** | NB is **optimal** (it's the true model) |
| Two identical features | double-counted ⇒ over-confident |
| A class has 0 training points | prior $= 0$ ⇒ never predicted |
| Continuous feature with $\sigma^2 = 0$ | density is a spike ⇒ numerical blow-up |
| Very large $d$ | products underflow ⇒ **use log-probabilities in practice** |

> **Practical note (good interview point):** real implementations compute
> $\log P(y) + \sum_i\log P(x_i\mid y)$ to avoid floating-point underflow. Sums instead
> of products. The argmax is unchanged.

---

## 14. MEMORY TRICKS

### 🧠 "**PRIOR × PRODUCT, PICK THE PEAK**"
$\hat y = \arg\max P(y)\prod P(x_i\mid y)$ — four P's.

### 🧠 "**(K−1) + Kd**" — say it out loud
The parameter formula. The $(K-1)$ is because priors sum to 1.

### 🧠 "**Naive = independent = multiply**"
The whole assumption in three words.

### 🧠 "**ONE ZERO KILLS THE CLASS**"
Scan for zeros before computing.

### 🧠 "**Naive Bayes is GENERATIVE — it can DREAM UP new data**"
NB models $p(x,y)$ so you can sample from it. Logistic regression can't.

### 🧠 "**Smoothing = adding a fake point of each kind**"
$\frac{k+1}{n+2}$ = pretend you saw one extra success and one extra failure.

### 🧠 "**Feature = 0? Use (1 − p)**"
The single most common arithmetic slip.

### 🧠 "**1/√(2π) = 0.3989 ≈ 0.4**"
And it **cancels** when both classes have the same σ.

### 🧠 "**Binary ⇒ LINE. Gaussian with different σ ⇒ CURVE.**"

---

## 15. CONNECTIONS

### ← Previous
- **MLE (W4)** ⭐: **every NB parameter is an MLE.** $\hat p(y) = n_y/n$ and
  $\hat p_i^y = \frac{\#\{f_i=1, y\}}{n_y}$ are the Bernoulli/categorical MLEs.
- **MAP / Bayesian estimation (W4)** ⭐: **Laplace smoothing IS MAP with a Beta prior.**
- **GMM (W4)**: both are generative; both use Bayes' rule to get class membership.
  GMM's responsibility formula and NB's posterior formula are the **same structure**.
- **Ridge (W6)**: smoothing $\alpha$ plays the same regularising role as $\lambda$.

### → Future / cross-links
- **Logistic Regression**: the discriminative counterpart with the same linear boundary
- **Decision Trees (W7)**: the contrast — trees find feature *interactions*, NB cannot
- **KNN (W7)**: the contrast — KNN is non-parametric and stores everything; NB is
  parametric and stores only a small table

### 🔑 The unifying picture

```
             GENERATIVE                     DISCRIMINATIVE
             models p(x,y)                  models p(y|x)
       ┌──────────────────────┐        ┌──────────────────────┐
       │  Naive Bayes  (W8)   │        │  Logistic Regression │
       │  GMM          (W4)   │   vs   │  SVM                 │
       │  LDA                 │        │  Decision Tree  (W7) │
       └──────────────────────┘        └──────────────────────┘
              ↑                                    ↑
       parameters from MLE (W4)            parameters from
       regularised by MAP/smoothing        loss minimisation (W5/6)
```

---

## 16. INTERVIEW INSIGHTS

| Question | Answer |
|---|---|
| Why is it called "naive"? | Because the conditional-independence assumption is naively simplistic and almost always false. |
| Why does it work despite a false assumption? | Classification only needs the **argmax** to be right, not the probabilities. Correlations often distort both classes' scores similarly, leaving the ranking intact. |
| Why is NB generative? | It models $p(x\mid y)p(y)$, from which you can sample new $(x,y)$ pairs. |
| Why use log-probabilities? | To avoid numerical underflow when multiplying many small probabilities. |
| What if a feature is continuous? | Use Gaussian NB (or discretise it into bins). |
| When is NB **optimal**? | When the features really are conditionally independent given $y$. |
| Why are NB's probabilities poorly calibrated? | Correlated features are counted multiple times, so evidence is over-weighted, pushing posteriors toward 0/1. |
| NB vs Logistic Regression? | NB: generative, faster, better with little data. LR: discriminative, lower asymptotic error, better calibrated. |
| Can NB learn XOR? | **No.** XOR is a pure interaction; NB has no interaction terms. |
| How do you handle a zero probability? | Laplace smoothing. |

---

## 17. TYPICAL IITM WORDING & RECOGNITION RULES

| Phrase | What it means / what to do |
|---|---|
| "$\hat p_i^y$" | $P(f_i = 1\mid y)$ — count $f_i{=}1$ in class $y$, divide by class size |
| "$\hat p$, estimate for $P(y=1)$" | the class prior |
| "Assume that no Laplacian smoothing has been done" | zeros are allowed ⇒ **scan for zeros** |
| "under the Naive Bayes assumptions" | conditional independence ⇒ multiply |
| "how many parameters need to be estimated" | $(K-1) + Kd$ etc. |
| "total number of **independent (free)** parameters" | use $K-1$, not $K$ |
| "if the class conditional independence assumption is **not** enforced" | $(K-1)+K(2^d-1)$ |
| "What class would $x_{test}$ belong to?" | argmax; **no normalisation** |
| "compute the **joint** probability $P(X, Y{=}1)$" | prior × product; **no normalisation** |
| "If a test point **has** label 0, probability that the point is $x$" | **likelihood only, NO prior** |
| "compute $P(\Theta{=}1\mid X)$" | posterior ⇒ **NORMALISE** |
| "$(f_2\mid y{=}0)\sim\text{Normal}(0,1)$" | Gaussian NB — use the density |
| "the variances are equal for both categories" | shared σ² ⇒ one fewer parameter |
| "Gaussian Naive Bayes is a discriminative model" | **FALSE** — NB is generative |
| "main purpose of Laplace smoothing" | avoid zero probabilities for unseen values |

---

## 18. COMMON MISTAKES

| # | Mistake | Fix |
|---|---|---|
| 1 | **Forgetting $(1-p)$ when a feature is 0** | 🚨 the #1 arithmetic slip |
| 2 | Forgetting the **prior** in a prediction | $\arg\max P(y)\prod P(x_i\mid y)$ |
| 3 | Including the prior when only the **likelihood** is asked | "If the point has label 0..." ⇒ no prior |
| 4 | **Forgetting to normalise** when a posterior is asked | divide by the sum over classes |
| 5 | Using $K$ instead of $K-1$ for priors | "free parameters" ⇒ $K-1$ |
| 6 | Using $Kd$ when the joint (no CI) is asked | $K(2^d-1)$ |
| 7 | Counting 2 variances when they're **shared** | shared ⇒ 1 |
| 8 | **Reading $X$ with rows as data points** | IITM: **columns** are data points |
| 9 | Not checking for zeros first | huge time waste |
| 10 | Thinking NB is discriminative | it's **generative** |
| 11 | Forgetting $\frac{1}{\sqrt{2\pi}}$ in a Gaussian density | or, better, cancel it from both sides |
| 12 | Using $\sigma$ instead of $\sigma^2$ in the exponent | $\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ |
| 13 | Applying $\frac{k+1}{n+2}$ when the question describes a different augmentation | follow the question exactly |
| 14 | Thinking Laplace smoothing changes the *number* of parameters | it doesn't — it changes their *values* |

---

## 19. SHORTCUTS

| # | Situation | Shortcut | Time saved |
|---|---|---|---|
| 1 | Any prediction question | **Scan for a zero first** — it settles the answer | 3 min |
| 2 | Both classes Gaussian with the same σ | **Cancel $\frac{1}{\sqrt{2\pi}\sigma}$** | 90 sec |
| 3 | Parameter counting | $(K-1) + Kd$ — memorised, no thinking | 2 min |
| 4 | Priors are equal (balanced classes) | **Cancel the priors too** — compare only the products | 60 sec |
| 5 | $P(f_i = 0\mid y)$ | $1 - \hat p_i^y$ — one subtraction (often worth 4 marks!) | 2 min |
| 6 | MLE of class priors | count and divide | 1 min |
| 7 | Comparing scores | Take logs if the numbers get tiny; sums beat products | 1 min |
| 8 | Building the table | Do it **once**, then answer all sub-questions from it | 4 min |
| 9 | "Independent parameters" | $K-1$, and if unsure the range usually accepts both | — |
| 10 | Reading $X$ | Write "columns = points" in the margin first | 2 min |

---

## 20. ONE-PAGE SUMMARY

```
╔══════════════════════════════════════════════════════════════════╗
║              WEEK 8 — NAIVE BAYES (⭐⭐⭐⭐⭐ 8/8 PAPERS)            ║
╠══════════════════════════════════════════════════════════════════╣
║ THE ASSUMPTION                                                   ║
║   P(x₁,...,x_d | y) = ∏ᵢ P(xᵢ | y)     ← "naive", usually FALSE   ║
║   Buys: (K−1)+K(2^d −1)  →  (K−1)+Kd    EXPONENTIAL → LINEAR      ║
║                                                                  ║
║ CLASSIFICATION RULE                                              ║
║   ŷ = argmax_y  P(y) · ∏ᵢ P(xᵢ | y)                              ║
║   (drop P(x) — same for all classes)                             ║
║                                                                  ║
║ THE 5 STEPS                                                      ║
║   1 split by class · 2 priors nᵧ/n · 3 build p̂ᵢʸ table            ║
║   4 score each class · 5 argmax                                  ║
║   ⚡ SCAN FOR A ZERO FIRST — one zero kills a class               ║
║   ⚡ if xᵢ = 0 use (1 − p̂ᵢʸ)   ← #1 arithmetic slip               ║
║                                                                  ║
║ ⭐ PARAMETER COUNTING (6 PYQs — verified against every key)       ║
║   binary + NB          : (K−1) + K·d                             ║
║   binary, NO NB        : (K−1) + K·(2^d − 1)                     ║
║   Gaussian, separate σ²: 2 per class                             ║
║   Gaussian, SHARED σ²  : K means + 1 σ²                          ║
║   categorical (c vals) : K(c−1)                                  ║
║   check: K=3,d=4 → 47 (no CI) / 14 (CI) · K=2,d=4 → 9            ║
║          K=5,d=3 → 19 · K=k,d=5 → 6k−1 · [E·120] → 6             ║
║                                                                  ║
║ ⭐ GAUSSIAN NB                                                    ║
║   p(x|y) = (1/√(2π)σ_y) exp(−(x−μ_y)²/2σ_y²)                     ║
║   1/√(2π) = 0.3989 ≈ 0.4   ·   CANCELS if σ's are equal          ║
║   e^0=1 · e^−0.125=0.8825 · e^−0.5=0.6065 · e^−1.125=0.3247      ║
║                                                                  ║
║ ⭐ WHAT IS BEING ASKED? (decides prior & normalisation)           ║
║   "predicted label"        → argmax, no normalise                ║
║   "joint P(X, Y=1)"        → prior × product, no normalise       ║
║   "if it HAS label 0, P(x)"→ LIKELIHOOD ONLY, NO PRIOR           ║
║   "P(Y=1 | X)"             → NORMALISE by the sum over classes   ║
║                                                                  ║
║ ⭐ LAPLACE SMOOTHING   p̂ = (count+α)/(N+αc) ; binary α=1: (k+1)/(n+2)║
║   purpose: unseen values get small NONZERO probability           ║
║   = MAP with a Beta(2,2) prior                                   ║
║                                                                  ║
║ ⭐ NATURE                                                         ║
║   GENERATIVE (models p(x,y)) — NEVER discriminative              ║
║   boundary = where the classes TIE (not where a prob = 0)        ║
║   binary features ⇒ LINEAR boundary                              ║
║   Gaussian, shared σ² ⇒ LINEAR ; different σ² ⇒ QUADRATIC        ║
║   every parameter is an MLE (count and divide)                   ║
║   cannot learn feature interactions (e.g. XOR)                   ║
║                                                                  ║
║ ⚠️ X is d×n — COLUMNS ARE DATA POINTS                            ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 21. FORMULA SHEET — WEEK 8

| Quantity | Formula |
|---|---|
| NB assumption | $P(x\mid y) = \prod_i P(x_i\mid y)$ |
| Classification rule | $\arg\max_y P(y)\prod_i P(x_i\mid y)$ |
| Posterior (normalised) | $\frac{P(y)\prod P(x_i\mid y)}{\sum_{y'}P(y')\prod P(x_i\mid y')}$ |
| Prior MLE | $\hat P(y) = n_y/n$ |
| Bernoulli param MLE | $\hat p_i^y = \frac{\#\{f_i=1,\, y\}}{n_y}$ |
| Feature = 0 | $P(f_i=0\mid y) = 1 - \hat p_i^y$ |
| Gaussian likelihood | $\frac{1}{\sqrt{2\pi}\sigma_y}\exp\left(-\frac{(x-\mu_y)^2}{2\sigma_y^2}\right)$ |
| $\frac{1}{\sqrt{2\pi}}$ | 0.3989 |
| Laplace smoothing | $\frac{\text{count}+\alpha}{N+\alpha c}$; binary $\alpha{=}1$: $\frac{k+1}{n+2}$ |
| Params, binary + NB | $(K-1) + Kd$ |
| Params, binary, no NB | $(K-1) + K(2^d-1)$ |
| Params, Gaussian shared σ² | $(K-1) + K + 1$ per Gaussian feature |
| Params, Gaussian separate σ² | $(K-1) + 2K$ per Gaussian feature |
| Params, categorical (c values) | $K(c-1)$ per feature |
| Log form (practical) | $\arg\max_y \left[\log P(y) + \sum_i\log P(x_i\mid y)\right]$ |

---

## 22. PRACTICE QUESTIONS

### LEVEL 1 — EASY (5)

**Q1.** $K = 2$ classes, $d = 3$ binary features, NB. Number of parameters?
> $(2-1) + 2(3) = 1 + 6 = \mathbf{7}$. *20 sec.*

**Q2.** $P(f_1 = 1\mid y{=}1) = 0.3$. Find $P(f_1 = 0\mid y{=}1)$.
> $1 - 0.3 = \mathbf{0.7}$.

**Q3.** Is Naive Bayes generative or discriminative?
> **Generative.**

**Q4.** 6 samples: 2 of class A, 2 of B, 2 of C. MLE of the priors?
> $\mathbf{1/3}$ each.

**Q5.** What is the purpose of Laplace smoothing?
> To give **unseen** feature values a small **nonzero** probability, preventing a single
> zero from annihilating a class.

---

### LEVEL 2 — TYPICAL IITM (10)

**Q6.** *(PYQ [B·167])* $K=3$, $d=4$ binary, **without** conditional independence.
> $2 + 3(2^4 - 1) = 2 + 45 = \mathbf{47}$ ✅

**Q7.** *(PYQ [B·168])* Same, **with** conditional independence.
> $2 + 3(4) = \mathbf{14}$ ✅

**Q8.** *(PYQ [C·199])* $K=5$ classes, $d=3$ binary, NB.
> $4 + 5(3) = \mathbf{19}$ ✅

**Q9.** *(PYQ [D·114])* $k$ classes, 5 binary features, NB.
> $(k-1) + 5k = \mathbf{6k - 1}$ ✅

**Q10.** *(PYQ [G·Q13])* $K=2$, $d=4$ binary, NB.
> $1 + 8 = \mathbf{9}$ ✅

**Q11.** *(PYQ [E·120])* $K=2$; 1 Gaussian feature with **shared** variance + 1 binary feature.
> $1 + 2 + 1 + 2 = \mathbf{6}$ ✅

**Q12.** *(PYQ [E·117])* $\hat p = 0.4$, $p_1^0=0.25$, $p_2^0=0.35$, $p_1^1=0.15$, $p_2^1=0.05$. Predict $[1,0]$.
> Class 1: $0.4(0.15)(0.95) = 0.057$; Class 0: $0.6(0.25)(0.65) = 0.0975$ ⇒ $\mathbf{0}$ ✅

**Q13.** *(PYQ [E·116])* Find $P(f_2 = 0\mid y{=}1)$ if $p_2^1 = 0.05$.
> $1 - 0.05 = \mathbf{0.95}$ ✅ *(4 marks for one subtraction.)*

**Q14.** *(PYQ [C·194])* $X = \begin{bmatrix}1&0&0&0\\0&1&0&1\\0&1&1&0\end{bmatrix}$, $y=[1,0,1,1]$. Find $\hat p_2^1$.
> Class 1 = cols 1,3,4. $f_2$ there: 0,0,1 ⇒ $\mathbf{1/3 = 0.333}$ ✅

**Q15.** *(PYQ [D·121])* Predict $[1,1,0]$ for the 6-sample dataset (no smoothing).
> $P(f_3{=}0\mid y{=}0) = 0$ ⇒ class 0 annihilated ⇒ $\mathbf{1}$ ✅

---

### LEVEL 3 — CONCEPT TWIST (10)

**Q16.** *(PYQ [A·168])* "If a test point has label 0, what is the probability the point is $[0,0]^T$?"
> This is the **likelihood** $P(x\mid y{=}0)$, **not** the posterior.
> $= 0.6 \times \frac{1}{\sqrt{2\pi}} = 0.6(0.3989) = \mathbf{0.239}$ ✅ **Do NOT multiply by the prior.**

**Q17.** *(PYQ [A·169])* Predict for $[0, 1.5]^T$ with $f_2$ Gaussian.
> Cancel $\frac{1}{\sqrt{2\pi}}$: Class 0 $\propto 0.6(0.6)e^{-1.125} = 0.117$;
> Class 1 $\propto 0.4(0.5)e^{-0.125} = 0.177$ ⇒ $\mathbf{1}$ ✅

**Q18.** *(PYQ [F·122])* Spam filter: compute $P(\Theta{=}1\mid X)$ for $X = (1,0,1)$.
> Numerators: $0.4(0.144) = 0.0576$ and $0.6(0.024) = 0.0144$.
> $\frac{0.0576}{0.072} = \mathbf{0.80}$ ✅ **Must normalise.**

**Q19.** *(PYQ [A·164])* "Gaussian Naive Bayes is a discriminative model." T/F?
> **FALSE.** NB is always **generative**.

**Q20.** *(PYQ [F·124])* What is NB's decision boundary?
> $\{x : P(Y{=}1\mid X) = P(Y{=}0\mid X)\}$ — where they **tie**. Equivalently, where
> the two (prior × product) numerators are equal.

**Q21.** *(PYQ [G·Q4])* Why is Gaussian NB matched to "non-linear/curved"?
> Because with a **separate variance per class**, the log-odds contain $x^2$ terms ⇒ a
> **quadratic** boundary. (With shared variance it would be linear.)

**Q22.** Why does one zero probability destroy a class's entire score?
> The score is a **product**. Multiplying by 0 gives 0, regardless of how large the
> other factors are.

**Q23.** How is Laplace smoothing related to Week 4?
> It is exactly **MAP estimation with a Beta(2,2) prior** on each Bernoulli parameter.

**Q24.** *(PYQ [G·Q12])* Why is the answer 0.5 and not $\frac{1+1}{3+2} = 0.4$?
> Because the question describes adding **one** synthetic sample to class 1 (not the
> generic add-1-and-add-1 to the same class). New count $=2$, new class size $=4$ ⇒ 0.5.
> **Follow the stated augmentation, not the generic formula.**

**Q25.** Why is NB still accurate despite a false independence assumption?
> Classification needs only the **ranking** of the scores to be correct, not their
> absolute values. Correlations tend to distort all classes' scores in similar
> directions, leaving the argmax intact.

---

### LEVEL 4 — HARD (5)

**Q26.** Prove that Naive Bayes with binary features has a **linear** decision boundary.
> $$\log\frac{P(y{=}1\mid x)}{P(y{=}0\mid x)} = \log\frac{P(y{=}1)}{P(y{=}0)} + \sum_i\left[x_i\log\frac{p_i^1}{p_i^0} + (1-x_i)\log\frac{1-p_i^1}{1-p_i^0}\right]$$
> Collect terms: $= c_0 + \sum_i x_i c_i$ where $c_i = \log\frac{p_i^1(1-p_i^0)}{p_i^0(1-p_i^1)}$.
> This is **affine in $x$** ⇒ the boundary (log-odds = 0) is a **hyperplane**. ∎

**Q27.** Show that Gaussian NB with **shared** variance also gives a linear boundary.
> The log-likelihood ratio contains $-\frac{(x-\mu_1)^2}{2\sigma^2} + \frac{(x-\mu_0)^2}{2\sigma^2}$.
> The $x^2$ terms **cancel** (same $\sigma^2$), leaving a term linear in $x$. ⇒ linear.
> With **different** $\sigma_y^2$, the $x^2$ terms don't cancel ⇒ **quadratic**. ∎

**Q28.** *(PYQ [B·164/165/166])* Build the full table for the 8-column dataset and answer all three parts.
> Table in §6. $c+d = \mathbf{1.25}$; $a+c+e = \mathbf{1.5}$; predicted label for $[0,1,0]$ = $\mathbf{0}$ ✅

**Q29.** Derive the parameter count for the full joint (no CI) from first principles.
> Per class, the joint over $d$ binary features has $2^d$ possible outcomes. Their
> probabilities must sum to 1, so $2^d - 1$ are free. With $K$ classes that's
> $K(2^d-1)$. Plus $K-1$ for the priors. Total $= (K-1) + K(2^d - 1)$. ∎

**Q30.** Can NB classify XOR correctly? Explain.
> **No.** In XOR, $P(x_1{=}1\mid y) = P(x_2{=}1\mid y) = 0.5$ for **both** classes — the
> marginals carry **zero** information. All the signal is in the *interaction*, which NB
> cannot represent. NB would predict the majority class for every input.

---

### LEVEL 5 — MIXED (10)

**Q31.** Connect MLE (W4) → Naive Bayes (W8).
> Every NB parameter is an MLE: the priors are the categorical MLE $n_y/n$; the
> $\hat p_i^y$ are Bernoulli MLEs $k/n$. **NB is "MLE applied $Kd$ times".**

**Q32.** Connect MAP (W4) → Laplace smoothing (W8).
> Smoothing $\frac{k+1}{n+2}$ is the MAP estimate under a Beta(2,2) prior. Regularisation
> of probabilities, exactly parallel to Ridge's regularisation of weights.

**Q33.** MSQ: which are generative?
> ✅ Naive Bayes · ✅ GMM · ✅ LDA · ❌ Logistic Regression · ❌ Decision Tree · ❌ SVM

**Q34.** Compare NB and KNN on storage and prediction cost.
> **NB:** stores $O(Kd)$ parameters; predicts in $O(Kd)$. **KNN:** stores $O(nd)$ (the
> whole dataset); predicts in $O(nd)$. NB is dramatically cheaper at test time.

**Q35.** Compare NB and Decision Tree on feature interactions.
> **Tree:** captures interactions naturally (a split on $f_1$ then $f_2$ *is* an
> interaction). **NB:** cannot — it treats every feature independently.

**Q36.** *(PYQ [B·146])* Can NB achieve zero training error on any binary problem in $\mathbb{R}^2$?
> **No.** It has a restricted (linear or quadratic) boundary and cannot memorise
> arbitrary data. Only decision trees and 1-NN can.

**Q37.** MSQ: which statements about NB are TRUE?
> ✅ it's generative · ✅ it assumes conditional independence · ✅ its parameters are MLEs
> ✅ smoothing prevents zero probabilities · ❌ it's discriminative · ❌ it captures
> feature interactions · ❌ it always outperforms logistic regression

**Q38.** A dataset has 2 perfectly correlated (identical) features. What goes wrong in NB?
> That evidence is **counted twice**, making the posterior over-confident. The argmax is
> often still right, but the probabilities are badly calibrated.

**Q39.** Why is NB better than logistic regression with very little data?
> NB has far fewer effective degrees of freedom (its strong assumption acts as heavy
> regularisation), so it converges to its asymptotic error much faster and overfits less.

**Q40.** Exam value of this volume?
> **22 PYQ questions / ~62 marks / present in 8 of 8 papers.** The single highest-yield
> chapter in the syllabus. **You should be scoring 100% here.**

---

## 23. PREDICTED IITM QUESTIONS — WEEK 8

| # | Prediction | Difficulty | Confidence | Related PYQ |
|---|---|---|---|---|
| 1 | NB prediction from a binary feature table | ⭐⭐⭐ | **95%** | [B·166], [D·121], [F·119] |
| 2 | Parameter counting ($(K-1)+Kd$ or a variant) | ⭐⭐ | **88%** | [B·167/168], [D·114], [G·Q13] |
| 3 | Compute a specific $\hat p_i^y$ from a data matrix | ⭐⭐ | **75%** | [C·194/195], [B·164/165] |
| 4 | $P(f_i = 0\mid y) = 1 - p$ | ⭐ | **60%** | [E·116] |
| 5 | Gaussian NB prediction | ⭐⭐⭐⭐ | **60%** | [A·169] |
| 6 | Purpose / effect of Laplace smoothing | ⭐⭐ | **55%** | [D·116], [G·Q12] |
| 7 | Generative vs discriminative MSQ | ⭐⭐ | **50%** | [A·164] |
| 8 | Posterior with normalisation (spam-filter style) | ⭐⭐⭐⭐ | **50%** | [F·122] |
| 9 | MLE of class priors | ⭐ | **50%** | [F·118] |
| 10 | Decision boundary of NB (where they tie) | ⭐⭐⭐ | **45%** | [F·124] |
| 11 | Gaussian likelihood value $P(x\mid y)$ (no prior) | ⭐⭐⭐ | **45%** | [A·168] |
| 12 | Parameter count with a Gaussian + shared variance | ⭐⭐⭐⭐ | **40%** | [E·120] |
| 13 | Joint probability $P(X, Y{=}1)$ | ⭐⭐⭐ | **45%** | [G·Q11] |

**Expected marks from this volume: 12–18 out of 40. The highest single-chapter yield.**

---

## 24. VOLUME 9 QUALITY AUDIT

| Requirement | ✓ |
|---|---|
| Why · the parameter explosion · analogies | §1–3 |
| **Master classification rule + 5-step procedure** | §4 |
| **Parameter-counting master formula (verified 6/6 vs keys)** | §5 |
| **The table method — 9 PYQs fully worked** | §6 |
| **Gaussian NB + memorised constants + [A·168]/[A·169]** | §7 |
| **Laplace smoothing + the MAP connection** | §8 |
| Decision boundary + its geometry (linear vs quadratic) | §9 |
| Generative vs discriminative + NB vs LogReg | §10 |
| **Posterior normalisation + the "which is asked" table** | §11 |
| Flowchart | §12 |
| Assumptions · limitations · edge cases | §13 |
| Memory tricks (9) | §14 |
| Connections (MLE, MAP, GMM, Ridge, DT, KNN) | §15 |
| Interview insights | §16 |
| IITM wording · recognition rules | §17 |
| Common mistakes (14) | §18 |
| Shortcuts (10, with time saved) | §19 |
| One-page summary + formula sheet | §20–21 |
| Practice L1–L5 (40 Qs, PYQ-linked) | §22 |
| Predicted questions with confidence | §23 |

---

**→ Continue to VOLUME 10: Complete Practice Questions**
