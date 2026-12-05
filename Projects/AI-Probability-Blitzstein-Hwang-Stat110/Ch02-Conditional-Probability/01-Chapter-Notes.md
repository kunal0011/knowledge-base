# Chapter 2: Conditional Probability

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 2  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch02_conditional.py](ch02_conditional.py)

---

## 2.1 Conditioning Is the Soul of Statistics

### Beginner's Intuition: Updating Your Universe
When you learn that an event $B$ has occurred, everything outside $B$ is **impossible**. Your sample space shrinks from $S$ down to $B$, and we re-normalize probabilities so $P(B \mid B) = 1$:

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} \quad (\text{for } P(B) > 0)
$$

Blitzstein & Hwang's **Golden Mantra:** *"Conditioning is the soul of statistics"* — **all** probabilities are conditional on what you know!

---

## 2.2 Bayes' Rule & The Law of Total Probability (LOTP)

Rearranging $P(A \cap B) = P(A \mid B)P(B) = P(B \mid A)P(A)$ gives **Bayes' Rule**:

$$
P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}
$$

Often $P(B)$ isn't given directly — you compute it by splitting the universe into disjoint cases $A_1, \dots, A_k$ (**Law of Total Probability**):

$$
P(B) = \sum_{i=1}^k P(B \mid A_i) P(A_i)
$$

### Odds Form of Bayes' Rule (Intuition Boost!)
Define $\operatorname{Odds}(A) = \frac{P(A)}{P(A^c)}$. Then:

$$
\underbrace{\frac{P(A \mid B)}{P(A^c \mid B)}}_{\text{Posterior Odds}} = \underbrace{\frac{P(B \mid A)}{P(B \mid A^c)}}_{\text{Likelihood Ratio}} \times \underbrace{\frac{P(A)}{P(A^c)}}_{\text{Prior Odds}}
$$

---

## 2.3 Classic Traps: Prosecutor's Fallacy, Monty Hall & Simpson's Paradox

1. **Confusion of the Inverse (Prosecutor's Fallacy):** Confusing $P(A \mid B)$ with $P(B \mid A)$! Example: $P(\text{positive test} \mid \text{disease}) = 0.99$ does **not** mean $P(\text{disease} \mid \text{positive test}) = 0.99$ when the disease is rare (base rate matters!).
2. **Monty Hall Problem:** You pick Door 1 (1/3 chance of car). Host (who *knows* where the car is and *must* open a goat door) opens Door 3. Should you switch to Door 2? **Yes — switching wins with probability $2/3$!** Why? Because Door 1 only had $1/3$ chance; the remaining $2/3$ probability collapses onto Door 2 when Monty eliminates Door 3!
3. **Simpson's Paradox:** A trend can appear in **every** subgroup (e.g., Treatment A beats B for small stones *and* for large stones), yet reverse when aggregated, because a confounding variable (severity) skews group sizes!

---

## 2.4 Independence vs. Conditional Independence

- **Independent Events:** $P(A \cap B) = P(A)P(B)$ (equivalently, $P(A \mid B) = P(A)$ — knowing $B$ tells you nothing about $A$).
- **Pairwise vs. Mutual Independence:** Three events can be pairwise independent ($A \perp B$, $B \perp C$, $A \perp C$) yet **not** mutually independent! (Example: two fair coin flips $H_1, H_2$, and *"both flips match"* — any two are independent, but knowing any two determines the third!)
- **Independence $\neq$ Conditional Independence:**
  - Two independent events can become **dependent** given a common effect (e.g., two fair coins $X_1, X_2$ are independent, but given $X_1 + X_2 = 1$, they are perfectly dependent!).
  - Two dependent events can become **conditionally independent** given a common cause (e.g., wet grass and umbrella usage are dependent, but conditionally independent given *"it is raining"*).

---

## 2.5 Step-by-Step "Trivial" Details Explained

- **Why does $P(A \mid B)$ divide by $P(B)$?**
  Once you know $B$ happened, the outcomes outside $B$ have $0$ chance. If we didn't divide by $P(B)$, the probabilities inside $B$ would only sum to $P(B) < 1$ instead of $1$. Dividing every remaining outcome's probability by $P(B)$ re-scales the total probability of $B$ back to $1$.
- **Why isn't Monty Hall 50/50? (Full 3-Case Table):**
  Suppose you always pick Door 1, and you **switch**:
  - Case 1 (prob $1/3$): Car is behind Door 1 $\to$ Monty opens Door 2 or 3 $\to$ you switch $\to$ **Lose**.
  - Case 2 (prob $1/3$): Car is behind Door 2 $\to$ Monty *must* open Door 3 $\to$ you switch to Door 2 $\to$ **Win!**
  - Case 3 (prob $1/3$): Car is behind Door 3 $\to$ Monty *must* open Door 2 $\to$ you switch to Door 3 $\to$ **Win!**
  Switching wins in **2 out of 3** equally likely cases ($2/3$)!
- **Why does $P(A \cap B) = P(A)P(B)$ match $P(A \mid B) = P(A)$?**
  Substitute $P(A \cap B) = P(A \mid B)P(B)$ into $P(A \cap B) = P(A)P(B)$ and cancel $P(B)$ (when $P(B) > 0$): you get $P(A \mid B) = P(A)$ — learning $B$ didn't change $A$'s probability at all!
