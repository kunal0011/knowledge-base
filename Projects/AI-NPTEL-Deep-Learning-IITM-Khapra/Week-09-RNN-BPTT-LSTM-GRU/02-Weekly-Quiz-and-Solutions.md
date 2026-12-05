# Week 09: Weekly Quiz & Detailed Solutions

> **Topic:** RNNs, BPTT, Vanishing/Exploding Gradients, LSTM, GRU  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Why do **LSTMs** mitigate the vanishing gradient problem far better than vanilla $\tanh$ RNNs?
- (A) Because LSTMs do not use backpropagation.
- (B) Because the LSTM cell state update $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$ is additive, allowing gradients $\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \mathbf{f}_t$ to flow across many steps without repeated multiplication by $W_{hh}$ and $\tanh'$.
- (C) Because LSTMs use ReLU instead of sigmoid for all gates.
- (D) Because LSTMs process all time steps in parallel.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In a vanilla RNN, $\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \text{diag}(1 - \mathbf{h}_t^2) W_{hh}$, so gradients shrink exponentially if $\sigma_{\max}(W_{hh}) < 1$. In an LSTM, the cell state $\mathbf{c}_t$ updates additively: $\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} \approx \text{diag}(\mathbf{f}_t)$ (ignoring indirect paths through $\mathbf{h}_{t-1}$). When the forget gate $\mathbf{f}_t \approx \mathbf{1}$, gradients pass across hundreds of steps virtually unimpeded.

</details>

---

### Question 2 (Numerical)
A 1-layer **LSTM** takes input dimension $d = 50$ and has hidden state dimension $h = 100$. How many total trainable parameters does it have (assuming PyTorch's single bias per gate, i.e. $4h(h + d + 1)$)?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`60,400`**

**Step-by-Step Explanation:**
An LSTM has 4 gates/candidates ($f, i, c, o$), each with a weight matrix of size $h \times (h + d)$ and bias of size $h$:

$$
\text{Params} = 4 \times h(h + d + 1) = 4 \times 100 \times (100 + 50 + 1) = 400 \times 151 = 60,400
$$

*(Note: PyTorch `nn.LSTM` actually stores two bias vectors `bias_ih` and `bias_hh` per gate for cuDNN compatibility, which adds $4h = 400$ redundant bias parameters, giving $60,800$ in `nn.LSTM`; mathematically only $4h$ biases are needed.)*

</details>

---

### Question 3 (Numerical)
During BPTT, the gradient norm is $\|\mathbf{g}\|_2 = 15.0$, and gradient clipping is applied with threshold $\tau = 3.0$. By what factor is $\mathbf{g}$ scaled, and what is the new norm $\|\tilde{\mathbf{g}}\|_2$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **Factor = `0.2`, new norm = `3.0`**

**Step-by-Step Explanation:**
Since $\|\mathbf{g}\|_2 = 15.0 > \tau = 3.0$, we multiply $\mathbf{g}$ by $\frac{\tau}{\|\mathbf{g}\|_2} = \frac{3.0}{15.0} = 0.2$. The new norm is $\|\tilde{\mathbf{g}}\|_2 = 0.2 \times 15.0 = 3.0$, preserving the exact gradient direction.

</details>

---

### Question 4
In an **LSTM**, why is it standard practice (Jozefowicz et al., 2015) to initialize the **forget gate bias** $\mathbf{b}_f$ to $+1.0$ (or $+2.0$) rather than $0$?
- (A) To force the network to erase all past memory immediately.
- (B) So that $\mathbf{f}_t = \sigma(\dots + 1) \approx 0.73$ initially, keeping the cell state memory and gradient highway open early in training.
- (C) To prevent the output gate from saturating.
- (D) To reduce the number of parameters by 25%.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
If $\mathbf{b}_f = 0$, then at initialization $\mathbf{f}_t \approx \sigma(0) = 0.5$, so over $T = 20$ steps the cell gradient decays as $0.5^{20} \approx 10^{-6}$, starving long-range credit assignment before learning even starts. Initializing $\mathbf{b}_f = +1$ or $+2$ keeps $\mathbf{f}_t$ close to $1$ initially.

</details>

---

### Question 5
How does a **GRU** differ architecturally from an **LSTM**?
- (A) GRU merges the cell state $\mathbf{c}_t$ and hidden state $\mathbf{h}_t$ into a single state and uses 2 gates (update $\mathbf{z}_t$ and reset $\mathbf{r}_t$) instead of 3 gates + output gate.
- (B) GRU uses $3 \times 3$ convolutions instead of matrix multiplications.
- (C) GRU has more parameters than an LSTM of the same hidden size.
- (D) GRU cannot process variable-length sequences.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
GRU eliminates the separate cell state $\mathbf{c}_t$ and output gate $\mathbf{o}_t$, using an update gate $\mathbf{z}_t$ to convexly interpolate $(1 - \mathbf{z}_t)\odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$ and a reset gate $\mathbf{r}_t$ to gate $\mathbf{h}_{t-1}$ inside $\tilde{\mathbf{h}}_t$. This gives $3h(h+d+1)$ parameters (25% fewer than LSTM).

</details>

---

### Question 6
In a vanilla $\tanh$ RNN, suppose all activations stay near $0$ (so $\tanh'(a_t) \approx 1$) and the recurrent weight matrix $W_{hh}$ has eigenvalues all strictly less than $0.5$. What happens to $\left\|\frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_1}\right\|$ as sequence length $T \to 100$?
- (A) It explodes exponentially.
- (B) It vanishes exponentially toward $0$, making it nearly impossible to learn dependencies between $t=1$ and $t=100$.
- (C) It remains constant at $1.0$.
- (D) It oscillates with constant amplitude.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
By BPTT, $\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_1} \approx W_{hh}^{T-1}$. With spectral radius $< 0.5$, $(0.5)^{99} \approx 1.5 \times 10^{-30}$, completely vanishing the gradient signal from step $T$ back to step $1$.

</details>
