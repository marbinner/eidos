# The idea

A network of two linear layers sends an input $x$ to $y = W_1W_2x$: $W_2$ acts first and $W_1$ second, so the whole network is one matrix, the product $P = W_1W_2$. Fitted to a target matrix $A$ by gradient descent from a small start, it learns the target's parts one at a time, the largest first, with pauses between them, if their sizes differ enough. The scene shows why. It helps to know singular values and gradient descent.

# The mathematics

## The loss and its modes

For inputs of unit covariance, half the mean squared error is

$$ L = \tfrac12 \|W_1W_2 - A\|^2 $$

half the sum of the squared differences of the entries. Write the target by its singular values $s_1 \ge s_2 \ge \dots$:

$$ A = \sum_k s_k\, u_k v_k^\top $$

with unit vectors $u_k$ at right angles to each other, and $v_k$ likewise. Each term is a mode. How much of mode $k$ the product holds, its strength, is $u_k^\top P v_k$.

## Each mode is a pair of numbers

Suppose the start is lined up with the modes: mode $k$ goes in through $W_2$ with weight $b_k$ and out through $W_1$ with $a_k$. Then $P = \sum_k a_k b_k\, u_k v_k^\top$, and because the modes are at right angles the loss splits:

$$ L = \tfrac12 \sum_k (a_k b_k - s_k)^2 $$

Each mode is the two-weight problem of the scene on $y = w_1w_2x$, with slope $s_k$, and the modes never mix. For a balanced pair ($a_k = b_k$) gradient flow gives the product $p$ the rate $\dot p = 2p(s_k - p)$, so it follows a logistic curve, half way at

$$ t_{1/2} = \frac{\ln(s_k/p_0 - 1)}{2 s_k} $$

where $p_0$ is where it starts. Example: from $p_0 = 10^{-6}$, a mode with $s_k = 3$ is half learned at $t = \ln(2\,999\,999)/6 \approx 2.49$, and one with $s_k = 0.3$ only at about $21.0$. A $p_0$ a hundred times smaller adds only about $\ln(100)/(2s_k)$ when $p_0$ is small. From other starts the modes can mix.

## Pauses at saddles

The map that holds the first $k$ modes exactly and none of the rest is $A_k = \sum_{j \le k} s_j u_j v_j^\top$, the best map of rank $k$. Lined-up weights whose product is $A_k$, with every other pair at $(0, 0)$, are a point where the gradient is 0, with the loss

$$ \tfrac12 \sum_{j > k} s_j^2 $$

If $k<h$ and $s_{k+1}>0$, it is no minimum: mode $k+1$'s pair sits at $(0, 0)$, a saddle, where the loss falls away in one direction. A run from a small start leaves it slowly: the loss comes down in stairs. With a hidden width $h$ below the number of modes, the product's rank is at most $h$, and from a random start the flow tends to $A_h$ if $s_h>s_{h+1}$.

## What the flow keeps, and what a step costs

The flow keeps the imbalance $D = W_1^\top W_1 - W_2W_2^\top$: with $G = P - A$, both its parts change at the rate $-W_1^\top G W_2^\top - W_2 G^\top W_1$, which cancels. A step of length $\eta$ changes $D$ by $\eta^2(W_2G^\top GW_2^\top - W_1^\top GG^\top W_1)$.

At zero loss the sharpness $S$, the largest curvature of $L$, is $\sigma_1(W_1)^2 + \sigma_1(W_2)^2$. Since $\sigma_1(W_1)\sigma_1(W_2) \ge s_1$,

$$ S \ge 2 s_1 $$

Descent can rest only where $\eta S \le 2$, so with $\eta > 1/s_1$ no point of zero loss can hold it.

From noisy data with a teacher of low rank, the loss is least at the least-squares fit, whose small singular values, if the teacher's are large, come from the noise: those switch on last.

# In the picture

- The main chart: the singular values $\sigma_k(P)$ against time $t$, descent in cyan, flow dashed white, the levels $s_k$ in green, each mode's pair in grey.
- "loss": the stairs, with dashed levels $\tfrac12\sum_{j>k} s_j^2$ and pale green distances $\tfrac12\|P - A_k\|^2$.
- "matrices": $W_1$, $W_2$, $P$, $A_k$ and $A$ as coloured cells.
- "sharpness": $S$ in orange against $2/\eta$ in yellow; "kept": the change in $D$; "from data": the loss on fresh samples, red.

> Try first "one singular value after another".

see: prod1, prod2, lowrank, eos
