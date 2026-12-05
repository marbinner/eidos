# The idea

Some entries of a matrix are known and the rest, the gaps, are not. Two linear layers, $P = W_1W_2$, are fitted to the known entries alone, so the loss says nothing about the gaps: what the network puts there comes from how it learns. The scene compares it with three other fills. It helps to know singular values, gradient descent, and the scene on two layers of any size.

# The mathematics

## The loss and the fills

With $A$ the matrix and the sum over the seen entries only,

$$ L = \tfrac12 \sum_{(i,j)\ \text{seen}} (P_{ij} - A_{ij})^2 $$

Let $G$ be the misses $P_{ij} - A_{ij}$ on the seen entries, with 0 in the gaps. The gradients are $GW_2^\top$ for $W_1$ and $W_1^\top G$ for $W_2$, and gradient flow keeps $W_1^\top W_1 - W_2W_2^\top$, as when every entry is seen. Every matrix that agrees with the seen entries, a fill, has loss 0, and the loss cannot choose among them.

## Three fills to compare

- Zeros in the gaps: the fill whose entries have the least sum of squares.
- The least sum of singular values, $\sum_k \sigma_k$.
- The lowest rank. A matrix of rank $r$ has $r(m + n - r)$ free numbers, so fewer seen entries cannot pin one down, and neither can a row with nothing seen in it.

For a $2 \times 2$ with one gap, $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$ with $d$ unknown, all three are in closed form. Rank 1 needs $ad - bc = 0$, so $d = bc/a$ (if $a \ne 0$). For a $2 \times 2$, $(\sigma_1 + \sigma_2)^2$ is the sum of the squared entries plus $2|ad - bc|$; for $a \ne 0$ it is least at $bc/a$ brought into $[-|a|, |a|]$. Example, $a = 1$, $b = 2$, $c = -1$: zeros gives $d = 0$, the least sum $d = -1$, rank 1 $d = -2$. Their sums of singular values are $\sqrt{10} = 3.16$, $\sqrt 9 = 3$ and $\sqrt{10} = 3.16$: the lowest rank is not the least sum.

## What the start decides

The start with product 0 has $W_2 = 0$ and $W_1 = \alpha Q$, with $Q$ of orthonormal rows when the hidden width is at least the number of rows, so that $W_1W_1^\top = \alpha^2 I$. Its product first moves as

$$ \dot P = -\alpha^2 G $$

which is 0 in every gap. In the example the flow from $\alpha = 3$ ends at $d = -0.015$, near zeros.

From a small start the product, at first of the order of $\alpha^2$, grows fastest along the largest singular direction of the seen entries (zeros in the gaps), like $e^{2\sigma_1 t}$ with $\sigma_1$ its singular value. In the example the flow from $\alpha = 0.001$ ends at $d = -1.9955$, near the fill of rank 1. The price is time: there, for starts from $10^{-4}$ down, each tenfold smaller start takes about $\ln(10)/\sigma_1$ longer to fit.

This is what the runs show, not a law: a small start ends near the fill of lowest rank on some patterns and not on others, more often with more entries seen and with a smaller start; and a hidden layer narrow enough to force the rank can find it from a large start too.

# In the picture

- The matrix: a seen cell framed, with its number; a gap in strips, the flow's value (white), descent's (cyan) and the truth's (green).
- Under it, the gaps against time; with one gap, zeros (grey), the least sum (sand) and the fill of rank 1 (green) as levels, and faintly the flows from other sizes $\alpha$.
- The lenses: the map in the plane, charts over the same time, the start as a dial, and how many entries are enough.

> Try first "one gap: a small start", then "the start as a dial".

see: prodn, proddiag, lowrank
