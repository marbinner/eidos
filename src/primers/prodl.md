# The idea

The scene on two weights has the network $y=w_1w_2x$. Here the input passes through $L$ numbers in a row, $y=w_1w_2\cdots w_L\,x$, with $w_L$ acting first. The loss still depends only on the product, so every depth can fit the same line; depth changes how long a small start waits, how it rises, and where a step of descent can rest. It builds on the scene on two weights: the floor, the two ways down, and what the flow keeps.

# The mathematics

## The loss and what the flow keeps

Half the mean squared error is

$$ \ell(w) = \tfrac12 c\,(w_1 w_2 \cdots w_L - a)^2 + \text{const} $$

with $a$ the least-squares slope and $c$ the mean of $x^2$; the loss is $\ell$ here because $L$ counts the weights. With $p=w_1\cdots w_L$ and $r=p-a$, the gradient's entry $i$ is $c\,r\prod_{j\ne i}w_j$. Under the flow every $w_i^2$ then changes at the same rate, $-2c\,r\,p$, so every difference $w_i^2-w_j^2$ is kept. One step of descent, of length $\eta$, multiplies it by

$$ 1 - \eta^2 c^2 r^2 \prod_{k \ne i, j} w_k^2 $$

which for two weights is the familiar $1-\eta^2c^2r^2$.

## The wait and the rise

Start balanced: every $|w_i|$ the same, with the product on the slope's side. The differences stay 0, so the start stays balanced, and for $a>0$ and $p>0$ the flow moves the product by a law of its own:

$$ \dot p = L c\, p^{2 - 2/L}\,(a - p) $$

One layer gives $\dot p=c(a-p)$: no wait at all. Two give the logistic curve: from a product $p_0<a/2$ it is half-way, at $a/2$, at $t=\ln(a/p_0-1)/(2ca)$, a wait that grows like the logarithm of $1/p_0$. From three layers on the exponent $2-2/L$ is above 1 and the product creeps near 0: for a small start of size $w_0$ (so $p_0=w_0^L$) the half-way time is

$$ \frac{w_0^{-(L-2)}}{(L-2)\,c\,a} $$

plus a part that tends to a constant as $w_0$ shrinks. Once the start is small, each tenfold smaller $w_0$ multiplies the wait by about $10^{L-2}$. A worked example, with $a=c=1$ and four layers: $w_0=0.3$ gives $1/(2\times0.09)=5.56$ (exactly, 5.24); $w_0=0.03$ gives 556 (exactly, 555). The rise from $a/10$ to $9a/10$ has no memory of a balanced start below $a/10$, and for $a=c=1$ it is 2.20 for one or two layers, 1.80 for four and 1.20 for eight: the deeper row waits longer, then rises faster.

## The origin and the floor

For two layers (and $a\ne0$) the origin is a saddle, with curvatures $\pm c|a|$. For three or more, every first and second derivative of the loss is 0 there, and the gradient is 0 wherever two weights are 0: the ground near the origin is flat.

The floor, where $p=a$, is a surface of dimension $L-1$. On it (for $a\ne0$) the loss curves in one direction only, with sharpness

$$ S = c\,a^2 \sum_i \frac{1}{w_i^2} $$

least where every $|w_i|=|a|^{1/L}$, where $S=Lc\,|a|^{2-2/L}$. Descent can rest only where $\eta S\le2$, so no point of the floor can hold a step longer than $2/(Lc\,|a|^{2-2/L})$. For $|a|>1/2$ that limit falls with every layer added.

## Rows of matrices

For $y=W_1W_2\cdots W_Lx$ fitted to a map $A$ with modes $s_1>s_2>s_3$ (inputs of unit covariance), a start lined up with the modes lets each mode move as a row of $L$ numbers with slope $s_k$. From a small balanced start the waits then go about like $1/s_k$ for three layers or more. In the scene's example the flow has four layers with $w_0=0.3$ and $s=3,1.5,0.75$ half-way at 1.80, 3.54 and 6.92; two layers at 0.58, 0.92 and 1.33.

# In the picture

- The square: a slice of the weights, $w_1$ across and every other weight equal to $v$, drawn at height $\sqrt{L-1}\,v$ so that lengths are true. Level lines in grey, the floor in orange (brighter where sharper), yellow where $\eta S\le2$, the curve the flow keeps in purple.
- Cyan: descent, a dot at each step. White, dashed: the flow. Under the square, every weight as a bar.
- The lenses: charts over time, every depth side by side, the steps that settle at each depth, three modes of a map.

> Try first "two layers against four", then "each weight ten times smaller".

see: prod1, prodn, eostoy, gradflow
