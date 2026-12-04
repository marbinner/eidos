# The idea

Two matrices in a row make a map of the plane: an input point $x$ goes through $W_2$ first and $W_1$ second, $y = W_1 W_2 x$. Training adjusts both so that their product $P = W_1 W_2$ nears a target map $A$. From a small start they learn $A$'s strongest direction first and the weaker one later, each as a pair of numbers $w_1 w_2$ learns a slope. The scene follows gradient descent and gradient flow. It helps to know singular values.

# The mathematics

## The target's modes

Every map of the plane can be written as

$$ A = s_1 u_1 v_1^\top + s_2 u_2 v_2^\top $$

with unit input directions $v_1 \perp v_2$, unit output directions $u_1 \perp u_2$, and singular values $s_1 \ge s_2 \ge 0$. It sends $v_k$ to $s_k u_k$: the circle of unit inputs becomes an ellipse with half-axes $s_1 u_1$ and $s_2 u_2$. Each $(u_k, s_k, v_k)$ is a mode; how much of mode $k$ a map $P$ holds is its strength, $u_k^\top P v_k$.

## The loss and the two rules

With inputs of unit covariance and outputs $y = Ax$, the mean squared error is the squared distance between the maps, entry by entry; the loss is half of it:

$$ L = \tfrac12 \|W_1 W_2 - A\|^2 $$

With $G = P - A$, the slopes are $G W_2^\top$ for $W_1$ and $W_1^\top G$ for $W_2$. Gradient descent takes steps $W \to W - \eta \nabla L$; gradient flow follows $\dot W = -\nabla L$, the path those steps trace as $\eta$ shrinks to nothing. Step $k$ sits at time $t = k\eta$.

## Each mode is a pair of numbers

Suppose hidden unit $k$ alone carries mode $k$, $a_k$ of it in $W_1$ and $b_k$ in $W_2$: a start lined up with the target. Then $P = a_1 b_1 u_1 v_1^\top + a_2 b_2 u_2 v_2^\top$, and the loss splits into

$$ L = \tfrac12 (a_1 b_1 - s_1)^2 + \tfrac12 (a_2 b_2 - s_2)^2 $$

two copies of the scene with two numbers, slopes $s_1$ and $s_2$. Under the flow a balanced pair ($a_k = b_k$) from the product $p_0$ follows

$$ p(t) = \frac{s}{1 + (s/p_0 - 1)\, e^{-2st}} $$

and from a small $p_0$ is half-way at $t = \ln(s/p_0 - 1)/(2s)$: the larger $s$, the sooner. For $s_1 = 2$, $s_2 = 0.6$ and $p_0 = 0.0001$, that is $\ln 19\,999/4 \approx 2.48$ and $\ln 5\,999/1.2 \approx 7.25$. A small start out of line behaves nearly the same: its growing part is balanced, with the target's directions, though modes may share hidden units; the rest dies away if $s_2 > 0$.

## Pauses, and what the flow keeps

Lined-up weights holding the first mode and none of the second have zero gradient and loss $\tfrac12 s_2^2$. With two hidden units (and $s_2 > 0$) each is a saddle, with one direction downhill, where a small start rests between its two rises. With one hidden unit the product has rank 1, and (if $s_1 > s_2$) the flow ends there.

Under the flow the imbalance

$$ D = W_1^\top W_1 - W_2 W_2^\top $$

stays fixed: both terms change at the same rate, $-W_1^\top G W_2^\top - W_2 G^\top W_1$. A step of descent changes it by $\eta^2 (W_2 G^\top G W_2^\top - W_1^\top G G^\top W_1)$.

## How sharp the end is

The sharpness $S$ is the largest second derivative of the loss. Where $P = A$, $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2$, the layers' largest singular values squared. As $s_1 = \sigma_1(W_1 W_2) \le \sigma_1(W_1)\,\sigma_1(W_2)$, this is at least $2 s_1$, reached when the layers share the first mode evenly. Descent can settle only where $\eta S \le 2$: with a step longer than $1/s_1$, no point of zero loss will do.

# In the picture

- Grey: the circle of inputs. Green: $A$'s ellipse, half-axes $Av_1$ and $Av_2$.
- Cyan: descent's $P$ at the moment shown; dashed white: the flow's; dots: where $v_1$ and $v_2$ go.
- The lenses follow the strengths, layers, pairs, loss, $S$ against $2/\eta$ (yellow) and $D$ over time.

> Try first "one direction, then the other": the ellipse grows into a needle along $u_1$, and only later widens along $u_2$.

see: prod1, svd, prodn, eostoy
