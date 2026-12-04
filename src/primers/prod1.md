# The idea

A network can hardly be smaller than this: an input $x$, multiplied by a weight $w_2$ and then by a weight $w_1$, so that $y = w_1 w_2 x$. Fitted to points by least squares it learns a slope, and many pairs of weights give the same one. The scene follows two ways of learning from the same start, gradient descent and gradient flow: where each ends, how long it takes, and what it keeps on the way. You need the gradient, and a line fitted by least squares.

# The mathematics

## The loss and its floor

Half the mean squared error of the line of slope $w_1 w_2$ is

$$ L(w_1, w_2) = \tfrac12 c\,(w_1 w_2 - a)^2 + \text{const} $$

where $a$ is the least-squares slope, $c$ the mean of $x^2$, and the constant does not depend on the weights. Every point of the curve $w_1 w_2 = a$, the floor, fits best. With $r = w_1 w_2 - a$ the gradient is $\nabla L = c\,r\,(w_2, w_1)$: it is 0 at the origin too, a saddle when $a \ne 0$.

## Two ways down

Gradient descent takes steps $w \to w - \eta \nabla L$. Gradient flow is the path those steps trace as $\eta$ shrinks to nothing, $\dot w = -\nabla L$; step $k$ of descent is set beside the flow at time $t = k\eta$.

In $u = w_1 + w_2$ and $v = w_1 - w_2$ the flow is $\dot u = -c r u$ and $\dot v = c r v$, so $uv = w_1^2 - w_2^2$, the imbalance, never changes. The flow runs along a hyperbola to the point of the floor on it, coming ever closer without arriving (or, from the line $w_1 = -w_2$ when $a > 0$, into the saddle). One step multiplies $u$ by $1 - \eta c r$ and $v$ by $1 + \eta c r$:

$$ w_1^2 - w_2^2 \;\to\; (1 - \eta^2 c^2 r^2)\,(w_1^2 - w_2^2) $$

While $|\eta c r| < \sqrt 2$ the factor lies between $-1$ and 1: the imbalance never grows.

## The slow start

Near the saddle $r$ is nearly $-a$, and for $a > 0$ the flow makes $u$ grow like $e^{cat}$ while $v$ dies away: a small start waits, then learns quickly. From a balanced start, $w_1 = w_2$ with product $p_0$ below $a/2$, the product rises along the logistic curve

$$ w_1 w_2 = \frac{a}{1 + (a/p_0 - 1)\,e^{-2cat}} $$

and is half-way, at $a/2$, when $t = \ln(a/p_0 - 1)/(2ca)$. With $a = c = 1$ and $p_0 = 0.01$ that is $\ln(99)/2 = 2.30$; with $p_0 = 10^{-5}$, $\ln(99\,999)/2 = 5.76$: a thousand times smaller, and only $3.46$ later. A lopsided start, one weight large, has no such wait: the small weight moves nearly alone.

## Which point of the floor

On the floor the sharpness, the largest second derivative of $L$, is

$$ S = c\,(w_1^2 + w_2^2) = c\sqrt{(w_1^2 - w_2^2)^2 + 4a^2} $$

least, $2c|a|$, where $|w_1| = |w_2|$. So the flow lands somewhere flat from a balanced start (unless it goes into the saddle) and somewhere sharp from a lopsided one. Near the floor each step of descent multiplies the distance across it by about $1 - \eta S$, so descent can rest only where $\eta S \le 2$. If no step lets the imbalance grow, it lands no sharper than the flow; a step too long for where the flow lands sends it elsewhere, and the scene measures where.

# In the picture

- The plane of the weights: the floor in orange, brighter where sharper; in yellow, where $\eta S \le 2$; at the saddle, arrows along the way out and the way in.
- Cyan: descent, a dot at each step. White, dashed: the flow. Purple, dashed: the hyperbola the flow keeps to.
- The data: the points, the slope $a$ in green, the lines of slope $w_1 w_2$.
- The lenses: the product and the loss over time, the weights, the imbalance, the sharpness against $2/\eta$, where every start ends, how long starts of each size take.

> Try first "a small balanced start", then "a lopsided start" with the same product.

see: descent, stepsize, eostoy, prod2
