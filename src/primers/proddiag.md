# The idea

With more weights than data points, many settings of the weights fit the data exactly, and training has to pick one. Here each weight is a product of two numbers, $\beta_i = w_{1i} w_{2i}$, as in the scene on two weights in a row. The size of the start decides the pick: a large start finds nearly the shortest exact fit, a small one a fit with fewer weights in use. You need least squares and the gradient.

# The mathematics

## Many exact fits

There are $n$ data points with $d$ inputs each, the rows of the $n \times d$ matrix $X$, and targets $y$. The model is $y = \sum_i \beta_i x_i$, and the loss is half the mean squared error,

$$ L = \frac{1}{2n}\,|X\beta - y|^2 $$

with gradient $g = X^\top (X\beta - y)/n$ in $\beta$. If $n < d$ and the rows of $X$ are independent, every $\beta$ on a flat of dimension $d - n$ fits exactly. Two are named: the shortest, $X^\top (X X^\top)^{-1} y$, and the one of least $\sum_i |\beta_i|$. For the equation $\beta_1 + 0.5\,\beta_2 = 1$ the fits are a line; the shortest is $(0.8, 0.4)$, where a circle about 0 touches it, and the least sum is $(1, 0)$, where the diamond $|\beta_1| + |\beta_2| = 1$ does.

## What the flow keeps

Every run starts at $w_{1i} = \alpha$, $w_{2i} = 0$, so $\beta = 0$ whatever $\alpha$ is. The gradient is $g_i w_{2i}$ for $w_{1i}$ and $g_i w_{1i}$ for $w_{2i}$, so under gradient flow $w_{1i}^2 - w_{2i}^2$ stays $\alpha^2$, for each input. Then $w_{1i}^2 + w_{2i}^2 = \sqrt{\alpha^4 + 4\beta_i^2}$, and

$$ \dot\beta_i = -\sqrt{\alpha^4 + 4\beta_i^2}\; g_i $$

Each weight learns at a speed set by its own size: about $\alpha^2$ while $|\beta_i|$ is far below $\alpha^2$, about $2|\beta_i|$ once far above. From a large start all the speeds are nearly equal: plain regression from 0 on a faster clock, which tends to the shortest fit. From a small start the weights that get ahead grow fastest, like exponentials, and leave the others behind.

## Where it ends

The law says that $\tfrac12 \operatorname{arcsinh}(2\beta_i/\alpha^2)$ changes at the rate $-g_i$, and $g$ is always $X^\top$ times something. So the flow tends to

$$ \beta_i = \frac{\alpha^2}{2} \sinh\big(2 (X^\top \nu)_i\big) $$

for the $\nu$ that makes $X\beta = y$: the exact fit of least $\sum_i q(\beta_i)$, where $q'(b) = \tfrac12 \operatorname{arcsinh}(2b/\alpha^2)$. Where $|b|$ is far below $\alpha^2$, $q(b)$ is about $b^2/(2\alpha^2)$; as $\alpha$ shrinks to nothing it is about $|b| \ln(1/\alpha)$. So the end nears the shortest fit as $\alpha$ grows, the least sum as it shrinks. For the equation above, the flow's end from $\alpha = 3$ is 0.0014 from $(0.8, 0.4)$, and from $\alpha = 0.001$ is $(1.00, 0.0005)$.

A small start is not better: it prefers few weights in use, which can help when the truth behind the data has few. It also costs time.

## Descent

A step of gradient descent multiplies each $w_{1i}^2 - w_{2i}^2$ by $1 - \eta^2 g_i^2$, the most where the gradient is large, so its answer is in general not the flow's. Descent can rest only where $\eta S \le 2$, $S$ the sharpness, the largest second derivative of the loss. At an exact fit $S$ is the largest eigenvalue of $\tfrac1n X \operatorname{diag}(w_{1i}^2 + w_{2i}^2) X^\top$, under the flow at least $\alpha^2$ times that of $\tfrac1n X X^\top$: a large start ends in a sharp place.

# In the picture

- Two weights: the plane of $(\beta_1, \beta_2)$, the fits in green, the shortest fit and its circle in blue, the least sum and its diamond in rose, the flow (white, dashed) and descent (cyan), and the curve of $\sum_i q(\beta_i)$ through the flow's end.
- More weights: bars, the flow's white and descent's cyan, with marks for the truth (green), the shortest fit and the least sum.
- The lenses: the runs over time, and every size of start.

> Try first "one equation, two weights: a large start", then "the same, a small start".

see: prod1, underdet, sensing, prodfill
