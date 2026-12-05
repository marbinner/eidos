# The idea

In the scene on two weights, gradient flow keeps the imbalance $w_1^2 - w_2^2$, and plain gradient descent with a short step nearly keeps it, as each heads for one point of the floor of answers, $w_1 w_2 = a$. Let each step see only a few points, and the steps never stop: they slide along the floor towards its flattest point. You need that scene and the idea of a mini-batch.

# The mathematics

## A noisy step is a plain step on its own problem

The model $y = w_1 w_2 x$ is fitted to $N$ points $(x_i, y_i)$ whose least-squares slope through the origin is $a$. Half the mean squared error over all the points is $\tfrac12 c\,(w_1 w_2 - a)^2$ plus a constant, $c$ the mean of $x^2$. A batch of $B$ different points has its own least-squares slope $a_B$ and mean of $x^2$, $c_B$, and its loss is

$$ L_B = \tfrac12 c_B\,(w_1 w_2 - a_B)^2 + \text{const} $$

So a noisy step is a step of plain descent on $L_B$. The cleanest case is a fresh error: the slope $a + \sigma\xi$, $\xi$ standard normal, and $c_B = c$.

## The imbalance shrinks for ever

A step $w \to w - \eta\nabla L_B$ multiplies the imbalance by an exact factor:

$$ w_1^2 - w_2^2 \;\to\; (1 - \eta^2 c_B^2 r_B^2)\,(w_1^2 - w_2^2), \qquad r_B = w_1 w_2 - a_B $$

For plain descent the residual $w_1 w_2 - a$ is 0 on the floor, so the factor is 1 there. For a noisy step on the floor $r_B = a - a_B$, which is 0 for every batch only if every point lies on the line (or $B = N$). And

$$ 0 < |\eta c_B r_B| < \sqrt 2 \;\Rightarrow\; -1 < 1 - \eta^2 c_B^2 r_B^2 < 1 $$

so at every such step the imbalance shrinks. On the floor the sharpness (the loss's largest second derivative) is

$$ S = c\sqrt{(w_1^2 - w_2^2)^2 + 4a^2} $$

so a smaller imbalance is a flatter place. For $a \ne 0$, short steps and some noise, a noisy run's imbalance approaches 0 without reaching it: the run comes to jitter about a balanced point $|w_1| = |w_2|$, where $S = 2c|a|$ is least.

## How fast it slides

Over a short step the factor is about $e^{-\eta^2 c_B^2 r_B^2}$, and a unit of time holds $1/\eta$ steps, so the logarithm of the imbalance falls at about $\eta$ times the mean of $c_B^2 r_B^2$ over the draws. At a point of the floor that mean is $c^2\sigma^2$ for fresh errors, and for batches drawn without putting back exactly

$$ c^2\sigma_B^2 = \frac{N - B}{B(N - 1)} \times \text{the mean of } (x\varepsilon)^2 $$

with $\varepsilon$ a point's height above the line. So for short steps the slide's rate is about

$$ \eta\, c^2 \sigma^2 $$

and more, as the product's jitter about $a$ adds to $r_B$: for fresh errors near the flattest point, with $\eta S \le 0.2$ and $\eta c\sigma \le 0.1$, it measures 1.00 to 1.13 times this; more on sharper floor.

With $a = c = 1$, $\eta = 0.1$ and $\sigma = 0.5$ the law gives 0.025 per unit of time: a factor $e$ in 40 units, 400 steps.

## The jitter, and a step too long

For fresh errors and short steps near a point of the floor of sharpness $S$, the product's distance from $a$ is multiplied by about $1 - \eta S$ at each step and gets about $\eta S \sigma\xi$ added. Over the draws its variance settles near $V$, smaller on flatter ground, and at the balanced point its mean sits short of $a$:

$$ V = \frac{\eta S \sigma^2}{2 - \eta S}, \qquad |a - \text{mean}| \approx \tfrac12\,\eta c\,(\sigma^2 + V) $$

For $\eta S \le 0.2$ and $V \le a^2/10$ the variance measures up to 6 % below $V$, the shortfall within 2 % of its law.

A step with $|\eta c_B r_B| > \sqrt 2$ makes the imbalance grow: a noisy run can be thrown off where plain descent settles.

# In the picture

- The weight plane: the floor in orange, ringed where flattest; the flow (white, dashed), plain descent (cyan), the first noisy run (pale blue), the others as dots.
- The data: this step's batch and its line of slope $a_B$; the slope $a$ in green.
- The charts: the imbalance (logarithmic) beside its law (dashed green), and four more.

> Try first "three rules, one lopsided start".

see: prod1, noisefloor, noisescale, eostoy
