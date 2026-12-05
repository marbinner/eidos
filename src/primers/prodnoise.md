# The idea

In the scene on two weights, gradient flow and plain gradient descent stop wherever they reach the floor of answers, the curve $w_1 w_2 = a$, keeping all or nearly all of the imbalance $w_1^2 - w_2^2$ they started with. Real training steps on a few points at a time. With that one change the steps never stop: they slide along the floor towards its flattest point. You need the scene on two weights and the idea of a mini-batch.

# The mathematics

## A noisy step is a plain step on its own problem

Points $(x_i, y_i)$ lie about a line of slope $a$, and the model is $y = w_1 w_2 x$. Half the mean squared error over all the points is $\tfrac12 c\,(w_1 w_2 - a)^2$ plus a constant, $c$ the mean of $x^2$. A batch of $B$ different points has its own least-squares slope $a_B$ and its own mean of $x^2$, $c_B$, and its loss is

$$ L_B = \tfrac12 c_B\,(w_1 w_2 - a_B)^2 + \text{const} $$

So a noisy step is a step of plain descent on $L_B$. The cleanest case is a fresh error instead: the slope $a + \sigma\xi$, $\xi$ standard normal, and $c_B = c$.

## The imbalance shrinks for ever

A step $w \to w - \eta\nabla L_B$ multiplies the imbalance by an exact factor:

$$ w_1^2 - w_2^2 \;\to\; (1 - \eta^2 c_B^2 r_B^2)\,(w_1^2 - w_2^2), \qquad r_B = w_1 w_2 - a_B $$

For plain descent the residual is $w_1 w_2 - a$, 0 on the floor: the factor is 1 there, and it stops. For a noisy step on the floor $r_B = a - a_B$, not 0 unless every point lies on the line. At every step with $0 < |\eta c_B r_B| < \sqrt 2$ the factor lies strictly between $-1$ and 1, so the imbalance shrinks, for ever. On the floor the sharpness (the loss's largest second derivative) is

$$ S = c\sqrt{(w_1^2 - w_2^2)^2 + 4a^2} $$

so a smaller imbalance is a flatter place. For $a \ne 0$ the noisy runs approach, without reaching, the balanced points $|w_1| = |w_2|$, where $S = 2c|a|$ is least.

## How fast it slides

Over a short step the factor is about $e^{-\eta^2 c_B^2 r_B^2}$, and a unit of time holds $1/\eta$ steps: the logarithm of the imbalance falls at about $\eta$ times the mean of $c_B^2 r_B^2$. On the floor that mean is $c^2\sigma^2$ for fresh errors; for batches drawn without putting back it is exactly $c^2\sigma_B^2$, which is $(N - B)/(B(N - 1))$ times the mean of $(x\varepsilon)^2$, $\varepsilon$ a point's height above the line. So the slide's rate is about

$$ \eta\, c^2 \sigma^2 $$

and somewhat more: the product's own jitter about $a$ adds to $r_B$. For short steps, half the step about doubles the slide's time and quadruples its steps; the flow, the limit of ever shorter steps, keeps its imbalance. Reaching the floor takes a time like $1/S$, the slide a time like $1/(\eta c^2\sigma^2)$: two clocks.

With $a = c = 1$, $\eta = 0.1$ and $\sigma = 0.5$ the law gives 0.025 per unit of time: a factor $e$ in about 40 units, 400 steps. The scene measures 0.0281 for 50 runs from a lopsided start.

## The jitter, and a step too long

For fresh errors near a point of the floor of sharpness $S$, the product's distance from $a$ is multiplied by about $1 - \eta S$ at each step and gets about $\eta S \sigma\xi$ added. Its variance settles near $V = \eta S\sigma^2/(2 - \eta S)$, smaller on flatter ground, and near the balanced point its mean sits a little short of $a$, by about $\eta c(\sigma^2 + V)/2$.

Where $|\eta c_B r_B| > \sqrt 2$ the factor is below $-1$ and the imbalance grows; a noisy run can be thrown off where plain descent settles.

# In the picture

- The plane of the weights: the floor in orange, ringed where flattest; the flow (white, dashed), plain descent (cyan) and the first noisy run (pale blue), and the other noisy runs as dots.
- The data: this step's batch lit, its line of slope $a_B$, and the slope $a$ in green.
- The charts: the imbalance (logarithmic) beside the law (dashed green), the sharpness against $2/\eta$, the product, the loss, and the rate against the step and the batch.

> Try first "three rules, one lopsided start", then "the slide is a straight line".

see: prod1, noisefloor, noisescale, eostoy
