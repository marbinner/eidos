# The idea

The scenes before this one train two linear layers, $y = W_1 W_2 x$. Here one thing changes: between the layers each hidden unit passes its number through a ReLU, or a leaky one. What of the linear story survives, and what is new? You need the gradient, and the scene on two weights in a row.

# The mathematics

## The network

Unit $j$ has inner weights $w_{2j}$, a point of the plane, and an outer weight $w_{1j}$; $W_2$ acts first. With $\sigma(z) = z$ for $z > 0$ and $\sigma(z) = \rho z$ otherwise,

$$ f(x) = \sum_j w_{1j}\,\sigma(w_{2j} \cdot x) $$

$\rho = 0$ is the ReLU, $0 < \rho < 1$ a leaky ReLU, and at $\rho = 1$ the network is two linear layers. The inputs lie on the unit circle and the loss is $L = \tfrac12\operatorname{mean}_i (f(x_i) - y_i)^2$. With no biases, $f(\lambda x) = \lambda f(x)$ for $\lambda > 0$, so the values round the circle are all there is to $f$.

## What each unit keeps

Because $\sigma(z) = \sigma'(z)\,z$, gradient flow moves $w_{1j}^2$ and $|w_{2j}|^2$ at the same rate, so each unit keeps

$$ w_{1j}^2 - |w_{2j}|^2 $$

for every $\rho$. A step of gradient descent of length $\eta$ changes it by $\eta^2(g_{1j}^2 - |g_{2j}|^2)$, with $g_{1j}$, $g_{2j}$ the unit's two gradients. Under the flow a balanced unit, $|w_{1j}| = |w_{2j}|$, stays balanced, and its $w_{1j}$ never changes sign: it would have to pass through $w_{1j} = 0$, $w_{2j} = 0$, where the unit has no gradient.

## Turn, then grow

Write $\theta_j$ for the direction of $w_{2j}$ and $r_i = f(x_i) - y_i$. The pull of the residual on a unit pointing at angle $\theta$ is

$$ G(\theta) = -\operatorname{mean}_i\, r_i\,\sigma(\hat x_\theta \cdot x_i) $$

with $\hat x_\theta$ the unit vector at that angle. Whenever no input lies on the unit's edge, the line $w_{2j} \cdot x = 0$,

$$ \frac{d|w_{2j}|}{dt} = w_{1j}\,G(\theta_j), \qquad \frac{d\theta_j}{dt} = \frac{w_{1j}}{|w_{2j}|}\,G'(\theta_j) $$

A balanced unit turns uphill on $G$ if $w_{1j} > 0$, downhill if $w_{1j} < 0$, and grows where $w_{1j}G > 0$. If the flow on both sides would turn an edge back onto an input, the scene's flow holds it there, $|w_{2j}|$ changing as above. While all weights are tiny, $r \approx -y$. The turning speed does not depend on the size, but the growth is exponential: a small start first turns, then grows.

For example, for $y = x_1$ with the ReLU and 24 inputs round the circle, $G(\theta) = \tfrac14\cos\theta$ at the start. A balanced unit with $w_{1j} > 0$ climbs towards $0°$, where its size $|w_{1j}|\,|w_{2j}|$ grows at the rate $2 \times \tfrac14 = \tfrac12$. A start ten times smaller is a hundred times smaller in size, and waits about $\ln(100)/\tfrac12 = 9.21$ longer.

## Several tops, stages, dark units

At $\rho = 1$, $G$ is a cosine (or 0): one top. With the ReLU it can have several, and which a unit reaches depends on where it starts; for $y = |x_1|$ the two highest are at $0°$ and $180°$. If the units at one top grow first, the loss can pause at the best fit they make alone (here $\tfrac18$), a stage, until, if ever, $G$ pulls another unit round.

With $\rho = 0$, a unit with no input on its on side, where $w_{2j} \cdot x > 0$, has both gradients 0: it is dark, and never moves again. Round a whole circle no unit with $w_{2j} \ne 0$ can be dark; with inputs on an arc one can. With $\rho > 0$, none is.

# In the picture

- The plane: each unit in the direction of $w_{2j}$, blue for $w_{1j} > 0$, rose for $w_{1j} < 0$, grey when dark, ringed white for the flow and cyan for descent; the inputs on a ring, coloured by their targets.
- The pull: $G$ now, every unit riding it, and dashed, $G$ at the start.
- The function round the circle beside the green targets, and the charts over time.

> Try first "a line, no ReLU", then "a line, with the ReLU".

see: prod1, prodn, fit1d, particles
