# The idea

A distribution is often summed up by its mean, its variance, its lean; it can also be packed whole into one function. Choose a number $t$, average $e^{tX}$ over the distribution, and call the result $M(t)$: its derivatives at $t = 0$, when they exist, give back every moment of $X$. Its logarithm $K(t)$ adds for independent numbers, and so do the mean, the variance and the further cumulants. You need to know what a mean, a variance and a derivative are.

# The mathematics

## The moment generating function

For a random number $X$ and a number $t$,

$$ M(t) = E[e^{tX}] $$

where $E$ is the average over the distribution of $X$. Write $e^{tX}$ as its power series and average term by term:

$$ M(t) = 1 + E[X]\,t + E[X^2]\,\frac{t^2}{2} + E[X^3]\,\frac{t^3}{6} + \cdots $$

So $M(0) = 1$, the slope of $M$ at 0 is the mean $E[X]$, its second derivative there is $E[X^2]$, and so on: $M$ generates the moments. All this needs $M$ finite near 0. It is finite for an exponential of rate $\lambda$ only for $t < \lambda$, and for the log-normal, the Pareto and the Cauchy for no $t > 0$ at all. The characteristic function $\varphi(t) = E[e^{itX}]$ always exists, since $|e^{itX}| = 1$.

Example: a gamma of shape 2 and rate 1 has mean 2 and variance 2, and $M(t) = (1 - t)^{-2}$ for $t < 1$. At $t = 0.4$ that is $1/0.36 = 2.78$. Its second derivative at 0 is 6, which is $E[X^2]$, the variance 2 plus the squared mean 4.

## Cumulants, and why they add

$$ K(t) = \ln M(t) = \kappa_1 t + \kappa_2 \frac{t^2}{2} + \kappa_3 \frac{t^3}{6} + \cdots $$

The coefficients $\kappa_k$ are the cumulants. $\kappa_1$ is the mean $\mu$ and $\kappa_2$ the variance $\sigma^2$; $\kappa_3 = E[(X - \mu)^3]$ measures the lean, and $\kappa_4 = E[(X - \mu)^4] - 3\sigma^4$ the weight of the tails. If $X$ and $Y$ are independent, the average of $e^{tX} e^{tY}$ is the product of their averages, so

$$ K_{X+Y}(t) = K_X(t) + K_Y(t) $$

and every cumulant of the sum is the sum of theirs. The moments about 0 do not: Poissons of means 2 and 3 have $E[X^3] = 22$ and 57, their sum 205. A normal's $K$ is $\mu t + \sigma^2 t^2/2$, a parabola: it has no cumulants past the second, and the normals (counting a fixed number as a normal of spread 0) are the only distributions for which that is true.

## Sums, tilts and tails

Add $n$ independent copies and standardise the sum: subtract $n\mu$ and divide by $\sigma\sqrt n$. Its $k$-th cumulant past the first is $\kappa_k/(\sigma^k n^{k/2 - 1})$, so the third falls like $1/\sqrt n$, the fourth like $1/n$, and what is left in the end is $t^2/2$, the $K$ of the standard bell: the central limit theorem, seen through $K$.

Multiply the density by $e^{tx}$ and divide by $M(t)$: the result is a density again, the tilt by $t$, with mean $K'(t)$ and variance $K''(t)$. And for $t \ge 0$, $e^{tX}$ is positive and at least $e^{ta}$ whenever $X \ge a$, so

$$ P(X \ge a) \le e^{-ta} M(t) = e^{-(ta - K(t))} $$

For $a$ above the mean, the best $t$ has $K'(t) = a$, if any $t$ does. For a count one writes $s$ for $e^t$: $G(s) = E[s^X] = \sum_k P(X = k)\,s^k$, whose coefficients are the chances.

# In the picture

- Top left: $K(t)$ or $M(t)$ in green; the tangent at 0 in white, whose slope is the mean; the parabola in blue; pink where $M$ is infinite.
- The orange dot is $t$. Below it, green is the density $f(x)$ and orange is $e^{tx} f(x)$, whose area is $M(t)$, or the tilted density, whose mean is the slope $K'(t)$ at the dot.
- On the right, one picture of five: two $K$'s and their sum, with a table of what adds; the standardised sum's $K$ closing in on $t^2/2$; the Cauchy's $\varphi$; a tail and its bound; $G(s)$ for a count.

> Try first "slope and curvature", then click $K(t)$ over the chart: the slope at 0 is still the mean, and the curvature is now the variance.

see: moments, clt, expfamily, heavytails
