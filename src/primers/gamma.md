# The idea

The gamma distribution describes a wait: the time until the $k$-th event of a stream of events that come at random, at a steady rate, each regardless of the others. The wait for one such event is exponential; the wait for the $k$-th is a sum of $k$ of those waits. Two numbers fix it: the number of events, which need not be whole, and the rate. The scene shows the waits piling up, what the two numbers do, and two exact ties: with the Poisson count, and with the beta. You need to know what a density is.

# The mathematics

## The wait for the $k$-th event

Events come at rate $\lambda$, on average $\lambda$ per unit of time. The wait from one to the next is exponential, with density $\lambda e^{-\lambda x}$ and mean $1/\lambda$. The $k$-th comes after $k$ such waits, at $T_k$, with density

$$ f(x) = \frac{\lambda^{\alpha} x^{\alpha - 1} e^{-\lambda x}}{\Gamma(\alpha)}, \quad x > 0 $$

with shape $\alpha = k$ and rate $\lambda$. Some books use the scale $\theta = 1/\lambda$ instead of the rate.

Means and variances of independent waits add, so $T_k$ has mean $\alpha/\lambda$ and variance $\alpha/\lambda^2$. Its standard deviation over its mean is $1/\sqrt{\alpha}$, set by the shape alone. For $\alpha \ge 1$ the peak is at $(\alpha - 1)/\lambda$, and the skewness, how lopsided it is, is $2/\sqrt{\alpha}$: the more events, the nearer a bell.

Example: the 3rd event at rate 1 has mean 3, standard deviation $\sqrt{3} = 1.73$ and its peak at 2.

Stretching time changes only the rate: if $X$ has rate $\lambda$, then $cX$ has rate $\lambda / c$. Independent gammas with one rate add, and their shapes add; waits at different rates do not add to a gamma.

## Shapes that are not whole

The $\Gamma(\alpha)$ under the fraction makes the area 1. It is the gamma function,

$$ \Gamma(\alpha) = \int_0^\infty x^{\alpha - 1} e^{-x}\,dx, \qquad \Gamma(\alpha + 1) = \alpha\,\Gamma(\alpha) $$

so $\Gamma(k) = (k - 1)!$ at whole numbers, and it fills in smoothly between them: $\Gamma(\tfrac12) = \sqrt{\pi}$. The formula works for every shape $\alpha > 0$. Below shape 1 the density is infinite at 0, yet its area is still 1. Shape $\nu/2$ with rate $\tfrac12$ is the chi-square with $\nu$ degrees of freedom.

## Two exact ties

The $k$-th event comes after time $t$ exactly when at most $k - 1$ events have come by $t$. That count, $N(t)$, is Poisson with mean $\lambda t$, so

$$ P(T_k > t) = P(N(t) \le k - 1) = \sum_{j=0}^{k-1} e^{-\lambda t} \frac{(\lambda t)^j}{j!} $$

Example: $k = 4$, $\lambda = 1$, $t = 3$ give $e^{-3}(1 + 3 + 4.5 + 4.5) = 13 e^{-3} = 0.6472$.

Take independent $X$ of shape $a$ and $Y$ of shape $b$, with one rate $\lambda$, and write them as a total $s = x + y$ and a share $r = x/s$. Their joint density in $r$ and $s$ (the change of variables brings a factor $s$) splits into a part in $r$ alone and a part in $s$ alone:

$$ r^{a-1}(1-r)^{b-1} \times s^{a+b-1} e^{-\lambda s} $$

So the share is a beta with $a$ and $b$, the total is a gamma with shape $a + b$, and the share does not depend on the total.

As a belief about an unknown rate, a gamma stays a gamma after Poisson counts or exponential waits are seen: its shape gains the events counted, its rate the time watched.

# In the picture

- Each row is a stream: its waits in cyan, end to end up to the large dot, the $k$-th event.
- The green curve is $f(x)$, with its peak, median and mean, over a histogram of 2 000 waits; under it, the mean $\pm$ one standard deviation.
- The blue curve is $\Gamma(x)$, the green dot at $\alpha$.
- In the second picture the pink area is $P(T_k > t)$ and the pink bars are $P(N(t) \le k - 1)$.
- In the third, cyan and orange are the pairs with the smallest and largest totals.

> Try first "three waits, end to end", then "the $k$-th after $t$, or fewer than $k$ by $t$", and drag the white dot.

see: exponential, poisson, beta, chisqf
