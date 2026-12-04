# The idea

Make tries one after another, each a success with the same chance $p$, independently of the others, and stop at the first success. How many tries does it take? That number, $T$, has the geometric distribution. Wait instead for the $r$-th success and the number of tries has the negative binomial distribution, which turns up a second time as a count whose own mean is uncertain. All it needs is that the chances of independent events multiply.

# The mathematics

## The wait for one success

$T = k$ means $k - 1$ failures and then a success, so

$$ P(T = k) = (1-p)^{k-1}\,p, \qquad k = 1, 2, 3, \ldots $$

This scene counts the tries up to and with the success; some books count the failures before it, $T - 1 = 0, 1, 2, \ldots$ Each bar is $1 - p$ times the one before, so the most likely wait is always the shortest, one try. The mean is $1/p$ and the variance $(1-p)/p^2$. With a die, $p = 1/6$: the mean wait is 6 throws, yet $P(T \le 4) = 1 - (5/6)^4 = 0.518$, so half the waits are 4 throws or fewer.

## No memory

The wait is longer than $m$ exactly when the first $m$ tries all fail, so $P(T > m) = (1-p)^m$, and

$$ P(T > m + j \mid T > m) = \frac{(1-p)^{m+j}}{(1-p)^m} = P(T > j). $$

After $m$ failures, the wait still to come is distributed as the whole wait was at the start. Nothing is due: given no success so far, the chance at the next try is $p$, every time. For success to become due, that chance would have to rise with the wait, and independent tries with a fixed chance give it no way to. No other distribution on $1, 2, 3, \ldots$ forgets like this: if $S(k) = P(T > k)$ obeys $S(m + j) = S(m)\,S(j)$, then $S(k) = S(1)^k$, the geometric with $p = 1 - S(1)$.

## Several successes

The wait for the $r$-th success is $r$ geometric waits one after another: mean $r/p$, variance $r(1-p)/p^2$. For $T = k$, try $k$ is the $r$-th success and the other $r - 1$ fall anywhere among the first $k - 1$ tries:

$$ P(T = k) = \binom{k-1}{r-1}\,p^r (1-p)^{k-r}, \qquad k = r, r + 1, \ldots $$

Counted in failures, $X = T - r$. Its second story: draw a mean $\lambda$ from a gamma with shape $r$ and mean $\mu$, then a Poisson count with mean $\lambda$. That gives the same distribution, with $p = r/(r + \mu)$, and now $r$ need not be whole. Its variance is the Poisson's plus the spread of the uncertain mean:

$$ \operatorname{Var} X = \mu + \frac{\mu^2}{r} $$

It is always above the mean, and tends to the Poisson's as $r$ grows.

## Relatives

$P(pT > x) = (1-p)^{\lfloor x/p \rfloor}$, and $(1-p)^{1/p}$ tends to $e^{-1}$ as $p$ shrinks, so for a small $p$ the wait in units of $1/p$ tries is close to the exponential wait of mean 1. The exponential is the geometric of continuous time, and the gamma, the wait for $r$ events, is in the same way the negative binomial's. Collecting every one of $n$ equally likely kinds is $n$ geometric waits whose chances fall from $n/n$ to $1/n$, so its mean is $n(1 + 1/2 + \cdots + 1/n)$: 14.7 throws for the six faces of a die.

# In the picture

- At the top, the first twelve of 4 000 simulated runs, a row each, played try by try: grey dots fail, cyan ones succeed.
- In the middle, the green bars are the distribution and the cyan dots, then bars, the share of the runs with each value; yellow marks their mean.
- With $m > 0$, the runs still waiting after $m$ tries turn orange, and their further waits pile up under the orange lids.
- On the right, or below: the chance of success at the next try given none so far; the gamma of $\lambda$; the two cumulative curves; or the mean wait for each new kind.

> Try first "still waiting after ten": the orange lids lie exactly on the green bars.

see: bernoulli, poisson, exponential, gamma
