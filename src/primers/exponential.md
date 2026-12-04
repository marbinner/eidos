# The idea

Some events come one at a time, at a steady average rate, each regardless of the others. The time from any moment to the next one then follows the exponential distribution, a common model for waits made that way. It has no memory: a wait that has lasted long is no nearer its end. Lifetimes that wear out or harden do remember: the Weibull adds that with one more number. You need a density, a mean and a conditional probability.

# The mathematics

## The wait

Let $T$ be the wait for the next event, at rate $\lambda$ events per unit of time. Cut the time up to $t$ into $n$ short pieces, each holding an event with chance about $\lambda t/n$, independently: none comes with chance $(1 - \lambda t/n)^n$, which tends to

$$ S(t) = P(T > t) = e^{-\lambda t} $$

the survival. The density is minus its slope, highest at 0:

$$ f(t) = \lambda e^{-\lambda t} $$

The mean is $1/\lambda$, and so is the standard deviation. Half the waits are over by the median, the half-life $\ln 2/\lambda$, where $e^{-\lambda t} = 1/2$. A change of rate only stretches time: $\lambda T$ has survival $e^{-x}$ for every $\lambda$.

Example: at $\lambda = 0.5$ the mean wait is 2, the half-life $\ln 2/0.5 = 1.39$, and $1 - e^{-1} = 0.63$ of the waits are shorter than the mean.

## No memory

Given that the wait has lasted $a$ already,

$$ P(T > a + t \mid T > a) = \frac{e^{-\lambda (a + t)}}{e^{-\lambda a}} = e^{-\lambda t} $$

as new. The other way round, no memory says $S(a + t) = S(a)\,S(t)$, so $\ln S$ turns sums into sums; a function that does that and never rises is a straight line through 0. So among waits that can take any positive value only the exponential forgets. As a rate: the hazard $h(t) = f(t)/S(t)$, the rate of the event among those still waiting, is $\lambda$ at every age.

## Its arithmetic

- The first of independent waits at rates $\lambda_1, \lambda_2, \lambda_3$: all go on past $t$ with chance $e^{-(\lambda_1 + \lambda_2 + \lambda_3) t}$, so it is exponential with the sum of the rates; wait $i$ is first with chance $\lambda_i/(\lambda_1 + \lambda_2 + \lambda_3)$.
- The sum of $k$ waits is a gamma; the number of events in a time $t$ is Poisson with mean $\lambda t$.
- A random moment lands in a gap of length $g$ with chance in proportion to $g$: that gap has density $\lambda^2 t e^{-\lambda t}$ and mean $2/\lambda$, and what is left of it is a whole exponential wait. With gaps all $1/\lambda$ the wait averages $1/(2\lambda)$.
- Of all distributions on the positive numbers with mean $m$, the exponential has the largest entropy, $1 + \ln m$.

## Ageing: the Weibull

$$ P(T > t) = \exp(-(t/s)^k) $$

with shape $k$ and scale $s$; $k = 1$ is the exponential of rate $1/s$. The hazard $(k/s)(t/s)^{k-1}$ rises for $k > 1$ (wear) and falls for $k < 1$ (the weak fail early); the mean is $s\,\Gamma(1 + 1/k)$. The mean further life at age $a$, $E[T - a \mid T > a]$, falls where the hazard rises and grows where it falls: with $s = 2$, at $k = 3$ it is 1.79 new and 0.46 at age 2; at $k = 1/2$, 4 new and 8 at age 2.

## Watching stops

Watched only until $c$, the lifetimes still running are censored: known only to exceed $c$. The rate is estimated by the number of failures seen, $d$, over the total time watched: $d / \sum_i \min(T_i, c)$. Leaving the running ones out, or counting them as failed at $c$, gives too high a rate: with many lifetimes and $\lambda c = 1$ they settle at $2.4\lambda$ and $1.6\lambda$.

# In the picture

- Cyan: simulated samples; green: the law itself.
- Yellow: what is worked out from a sample.
- Pink: the waits longer than $a$ less $a$; the parts still running.
- Orange: the exponential beside a Weibull; all gaps beside the gap landed in.

> Try first "half-life against mean", then "waited already: no nearer".

see: poisson, geometric, gamma, extremes
