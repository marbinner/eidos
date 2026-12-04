# The idea

A sample is usually boiled down to one or two numbers: its total, its mean, its largest value. This scene asks when nothing about a parameter is lost by doing so. The answer depends on the model, and shows in the likelihood: two samples with the same summary give one likelihood curve. It helps to know what a likelihood and an unbiased estimate are.

# The mathematics

## The rest is noise

A statistic $T$ is anything worked out from the sample $x = (x_1, \ldots, x_n)$. It is sufficient for the parameter $\theta$ of a model when, given the value of $T$, the distribution of the whole sample no longer involves $\theta$.

Take $n$ tosses of a coin with chance $p$ of heads, and let $T$ be the number of heads $k$. Each sequence with $k$ heads has chance $p^k (1-p)^{n-k}$, and there are $\binom{n}{k}$ of them, so given $k$ each has chance

$$ \frac{p^k (1-p)^{n-k}}{\binom{n}{k}\, p^k (1-p)^{n-k}} = \frac{1}{\binom{n}{k}} $$

whatever $p$ is. With 7 heads in 10 tosses each of the 120 orders has chance $1/120$, so anyone told only "7" can shuffle the order afresh and have a sample as good as the real one.

## The factorisation

$T$ is sufficient exactly when the density of the sample splits into two factors:

$$ f(x \mid \theta) = g\big(T(x), \theta\big)\, h(x) $$

the first touching the data only through $T$, the second free of $\theta$. So if $T(x) = T(y)$, the likelihoods of $x$ and $y$ differ by the constant factor $h(x)/h(y)$: the same peak, the same shape, the same likelihood interval, and with one prior the same posterior.

Poisson counts with mean $\lambda$ have $f(x \mid \lambda) = \lambda^{\sum x_i} e^{-n\lambda} / \prod x_i!$. The samples $(2, 0, 1)$ and $(0, 3, 0)$ both have total 3, so their likelihoods are $\lambda^3 e^{-3\lambda}/2$ and $\lambda^3 e^{-3\lambda}/6$: one is 3 times the other at every $\lambda$; both peak at $\hat\lambda = 1$.

## Which models have a summary

An exponential family has density $h(x) \exp(\eta \cdot T(x) - A(\eta))$, so for $n$ independent values the data enter only through $\sum T(x_i)$: one or two numbers. The coin, the counts, the waits and the bells are of this kind. Among models with smooth densities whose possible values do not depend on the parameter, only exponential families have a sufficient statistic whose size stays fixed as the sample grows (the Pitman–Koopman–Darmois theorem). The uniform on 0 to $\theta$ is outside that condition: its likelihood is $\theta^{-n}$ when $\theta$ is at least the largest value and 0 otherwise, so the largest value alone is sufficient. For the centre of a Cauchy curve nothing less than all the values, sorted, will do.

## A better estimate

If an estimate $\delta$ is unbiased, its average over the samples with the same $T$, $\delta^* = E[\delta \mid T]$, needs no $\theta$ ($T$ is sufficient), is still unbiased, and has a variance no larger: the Rao–Blackwell theorem. For ten Poisson counts, let $\delta$ be 1 if the first count is 0, else 0: unbiased for $e^{-\lambda}$. Given the total $S$, the first count is binomial with $S$ tries of chance $1/10$, so $\delta^* = (1 - 1/10)^S$. At $\lambda = 1$ the variances are 0.233 and 0.0142.

## What the summary cannot see

Sufficient is always "for this model". What $T$ throws away has, under the model, a distribution that needs no $\theta$, and that is where a wrong model shows: clustered counts can have the same total, and so the same likelihood, as Poisson counts.

# In the picture

- The strips: samples $A$ (cyan) and $B$ (orange), with their statistics.
- The likelihood chart: each curve divided by its own peak, $A$'s wide, $B$'s thin on top. Green: the value $A$ was drawn from; yellow: the peaks.
- The third chart: the orders of the heads, a better estimate, or a check of the model against samples made up from $A$'s statistic (purple).

> Try first "seven heads, any order": two coins, one curve, every order alike.

see: likelihood, expfamily, estimators
