# The idea

Bayes' rule updates a belief by multiplying a prior by the likelihood and rescaling to area 1, in general by an integral. For some pairs of likelihood and prior the product is again of the prior's family, and updating is adding counts and totals: the prior is called conjugate. The scene shows five such pairs and the one rule behind them. You need Bayes' rule for a parameter, from the scene on Bayesian updating.

# The mathematics

## The prior as imagined observations

Take a coin with chance $p$ of heads and a prior $\mathrm{Beta}(a, b)$, with density in proportion to $p^{a-1}(1-p)^{b-1}$. The likelihood of $h$ heads and $t$ tails is $p^h(1-p)^t$, and multiplying adds the powers:

$$ \mathrm{Beta}(a, b) \text{ and } h \text{ heads}, t \text{ tails} \ \to\ \mathrm{Beta}(a + h, b + t) $$

So the prior acts as $\nu = a + b$ earlier tosses, a share $m = a/(a + b)$ of them heads. Pooled with $n$ real tosses, a share $\bar x$ heads, the posterior's mean is

$$ \frac{\nu m + n \bar x}{\nu + n} $$

Likewise $\mathrm{Gamma}(\alpha, \beta)$ (shape, rate) on a Poisson mean counts as $\beta$ counts totalling $\alpha$, and on an exponential wait's rate as $\alpha - 1$ waits totalling $\beta$; $N(m, v)$ on a bell's mean, its spread $\sigma$ known, as $\sigma^2/v$ values averaging $m$; a Dirichlet on a die's chances as $\alpha_1 + \alpha_2 + \alpha_3$ rolls.

Example: $\mathrm{Beta}(3, 7)$ is worth 10 tosses at 0.30. With 7 heads in 10 tosses the posterior is $\mathrm{Beta}(10, 10)$, mean $(10 \times 0.30 + 10 \times 0.70)/20 = 0.50$.

## One rule

Each likelihood here, for one value $x$, has the form

$$ f(x \mid \eta) = h(x)\, e^{\eta T(x) - A(\eta)} $$

with $\eta$ the natural parameter (the log-odds $\ln(p/(1-p))$ for the coin, $\ln\lambda$ for counts), $T(x)$ what of $x$ matters, and $A(\eta)$ the logarithm of what makes the total 1. For $n$ values the likelihood is $e^{\eta \sum T(x_i) - nA(\eta)}$ times terms without $\eta$. A prior with density over $\eta$

$$ \pi(\eta) \propto e^{\eta\chi - \nu A(\eta)} $$

times that has the same form, with $\chi + \sum T(x_i)$ and $\nu + n$: the update is addition, and the data enter only through $n$ and their total of $T$. For each pair here this prior expects the mean of $T$ to be $\chi/\nu$: it counts as $\nu$ observations averaging $\chi/\nu$. (Over the usual parameter $\theta$ the density gains the factor $|d\eta/d\theta|$, giving a beta, gamma, bell or Dirichlet.)

## The next value

The prediction for the next value averages the likelihood over the posterior:

$$ p(x_{\text{new}} \mid \text{data}) = \int f(x_{\text{new}} \mid \theta)\, \text{posterior}(\theta)\, d\theta $$

For Poisson counts it is a negative binomial; for a bell whose spread is unknown too, Student's $t$. It has the mean of the likelihood with the pooled average plugged in, but is wider, because $\theta$ is still unsure: for a count or a bell's value, by the factor $1 + 1/(\nu + n)$ in variance. Example: $\mathrm{Gamma}(3, 1)$ and 5 counts totalling 17 give $\mathrm{Gamma}(20, 6)$; the plug-in Poisson has mean and variance $20/6 = 3.33$, the negative binomial mean 3.33 and variance $3.33 \times (1 + 1/6) = 3.89$.

## What such a prior cannot say

A beta prior has at most one hump. A mixture of two conjugate priors can have two, and stays a mixture: each part updates as above, its weight multiplied by how probable that part made the data. With much data a prior that leaves the true value room stops mattering: the posterior nears a bell centred at the estimate $\hat\theta$ that makes the data most probable, variance $1/(n I(\hat\theta))$, $I$ the Fisher information of one observation. After a strong prior in the wrong place, slowly.

# In the picture

- Purple: the prior; on the beam, its imagined observations (drag the dot); beside the chart, its worth $\nu$ (drag the bar).
- Cyan: the data, and the likelihood rescaled to area 1.
- Yellow: the posterior; on the beam, the balance point, the pooled average.
- Green: the true value.
- On the right, a lens: the rule; the prediction against the plug-in (orange); two humps; the large-sample bell (orange).

> Try first "how much is the prior worth?", then "one rule, five pairs".

see: bayes, expfamily, sufficient, fisherinfo
