# The idea

A coin, a count, a waiting time and a bell look unrelated, but each can be written in one form with four parts. In that form their means and variances, their maximum likelihood fits and the distance between two of them all come from one function. You need densities (or the chances of a count), means and variances, the exponential and the logarithm, and the slope and curvature of a curve.

# The mathematics

## Four parts

A member of the exponential family has the density

$$ f(x \mid \eta) = h(x)\, e^{\eta T(x) - A(\eta)} $$

The base $h(x) \ge 0$ is what is there before the parameter acts. The statistic $T(x)$ is what of $x$ the parameter cares about. The natural parameter $\eta$ tilts the base by $e^{\eta T(x)}$: for $\eta > 0$ it weighs the values where $T(x)$ is large more heavily. And $A(\eta)$ is whatever makes the total 1:

$$ A(\eta) = \ln \sum_x h(x)\, e^{\eta T(x)} $$

an integral in place of the sum for a density. Where the sum is infinite there is no member.

Example: a Poisson count has $P(X = x) = e^{-\lambda} \lambda^x / x! = (1/x!)\, e^{x \ln\lambda - \lambda}$. So $h(x) = 1/x!$, $T(x) = x$, $\eta = \ln\lambda$ and $A(\eta) = e^{\eta}$; indeed $\sum_x e^{\eta x}/x! = e^{e^{\eta}}$.

## The slope of $A$ is the mean, its curvature the variance

The slope of the sum is the sum of $T(x)$ times each term; dividing by the sum turns the terms into the member's own chances:

$$ A'(\eta) = E[T(X)], \qquad A''(\eta) = \operatorname{Var} T(X) $$

The second follows the same way. A variance is never negative, so $A$ is convex; when $T$ is not constant, $A$ curves up everywhere and its slope $\mu = A'(\eta)$ rises with $\eta$, so no two members share a mean. Every member has two names: $\eta$, and its mean $\mu$.

For the Poisson, $A' = A'' = e^{\eta} = \lambda$: the mean and the variance of a count are both $\lambda$, at $\eta = \ln 4$ both 4. For a coin, $A(\eta) = \ln(1 + e^{\eta})$, so $\mu = 1/(1 + e^{-\eta}) = p$, the logistic curve, and $A'' = p(1 - p)$.

## Fitting is matching

For $n$ independent values $x_1, \ldots, x_n$, with $\bar T$ the average of the $T(x_i)$, the log-likelihood is

$$ \ell(\eta) = n\,(\eta \bar T - A(\eta)) + \sum_i \ln h(x_i) $$

The last sum does not involve $\eta$. The rest is a straight line less a convex curve, with at most one peak, where their slopes agree: $A'(\hat\eta) = \bar T$. The fitted member is the one whose mean of $T$ is the sample's average; the data enter only through $\bar T$.

## Distance between members

The Kullback–Leibler divergence $D(P \,\|\, Q)$, the average of $\ln(P(x)/Q(x))$ over values from $P$, between members at $\eta_1$ and $\eta_2$ is

$$ D = A(\eta_2) - A(\eta_1) - A'(\eta_1)(\eta_2 - \eta_1) $$

since $\ln P - \ln Q = (\eta_1 - \eta_2)T(x) - A(\eta_1) + A(\eta_2)$, and $T$ averages $A'(\eta_1)$. It is the gap, at $\eta_2$, between $A$ and its tangent at $\eta_1$. For a small step $\delta = \eta_2 - \eta_1$ it is close to $\tfrac12 A''(\eta_1)\, \delta^2$: the curvature of $A$ is the Fisher information in $\eta$.

## More statistics, and what is not a member

A bell with mean and variance both unknown has $T(x) = (x, x^2)$ and $\eta \cdot T(x) = \eta_1 x + \eta_2 x^2$: $A$ is a surface, its slopes the means of $x$ and $x^2$. The Cauchy is not a member: $\ln f(x \mid \theta) - \ln f(x \mid 0)$ changes shape as $\theta$ moves, and no fixed $T$ fits every one.

# In the picture

- Green: the member at $\eta$ and its points. Grey: the base $h$, to its own scale; blue beneath, $T(x)$.
- White: $A(\eta)$. Blue: its tangent, of slope $A'(\eta)$, and below, $\mu = A'(\eta)$ against $\eta$. Orange: the parabola with $A$'s curvature.
- Fitting: the cyan line $\eta \bar T$, and in yellow the gap $\eta \bar T - A(\eta)$, highest at $\hat\eta$.
- Distance: $P$ green, $Q$ purple, the divergence pink.

> Try first "tilt a base": watch $A$ drawn as $\eta$ slides up towards 0.

see: mgf, likelihood, sufficient, conjugate
