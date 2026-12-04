# The idea

A Bernoulli try is the smallest random thing there is: a success with chance $p$, else a failure. Make $n$ such tries, independently and each with the same chance, and count the successes: the count $X$ has the binomial distribution. It is the usual first model for a count of "how many out of $n$". The scene asks why its bars have their shape, how far they spread, what they become, and what breaks when its conditions fail. You need probability, the mean and the variance.

# The mathematics

## Why the formula

One particular order of $k$ successes and $n - k$ failures has chance $p^k (1-p)^{n-k}$: the chances of independent tries multiply. There are $\binom{n}{k} = n!/(k!\,(n-k)!)$ such orders, the ways to choose which $k$ of the $n$ tries succeed. So

$$ P(X = k) = \binom{n}{k}\, p^k (1-p)^{n-k}, \quad k = 0, 1, \ldots, n $$

Ten tosses of a fair coin: each order of five heads and five tails has chance $(1/2)^{10} = 1/1024$, and there are $\binom{10}{5} = 252$ of them, so $P(X = 5) = 252/1024 \approx 0.246$.

The two factors pull against each other. The orders grow in number towards the middle; the chance of one order changes by the factor $p/(1-p)$ with each success more, falling when $p < 1/2$. The bars are tallest where the two balance, within one of the mean $np$.

## Mean, spread and lean

Write $X = X_1 + \cdots + X_n$, each $X_i$ being 1 for a success and 0 for a failure. Each has mean $p$ and variance $p(1-p)$. Means always add, so the mean is $np$. Variances add when the tries are independent, so

$$ \operatorname{Var}(X) = np(1-p) $$

largest at $p = 1/2$, and 0 at $p = 0$ or 1, where every go counts the same. When $p$ is far from $1/2$ the bars lean, with skewness $(1-2p)/\sqrt{np(1-p)}$, a lean that fades as $n$ grows. And $k$ successes at chance $p$ are $n - k$ failures at chance $1 - p$: the bars mirror. The share $k/n$ has standard deviation $\sqrt{p(1-p)/n}$.

## Its relatives

When $np(1-p)$ is large, the cumulative chances $P(X \le k)$ come close to those of the normal with the same mean and standard deviation, read half a step on, at $k + 1/2$. A common rule of thumb calls this good enough when $np$ and $n(1-p)$ are both at least 5; the scene measures it. With many tries, each unlikely, and $np = \lambda$ held fixed, the binomial becomes the Poisson:

$$ P(X = k) \to e^{-\lambda} \lambda^k / k! $$

## When the conditions fail

The tell-tale number is the variance over $np(1-p)$. Independent tries with chances $p_i$ fixed but unequal, with average $p$, have variance $\sum p_i(1-p_i) = np(1-p) - \sum (p_i - p)^2$: narrower. Drawing $n$ of $N$ balls without putting any back multiplies the variance by $(N-n)/(N-1)$: narrower. A chance drawn afresh for each go, so that two tries of a go are correlated by $\rho$, multiplies it by $1 + (n-1)\rho$: wider. Tries that repeat the one before with chance $r$ (else are fresh) are correlated by $r^j$ when $j$ apart, and spread wider too.

Read the other way, as a function of $p$, the bar at the $k$ seen is the likelihood of $p$, largest at $p = k/n$.

# In the picture

- The grid: each row is one go of $n$ tries, a success lit in cyan, the green shade behind each try its chance; each row's count falls into the pile.
- Green bars: $P(X = k)$; narrow cyan bars: the pile's shares. The green bracket is the mean plus and minus one standard deviation, the yellow one the pile's.
- Below: the orders (blue) times the chance of one order (red) make the bar (green), on a logarithmic scale; or the cumulative curves, the greatest gap in pink; or the variance against $p$.
- Orange: the bell, the Poisson, or the law of tries made another way.

> Try first "a fair coin ten times", and watch the pile settle on the bars; then "a rare success leans".

see: distributions, moments, lln, poisson
