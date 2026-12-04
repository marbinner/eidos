# The idea

Draw many values from one distribution and keep the largest. How large is it likely to be as their number grows? Averages of many values with a finite variance tend to a bell; the largest of many has laws of its own, which answer other questions: how high a century's highest flood may go, how weak the weakest of many links is. You need a distribution's cumulative curve $F(x) = P(X \le x)$ and the idea of independent draws.

# The mathematics

## The largest of $n$

The largest of $n$ independent values, $M_n$, is at most $x$ exactly when every one of them is, so

$$ P(M_n \le x) = F(x)^n $$

The smallest, $m_n$, is above $x$ when every value is: $P(m_n > x) = (1 - F(x))^n$.

Example: for exponential values, $F(x) = 1 - e^{-x}$. The median of the largest of 100 solves $F(x)^{100} = 1/2$, so $1 - e^{-x} = 2^{-1/100}$ and $x = -\ln(1 - 2^{-1/100}) = 4.975$, near $\ln 100 = 4.605$. Shift by $\ln n$, and as $n$ grows the law settles:

$$ P(M_n \le x + \ln n) = \left(1 - \frac{e^{-x}}{n}\right)^n \to \exp(-e^{-x}) \quad (x \ge -\ln n) $$

That limit is the Gumbel: the largest of $n$ exponential values sits near $\ln n$ with a spread that settles on $\pi/\sqrt{6} = 1.28$.

## Three shapes and no others

Suppose that for some numbers $b_n$ and $a_n > 0$ the centred and scaled largest, $(M_n - b_n)/a_n$, settles on a distribution that is not a single point. Then, up to a shift and a stretch, that distribution is

$$ G(z) = \exp\left(-(1 + \xi z)^{-1/\xi}\right) $$

where $1 + \xi z > 0$, read as $\exp(-e^{-z})$ at $\xi = 0$: the generalised extreme value law. Its shape number $\xi$ makes three kinds:

- $\xi = 0$, the Gumbel: many sources whose tails fall faster than any power, such as the exponential, the bell, the gamma and the log-normal. It leans right; its mean is $\gamma = 0.5772$ (Euler's constant), above its peak at 0, and its variance $\pi^2/6$.
- $\xi > 0$, the Fréchet: tails that fall like a power, $P(X > x) \approx c\,x^{-\alpha}$, with $\xi = 1/\alpha$. The Pareto's largest grows like $n^{1/\alpha}$.
- $\xi < 0$, the reversed Weibull: sources bounded above whose chance of coming within $t$ of the bound behaves like a power of $t$, such as the uniform; the largest creeps up on the bound.

A source may also have no such limit (the Poisson has none). The limit comes at different speeds: the gap between the cumulative curves falls tenfold with each tenfold $n$ for the exponential, but only like $1/\ln n$ for the bell.

## Floods and records

A year's hundred-year level $L$ is passed with chance $1/100$. If the years are independent and alike, a century has none past it with chance $0.99^{100} = 0.37$, so at least one with chance $0.63$, and two or more with chance $0.26$. Estimated from thirty years, $L$ is read off a fitted curve beyond the data, where two fits that agree on the data can part.

In a row of independent values from any continuous distribution, each of the first $k$ is equally likely to be the largest of them, so the $k$-th is a record with chance $1/k$. The expected number of records in $n$ values is

$$ 1 + \frac{1}{2} + \dots + \frac{1}{n} \approx \ln n + 0.577 $$

which is 7.49 for $n = 1000$.

Add independent Gumbel noise to scores $s_i$ and take the largest; item $i$ comes out on top with chance $e^{s_i} / \sum_j e^{s_j}$, the softmax of the scores.

# In the picture

- Top left, green: the source's density; cyan ticks: one batch of $n$ draws; yellow: its largest, falling into the pile.
- Below: the pile of largest values (cyan bars), the density of the exact law $F(x)^n$ (green) and its limit (orange, dashed).
- On the right, by tab: where the largest sits as $n$ grows, the three shapes, a simulated century, thirty years fitted two ways, records, and Gumbel noise.

> Try first "the largest of 10, 100, 1000", then press $n = 10$, 100 and 1000 over the pile.

see: clt, exponential, heavytails, multinomial
