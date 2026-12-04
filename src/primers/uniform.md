# The idea

A uniform number is as likely to fall in any stretch of its interval as in any other as long: its density is flat. A computer's random numbers are uniform from 0 to 1. A simulation makes every other random number from them, and a right model turns continuous data back into them. The scene uses the density $f$, the cumulative curve $F(x) = P(X \le x)$ and the quantile function $Q$, $F$ read the other way.

# The mathematics

## Flat, and where the 12 comes from

On $a$ to $b$ the density is $1/(b - a)$, the mean is the middle, $m = (a + b)/2$, and the variance is the average squared distance from it. With $h = (b - a)/2$, the squared distance $(x - m)^2$ is a parabola, 0 in the middle and $h^2$ at the ends, and its average over the interval is a third of that:

$$ \operatorname{Var} X = \frac{h^2}{3} = \frac{(b - a)^2}{12} $$

A fair die with faces 1 to $n$ has variance $(n^2 - 1)/12$: for six faces, $35/12 \approx 2.92$. Of all densities on $a$ to $b$, the uniform has the largest entropy, $\ln(b - a)$.

## From uniform to anything

For $U$ uniform on 0 to 1,

$$ X = Q(U) \text{ has the cumulative curve } F $$

because $Q(U) \le x$ exactly when $U \le F(x)$, which has chance $F(x)$. Where $f$ is continuous and $f(x) > 0$, the slope of $Q$ is $1/f(x)$: where the curve is nearly flat, many $u$ land close together. For a count, $Q$ is a staircase, and each step is as wide as its count's chance.

Example: the exponential with rate 1 has $Q(u) = -\ln(1 - u)$, so $u = 0.5$ gives $x = \ln 2 \approx 0.693$, its median.

A second way: throw points evenly into a box over a density on 0 to 1, of height $M$ at least its peak; keep those under the curve. The kept points' $x$ have the density $f$; on average a share $1/M$ is kept.

## And back

If $X$ is continuous with cumulative curve $F$, the same fact read backwards gives

$$ F(X) \text{ is uniform on 0 to 1} $$

So data put through the right model's $F$ come out uniform. For normal data, a normal model too narrow (its tails too light) gives too many values near 0 and 1; one too wide, a hump; a shifted one, a slope. A $p$-value of a continuous statistic is such a value: uniform when the null hypothesis is true and fixes that statistic's distribution. For a count, $F(X)$ takes only the values $F(0), F(1), \ldots$, so it is not uniform.

## Sums, order and the largest

The sum of $n$ independent uniform numbers has a density made of $n$ polynomial pieces: flat, a triangle, three arcs of parabola; by twelve, less 6, its cumulative curve stays within 0.0024 of the standard bell's.

Sort $n$ of them. The $k$-th smallest is below $x$ exactly when at least $k$ of the $n$ are, which makes it

$$ X_{(k)} \sim \mathrm{Beta}(k,\ n - k + 1) $$

The $n + 1$ gaps they leave, ends included, all have the distribution $\mathrm{Beta}(1, n)$, with mean $1/(n + 1)$.

On 0 to 1 the largest of $n$ is below $x$ with chance $x^n$. For data from 0 to an unknown $b$, the largest seen is the most likely $b$ but averages $nb/(n + 1)$: too low. Both $(n + 1)/n$ times it and twice the mean are right on average; their spreads are $b/\sqrt{n(n + 2)}$, falling like $1/n$, and $b/\sqrt{3n}$, falling only like $1/\sqrt{n}$.

# In the picture

- The cyan strip: uniform numbers from 0 to 1 (in "and back", the data's $F(x)$).
- Green: the distribution made or followed: $Q$, $f$, the beta humps, the true $b$.
- Purple: the model of "and back".
- In "the largest": pink the largest, yellow $(n + 1)/n$ times it, orange twice the mean.
- The white dot: drag it to send one $u$ through $Q$.

> Try first "any distribution from a uniform one", then click "a count" over the picture.

see: distributions, beta, exponential, pvalues
