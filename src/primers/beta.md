# The idea

The beta distribution describes a number between 0 and 1 that is not known, most often a chance or a share. Two numbers, $a$ and $b$, set its shape. It turns up in ways that look unrelated (a belief about a chance, the $k$-th smallest of some random numbers, the share an urn settles on), and the scene runs each by chance to show them piling up under one curve. You need the idea of a density (area is probability) and the binomial count.

# The mathematics

## The density and its shapes

For $a > 0$ and $b > 0$,

$$ f(x) = \frac{x^{a-1}(1-x)^{b-1}}{B(a, b)}, \qquad 0 < x < 1 $$

where $B(a, b)$ makes the area 1. Near 0 the factor $x^{a-1}$ decides: with $a > 1$ the density falls to 0 there, with $a = 1$ it stays finite, with $a < 1$ it rises without limit (the area stays 1). Near 1, $b$ does the same. So both above 1 give one hump, its peak at $(a - 1)/(a + b - 2)$; both below 1 pile it up at both ends; one below and one above pile it up against one end; $a = b$ makes it symmetric; $a = b = 1$ makes it flat. Its mean $m$ and variance are

$$ m = \frac{a}{a + b}, \qquad \operatorname{Var} = \frac{m(1 - m)}{a + b + 1} $$

so the mean says where it is and the count $a + b$ how tight.

Example: $\mathrm{Beta}(2, 5)$ has mean $2/7 = 0.286$ and peak $1/5 = 0.2$; its variance is $(2/7)(5/7)/8 = 0.0255$, a standard deviation of 0.160.

## Three ways of making it

A belief. Start from a flat belief about a chance $p$, $\mathrm{Beta}(1, 1)$. Seeing $h$ successes and $t$ failures multiplies it by $p^h (1-p)^t$ and rescales it to area 1: $\mathrm{Beta}(1 + h, 1 + t)$. Its mean, $(h + 1)/(h + t + 2)$, is the chance, under this belief, that the next try succeeds: after $n$ successes in $n$ tries, $(n + 1)/(n + 2)$, not 1.

Order. Sort $n$ independent uniform numbers on 0 to 1. For the $k$-th smallest to be near $x$, $k - 1$ of the others must fall below $x$ and $n - k$ above, so its density is

$$ \frac{n!}{(k-1)!\,(n-k)!}\, x^{k-1}(1-x)^{n-k} $$

which is $\mathrm{Beta}(k, n - k + 1)$.

A share. Begin an urn with $a$ red and $b$ blue balls; draw one, put it back with another of its colour, and repeat. Each urn's share of red settles, each at its own value, and those values are spread as $\mathrm{Beta}(a, b)$. So is $X/(X + Y)$ for independent gamma amounts $X$ and $Y$ of shapes $a$ and $b$ and one rate.

## The tie with the binomial

"The $k$-th smallest of $n$ uniform numbers is below $p$" says the same as "at least $k$ of the $n$ are below $p$", and that count is binomial. So, writing $X_{(k)}$ for the $k$-th smallest, the beta's area left of $p$ is a binomial tail:

$$ P(X_{(k)} \le p) = \sum_{j=k}^{n} \binom{n}{j} p^j (1-p)^{n-j} $$

For $k = 3$, $n = 10$, $p = 0.3$ both are 0.617. This is why the usual "exact" confidence limits for a chance are beta quantiles.

## Ahead or behind

A fair walk goes up one on heads and down one on tails. For long walks, the share of the time it spends above 0 is spread as $\mathrm{Beta}(\tfrac12, \tfrac12)$, density $1/(\pi\sqrt{x(1-x)})$, lowest at one half. This is a limit: for walks of 2 000 steps the exact law's cumulative curve is within 0.018 of it.

# In the picture

- Green on top: $\mathrm{Beta}(a, b)$, its middle 95 % shaded; white, its mean (solid) and median (dashed); the dot, its peak. Drag the green dots.
- Cyan bars: what the face below has made, piling up under the curve.
- The map: $a$ across, $b$ up; the white line keeps the mean, the orange curve $a + b$.
- Yellow, in the faces: what each run picks out. Pink: the two equal areas of the tie.

> Try first "the gallery of shapes", then "the $k$-th of $n$".

see: bayes, uniform, gamma, conjugate
