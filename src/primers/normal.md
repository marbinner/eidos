# The idea

The normal distribution, the bell curve, describes a number most often near one value and ever more rarely far from it, equally on both sides. Its two numbers are the mean $\mu$, where it is centred, and the standard deviation $\sigma$, how wide it is. Sums of many small independent pieces of finite variance come close to it. It leans on "Mean, spread and shape" and "Central limit theorem".

# The mathematics

## Two numbers and a parabola

The density of the bell is

$$ f(x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-(x-\mu)^2/(2\sigma^2)} $$

Every bell is the standard one ($\mu = 0$, $\sigma = 1$) moved and stretched: $z = (x - \mu)/\sigma$ has the standard bell. So every bell has the same share within $k\sigma$ of its mean: 68.27 %, 95.45 % and 99.73 % for $k = 1$, 2 and 3. The curve bends (its second derivative changes sign) at $\mu \pm \sigma$. Its logarithm is a downward parabola,

$$ \ln f(x) = -\frac{(x-\mu)^2}{2\sigma^2} - \ln\left(\sigma\sqrt{2\pi}\right) $$

so its tails fall ever faster: the chance beyond $k\sigma$ is 0.0027 for $k = 3$ and $5.7 \times 10^{-7}$ for $k = 5$. A two-sided exponential with the same spread loses the same factor, $e^{-\sqrt{2}} = 0.24$, at every step of $k$, and so is far more likely far out.

## Adding two

If $X$ and $Y$ are independent, with densities $f_X$ and $f_Y$, the density of $X + Y$ at $s$ is

$$ h(s) = \int f_X(x)\, f_Y(s - x)\, dx $$

the area under the product of $f_X$ with $f_Y$ placed so that $x + y = s$. For independent $X$ and $Y$ of any shape with finite variances, the means add and the variances add. Two bells add to a bell, with mean $\mu_X + \mu_Y$ and spread $\sqrt{\sigma_X^2 + \sigma_Y^2}$: spreads 3 and 4 give $\sqrt{9 + 16} = 5$, not 7. An average of $n$ independent copies has spread $\sigma/\sqrt{n}$.

## What only the bell does

Each is a theorem with conditions, shown here, not proved.

- Of all densities with a given mean and variance, the bell has the largest entropy $-\int f \ln f\,dx$. With $\sigma = 1$: $\tfrac12 \ln(2\pi e) = 1.419$, against 1.347 for the two-sided exponential, 1.242 for a flat block.
- Among distributions of finite, non-zero variance, only the bell comes back when independent copies of it are added, moved and rescaled; that is why the central limit theorem lands on it.
- For samples of two or more independent draws from one distribution of finite, non-zero variance, the sample's mean and standard deviation are independent only if it is normal.
- If two independent coordinates have a joint distribution unchanged by every turn about the origin, both are normal with mean 0 and the same spread (or both always 0). For standard bells, $f(x)\,f(y) \propto e^{-(x^2 + y^2)/2}$ depends on the distance from the origin alone.

## Relatives

For standard normal $Z$: $Z^2$ is chi-square with 1 degree of freedom, a sum of $k$ independent squares chi-square with $k$; the ratio of two independent standard normals is Cauchy; $e^Z$ is log-normal. For $n$ independent values from one bell, their mean less $\mu$, over its estimated standard error, is Student's $t$ with $n - 1$ degrees of freedom. The generating function $E[e^{tX}] = e^{\mu t + \sigma^2 t^2/2}$ is the exponential of a quadratic, so every cumulant after the second is 0.

## Is it a bell?

A quantile plot puts a sample's sorted values against a bell's values at the same ranks. A bell's sample lies near a straight line; a skewed one's dots bend, a heavy-tailed one's bend away from the line at both ends, a bounded one's flatten there.

# In the picture

- Green: the distribution shown, or the one the values come from. White dots: the peak at $\mu$ and the bends at $\mu \pm \sigma$.
- Orange: what it is compared with; blue: a sum; pink: what goes wrong.
- Cyan: simulated; yellow: worked out from a sample; purple: the bell, only assumed.

> Try first "one, two, three $\sigma$", then "five sigma".

see: moments, clt, gauss2, maxent
