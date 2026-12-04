# The idea

How far is a sample's mean from the true mean? In standard errors, the answer is a bell number, but only if the true spread $\sigma$ is known. In practice it is not, and the sample's own spread $s$ stands in for it. Then the answer follows Student's $t$ distribution: a bell with heavier tails, because $s$ itself varies from sample to sample. Here: where the $t$ comes from, how heavy its tails are, and what using the bell instead costs. You need the bell, the standard error and confidence intervals.

# The mathematics

## Where the $t$ comes from

Take $n$ values from a bell with mean $\mu$ and spread $\sigma$; call their mean $\bar x$ and their spread $s$ (the root of their squared deviations summed and divided by $n - 1$). Then

$$ z = \frac{\bar x - \mu}{\sigma/\sqrt n}, \qquad t = \frac{\bar x - \mu}{s/\sqrt n} = z \, \frac{\sigma}{s} $$

$z$ is a standard bell number $Z$. Write $V = (n - 1)s^2/\sigma^2$: it is chi-square with $\nu = n - 1$ degrees of freedom (one fewer than $n$, because the deviations $x_i - \bar x$ must add up to 0). For samples from a bell, and only for them, $\bar x$ and $s$ are independent, so $Z$ and $V$ are, and

$$ t = \frac{Z}{\sqrt{V/\nu}} $$

That ratio's distribution is Student's $t$ with $\nu$ degrees of freedom. Its density is

$$ f(t) = \frac{\Gamma\left(\frac{\nu + 1}{2}\right)}{\sqrt{\nu\pi}\;\Gamma\left(\frac{\nu}{2}\right)} \left(1 + \frac{t^2}{\nu}\right)^{-(\nu + 1)/2} $$

## Its tails

When $s$ comes out much smaller than $\sigma$, $t$ is thrown far out, and often enough: the chance that $s$ falls below a small share $\varepsilon$ of $\sigma$ shrinks only like $\varepsilon^{\nu}$. So the density falls like the power $|t|^{-(\nu + 1)}$, a straight line on logarithmic axes, where the bell's falls like $e^{-t^2/2}$. A moment $E|t|^k$ exists only for $k < \nu$: at $\nu = 1$ (the Cauchy) there is no mean, at $\nu = 2$ no variance, and from $\nu = 3$ the variance is $\nu/(\nu - 2)$. As $\nu$ grows, $s$ settles on $\sigma$ and the $t$ tends to the bell.

Example: for $\nu = 2$ the cumulative curve is $F(t) = \frac{1}{2} + t / (2\sqrt{t^2 + 2})$. So the share beyond $\pm 1.96$ is $1 - 1.96/\sqrt{1.96^2 + 2} = 1 - 1.96/2.417 = 0.189$, nearly four times the bell's 0.05; and 95 % lies within $\pm 4.30$, where $t/\sqrt{t^2 + 2} = 0.95$.

## A bell of unsure width

Given $V$, $t$ is a bell of variance $\nu/V$, that is of precision (one over the variance) $\lambda = V/\nu$, which is gamma-distributed with shape and rate both $\nu/2$. So a $t$ can be drawn in two steps, a precision from that gamma and a value from the bell of that width: it is an average of bells. The same averaging is why a bell model whose variance is unknown, with the usual conjugate prior, predicts a $t$ for the next value.

## What it is for, and where it stops

For values from a bell, $\bar x \pm t_{0.975}\, s/\sqrt n$, with $t_{0.975}$ the $t$'s 95 % point for $\nu = n - 1$, covers $\mu$ in exactly 95 % of samples. With 1.96 instead, five values cover only 87.8 %. For other sources the derivation fails. In the scene's simulations of $t$ intervals at $n = 5$, an exponential source gives 88.4 %, symmetric heavy tails 96.3 %, and a heavy right tail 80.2 %. Fitted as a model, a $t$ lets a wild value count for less than a bell would.

# In the picture

- The strip: samples arriving, each with its values (cyan), $\bar x$ and $\bar x \pm s$ (yellow), against $\mu$ and $\mu \pm \sigma$ (green).
- The piles: $z$ over the bell (orange) and $t$ over Student's $t$ (green); pink bars lie beyond $\pm 1.96$.
- The lenses: the tails (linear or logarithmic axes), $t$ against $s$, bells averaged into a $t$, coverage against $n$, and a $t$ and a bell fitted to data with one wild value.

> Try first "three values per sample", then "1.96 with five values".

see: normal, chisqf, intervals, heavytails
