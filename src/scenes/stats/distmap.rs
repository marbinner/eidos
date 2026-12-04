//! How the distributions are related: a map of the course's distributions, with a
//! demonstration that runs on every road between two of them.
//!
//! The places are the distributions, grouped on the map by what they are about (counts;
//! waits; numbers from 0 to 1; the bell and its kin; tails and extremes). The roads are of
//! six kinds: a special case, a sum or a count of copies, a transformation, a limit, a
//! mixture and conditioning. Each road is a row of [`Road`]: what it takes and gives, the
//! exact law of what it gives at each value of its parameter, the law it leads to, and
//! how one draw is made by the operation itself (added, squared, divided, sorted, kept or
//! thrown away). A run makes 2 000 draws on a logarithmic clock, so that the first can be
//! watched one at a time, and compares them with the law the road leads to by the
//! largest gap between the two cumulative curves: for an exact road that gap is sampling
//! error alone, for a limit it is shown against the exact gap between the two laws, which
//! shrinks as the parameter grows. The statements are held by the tests at the end of the
//! file, each against an independent computation (a sum, an integral, a convolution).

use super::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, BUTTONS, CURVES, MARKS, OWN};
use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "distmap",
    title: "How the distributions are related",
    group: TOGETHER,
    blurb: "A map of the distributions with a live demonstration on every road: sums, limits, transformations, mixtures and special cases that turn one into another.",
    make: |_| Box::new(DistMap::create()),
};

use crate::math::laws::{self, AnyLaw, BetaBinomial, Dirichlet, Gumbel, Hypergeometric, Law, Multinomial, NegativeBinomial, Pareto, Weibull};
use crate::math::stats::{normal, unit, Dist};

// ----- the places ----------------------------------------------------------------------------

/// The regions of the map: what the distributions in each are about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Counts,
    Waits,
    Unit,
    Bell,
    Tails,
}

impl Region {
    const ALL: [Region; 5] = [Region::Counts, Region::Waits, Region::Unit, Region::Bell, Region::Tails];

    fn name(self) -> &'static str {
        match self {
            Region::Counts => "counts",
            Region::Waits => "waits",
            Region::Unit => "on 0 to 1",
            Region::Bell => "the bell and its kin",
            Region::Tails => "tails and extremes",
        }
    }
}

/// The distributions on the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Place {
    Bernoulli,
    Binomial,
    Geometric,
    NegBin,
    Poisson,
    Hyper,
    Multinomial,
    BetaBin,
    Uniform,
    Beta,
    Dirichlet,
    Exponential,
    Gamma,
    Weibull,
    Normal,
    ChiSquare,
    StudentT,
    F,
    Cauchy,
    LogNormal,
    Pareto,
    Gumbel,
}

impl Place {
    const ALL: [Place; 22] = [
        Place::Bernoulli,
        Place::Binomial,
        Place::Geometric,
        Place::NegBin,
        Place::Poisson,
        Place::Hyper,
        Place::Multinomial,
        Place::BetaBin,
        Place::Uniform,
        Place::Beta,
        Place::Dirichlet,
        Place::Exponential,
        Place::Gamma,
        Place::Weibull,
        Place::Normal,
        Place::ChiSquare,
        Place::StudentT,
        Place::F,
        Place::Cauchy,
        Place::LogNormal,
        Place::Pareto,
        Place::Gumbel,
    ];

    fn index(self) -> usize {
        self as usize
    }

    fn name(self) -> &'static str {
        match self {
            Place::Bernoulli => "Bernoulli",
            Place::Binomial => "binomial",
            Place::Geometric => "geometric",
            Place::NegBin => "negative binomial",
            Place::Poisson => "Poisson",
            Place::Hyper => "hypergeometric",
            Place::Multinomial => "multinomial",
            Place::BetaBin => "beta-binomial",
            Place::Uniform => "uniform",
            Place::Beta => "beta",
            Place::Dirichlet => "Dirichlet",
            Place::Exponential => "exponential",
            Place::Gamma => "gamma",
            Place::Weibull => "Weibull",
            Place::Normal => "normal",
            Place::ChiSquare => "chi-square",
            Place::StudentT => "Student's $t$",
            Place::F => "$F$",
            Place::Cauchy => "Cauchy",
            Place::LogNormal => "log-normal",
            Place::Pareto => "Pareto",
            Place::Gumbel => "Gumbel",
        }
    }

    /// The name on a narrow map.
    fn short(self) -> &'static str {
        match self {
            Place::NegBin => "neg. binomial",
            Place::Hyper => "hypergeom.",
            Place::Multinomial => "multinom.",
            Place::BetaBin => "beta-binom.",
            Place::Exponential => "exponent.",
            Place::StudentT => "$t$",
            _ => self.name(),
        }
    }

    #[cfg(test)]
    fn region(self) -> Region {
        match self {
            Place::Bernoulli | Place::Binomial | Place::Geometric | Place::NegBin | Place::Poisson | Place::Hyper | Place::Multinomial | Place::BetaBin => Region::Counts,
            Place::Uniform | Place::Beta | Place::Dirichlet => Region::Unit,
            Place::Exponential | Place::Gamma | Place::Weibull => Region::Waits,
            Place::Normal | Place::ChiSquare | Place::StudentT | Place::F => Region::Bell,
            Place::Cauchy | Place::LogNormal | Place::Pareto | Place::Gumbel => Region::Tails,
        }
    }

    /// What it is the answer to: the line shown when it is chosen.
    fn question(self) -> &'static str {
        match self {
            Place::Bernoulli => r"One try: 1 if it succeeds (chance $p$), else 0.",
            Place::Binomial => r"How many of $n$ independent tries succeed, each with chance $p$?",
            Place::Geometric => r"On which try does the first success come? (Counted 1, 2, …; some books count the failures before it, 0, 1, ….)",
            Place::NegBin => r"How many failures come before the $r$-th success? (Some books count the tries, $r$ more.)",
            Place::Poisson => r"How many events come in a fixed time, when they come independently at a steady rate?",
            Place::Hyper => r"How many marked items are among $n$ drawn without putting back from $N$ items of which $K$ are marked?",
            Place::Multinomial => r"How many of $n$ independent draws fall in each of $k$ categories?",
            Place::BetaBin => r"How many of $n$ tries succeed when their common chance is itself uncertain, drawn from a beta?",
            Place::Uniform => r"A number equally likely to be anywhere in an interval: what a computer's random numbers imitate.",
            Place::Beta => r"A number from 0 to 1: the $k$-th smallest of uniform numbers, or one gamma's share of a total.",
            Place::Dirichlet => r"Several shares that add up to 1: independent gammas divided by their total.",
            Place::Exponential => r"How long until the next event, when events come at a steady rate and the wait has no memory?",
            Place::Gamma => r"How long until the $k$-th event? (Rate $\lambda$ here; some books use the scale $1/\lambda$.)",
            Place::Weibull => r"How long does a thing last whose chance of ending, at each age, grows (or falls) as a power of its age?",
            Place::Normal => r"What a sum of many small independent pieces, none of them dominant, comes close to.",
            Place::ChiSquare => r"The sum of $\nu$ squared independent standard normal numbers; also how a normal sample's variance $S^2$ varies: from $n$ values, $(n-1)S^2/\sigma^2$ is chi-square with $n - 1$.",
            Place::StudentT => r"A standard normal number divided by an independent estimate of its spread.",
            Place::F => r"The ratio of two independent estimates of one variance, each from a normal sample.",
            Place::Cauchy => r"The ratio of two independent standard normal numbers: tails so heavy it has no mean.",
            Place::LogNormal => r"A number whose logarithm is normal: a common model for a product of many positive factors.",
            Place::Pareto => r"A size above a threshold $x_m$ whose chance of passing $x$ falls as the power $(x_m/x)^\alpha$.",
            Place::Gumbel => r"Where the largest of many independent draws from one law settles, once centred and scaled, for many laws whose tails fall faster than any power: the exponential, the gamma, the normal, the log-normal. Not every law's largest settles: a Poisson or geometric count's does not.",
        }
    }

    /// A law of the family with typical parameters, for its picture on the map.
    fn thumb(self) -> AnyLaw {
        match self {
            Place::Bernoulli => Dist::Bernoulli { p: 0.3 }.into(),
            Place::Binomial => Dist::Binomial { n: 10, p: 0.3 }.into(),
            Place::Geometric => Dist::Geometric { p: 0.3 }.into(),
            Place::NegBin => NegativeBinomial { r: 3.0, p: 0.4 }.into(),
            Place::Poisson => Dist::Poisson { mean: 3.0 }.into(),
            Place::Hyper => Hypergeometric { population: 30, successes: 12, draws: 10 }.into(),
            // (one count of each: a multinomial's count is binomial, a Dirichlet's share beta)
            Place::Multinomial => Dist::Binomial { n: 8, p: 0.5 }.into(),
            Place::BetaBin => BetaBinomial { n: 10, a: 0.8, b: 1.2 }.into(),
            Place::Uniform => Dist::Uniform { lo: 0.0, hi: 1.0 }.into(),
            Place::Beta => Dist::Beta { a: 2.0, b: 4.0 }.into(),
            Place::Dirichlet => Dist::Beta { a: 2.0, b: 2.0 }.into(),
            Place::Exponential => Dist::Exponential { rate: 1.0 }.into(),
            Place::Gamma => Dist::Gamma { shape: 3.0, rate: 1.0 }.into(),
            Place::Weibull => Weibull { scale: 1.0, shape: 2.0 }.into(),
            Place::Normal => Dist::STANDARD_NORMAL.into(),
            Place::ChiSquare => Dist::ChiSquare { df: 4.0 }.into(),
            Place::StudentT => Dist::StudentT { df: 2.0 }.into(),
            Place::F => Dist::F { d1: 5.0, d2: 10.0 }.into(),
            Place::Cauchy => Dist::Cauchy { centre: 0.0, scale: 1.0 }.into(),
            Place::LogNormal => Dist::LogNormal { mu: 0.0, sigma: 0.6 }.into(),
            Place::Pareto => Pareto { scale: 1.0, shape: 2.0 }.into(),
            Place::Gumbel => Gumbel { location: 0.0, scale: 1.0 }.into(),
        }
    }

    /// Where it stands on the map: across and down, from 0 to 1.
    fn at(self) -> Vec2 {
        let (x, y) = match self {
            Place::Bernoulli => (0.077, 0.092),
            Place::Binomial => (0.899, 0.084),
            Place::Geometric => (0.144, 0.193),
            Place::NegBin => (0.272, 0.326),
            Place::Poisson => (0.804, 0.317),
            Place::Hyper => (0.295, 0.049),
            Place::Multinomial => (0.732, 0.216),
            Place::BetaBin => (0.360, 0.240),
            Place::Uniform => (0.747, 0.423),
            Place::Beta => (0.576, 0.453),
            Place::Dirichlet => (0.788, 0.586),
            Place::Exponential => (0.089, 0.409),
            Place::Gamma => (0.373, 0.477),
            Place::Weibull => (0.377, 0.587),
            Place::Normal => (0.885, 0.745),
            Place::ChiSquare => (0.732, 0.721),
            Place::StudentT => (0.409, 0.797),
            Place::F => (0.396, 0.686),
            Place::Cauchy => (0.244, 0.885),
            Place::LogNormal => (0.237, 0.967),
            Place::Pareto => (0.076, 0.749),
            Place::Gumbel => (0.231, 0.678),
        };
        Vec2::new(x, y)
    }
}

// ----- the roads ---------------------------------------------------------------------------

/// The kinds of road, each drawn its own way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Special,
    Sum,
    Transform,
    Limit,
    Mixture,
    Condition,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Special => "a special case",
            Kind::Sum => "a sum or a count of copies",
            Kind::Transform => "a transformation",
            Kind::Limit => "a limit",
            Kind::Mixture => "a mixture",
            Kind::Condition => "conditioning",
        }
    }

    /// The sign on its badge.
    fn sign(self) -> &'static str {
        match self {
            Kind::Special => "$=$",
            Kind::Sum => "$+$",
            Kind::Transform => "$g$",
            Kind::Limit => r"$\infty$",
            Kind::Mixture => r"$\sim$",
            Kind::Condition => r"$\mid$",
        }
    }

    /// How its line is dashed: (period, share drawn) in pixels; a period of 0 is solid.
    fn dash(self) -> (f32, f32) {
        match self {
            Kind::Special => (5.0, 0.35),
            Kind::Limit => (10.0, 0.6),
            _ => (0.0, 1.0),
        }
    }
}

/// How one draw of a road is shown being made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    /// Tries in a row, each a success or not (pieces 1 or 0).
    Tries,
    /// Pieces laid end to end along a line from 0: their sum is where the last ends.
    Hops,
    /// Waits laid end to end along a time line, the events counted up to time 1.
    Window,
    /// One number put through a function.
    Map,
    /// Two numbers combined into one.
    Two,
    /// Several numbers, one of them picked (the k-th smallest, the largest) or averaged.
    Dots,
    /// Lengths end to end, then shrunk to a total of 1: shares.
    Shares,
    /// A parameter drawn first, then a draw with that parameter.
    Mixed,
    /// Counts of several kinds, kept only when their total is the one asked for.
    Kept,
    /// A draw from the source law as it is.
    Plain,
}

/// The roads of the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Road {
    BernBin,
    BernGeom,
    BinBern,
    NbGeom,
    GeomNb,
    ExpGamma,
    GammaExp,
    GammaChi,
    BetaUnif,
    TCauchy,
    MultBin,
    DirBeta,
    ExpPois,
    NormChi,
    NormNorm,
    PoisPois,
    CauchyAvg,
    NormLogn,
    UnifExp,
    ExpWeib,
    ExpPareto,
    NormCauchy,
    NormChiT,
    ChiF,
    TF,
    GammaBeta,
    GammaDir,
    UnifBeta,
    BinPois,
    BinNorm,
    PoisNorm,
    GammaNorm,
    ChiNorm,
    TNorm,
    HyperBin,
    NbPois,
    GeomExp,
    ExpGumbel,
    PoisNb,
    BinBetaBin,
    NormT,
    PoisMult,
    PoisBin,
    BinHyper,
}

/// What a road is, apart from how its draws are made.
struct Spec {
    kind: Kind,
    from: Place,
    /// A second ingredient (the chi-square under Student's t, the gamma a mean is drawn from).
    with: Option<Place>,
    to: Place,
    /// The operation in a few symbols.
    title: &'static str,
    /// What it says, with its conditions.
    says: &'static str,
    /// The parameter that moves (empty if none), its values, and which is shown first.
    param: &'static str,
    values: &'static [f64],
    first: usize,
    /// For a special case that holds at one value of the parameter only: that value.
    special: Option<f64>,
    style: Style,
}

use Kind::*;
use Place as P;

const SPECS: [Spec; 44] = [
    Spec {
        kind: Sum,
        from: P::Bernoulli,
        with: None,
        to: P::Binomial,
        title: r"$X_1 + \cdots + X_n$",
        says: r"The number of successes in $n$ independent tries, each a success with chance $p = 0.3$, is binomial $(n, p)$: the sum of $n$ independent Bernoulli $(p)$ numbers.",
        param: "$n$",
        values: &[1.0, 2.0, 5.0, 10.0, 30.0],
        first: 3,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Sum,
        from: P::Bernoulli,
        with: None,
        to: P::Geometric,
        title: "tries to the first success",
        says: r"Independent tries, each a success with chance $p$, until the first success: the number of tries it takes, counted 1, 2, …, is geometric $(p)$.",
        param: "$p$",
        values: &[0.5, 0.3, 0.1],
        first: 1,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Special,
        from: P::Binomial,
        with: None,
        to: P::Bernoulli,
        title: "$n = 1$",
        says: r"A binomial count of one try is a Bernoulli number: 1 with chance $p$, else 0. Here $p = 0.3$; with more tries the two part.",
        param: "$n$",
        values: &[1.0, 2.0, 3.0, 5.0],
        first: 0,
        special: Some(1.0),
        style: Style::Plain,
    },
    Spec {
        kind: Special,
        from: P::NegBin,
        with: None,
        to: P::Geometric,
        title: "$r = 1$",
        says: r"The tries up to the $r$-th success are $X + r$, $X$ the negative binomial count of the failures before it. With $r = 1$ they are the tries up to the first: geometric $(p)$. Here $p = 0.3$.",
        param: "$r$",
        values: &[1.0, 2.0, 3.0, 5.0],
        first: 0,
        special: Some(1.0),
        style: Style::Plain,
    },
    Spec {
        kind: Sum,
        from: P::Geometric,
        with: None,
        to: P::NegBin,
        title: r"$(G_1 - 1) + \cdots + (G_r - 1)$",
        says: r"Tries with chance $p = 0.3$, until $r$ successes: the failures before each success are $G_i - 1$, $G_i$ geometric, all independent, and their total, the failures before the $r$-th success, is negative binomial $(r, p)$.",
        param: "$r$",
        values: &[1.0, 2.0, 3.0, 5.0, 10.0],
        first: 2,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Sum,
        from: P::Exponential,
        with: None,
        to: P::Gamma,
        title: r"$E_1 + \cdots + E_k$",
        says: r"Add $k$ independent exponential waits, each of rate $\lambda = 1$: the time of the $k$-th event is gamma (shape $k$, rate $\lambda$). The rates must be equal.",
        param: "$k$",
        values: &[1.0, 2.0, 3.0, 5.0, 10.0],
        first: 2,
        special: None,
        style: Style::Hops,
    },
    Spec {
        kind: Special,
        from: P::Gamma,
        with: None,
        to: P::Exponential,
        title: "shape 1",
        says: r"A gamma of shape $k = 1$ and rate $\lambda$ is the exponential of rate $\lambda$, density $\lambda e^{-\lambda x}$. Here $\lambda = 1$; other shapes part from it.",
        param: "shape $k$",
        values: &[0.5, 1.0, 2.0, 4.0],
        first: 1,
        special: Some(1.0),
        style: Style::Plain,
    },
    Spec {
        kind: Special,
        from: P::Gamma,
        with: None,
        to: P::ChiSquare,
        title: r"shape $\nu/2$, rate $1/2$",
        says: r"The chi-square with $\nu$ degrees of freedom is the gamma of shape $\nu/2$ and rate $1/2$, for every $\nu$: draws of that gamma land under the chi-square's curve.",
        param: r"$\nu$",
        values: &[1.0, 2.0, 3.0, 5.0, 10.0],
        first: 2,
        special: None,
        style: Style::Plain,
    },
    Spec {
        kind: Special,
        from: P::Beta,
        with: None,
        to: P::Uniform,
        title: "$a = b = 1$",
        says: r"The beta $(a, b)$ density is in proportion to $x^{a-1}(1-x)^{b-1}$ on 0 to 1. With $a = b = 1$ it is flat: the uniform on 0 to 1.",
        param: "$a = b$",
        values: &[0.5, 1.0, 2.0, 4.0],
        first: 1,
        special: Some(1.0),
        style: Style::Plain,
    },
    Spec {
        kind: Special,
        from: P::StudentT,
        with: None,
        to: P::Cauchy,
        title: r"$\nu = 1$",
        says: r"Student's $t$ with one degree of freedom is the standard Cauchy, density $1/(\pi(1 + x^2))$. With more, its tails are lighter.",
        param: r"$\nu$",
        values: &[1.0, 2.0, 5.0, 30.0],
        first: 0,
        special: Some(1.0),
        style: Style::Plain,
    },
    Spec {
        kind: Special,
        from: P::Multinomial,
        with: None,
        to: P::Binomial,
        title: "one count",
        says: r"Any one count of a multinomial is binomial: of $n = 10$ draws, each in category 1 with chance $p_1 = 0.3$, the number in category 1 is binomial $(n, p_1)$, however many categories share the rest. With two categories the multinomial is that count and $n$ less it.",
        param: "categories $k$",
        values: &[2.0, 3.0, 5.0],
        first: 1,
        special: None,
        style: Style::Kept,
    },
    Spec {
        kind: Special,
        from: P::Dirichlet,
        with: None,
        to: P::Beta,
        title: "one share",
        says: r"One share of a Dirichlet $(\alpha_1, \ldots, \alpha_k)$ is beta $(\alpha_1, \alpha_0 - \alpha_1)$, $\alpha_0$ their total; with two shares the Dirichlet is the beta. Here $\alpha_1 = 2$ and the others add up to 3: the first share is beta $(2, 3)$.",
        param: "shares $k$",
        values: &[2.0, 3.0, 5.0],
        first: 1,
        special: None,
        style: Style::Shares,
    },
    Spec {
        kind: Sum,
        from: P::Exponential,
        with: None,
        to: P::Poisson,
        title: "events by time 1",
        says: r"Events whose waits, one after another, are independent exponentials of rate $\lambda$: the number that come by time 1 is Poisson with mean $\lambda$.",
        param: r"$\lambda$",
        values: &[0.5, 1.0, 3.0, 10.0],
        first: 2,
        special: None,
        style: Style::Window,
    },
    Spec {
        kind: Sum,
        from: P::Normal,
        with: None,
        to: P::ChiSquare,
        title: r"$Z_1^2 + \cdots + Z_\nu^2$",
        says: r"The sum of the squares of $\nu$ independent standard normal numbers is chi-square with $\nu$ degrees of freedom; one square alone is chi-square with 1.",
        param: r"$\nu$",
        values: &[1.0, 2.0, 3.0, 5.0, 10.0],
        first: 2,
        special: None,
        style: Style::Hops,
    },
    Spec {
        kind: Sum,
        from: P::Normal,
        with: None,
        to: P::Normal,
        title: r"$X_1 + \cdots + X_n$",
        says: r"Independent normal numbers add up to a normal one, their means adding and their variances adding: $n$ of them, each of mean 0.5 and standard deviation 1, give mean $0.5n$ and standard deviation $\sqrt{n}$.",
        param: "$n$",
        values: &[2.0, 3.0, 5.0, 10.0],
        first: 1,
        special: None,
        style: Style::Hops,
    },
    Spec {
        kind: Sum,
        from: P::Poisson,
        with: None,
        to: P::Poisson,
        title: r"$N_1 + \cdots + N_n$",
        says: r"Independent Poisson counts add up to a Poisson count, their means adding: $n$ counts of mean 1.5 give one of mean $1.5n$.",
        param: "$n$",
        values: &[2.0, 3.0, 5.0, 10.0],
        first: 1,
        special: None,
        style: Style::Hops,
    },
    Spec {
        kind: Sum,
        from: P::Cauchy,
        with: None,
        to: P::Cauchy,
        title: r"$(C_1 + \cdots + C_n)/n$",
        says: r"The average of $n$ independent standard Cauchy numbers is standard Cauchy again, for every $n$: averaging does not narrow it at all.",
        param: "$n$",
        values: &[1.0, 2.0, 10.0, 100.0, 1000.0],
        first: 2,
        special: None,
        style: Style::Dots,
    },
    Spec {
        kind: Transform,
        from: P::Normal,
        with: None,
        to: P::LogNormal,
        title: "$e^Z$",
        says: r"If $Z$ is normal with mean $\mu$ and standard deviation $\sigma$, $e^Z$ is log-normal $(\mu, \sigma)$: its logarithm is normal. Here $\mu = 0$.",
        param: r"$\sigma$",
        values: &[0.25, 0.5, 1.0],
        first: 1,
        special: None,
        style: Style::Map,
    },
    Spec {
        kind: Transform,
        from: P::Uniform,
        with: None,
        to: P::Exponential,
        title: r"$-\ln U/\lambda$",
        says: r"If $U$ is uniform on 0 to 1, $-\ln U/\lambda$ is exponential of rate $\lambda$: it passes $x$ when $U < e^{-\lambda x}$, which has chance $e^{-\lambda x}$.",
        param: r"$\lambda$",
        values: &[0.5, 1.0, 2.0],
        first: 1,
        special: None,
        style: Style::Map,
    },
    Spec {
        kind: Transform,
        from: P::Exponential,
        with: None,
        to: P::Weibull,
        title: "$E^{1/k}$",
        says: r"If $E$ is exponential of rate 1, $\lambda E^{1/k}$ is Weibull (scale $\lambda$, shape $k$): it passes $x$ with chance $e^{-(x/\lambda)^k}$. Here $\lambda = 1$; $k = 1$ gives the exponential back.",
        param: "$k$",
        values: &[0.5, 1.0, 2.0, 4.0],
        first: 2,
        special: None,
        style: Style::Map,
    },
    Spec {
        kind: Transform,
        from: P::Exponential,
        with: None,
        to: P::Pareto,
        title: r"$e^{E/\alpha}$",
        says: r"If $E$ is exponential of rate 1, $x_m e^{E/\alpha}$ is Pareto (scale $x_m$, shape $\alpha$): it passes $x \ge x_m$ with chance $(x_m/x)^\alpha$. Here $x_m = 1$.",
        param: r"$\alpha$",
        values: &[1.0, 2.0, 3.0],
        first: 1,
        special: None,
        style: Style::Map,
    },
    Spec {
        kind: Transform,
        from: P::Normal,
        with: None,
        to: P::Cauchy,
        title: "$Z_1/Z_2$",
        says: r"The ratio of two independent standard normal numbers is standard Cauchy.",
        param: "",
        values: &[1.0],
        first: 0,
        special: None,
        style: Style::Two,
    },
    Spec {
        kind: Transform,
        from: P::Normal,
        with: Some(P::ChiSquare),
        to: P::StudentT,
        title: r"$Z/\sqrt{V/\nu}$",
        says: r"A standard normal $Z$ divided by $\sqrt{V/\nu}$, with $V$ an independent chi-square of $\nu$ degrees of freedom, is Student's $t$ with $\nu$.",
        param: r"$\nu$",
        values: &[1.0, 2.0, 5.0, 30.0],
        first: 2,
        special: None,
        style: Style::Two,
    },
    Spec {
        kind: Transform,
        from: P::ChiSquare,
        with: None,
        to: P::F,
        title: "$(U/d_1)/(V/d_2)$",
        says: r"Independent chi-square numbers $U$ and $V$ of $d_1$ and $d_2$ degrees of freedom, each divided by its degrees of freedom: their ratio is $F(d_1, d_2)$. Here $d_2 = 10$.",
        param: "$d_1$",
        values: &[1.0, 2.0, 5.0, 10.0],
        first: 2,
        special: None,
        style: Style::Two,
    },
    Spec {
        kind: Transform,
        from: P::StudentT,
        with: None,
        to: P::F,
        title: "$T^2$",
        says: r"The square of Student's $t$ with $\nu$ degrees of freedom is $F(1, \nu)$.",
        param: r"$\nu$",
        values: &[2.0, 5.0, 10.0, 30.0],
        first: 1,
        special: None,
        style: Style::Map,
    },
    Spec {
        kind: Transform,
        from: P::Gamma,
        with: None,
        to: P::Beta,
        title: "$X/(X + Y)$",
        says: r"Independent gammas $X$ and $Y$ of shapes $a$ and $b$ and one rate: the share $X/(X + Y)$ is beta $(a, b)$, whatever the rate. Here $b = 3$.",
        param: "$a$",
        values: &[0.5, 1.0, 2.0, 5.0],
        first: 2,
        special: None,
        style: Style::Shares,
    },
    Spec {
        kind: Transform,
        from: P::Gamma,
        with: None,
        to: P::Dirichlet,
        title: r"$G_i/\textstyle\sum_j G_j$",
        says: r"Independent gammas of shapes $\alpha_1, \ldots, \alpha_k$ and one rate, each divided by their total: the shares are Dirichlet $(\alpha_1, \ldots, \alpha_k)$. Here $\alpha = (2, 3, 1.5)$, measured on the first share, which is beta $(2, 4.5)$.",
        param: "",
        values: &[1.0],
        first: 0,
        special: None,
        style: Style::Shares,
    },
    Spec {
        kind: Transform,
        from: P::Uniform,
        with: None,
        to: P::Beta,
        title: "$k$-th smallest",
        says: r"The $k$-th smallest of $n$ independent uniform numbers on 0 to 1 is beta $(k, n + 1 - k)$. Here $n = 7$.",
        param: "$k$",
        values: &[1.0, 2.0, 4.0, 7.0],
        first: 1,
        special: None,
        style: Style::Dots,
    },
    Spec {
        kind: Limit,
        from: P::Binomial,
        with: None,
        to: P::Poisson,
        title: r"$n \to \infty$, $np = 3$",
        says: r"Binomial $(n, \lambda/n)$ tends to Poisson $(\lambda)$ as $n$ grows: many tries, each unlikely, with $\lambda = 3$ successes expected.",
        param: "$n$",
        values: &[5.0, 10.0, 30.0, 100.0, 1000.0],
        first: 1,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Limit,
        from: P::Binomial,
        with: None,
        to: P::Normal,
        title: r"$n \to \infty$",
        says: r"Binomial $(n, p)$ comes ever closer to the normal of the same mean $np$ and variance $np(1 - p)$ as $n$ grows: a sum of many independent pieces. Here $p = 0.3$.",
        param: "$n$",
        values: &[5.0, 10.0, 30.0, 100.0, 1000.0],
        first: 1,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Limit,
        from: P::Poisson,
        with: None,
        to: P::Normal,
        title: r"$\lambda \to \infty$",
        says: r"Poisson $(\lambda)$ comes ever closer to the normal of mean $\lambda$ and variance $\lambda$ as $\lambda$ grows.",
        param: r"$\lambda$",
        values: &[1.0, 3.0, 10.0, 30.0, 100.0, 1000.0],
        first: 1,
        special: None,
        style: Style::Window,
    },
    Spec {
        kind: Limit,
        from: P::Gamma,
        with: None,
        to: P::Normal,
        title: r"$k \to \infty$",
        says: r"The gamma of shape $k$ and rate 1, the time of the $k$-th event, comes ever closer to the normal of mean $k$ and variance $k$ as $k$ grows.",
        param: "$k$",
        values: &[1.0, 3.0, 10.0, 30.0, 100.0, 1000.0],
        first: 1,
        special: None,
        style: Style::Hops,
    },
    Spec {
        kind: Limit,
        from: P::ChiSquare,
        with: None,
        to: P::Normal,
        title: r"$\nu \to \infty$",
        says: r"The chi-square with $\nu$ degrees of freedom comes ever closer to the normal of mean $\nu$ and variance $2\nu$ as $\nu$ grows.",
        param: r"$\nu$",
        values: &[1.0, 3.0, 10.0, 30.0, 100.0, 1000.0],
        first: 1,
        special: None,
        style: Style::Hops,
    },
    Spec {
        kind: Limit,
        from: P::StudentT,
        with: None,
        to: P::Normal,
        title: r"$\nu \to \infty$",
        says: r"Student's $t$ with $\nu$ degrees of freedom tends to the standard normal as $\nu$ grows: the spread it is divided by settles on the true one.",
        param: r"$\nu$",
        values: &[1.0, 2.0, 5.0, 10.0, 30.0, 100.0],
        first: 2,
        special: None,
        style: Style::Two,
    },
    Spec {
        kind: Limit,
        from: P::Hyper,
        with: None,
        to: P::Binomial,
        title: r"$N \to \infty$",
        says: r"Draw $n = 10$ items without putting back from $N$ of which $K = 0.3N$ are marked: as $N$ grows each draw changes what is left less, and the hypergeometric count tends to binomial $(n, 0.3)$, drawing with putting back.",
        param: "$N$",
        values: &[20.0, 50.0, 100.0, 1000.0, 10000.0],
        first: 1,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Limit,
        from: P::NegBin,
        with: None,
        to: P::Poisson,
        title: r"$r \to \infty$",
        says: r"The negative binomial $(r, p)$ with its mean $r(1 - p)/p$ held at 3 (so $p = r/(r + 3)$) tends to Poisson $(3)$ as $r$ grows.",
        param: "$r$",
        values: &[1.0, 3.0, 10.0, 30.0, 100.0, 1000.0],
        first: 1,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Limit,
        from: P::Geometric,
        with: None,
        to: P::Exponential,
        title: r"$p \to 0$",
        says: r"The tries $X$ up to the first success, each with chance $p$: as $p$ falls, $X$ comes ever closer to the exponential of rate $p$ (and $pX$ to the exponential of rate 1).",
        param: "$1/p$",
        values: &[2.0, 5.0, 10.0, 30.0, 100.0],
        first: 1,
        special: None,
        style: Style::Tries,
    },
    Spec {
        kind: Limit,
        from: P::Exponential,
        with: None,
        to: P::Gumbel,
        title: r"largest $- \ln n$",
        says: r"The largest $M_n$ of $n$ independent exponential numbers of rate 1, less $\ln n$, tends to the Gumbel (location 0, scale 1): $P(M_n - \ln n \le x) = (1 - e^{-x}/n)^n \to e^{-e^{-x}}$ for $x \ge -\ln n$.",
        param: "$n$",
        values: &[2.0, 5.0, 10.0, 100.0, 1000.0],
        first: 2,
        special: None,
        style: Style::Dots,
    },
    Spec {
        kind: Mixture,
        from: P::Poisson,
        with: Some(P::Gamma),
        to: P::NegBin,
        title: r"mean $\sim$ gamma",
        says: r"A Poisson count whose mean is itself drawn from a gamma (shape $r$, rate $r/3$, so of mean 3) is negative binomial $(r, p)$ with $p = r/(r + 3)$: the same mean, more spread. (For $r$ not whole it is the same formula with $\Gamma$ in place of the factorials, and no longer a count of failures.)",
        param: "$r$",
        values: &[0.5, 1.0, 3.0, 10.0],
        first: 1,
        special: None,
        style: Style::Mixed,
    },
    Spec {
        kind: Mixture,
        from: P::Binomial,
        with: Some(P::Beta),
        to: P::BetaBin,
        title: r"chance $\sim$ beta",
        says: r"A binomial count of $n = 20$ tries whose chance is itself drawn from a beta $(a, b)$ is beta-binomial $(n, a, b)$. Here $a/(a + b) = 0.3$; the smaller $a + b$, the more spread.",
        param: "$a + b$",
        values: &[1.0, 3.0, 10.0, 50.0],
        first: 1,
        special: None,
        style: Style::Mixed,
    },
    Spec {
        kind: Mixture,
        from: P::Normal,
        with: Some(P::Gamma),
        to: P::StudentT,
        title: r"precision $\sim$ gamma",
        says: r"A normal number of mean 0 whose precision (one over its variance) is itself drawn from a gamma of shape $\nu/2$ and rate $\nu/2$ is Student's $t$ with $\nu$ degrees of freedom.",
        param: r"$\nu$",
        values: &[1.0, 2.0, 5.0, 30.0],
        first: 1,
        special: None,
        style: Style::Mixed,
    },
    Spec {
        kind: Condition,
        from: P::Poisson,
        with: None,
        to: P::Multinomial,
        title: "given the total",
        says: r"Independent Poisson counts of means 1, 2 and 3, kept only when they add up to $n$, are multinomial ($n$ draws, chances $1/6$, $2/6$, $3/6$). Measured on the first count, which is then binomial $(n, 1/6)$.",
        param: "$n$",
        values: &[3.0, 6.0, 10.0],
        first: 1,
        special: None,
        style: Style::Kept,
    },
    Spec {
        kind: Condition,
        from: P::Poisson,
        with: None,
        to: P::Binomial,
        title: "given the total",
        says: r"Two independent Poisson counts of means 2 and 3, kept only when they add up to $n$: the first is binomial $(n, 0.4)$, with $0.4 = 2/(2 + 3)$.",
        param: "$n$",
        values: &[2.0, 5.0, 10.0],
        first: 1,
        special: None,
        style: Style::Kept,
    },
    Spec {
        kind: Condition,
        from: P::Binomial,
        with: None,
        to: P::Hyper,
        title: "given the total",
        says: r"Independent binomial counts of $n_1 = 10$ and $n_2 = 15$ tries with one chance $p$, kept only when they add up to $t$: the first is hypergeometric (25 items, 10 marked, $t$ drawn), whatever $p$ is (here 0.4).",
        param: "$t$",
        values: &[5.0, 10.0, 15.0],
        first: 1,
        special: None,
        style: Style::Kept,
    },
];

impl Road {
    const ALL: [Road; 44] = [
        Road::BernBin,
        Road::BernGeom,
        Road::BinBern,
        Road::NbGeom,
        Road::GeomNb,
        Road::ExpGamma,
        Road::GammaExp,
        Road::GammaChi,
        Road::BetaUnif,
        Road::TCauchy,
        Road::MultBin,
        Road::DirBeta,
        Road::ExpPois,
        Road::NormChi,
        Road::NormNorm,
        Road::PoisPois,
        Road::CauchyAvg,
        Road::NormLogn,
        Road::UnifExp,
        Road::ExpWeib,
        Road::ExpPareto,
        Road::NormCauchy,
        Road::NormChiT,
        Road::ChiF,
        Road::TF,
        Road::GammaBeta,
        Road::GammaDir,
        Road::UnifBeta,
        Road::BinPois,
        Road::BinNorm,
        Road::PoisNorm,
        Road::GammaNorm,
        Road::ChiNorm,
        Road::TNorm,
        Road::HyperBin,
        Road::NbPois,
        Road::GeomExp,
        Road::ExpGumbel,
        Road::PoisNb,
        Road::BinBetaBin,
        Road::NormT,
        Road::PoisMult,
        Road::PoisBin,
        Road::BinHyper,
    ];

    fn index(self) -> usize {
        self as usize
    }

    fn spec(self) -> &'static Spec {
        &SPECS[self.index()]
    }

    fn kind(self) -> Kind {
        self.spec().kind
    }

    /// The value of its parameter at place i of its values (clamped).
    fn value(self, i: usize) -> f64 {
        let v = self.spec().values;
        v[i.min(v.len() - 1)]
    }

    /// Whether what it gives follows the law it leads to exactly at this value.
    fn exact_at(self, v: f64) -> bool {
        match (self.kind(), self.spec().special) {
            (Kind::Limit, _) => false,
            (_, Some(s)) => v == s,
            _ => true,
        }
    }

    /// The exact law of what the road's operation gives at this value of its parameter.
    fn result(self, v: f64) -> Curve {
        use Road::*;
        let law = |d: Dist| Curve::Law(d.into());
        match self {
            BinBern => law(Dist::Binomial { n: v as u32, p: 0.3 }),
            NbGeom => Curve::Shift(NegativeBinomial { r: v, p: 0.3 }.into(), v),
            GammaExp => law(Dist::Gamma { shape: v, rate: 1.0 }),
            GammaChi => law(Dist::Gamma { shape: 0.5 * v, rate: 0.5 }),
            BetaUnif => law(Dist::Beta { a: v, b: v }),
            TCauchy => law(Dist::StudentT { df: v }),
            BinPois => law(Dist::Binomial { n: v as u32, p: 3.0 / v }),
            BinNorm => law(Dist::Binomial { n: v as u32, p: 0.3 }),
            PoisNorm => law(Dist::Poisson { mean: v }),
            GammaNorm => law(Dist::Gamma { shape: v, rate: 1.0 }),
            ChiNorm => law(Dist::ChiSquare { df: v }),
            TNorm => law(Dist::StudentT { df: v }),
            HyperBin => Curve::Law(Hypergeometric { population: v as u32, successes: (0.3 * v).round() as u32, draws: 10 }.into()),
            NbPois => Curve::Law(NegativeBinomial { r: v, p: v / (v + 3.0) }.into()),
            GeomExp => law(Dist::Geometric { p: 1.0 / v }),
            ExpGumbel => Curve::MaxExp(v),
            _ => self.target(v),
        }
    }

    /// The law the road leads to, at this value of its parameter: the green curve.
    fn target(self, v: f64) -> Curve {
        use Road::*;
        let law = |d: Dist| Curve::Law(d.into());
        match self {
            BernBin => law(Dist::Binomial { n: v as u32, p: 0.3 }),
            BernGeom => law(Dist::Geometric { p: v }),
            BinBern => law(Dist::Bernoulli { p: 0.3 }),
            NbGeom => law(Dist::Geometric { p: 0.3 }),
            GeomNb => Curve::Law(NegativeBinomial { r: v, p: 0.3 }.into()),
            ExpGamma => law(Dist::Gamma { shape: v, rate: 1.0 }),
            GammaExp => law(Dist::Exponential { rate: 1.0 }),
            GammaChi => law(Dist::ChiSquare { df: v }),
            BetaUnif => law(Dist::Uniform { lo: 0.0, hi: 1.0 }),
            TCauchy => law(Dist::Cauchy { centre: 0.0, scale: 1.0 }),
            MultBin => law(Dist::Binomial { n: 10, p: 0.3 }),
            DirBeta => law(Dist::Beta { a: 2.0, b: 3.0 }),
            ExpPois => law(Dist::Poisson { mean: v }),
            NormChi => law(Dist::ChiSquare { df: v }),
            NormNorm => law(Dist::Normal { mean: 0.5 * v, sd: v.sqrt() }),
            PoisPois => law(Dist::Poisson { mean: 1.5 * v }),
            CauchyAvg | NormCauchy => law(Dist::Cauchy { centre: 0.0, scale: 1.0 }),
            NormLogn => law(Dist::LogNormal { mu: 0.0, sigma: v }),
            UnifExp => law(Dist::Exponential { rate: v }),
            ExpWeib => Curve::Law(Weibull { scale: 1.0, shape: v }.into()),
            ExpPareto => Curve::Law(Pareto { scale: 1.0, shape: v }.into()),
            NormChiT | NormT => law(Dist::StudentT { df: v }),
            ChiF => law(Dist::F { d1: v, d2: 10.0 }),
            TF => law(Dist::F { d1: 1.0, d2: v }),
            GammaBeta => law(Dist::Beta { a: v, b: 3.0 }),
            GammaDir => law(Dist::Beta { a: 2.0, b: 4.5 }),
            UnifBeta => law(Dist::Beta { a: v, b: 8.0 - v }),
            BinPois | NbPois => law(Dist::Poisson { mean: 3.0 }),
            BinNorm => law(Dist::Normal { mean: 0.3 * v, sd: (0.21 * v).sqrt() }),
            PoisNorm => law(Dist::Normal { mean: v, sd: v.sqrt() }),
            GammaNorm => law(Dist::Normal { mean: v, sd: v.sqrt() }),
            ChiNorm => law(Dist::Normal { mean: v, sd: (2.0 * v).sqrt() }),
            TNorm => law(Dist::STANDARD_NORMAL),
            HyperBin => law(Dist::Binomial { n: 10, p: 0.3 }),
            GeomExp => law(Dist::Exponential { rate: 1.0 / v }),
            ExpGumbel => Curve::Law(Gumbel { location: 0.0, scale: 1.0 }.into()),
            PoisNb => Curve::Law(NegativeBinomial { r: v, p: v / (v + 3.0) }.into()),
            BinBetaBin => Curve::Law(BetaBinomial { n: 20, a: 0.3 * v, b: 0.7 * v }.into()),
            PoisMult => law(Dist::Binomial { n: v as u32, p: 1.0 / 6.0 }),
            PoisBin => law(Dist::Binomial { n: v as u32, p: 0.4 }),
            BinHyper => Curve::Law(Hypergeometric { population: 25, successes: 10, draws: v as u32 }.into()),
        }
    }

    /// The law of the source pieces, for the strip that shows one draw being made (where
    /// there is one law to show).
    fn source(self, v: f64) -> Option<AnyLaw> {
        use Road::*;
        let law: Option<Dist> = match self {
            ExpGamma | ExpWeib | ExpPareto | GammaNorm | ExpGumbel => Some(Dist::Exponential { rate: 1.0 }),
            ExpPois => Some(Dist::Exponential { rate: v }),
            PoisNorm => Some(Dist::Exponential { rate: v }),
            NormChi | ChiNorm | NormCauchy | NormChiT | TNorm => Some(Dist::STANDARD_NORMAL),
            NormNorm => Some(Dist::Normal { mean: 0.5, sd: 1.0 }),
            PoisPois => Some(Dist::Poisson { mean: 1.5 }),
            CauchyAvg => Some(Dist::Cauchy { centre: 0.0, scale: 1.0 }),
            NormLogn => Some(Dist::Normal { mean: 0.0, sd: v }),
            UnifExp | UnifBeta => Some(Dist::Uniform { lo: 0.0, hi: 1.0 }),
            TF => Some(Dist::StudentT { df: v }),
            ChiF => Some(Dist::ChiSquare { df: v }),
            PoisNb => Some(Dist::Gamma { shape: v, rate: v / 3.0 }),
            BinBetaBin => Some(Dist::Beta { a: 0.3 * v, b: 0.7 * v }),
            NormT => Some(Dist::Gamma { shape: 0.5 * v, rate: 0.5 * v }),
            _ => None,
        };
        law.map(AnyLaw::from)
    }

    /// The gap between what the road gives and the law it leads to, exactly: 0 for an
    /// exact road (up to rounding), the largest gap between the two cumulative curves for
    /// a limit or a special case away from its value.
    fn exact_gap(self, v: f64) -> f64 {
        largest_gap(self.result(v), self.target(v))
    }

    /// One draw made by the road's operation at this value of its parameter: its pieces
    /// go in `d`, and what came out is `d.result`.
    fn draw(self, v: f64, rng: &mut Rng, d: &mut Draw) {
        use Road::*;
        d.pieces.clear();
        d.count = 0;
        d.aside = f64::NAN;
        d.thrown = 0;
        let coin = |rng: &mut Rng, p: f64| if unit(rng) < p { 1.0 } else { 0.0 };
        let exp = |rng: &mut Rng, rate: f64| -unit(rng).ln() / rate;
        let cauchy = |rng: &mut Rng| (std::f64::consts::PI * (unit(rng) - 0.5)).tan();
        let n = v.max(0.0) as usize;
        d.result = match self {
            BernBin | BinPois | BinNorm => {
                let p = match self {
                    BinPois => 3.0 / v,
                    _ => 0.3,
                };
                let mut count = 0.0;
                for _ in 0..n {
                    let c = coin(rng, p);
                    d.push(c);
                    count += c;
                }
                count
            }
            BernGeom | GeomExp => {
                let p = if self == GeomExp { 1.0 / v } else { v };
                tries_until(rng, p, 1, d).0
            }
            GeomNb => tries_until(rng, 0.3, n.max(1), d).1,
            NbPois => tries_until(rng, v / (v + 3.0), n.max(1), d).1,
            HyperBin => {
                let (mut left, mut marked) = (v.round(), (0.3 * v).round());
                let mut got = 0.0;
                for _ in 0..10 {
                    let c = if unit(rng) * left < marked { 1.0 } else { 0.0 };
                    d.push(c);
                    got += c;
                    marked -= c;
                    left -= 1.0;
                }
                got
            }
            BinBern | NbGeom | GammaExp | GammaChi | BetaUnif | TCauchy => {
                let x = match self.result(v) {
                    Curve::Law(l) => l.sample(rng),
                    Curve::Shift(l, by) => l.sample(rng) + by,
                    Curve::MaxExp(_) => f64::NAN,
                };
                d.push(x);
                x
            }
            MultBin => {
                let k = n.max(2);
                let mut weights = vec![0.3];
                weights.extend(std::iter::repeat_n(0.7 / (k - 1) as f64, k - 1));
                let counts = Multinomial::new(10, &weights).sample(rng);
                for c in &counts {
                    d.push(*c as f64);
                }
                counts.first().map_or(f64::NAN, |c| *c as f64)
            }
            DirBeta => {
                let k = n.max(2);
                let mut alpha = vec![2.0];
                alpha.extend(std::iter::repeat_n(3.0 / (k - 1) as f64, k - 1));
                let shares = Dirichlet::new(&alpha).sample(rng);
                for s in &shares {
                    d.push(*s);
                }
                shares.first().copied().unwrap_or(f64::NAN)
            }
            ExpPois | PoisNorm => {
                // waits until the time passes 1: the events before it are counted
                let (mut t, mut count) = (0.0, 0.0);
                loop {
                    let w = exp(rng, v);
                    d.push(w);
                    t += w;
                    if t > 1.0 || count >= 1e6 {
                        break;
                    }
                    count += 1.0;
                }
                count
            }
            ExpGamma | GammaNorm => {
                let mut t = 0.0;
                for _ in 0..n {
                    let w = exp(rng, 1.0);
                    d.push(w);
                    t += w;
                }
                t
            }
            NormChi | ChiNorm => {
                let mut s = 0.0;
                for _ in 0..n {
                    let z = normal(rng);
                    d.push(z);
                    s += z * z;
                }
                s
            }
            NormNorm => {
                let mut s = 0.0;
                for _ in 0..n {
                    let x = 0.5 + normal(rng);
                    d.push(x);
                    s += x;
                }
                s
            }
            PoisPois => {
                let mut s = 0.0;
                for _ in 0..n {
                    let x = Dist::Poisson { mean: 1.5 }.sample(rng);
                    d.push(x);
                    s += x;
                }
                s
            }
            CauchyAvg => {
                let mut s = 0.0;
                for _ in 0..n {
                    let x = cauchy(rng);
                    d.push(x);
                    s += x;
                }
                s / n.max(1) as f64
            }
            NormLogn => {
                let z = v * normal(rng);
                d.push(z);
                z.exp()
            }
            UnifExp => {
                let u = unit(rng);
                d.push(u);
                -u.ln() / v
            }
            ExpWeib => {
                let e = exp(rng, 1.0);
                d.push(e);
                e.powf(1.0 / v)
            }
            ExpPareto => {
                let e = exp(rng, 1.0);
                d.push(e);
                (e / v).exp()
            }
            NormCauchy => {
                let (a, b) = (normal(rng), normal(rng));
                d.push(a);
                d.push(b);
                a / b
            }
            NormChiT | TNorm => {
                let z = normal(rng);
                let s = Dist::ChiSquare { df: v }.sample(rng);
                d.push(z);
                d.push(s);
                z / (s / v).sqrt()
            }
            ChiF => {
                let (a, b) = (Dist::ChiSquare { df: v }.sample(rng), Dist::ChiSquare { df: 10.0 }.sample(rng));
                d.push(a);
                d.push(b);
                (a / v) / (b / 10.0)
            }
            TF => {
                let t = Dist::StudentT { df: v }.sample(rng);
                d.push(t);
                t * t
            }
            GammaBeta => {
                let (x, y) = (Dist::Gamma { shape: v, rate: 1.0 }.sample(rng), Dist::Gamma { shape: 3.0, rate: 1.0 }.sample(rng));
                d.push(x);
                d.push(y);
                x / (x + y)
            }
            GammaDir => {
                let mut total = 0.0;
                for a in [2.0, 3.0, 1.5] {
                    let g = Dist::Gamma { shape: a, rate: 1.0 }.sample(rng);
                    d.push(g);
                    total += g;
                }
                d.pieces[0] / total
            }
            UnifBeta => {
                for _ in 0..7 {
                    let u = unit(rng);
                    d.push(u);
                }
                d.pieces.sort_by(f64::total_cmp);
                d.pieces[(n.clamp(1, 7)) - 1]
            }
            ExpGumbel => {
                let mut most = 0.0f64;
                for _ in 0..n {
                    let e = exp(rng, 1.0);
                    d.push(e);
                    most = most.max(e);
                }
                most - v.ln()
            }
            PoisNb => {
                let mean = Dist::Gamma { shape: v, rate: v / 3.0 }.sample(rng);
                d.aside = mean;
                Dist::Poisson { mean: mean.max(1e-300) }.sample(rng)
            }
            BinBetaBin => {
                let p = Dist::Beta { a: 0.3 * v, b: 0.7 * v }.sample(rng);
                d.aside = p;
                let mut count = 0.0;
                for _ in 0..20 {
                    let c = coin(rng, p);
                    d.push(c);
                    count += c;
                }
                count
            }
            NormT => {
                let tau = Dist::Gamma { shape: 0.5 * v, rate: 0.5 * v }.sample(rng);
                d.aside = tau;
                normal(rng) / tau.max(1e-300).sqrt()
            }
            PoisMult | PoisBin | BinHyper => {
                let total = v.round();
                let mut counts = [0.0; 3];
                let mut thrown = 0;
                loop {
                    let k = match self {
                        PoisMult => {
                            for (c, m) in counts.iter_mut().zip([1.0, 2.0, 3.0]) {
                                *c = Dist::Poisson { mean: m }.sample(rng);
                            }
                            3
                        }
                        PoisBin => {
                            counts[0] = Dist::Poisson { mean: 2.0 }.sample(rng);
                            counts[1] = Dist::Poisson { mean: 3.0 }.sample(rng);
                            2
                        }
                        _ => {
                            counts[0] = (0..10).map(|_| coin(rng, 0.4)).sum();
                            counts[1] = (0..15).map(|_| coin(rng, 0.4)).sum();
                            2
                        }
                    };
                    if counts[..k].iter().sum::<f64>() == total || thrown >= 100_000 {
                        for c in &counts[..k] {
                            d.push(*c);
                        }
                        break;
                    }
                    thrown += 1;
                }
                d.thrown = thrown;
                counts[0]
            }
        };
    }
}

/// Tries with chance p until `successes` of them succeed (each try a piece, 1 or 0):
/// how many tries it took and how many failed.
fn tries_until(rng: &mut Rng, p: f64, successes: usize, d: &mut Draw) -> (f64, f64) {
    let (mut tries, mut got) = (0.0, 0);
    // (a chance that is not a positive number never succeeds: stop somewhere)
    while got < successes && tries < 1e6 {
        let c = if unit(rng) < p { 1.0 } else { 0.0 };
        d.push(c);
        tries += 1.0;
        got += c as usize;
    }
    (tries, tries - successes as f64)
}

/// One draw: the pieces the operation took, and what came out.
#[derive(Clone, Debug, Default)]
struct Draw {
    /// The pieces (tries as 1 or 0, waits, normal numbers, counts, shares, ...): at most
    /// `MOST_PIECES` are kept, which is all a strip can show.
    pieces: Vec<f64>,
    /// How many pieces there were, kept or not.
    count: usize,
    /// A mixture's parameter, drawn first.
    aside: f64,
    /// Conditioning: how many draws were thrown away before this one was kept.
    thrown: u64,
    result: f64,
}

/// The most pieces of one draw that are kept for its picture.
const MOST_PIECES: usize = 1200;

impl Draw {
    fn push(&mut self, x: f64) {
        if self.pieces.len() < MOST_PIECES {
            self.pieces.push(x);
        }
        self.count += 1;
    }
}

// ----- laws, and the gaps between them -----------------------------------------------------

/// A law to compare with: one of the library's, one moved along, or the largest of
/// exponential numbers centred (which the library holds only as an order statistic).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Curve {
    Law(AnyLaw),
    /// The law moved along by `by` (the tries X + r of a negative binomial count of
    /// failures X).
    Shift(AnyLaw, f64),
    /// The largest of n independent exponential numbers of rate 1, less ln n.
    MaxExp(f64),
}

impl Curve {
    fn discrete(self) -> bool {
        match self {
            Curve::Law(l) | Curve::Shift(l, _) => l.discrete(),
            Curve::MaxExp(_) => false,
        }
    }

    fn cdf(self, x: f64) -> f64 {
        match self {
            Curve::Law(l) => l.cdf(x),
            Curve::Shift(l, by) => l.cdf(x - by),
            Curve::MaxExp(n) => {
                if x.is_nan() {
                    f64::NAN
                } else if x <= -n.ln() {
                    0.0
                } else {
                    (n * (-(-x).exp() / n).ln_1p()).exp()
                }
            }
        }
    }

    /// P(X < x), the cumulative curve just before x.
    fn below(self, x: f64) -> f64 {
        if self.discrete() && x == x.floor() {
            self.cdf(x - 1.0)
        } else {
            self.cdf(x)
        }
    }

    /// The density, or for a count the probability of x.
    fn density(self, x: f64) -> f64 {
        match self {
            Curve::Law(l) => l.density(x),
            Curve::Shift(l, by) => l.density(x - by),
            Curve::MaxExp(n) => {
                if x.is_nan() {
                    f64::NAN
                } else if x <= -n.ln() {
                    0.0
                } else {
                    let e = (-x).exp();
                    e * ((n - 1.0) * (-e / n).ln_1p()).exp()
                }
            }
        }
    }

    fn quantile(self, p: f64) -> f64 {
        match self {
            Curve::Law(l) => l.quantile(p),
            Curve::Shift(l, by) => l.quantile(p) + by,
            // (1 − e^{−x}/n)^n = p
            Curve::MaxExp(n) => -(n * -(p.ln() / n).exp_m1()).ln(),
        }
    }

    #[cfg(test)]
    fn mean(self) -> Option<f64> {
        match self {
            Curve::Law(l) => l.mean(),
            Curve::Shift(l, by) => l.mean().map(|m| m + by),
            // E[max] = H_n, less ln n
            Curve::MaxExp(n) => Some((1..=n as u64).map(|k| 1.0 / k as f64).sum::<f64>() - n.ln()),
        }
    }
}

/// The largest gap between two cumulative curves: the library's for two of its laws;
/// otherwise over the whole numbers if either counts (at each and just below it), else
/// on a fine grid refined at the largest.
fn largest_gap(a: Curve, b: Curve) -> f64 {
    if let (Curve::Law(x), Curve::Law(y)) = (a, b) {
        return laws::largest_cdf_gap(&x, &y).0;
    }
    let lo = a.quantile(1e-12).min(b.quantile(1e-12));
    let hi = a.quantile(1.0 - 1e-12).max(b.quantile(1.0 - 1e-12));
    if !(lo.is_finite() && hi.is_finite() && hi >= lo) {
        return f64::NAN;
    }
    let gap = |x: f64| (a.cdf(x) - b.cdf(x)).abs().max((a.below(x) - b.below(x)).abs());
    if a.discrete() || b.discrete() {
        let (lo, hi) = (lo.floor(), hi.ceil());
        if hi - lo > 1e6 {
            return f64::NAN;
        }
        let mut best = 0.0f64;
        let mut k = lo;
        while k <= hi {
            best = best.max(gap(k));
            k += 1.0;
        }
        return best;
    }
    let n = 4000;
    let at = |i: usize| lo + (hi - lo) * i as f64 / n as f64;
    let (mut best, mut i_best) = (0.0f64, 0);
    for i in 0..=n {
        let g = gap(at(i));
        if g > best {
            (best, i_best) = (g, i);
        }
    }
    // (golden sections between the neighbours of the best point of the grid)
    let (mut l, mut r) = (at(i_best.saturating_sub(1)), at((i_best + 1).min(n)));
    let golden = 0.5 * (5f64.sqrt() - 1.0);
    for _ in 0..80 {
        let (c, d) = (r - golden * (r - l), l + golden * (r - l));
        if gap(c) > gap(d) {
            r = d;
        } else {
            l = c;
        }
    }
    best.max(gap(0.5 * (l + r)))
}

/// One result of a run with the target's cumulative curve at it and just below it (worked
/// out once, as it is made).
#[derive(Clone, Copy, Debug)]
struct Seen {
    x: f64,
    at: f64,
    below: f64,
}

/// The largest gap between the cumulative curve of a sample (sorted, with the target's
/// curve at each value) and the target's: at each distinct value, just after it and
/// just before it. Where it is, too.
fn sample_gap(sorted: &[Seen]) -> (f64, f64) {
    let n = sorted.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let (mut best, mut at) = (0.0f64, sorted[0].x);
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && sorted[j].x == sorted[i].x {
            j += 1;
        }
        let s = sorted[i];
        let after = (j as f64 / n as f64 - s.at).abs();
        let before = (i as f64 / n as f64 - s.below).abs();
        if after.max(before) > best {
            best = after.max(before);
            at = s.x;
        }
        i = j;
    }
    (best, at)
}

/// The gap that the cumulative curve of a sample of n drawn from a continuous law itself
/// passes one time in twenty (Kolmogorov's 0.95 point, 1.358, with Stephens's
/// correction for n); for a count, it passes it less often.
fn sampling_bound(n: usize) -> f64 {
    let r = (n.max(1) as f64).sqrt();
    KOLMOGOROV_95 / (r + 0.12 + 0.11 / r)
}

/// The 0.95 point of Kolmogorov's distribution, where 1 − 2 Σ (−1)^(k−1) e^(−2k²x²) = 0.95.
const KOLMOGOROV_95: f64 = 1.358_1;

// ----- a run of draws ------------------------------------------------------------------------

/// How many draws a run makes, and over how long (seconds of the scene's time, on a
/// logarithmic clock: the first come about one a second, so that each can be watched
/// being made; then faster and faster).
const DRAWS: usize = 2000;
const RUN_SECONDS: f64 = 16.0;
/// Below this many draws a second, each is shown being made and falling into its bar.
const SLOW: f64 = 3.0;

/// Draws of one road at one value, made by the road's operation as the clock reaches
/// them, and how far they have come.
struct Run {
    road: Road,
    value: f64,
    film: Film,
    rng: Rng,
    /// The newest draw's pieces.
    newest: Draw,
    /// Every result made, in the order made, with the target's cumulative curve at it.
    made: Vec<Seen>,
    /// Those landed, sorted.
    sorted: Vec<Seen>,
    /// Draws thrown away before those kept (conditioning).
    thrown: u64,
    target: Curve,
    /// The largest gap between the landed draws' cumulative curve and the target's, and
    /// where it is.
    gap: (f64, f64),
}

impl Run {
    fn new(road: Road, at: usize, seed: u64) -> Run {
        let value = road.value(at);
        let mut film = Film::log(DRAWS as f64, RUN_SECONDS);
        film.play();
        Run {
            road,
            value,
            film,
            rng: Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((road.index() as u64) << 20) ^ ((at as u64) << 8)),
            newest: Draw::default(),
            made: Vec::with_capacity(DRAWS),
            sorted: Vec::with_capacity(DRAWS),
            thrown: 0,
            target: road.target(value),
            gap: (f64::NAN, f64::NAN),
        }
    }

    /// One more draw.
    fn make(&mut self) {
        self.road.draw(self.value, &mut self.rng, &mut self.newest);
        let x = self.newest.result;
        self.thrown += self.newest.thrown;
        self.made.push(Seen { x, at: self.target.cdf(x), below: self.target.below(x) });
    }

    /// How many have landed: those the clock has passed (and been made).
    fn landed(&self) -> usize {
        (self.film.at().floor().max(0.0) as usize).min(self.made.len())
    }

    /// How far the draw in the making has come, from 0 to 1, while draws are few enough a
    /// second to watch; 1 once they are not.
    fn phase(&self) -> f64 {
        if self.rate() >= SLOW || self.film.ended() {
            return 1.0;
        }
        let at = self.film.at();
        if (at.floor() as usize) < self.made.len() {
            at - at.floor()
        } else {
            1.0
        }
    }

    /// Draws a second at this point of the clock.
    fn rate(&self) -> f64 {
        (DRAWS as f64 + 1.0).ln() / RUN_SECONDS * (self.film.at() + 1.0)
    }

    /// The clock `dt` on, the draws it has reached made (within the allowance), and those
    /// landed sorted in. Says whether anything changed.
    fn advance(&mut self, dt: f32, allowance: f64) -> bool {
        let before = (self.film.at(), self.made.len());
        self.film.advance(dt);
        let budget = crate::clock::Budget::new(allowance);
        let want = ((self.film.at().floor() as usize) + 1).min(DRAWS);
        while self.made.len() < want && !budget.spent() {
            self.make();
        }
        self.land();
        before != (self.film.at(), self.made.len())
    }

    /// Sort in the draws that have landed since, and measure the gap again.
    fn land(&mut self) {
        let landed = self.landed();
        if landed == self.sorted.len() {
            return;
        }
        for s in &self.made[self.sorted.len()..landed] {
            let i = self.sorted.partition_point(|t| t.x < s.x);
            self.sorted.insert(i, *s);
        }
        self.gap = sample_gap(&self.sorted);
    }

    /// Every draw made and landed at once.
    fn finish(&mut self) {
        while self.made.len() < DRAWS {
            self.make();
        }
        self.film.seek(DRAWS as f64);
        self.film.pause();
        self.land();
    }

    /// Still to do: the clock runs, or draws it has reached are still to be made.
    fn busy(&self) -> bool {
        self.film.playing || self.made.len() < (self.film.at().floor() as usize + 1).min(DRAWS)
    }
}

// ----- the walks of the things to try --------------------------------------------------------

/// A route through the map: roads, each at one of its values, walked one at a time.
struct Route {
    button: &'static str,
    caption: &'static str,
    name: &'static str,
    steps: &'static [(Road, usize)],
}

const ROUTES: [Route; 5] = [
    Route {
        button: "from a coin to the bell",
        name: "from a coin to the bell",
        caption: r"Road 1: ten tries, each a success with chance 0.3, added up: the count is binomial, and 2 000 counts settle on its bars (largest gap 0.020, sampling error alone). Walk on with ▸ over the map. Road 2: the binomial against the bell of the same mean and variance: the exact gap is 0.15 at $n = 10$ and 0.016 at $n = 1000$, shrinking like $1/\sqrt{n}$ (click the values of $n$). Road 3: tries that are many but each unlikely ($p = 3/n$) give Poisson counts instead: 0.050 at $n = 10$, 0.00045 at $n = 1000$, like $1/n$. Road 4: Poisson counts of a large mean come ever closer to bells too: 0.15 at $\lambda = 3$, 0.0084 at $\lambda = 1000$.",
        steps: &[(Road::BernBin, 3), (Road::BinNorm, 1), (Road::BinPois, 1), (Road::PoisNorm, 1)],
    },
    Route {
        button: "from a uniform number to everything on 0 to 1",
        name: "from a uniform number to everything on 0 to 1",
        caption: r"Every road of this route is exact. Road 1: the second smallest of seven uniform numbers is beta $(2, 6)$. Road 2: beta $(1, 1)$ is the uniform itself (click $a = b = 2$ and they part: exact gap 0.096). Road 3: $-\ln U$ is exponential. Road 4: three independent exponential waits of one rate add up to a gamma. Road 5: a gamma's share of a total of two independent gammas of one rate is beta. Road 6: three independent gammas of one rate over their total are Dirichlet, and road 7: one share of a Dirichlet is beta again. In each run the largest gap is between 0.009 and 0.024, below the 0.030 that sampling alone passes one time in twenty.",
        steps: &[(Road::UnifBeta, 1), (Road::BetaUnif, 1), (Road::UnifExp, 1), (Road::ExpGamma, 2), (Road::GammaBeta, 2), (Road::GammaDir, 0), (Road::DirBeta, 1)],
    },
    Route {
        button: "the waits",
        name: "the waits",
        caption: r"Road 1: tries with chance 0.3 each until the first success take a geometric number of tries. Road 2: as the chance $p$ falls, the tries come ever closer to an exponential wait: the exact gap is $1 - e^{-p}$, 0.095 at $p = 1/10$ and 0.00995 at $1/100$. Road 3: three independent exponential waits of one rate add up to a gamma, the time of the third event. Road 4: a gamma of shape 1 is the exponential; click shape 2 and they part by $1/e = 0.37$. Road 5: the square root of an exponential wait is a Weibull of shape 2, whose chance of ending, at each age, grows with the age.",
        steps: &[(Road::BernGeom, 1), (Road::GeomExp, 2), (Road::ExpGamma, 2), (Road::GammaExp, 1), (Road::ExpWeib, 2)],
    },
    Route {
        button: "the bell's kin",
        name: "the bell's kin",
        caption: r"Road 1: three independent standard normal numbers squared and added: chi-square with 3 degrees of freedom. Road 2: a standard normal number over $\sqrt{V/5}$, $V$ an independent chi-square with 5: Student's $t$, a bell with heavier tails. Road 3: two independent chi-squares, each over its degrees of freedom, in a ratio: $F(5, 10)$. Road 4: the square of a $t$ is an $F$ with 1 on top. Road 5: with one degree of freedom $t$ is the Cauchy, and so (road 6) is the ratio of two independent standard normal numbers. Road 7: as the degrees of freedom grow, $t$ comes back to the bell: the exact gap falls from 0.030 at $\nu = 5$ to 0.0016 at $\nu = 100$, like $1/\nu$.",
        steps: &[(Road::NormChi, 2), (Road::NormChiT, 2), (Road::ChiF, 2), (Road::TF, 1), (Road::TCauchy, 0), (Road::NormCauchy, 0), (Road::TNorm, 2)],
    },
    Route {
        button: "from counts to waits",
        name: "counts and waits: one stream, two views",
        caption: r"One stream of tries, read two ways. Road 1: count the successes in 10 tries: binomial. Road 2: count the tries up to the first success: geometric. Make the tries many and each unlikely, and the count comes ever closer to Poisson (road 3: exact gap 0.015 at $n = 30$, $p = 0.1$) and the wait to exponential (road 4: 0.095 at $p = 0.1$). Road 5: in continuous time, independent exponential waits of rate 3 give counts by time 1 that are Poisson with mean 3, exactly. The two views always agree: the $k$-th event comes after time $t$ exactly when fewer than $k$ events come by $t$.",
        steps: &[(Road::BernBin, 3), (Road::BernGeom, 1), (Road::BinPois, 2), (Road::GeomExp, 2), (Road::ExpPois, 2)],
    },
];

/// The seed every thing to try runs with.
const SEED: u64 = 1;

// ----- the scene ---------------------------------------------------------------------------

/// On a narrow screen the map and the road are two pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Map,
    Road,
}

/// What the pointer is over on the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hit {
    Place(Place),
    Road(Road),
}

pub struct DistMap {
    /// The place chosen (its roads lit and its question shown), unless a route is walked.
    place: Option<Place>,
    /// The road shown beside the map, and which of its values.
    road: Road,
    at: usize,
    /// A route being walked: which, and how far along.
    route: Option<(usize, usize)>,
    page: Page,
    seed: u64,
    run: Run,
    /// The exact gap at each value of each road, worked out a few at a time (NaN until).
    gaps: Vec<Vec<f64>>,
    look: Look,
    /// What the gliding numbers are going to, and for which road and value.
    look_key: Option<(Road, usize)>,
    look_goals: (Vec<f32>, Vec<f32>),
    /// A count's laws as bars that glide: the target's, and the exact law of the draws.
    bars_t: plot::Bars,
    bars_r: plot::Bars,
    labels: [Labels; 4],
    axes: [Axis; 6],
    /// The draw on show in the strip, which of the run it is (1, 2, ...), and how long
    /// it has been on show.
    on_show: Draw,
    on_show_n: usize,
    on_show_age: f32,
    /// How far the draw on show has been made, from 0 to 1: it follows the run's clock
    /// while draws come slowly, never faster than in a quarter of a second, and never back.
    unroll: f32,
    /// The strip's numbers go to the draw on show at once in the next frame.
    strip_snap: bool,
    /// What the pointer was over in the last frame.
    hover: Option<Hit>,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    /// The layout last drawn was narrow (for the panel's words).
    narrow: bool,
}

/// Numbers that glide when a setting changes, kept apart from the true ones.
#[derive(Default)]
struct Look {
    /// The light of each road and each place on the map (0 dim, 1 full).
    lights: Glide,
    /// The main chart's x range and top, and the cumulative chart's x range.
    range: Glide,
    /// The target's density at `CURVE_N` places across the chart (a count's at each whole
    /// number of the range, in `bars`), and the exact law of the draws'.
    curves: Glide,
    /// The draws' cumulative curve at `EMP_N` places across the chart.
    emp: Glide,
    /// The largest gap's mark (where, and the two curves' heights there) and this run's
    /// gap, for the chart of gaps.
    mark: Glide,
    /// The numbers of the draw on show in the strip: its result, its mixture's
    /// parameter, and its first `STRIP_GLIDES` pieces.
    strip: Glide,
    moving: bool,
}

/// How many places the draws' cumulative curve is followed at.
const EMP_N: usize = 240;
/// How many of a draw's pieces glide to the next draw's (the rest are drawn as they are).
const STRIP_GLIDES: usize = 64;
/// Once draws come too fast to watch, the strip shows one every so long (seconds).
const STRIP_EVERY: f32 = 0.45;

/// How many points a gliding curve has.
const CURVE_N: usize = 241;

impl DistMap {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> DistMap {
        let mut s = DistMap {
            place: None,
            road: Road::BernBin,
            at: 0,
            route: None,
            page: Page::Map,
            seed: SEED,
            run: Run::new(Road::BernBin, 0, SEED),
            gaps: Road::ALL.iter().map(|r| vec![f64::NAN; r.spec().values.len()]).collect(),
            look: Look::default(),
            look_key: None,
            look_goals: (Vec::new(), Vec::new()),
            bars_t: plot::Bars::default(),
            bars_r: plot::Bars::default(),
            labels: Default::default(),
            axes: Default::default(),
            on_show: Draw::default(),
            on_show_n: 0,
            on_show_age: 0.0,
            unroll: 1.0,
            strip_snap: false,
            hover: None,
            canvas: None,
            narrow: false,
        };
        s.set_up(0);
        s
    }

    /// Set up one of the things to try: its route, from the start, with the seed every
    /// thing to try runs with.
    fn set_up(&mut self, k: usize) {
        let k = k.min(ROUTES.len() - 1);
        self.route = Some((k, 0));
        self.place = None;
        self.seed = SEED;
        self.page = Page::Map;
        let (road, at) = ROUTES[k].steps[0];
        self.show(road, at);
    }

    /// Show a road at one of its values, with a new run.
    fn show(&mut self, road: Road, at: usize) {
        self.road = road;
        self.at = at.min(road.spec().values.len() - 1);
        self.run = Run::new(road, self.at, self.seed);
    }

    /// A step along the route being walked (−1 back, 1 on).
    fn walk(&mut self, by: isize) {
        if let Some((k, i)) = self.route {
            let n = ROUTES[k].steps.len() as isize;
            let j = (i as isize + by).clamp(0, n - 1) as usize;
            if j != i {
                self.route = Some((k, j));
                let (road, at) = ROUTES[k].steps[j];
                self.show(road, at);
            }
        }
    }

    /// A place chosen on the map: its roads lit, and the first of them shown (unless the
    /// road shown is one of them already).
    fn choose_place(&mut self, p: Place) {
        self.place = Some(p);
        self.route = None;
        if !touches(self.road, p) {
            if let Some(r) = roads_of(p).first() {
                self.show(*r, r.spec().first);
            }
        }
    }

    /// A road chosen on the map: shown at its first value. On a route, the route goes
    /// to it if it is one of its steps, and is left otherwise.
    fn choose_road(&mut self, r: Road) {
        if let Some((k, _)) = self.route {
            if let Some(j) = ROUTES[k].steps.iter().position(|(s, _)| *s == r) {
                self.route = Some((k, j));
                self.show(r, ROUTES[k].steps[j].1);
                return;
            }
            self.route = None;
        }
        if let Some(p) = self.place {
            if !touches(r, p) {
                self.place = Some(r.spec().to);
            }
        } else {
            self.place = Some(r.spec().to);
        }
        self.show(r, r.spec().first);
    }

    /// Another value of the road's parameter.
    fn choose_value(&mut self, at: usize) {
        if at != self.at {
            self.show(self.road, at);
        }
    }

    /// The same road with new draws.
    fn new_draws(&mut self) {
        self.seed = self.seed.wrapping_add(1);
        self.show(self.road, self.at);
    }

    fn play_or_pause(&mut self) {
        self.run.film.click();
    }

    /// Which draw the strip shows: each as it is made while they come slowly enough to
    /// watch, then the newest every `STRIP_EVERY` seconds, and the last at the end.
    fn pick_on_show(&mut self, dt: f32) {
        let n = self.run.made.len();
        self.on_show_age += dt.max(0.0);
        let slow = self.run.rate() < SLOW;
        let due = slow || self.on_show_age >= STRIP_EVERY || self.on_show_n == 0 || !self.run.busy();
        if n != self.on_show_n && due {
            self.on_show = self.run.newest.clone();
            self.on_show_n = n;
            self.on_show_age = 0.0;
            // (nothing of it is made in the frame it comes on show; and where its pieces
            // come one by one, they come where they are, not gliding from the last draw's)
            self.unroll = 0.0;
            self.strip_snap = matches!(self.road.spec().style, Style::Tries | Style::Hops | Style::Window | Style::Dots);
            return;
        }
        let goal = if slow && n == self.on_show_n { (self.run.phase() / 0.6).min(1.0) as f32 } else { 1.0 };
        self.unroll = goal.min(self.unroll + 4.0 * dt.max(0.0)).max(self.unroll);
    }

    /// The exact gap of the road shown at a value, if worked out yet.
    fn gap_at(&self, road: Road, at: usize) -> Option<f64> {
        self.gaps.get(road.index()).and_then(|g| g.get(at)).copied().filter(|g| !g.is_nan())
    }

    /// Work out the exact gaps of the road shown that are still to do (the one shown
    /// first) within the allowance. Says whether any is left.
    fn work_out_gaps(&mut self, allowance: f64) -> bool {
        let road = self.road;
        let n = road.spec().values.len();
        let budget = crate::clock::Budget::new(allowance);
        let order = std::iter::once(self.at).chain(0..n);
        let mut left = false;
        for i in order {
            if self.gaps[road.index()][i].is_nan() {
                if budget.spent() {
                    left = true;
                    break;
                }
                self.gaps[road.index()][i] = road.exact_gap(road.value(i));
            }
        }
        left
    }
}

/// Whether a road touches a place (from, to or with it).
fn touches(r: Road, p: Place) -> bool {
    let s = r.spec();
    s.from == p || s.to == p || s.with == Some(p)
}

/// The roads of a place: those into it first, then those out of it.
fn roads_of(p: Place) -> Vec<Road> {
    let into = Road::ALL.iter().filter(|r| r.spec().to == p);
    let out = Road::ALL.iter().filter(|r| r.spec().to != p && (r.spec().from == p || r.spec().with == Some(p)));
    into.chain(out).copied().collect()
}

/// A road named from one end: "binomial → Poisson".
fn road_name(r: Road) -> String {
    let s = r.spec();
    if s.from == s.to {
        format!(r"{} $\to$ {}", s.from.name(), s.to.name())
    } else {
        match s.with {
            Some(w) => format!(r"{} (with {}) $\to$ {}", s.from.name(), w.name(), s.to.name()),
            None => format!(r"{} $\to$ {}", s.from.name(), s.to.name()),
        }
    }
}

/// The same with short names, for a button.
fn road_short(r: Road) -> String {
    let s = r.spec();
    format!(r"{} $\to$ {}", s.from.short(), s.to.short())
}

// ----- the panel ---------------------------------------------------------------------------

impl DistMap {
    fn key(&self) -> Vec<(Color, &'static str)> {
        let mut k = vec![
            (pal::MUTED, "the map: each box a distribution, with a small picture of its curve where there is room; each road a way from one to another, its kind on its badge:"),
            (pal::MUTED, r"$=$ (dotted): a special case, the other law with a parameter set;"),
            (pal::MUTED, r"$+$: a sum, or a count, of independent copies;"),
            (pal::MUTED, r"$g$: a transformation, a function of one or two numbers;"),
            (pal::MUTED, r"$\infty$ (dashed): a limit, as a parameter grows;"),
            (pal::MUTED, r"$\sim$: a mixture, a parameter itself drawn at random first;"),
            (pal::MUTED, r"$\mid$: conditioning, keeping only the draws whose total is right; a thin branch joins a second ingredient"),
            (pal::WHITE, "white: the road shown and its two places; bright: the roads of the place chosen or of the route walked"),
        ];
        k.extend([
            (DATA, "cyan: the draws made by the road's operation, the newest being made in the strip, their histogram and their cumulative curve"),
            (TRUTH, "green: the law the road leads to (and the small curves on the map)"),
            (OTHER, "orange: the exact law of the draws where it is another (a limit, a special case away from its value)"),
            (ALARM, "pink: the largest gap between two cumulative curves"),
            (ASSUMED, "purple: in a mixture, the law the parameter is drawn from"),
        ]);
        k
    }

    fn numbers(&self, ui: &mut egui::Ui) {
        let road = self.road;
        let s = road.spec();
        let v = road.value(self.at);
        ui::readout(ui, "road", road_name(road));
        ui::readout(ui, "kind", s.kind.word());
        if !s.param.is_empty() {
            ui::readout(ui, s.param, num_short(v, 4));
        }
        ui::readout(ui, "draws landed", format!("{} of {}", num_count(self.run.sorted.len()), num_count(DRAWS)));
        if s.style == Style::Kept && s.kind == Kind::Condition {
            ui::readout(ui, "draws thrown away", num_count(self.run.thrown));
        }
        if self.run.sorted.len() > 1 {
            ui::readout(ui, "largest gap, these draws", num_sig(self.run.gap.0, 2));
        }
        ui::readout(ui, "sampling alone: 1 in 20 above", num_sig(sampling_bound(DRAWS), 2));
        if !road.exact_at(v) {
            if let Some(g) = self.gap_at(road, self.at) {
                ui::readout(ui, "exact gap between the two laws", num_sig(g, 2));
            }
        }
    }
}

impl Scene for DistMap {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        let shown = !self.narrow || self.page == Page::Road;
        (shown && (self.run.busy() || self.unroll < 1.0)) || self.look.moving || self.gaps[self.road.index()].iter().any(|g| g.is_nan())
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("a box on the map: choose that distribution    a badge on a road: show that road    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"Each box on the map is a distribution, and each road a way to turn one into another: a special case, a sum, a transformation, a limit, a mixture, or keeping only the draws whose total is right. Choose a road by its badge and it runs beside the map: draws made by the road's own operation pile up under the curve of the law it leads to, and the largest gap between the two cumulative curves says how close they are. Choose a box to light up its roads.",
        );

        ui::section(ui, "Things to try");
        for (k, route) in ROUTES.iter().enumerate() {
            if ui::experiment(ui, route.button, route.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The road shown");
        let roads: Vec<Road> = match (self.route, self.place) {
            (Some((k, _)), _) => ROUTES[k].steps.iter().map(|(r, _)| *r).collect(),
            (None, Some(p)) => roads_of(p),
            (None, None) => roads_of(self.road.spec().to),
        };
        let names: Vec<String> = roads.iter().map(|r| road_short(*r)).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut which = roads.iter().position(|r| *r == self.road).unwrap_or(usize::MAX);
        if ui::choice(ui, &refs, &mut which) {
            if let Some(r) = roads.get(which) {
                self.choose_road(*r);
            }
        }
        ui::note(ui, self.road.spec().says);
        let s = self.road.spec();
        if s.values.len() > 1 {
            let words: Vec<String> = s.values.iter().map(|v| format!("{} = {}$", s.param.trim_end_matches('$'), num_short(*v, 4))).collect();
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let mut at = self.at;
            if ui::choice(ui, &refs, &mut at) {
                self.choose_value(at);
            }
        }
        ui.horizontal(|ui| {
            if ui.button(ui::label_text(ui, self.run.film.word(), 12.5, None, false)).clicked() {
                self.play_or_pause();
            }
            if ui.button(ui::label_text(ui, "new draws", 12.5, None, false)).clicked() {
                self.new_draws();
            }
            if ui.button(ui::label_text(ui, "all at once", 12.5, None, false)).clicked() {
                self.run.finish();
            }
        });
        ui::note(ui, "A run makes 2 000 draws, the first slowly enough to watch each being made, then faster and faster. Every draw is simulated, from a seed.");

        ui::section(ui, "Reading the picture");
        ui::key(ui, &self.key());

        ui::section(ui, "Words");
        ui::term(ui, "Special case:", "one family is another with a parameter set to a value (an exponential is a gamma of shape 1).");
        ui::term(ui, "Sum of copies:", "independent numbers from one law added up (or counted, as events by a time); also called a convolution.");
        ui::term(ui, "Transformation:", r"a function of the number, $e^Z$, $Z_1/Z_2$, or the $k$-th smallest of several.");
        ui::term(ui, "Limit:", "a law that another comes as close as you like to as a parameter grows.");
        ui::term(ui, "Mixture:", "first a parameter is drawn from one law, then the number from the law with that parameter.");
        ui::term(ui, "Conditioning:", "keeping only the draws that meet a condition (here, a total) and asking how those are spread.");
        ui::term(ui, "Cumulative curve:", r"$F(x) = P(X \le x)$; for a sample, the share of it at or below $x$.");
        ui::term(ui, "Largest gap:", "the greatest vertical distance between two cumulative curves (the Kolmogorov distance): no interval's chance differs by more than twice it.");
        ui::term(ui, "Sampling error:", "how far a sample's picture is from its own law by chance alone; the largest gap of 2 000 draws from a continuous law is above 0.030 one time in twenty (from a count, less often).");
        ui::term(ui, "Independent:", "knowing one number tells nothing about the other.");
        ui::term(ui, "Standard normal:", r"the normal of mean 0 and standard deviation 1; $Z$ stands for one.");
        ui::term(ui, "Degrees of freedom:", r"$\nu$ of the chi-square, $t$ and $F$: how many squared standard normal numbers are added in them.");
        ui::term(ui, "Rate, shape, scale:", r"the library's conventions: an exponential and a gamma take a rate $\lambda$ (mean $1/\lambda$ for the exponential; many books give the scale $1/\lambda$); a geometric counts the tries up to and including the first success; a negative binomial counts the failures before the $r$-th success; a Weibull of scale $\lambda$ and shape $k$ passes $x$ with chance $e^{-(x/\lambda)^k}$; a Pareto of scale $x_m$ and shape $\alpha$ passes $x \ge x_m$ with chance $(x_m/x)^\alpha$; the Gumbel is the one for maxima.");

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("distributions", "the zoo: each distribution's curves and parameters"),
                ("bernoulli", "the coin, and its sums"),
                ("normal", "the bell itself"),
                ("gamma", "the waits for several events"),
                ("mgf", "generating functions: why sums behave as they do"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        self.draw(f);
    }
}

// ----- the layout --------------------------------------------------------------------------

/// Where things go in a window: the map and the road beside it (a desktop), or one of
/// them under two tabs (a phone).
struct Layout {
    size: Vec2,
    narrow: bool,
    text: f32,
    small: f32,
    tabs: [Rect; 2],
    map: Option<Rect>,
    demo: Option<Rect>,
}

impl Layout {
    fn of(f: &Frame, page: Page) -> Layout {
        let size = f.view_size().max(Vec2::splat(1.0));
        let narrow = size.x < 760.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (12.5, 11.5) };
        let margin = if narrow { 10.0 } else { 18.0 };
        let top = f.top_inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let (x0, x1) = (margin, (size.x - margin).max(margin + 1.0));
        let y1 = (size.y - 8.0).max(top + 1.0);
        let none = (Vec2::ZERO, Vec2::ZERO);
        if narrow {
            let h = 26.0;
            let row = plot::even_row(2, x0, x1, top, h, 6.0);
            let body = (Vec2::new(x0, top + h + 8.0), Vec2::new(x1, y1.max(top + h + 9.0)));
            let (map, demo) = match page {
                Page::Map => (Some(body), None),
                Page::Road => (None, Some(body)),
            };
            Layout { size, narrow, text, small, tabs: [row[0], row[1]], map, demo }
        } else {
            let split = x0 + (x1 - x0) * 0.56;
            Layout {
                size,
                narrow,
                text,
                small,
                tabs: [none, none],
                map: Some((Vec2::new(x0, top), Vec2::new(split - 12.0, y1))),
                demo: Some((Vec2::new(split + 16.0, top), Vec2::new(x1, y1))),
            }
        }
    }
}

// The kinds of line drawn (see `plot::hold`), each with a count of its own.
/// The roads: solid ones, and the dotted and dashed ones in batches of their own style.
const K_ROADS: u8 = OWN;
const K_DOTTED: u8 = OWN + 1;
const K_DASHED: u8 = OWN + 2;
/// The strip of the draw being made (its count changes from draw to draw).
const K_STRIP: u8 = OWN + 3;
/// The fan of a transformation, and the strips' axes.
const K_FAN: u8 = OWN + 4;
/// The draws' cumulative curve.
const K_EMP: u8 = OWN + 5;
/// The target's curves.
const K_TARGET: u8 = OWN + 6;
/// The exact law of the draws, where it is another.
const K_OTHER: u8 = OWN + 7;
/// The chart of exact gaps against the parameter.
const K_GAPS: u8 = OWN + 8;
/// Leaders of labels, and marks whose number changes.
const K_LEAD: u8 = OWN + 9;
/// A count's stems.
const K_STEMS: u8 = OWN + 10;
/// A count's axis.
const K_TICKS: u8 = OWN + 11;

fn hold(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, BUTTONS, K_ROADS, K_STRIP, K_FAN, K_EMP, K_TARGET, K_OTHER, K_GAPS, K_LEAD, K_STEMS, K_TICKS],
        &[MARKS, K_GAPS],
        &[0, 1, 2, 3],
    );
}

/// A place off the picture, for a mark with nothing to show: `eidos motion` does not
/// follow it there, so that it does not seem to jump when it comes back.
const OFF: Vec2 = Vec2::new(-400.0, -400.0);

/// The line of a draw's making from a towards b, a share t of the way: off the
/// picture while it has hardly begun, so that a new draw's line does not seem to jump
/// back from where the last one ended.
fn reach(f: &mut Frame, a: Vec2, b: Vec2, t: f32, width: f32, color: Color) {
    let (a, b) = if t < 0.04 { (OFF, OFF) } else { (a, a.lerp(b, t.min(1.0))) };
    plot::line_of(f, K_STRIP, a, b, width, color);
}

/// A batch of lines of one kind and dash.
fn styled<'b>(f: &'b mut Frame<'_>, kind: u8, (dash, duty): (f32, f32)) -> &'b mut crate::gfx::draw::LineBatch {
    let style = LineStyle { dash, duty, depth_bias: 0.0, fade_power: 60.0 + kind.min(31) as f32, ..Default::default() };
    f.dl.lines_with(LineKind::Overlay, style)
}

fn seg(f: &mut Frame, kind: u8, dash: (f32, f32), a: Vec2, b: Vec2, width: f32, color: Color) {
    if !(a.is_finite() && b.is_finite()) {
        return;
    }
    let (a, b) = (f.hud(a), f.hud(b));
    styled(f, kind, dash).segment(a, b, width, color);
}

/// A circle on the screen, as a line of 20 pieces in the batch of `kind`.
fn ring(f: &mut Frame, kind: u8, centre: Vec2, radius: f32, width: f32, color: Color) {
    let pts: Vec<Vec2> = (0..=20).map(|i| centre + Vec2::from_angle(i as f32 * TAU / 20.0) * radius).collect();
    plot::path_of(f, kind, &pts, width, color);
}

/// Whole numbers along the foot of a count's chart, a round step apart (1, 2, 5, 10, ...),
/// in a batch of their own (their number changes with the count's range).
fn count_axis(f: &mut Frame, p: &Plot, size: f32) {
    if p.tiny() {
        return;
    }
    let (lo, hi) = (p.x[0].ceil(), p.x[1].floor());
    let step = plot::round_step(((hi - lo) / (p.width() as f64 / 46.0).max(1.0)).max(1.0));
    let y = p.rect.1.y;
    plot::line_of(f, K_TICKS, Vec2::new(p.rect.0.x, y), Vec2::new(p.rect.1.x, y), 1.0, pal::DIM.a(0.6));
    let mut k = (lo / step).ceil() * step;
    while k <= hi {
        let x = p.px_x(k);
        plot::line_of(f, K_TICKS, Vec2::new(x, y), Vec2::new(x, y + 4.0), 1.0, pal::DIM.a(0.8));
        f.text_px(Vec2::new(x, y + 6.0), num_count(k as i64), size - 1.0, pal::DIM, Align2::CENTER_TOP);
        k += step;
    }
}

/// The dark backing of a chart, as the course's charts have it.
fn backing(f: &mut Frame, p: &Plot) {
    if !p.tiny() {
        p.backing(f, 40.0, 28.0, 20.0, 8.0);
    }
}

// ----- the map -----------------------------------------------------------------------------

/// Where everything on the map is, for one window.
struct MapGeo {
    /// The area the places stand in.
    area: Rect,
    centre: [Vec2; 22],
    half: [Vec2; 22],
    /// Whether the boxes have room for a small curve under the name.
    thumbs: bool,
    size: f32,
    roads: Vec<RoadGeo>,
}

/// One road's line: from a, bent at its badge, to b; a road from a place to itself is a
/// small loop with its badge on it; a second ingredient comes in on a branch.
#[derive(Clone, Copy, Debug)]
struct RoadGeo {
    a: Vec2,
    badge: Vec2,
    b: Vec2,
    /// A loop's centre and radius.
    lap: Option<(Vec2, f32)>,
    branch: Option<(Vec2, Vec2)>,
}

/// The badge's radius.
fn badge_r(narrow: bool) -> f32 {
    if narrow {
        7.5
    } else {
        9.0
    }
}

/// Where a ray from the centre of a box (half sizes `half`) along `dir` leaves it.
fn edge(centre: Vec2, half: Vec2, dir: Vec2) -> Vec2 {
    let d = dir.normalize_or_zero();
    if d == Vec2::ZERO {
        return centre;
    }
    let tx = if d.x.abs() > 1e-6 { half.x / d.x.abs() } else { f32::INFINITY };
    let ty = if d.y.abs() > 1e-6 { half.y / d.y.abs() } else { f32::INFINITY };
    centre + d * tx.min(ty)
}

/// Which way a road bends off the straight line between its places: 0 for the only road
/// between two places, ±1 for one of two.
fn bend(road: Road) -> f32 {
    let s = road.spec();
    let pair = |r: &Road| {
        let t = r.spec();
        (t.from == s.from && t.to == s.to) || (t.from == s.to && t.to == s.from)
    };
    let same: Vec<Road> = Road::ALL.iter().filter(|r| pair(r)).copied().collect();
    if same.len() < 2 {
        return 0.0;
    }
    // (the two bend to opposite sides of the line from the lower-numbered place)
    let first = same[0] == road;
    let forward = s.from.index() < s.to.index();
    match (first, forward) {
        (true, true) | (false, false) => 1.0,
        _ => -1.0,
    }
}

impl MapGeo {
    fn of(f: &Frame, area: Rect, narrow: bool) -> MapGeo {
        let size = if narrow { 10.5 } else { 12.0 };
        let (w, h) = (area.1.x - area.0.x, area.1.y - area.0.y);
        let thumbs = !narrow && h > 560.0 && w > 380.0;
        let tall = if thumbs { 40.0 } else { size + 9.0 };
        let mut half = [Vec2::ZERO; 22];
        for p in Place::ALL {
            let name = if narrow { p.short() } else { p.name() };
            let wide = (f.text_size(name, size).x + if narrow { 10.0 } else { 16.0 }).max(if thumbs { 74.0 } else { 0.0 });
            half[p.index()] = Vec2::new(0.5 * wide, 0.5 * tall);
        }
        // (the places' spots are laid out so that their boxes stay inside their regions)
        // (on a narrow map the boxes are wider for its size: kept a little in from the sides)
        let inset = Vec2::new(if narrow { 8.0 } else { 0.0 }, 0.0);
        let inner = (area.1 - area.0 - 2.0 * inset).max(Vec2::splat(1.0));
        let mut centre = [Vec2::ZERO; 22];
        for p in Place::ALL {
            centre[p.index()] = area.0 + inset + p.at() * inner;
        }
        let r = badge_r(narrow);
        let roads = Road::ALL
            .iter()
            .map(|&road| {
                let s = road.spec();
                let (i, j) = (s.from.index(), s.to.index());
                if i == j {
                    // a loop over the box's upper right corner
                    let rad = r + 3.0;
                    let c = centre[i] + Vec2::new(half[i].x - 6.0, -half[i].y - rad + 2.0);
                    let badge = c + Vec2::new(rad, 0.0);
                    return RoadGeo { a: c, badge, b: c, lap: Some((c, rad)), branch: None };
                }
                let (ci, cj) = (centre[i], centre[j]);
                let along = (cj - ci).normalize_or_zero();
                let across = Vec2::new(-along.y, along.x);
                let badge = 0.5 * (ci + cj) + across * bend(road) * if narrow { 13.0 } else { 17.0 };
                let a = edge(ci, half[i] + Vec2::splat(2.0), badge - ci);
                let b = edge(cj, half[j] + Vec2::splat(3.0), badge - cj);
                let branch = s.with.map(|w| (edge(centre[w.index()], half[w.index()] + Vec2::splat(2.0), badge - centre[w.index()]), badge));
                RoadGeo { a, badge, b, lap: None, branch }
            })
            .collect();
        MapGeo { area, centre, half, thumbs, size, roads }
    }

    /// The box of a place.
    fn rect(&self, p: Place) -> Rect {
        let (c, h) = (self.centre[p.index()], self.half[p.index()]);
        (c - h, c + h)
    }

    /// The screen rectangle of a region of the map.
    fn region(&self, r: Region) -> Rect {
        let (x0, y0, x1, y1) = match r {
            Region::Counts => (0.0, 0.0, 1.0, 0.36),
            Region::Waits => (0.0, 0.36, 0.5, 0.62),
            Region::Unit => (0.5, 0.36, 1.0, 0.62),
            Region::Tails => (0.0, 0.62, 0.32, 1.0),
            Region::Bell => (0.32, 0.62, 1.0, 1.0),
        };
        let (a, size) = (self.area.0, self.area.1 - self.area.0);
        let gap = 3.0;
        (a + Vec2::new(x0, y0) * size + Vec2::splat(gap), a + Vec2::new(x1, y1) * size - Vec2::splat(gap))
    }

    /// What is under the pointer: a badge first (they are small), then a box.
    fn hit(&self, at: Vec2, narrow: bool) -> Option<Hit> {
        let r = badge_r(narrow) + 3.0;
        let mut best: Option<(f32, Road)> = None;
        for (road, g) in Road::ALL.iter().zip(&self.roads) {
            let d = at.distance(g.badge);
            if d <= r && best.is_none_or(|(b, _)| d < b) {
                best = Some((d, *road));
            }
        }
        if let Some((_, road)) = best {
            return Some(Hit::Road(road));
        }
        Place::ALL.iter().find(|p| plot::within(at, self.rect(**p), 2.0)).map(|p| Hit::Place(*p))
    }
}

/// The small curve of each place's law, as points across and up from 0 to 1, worked out
/// once: a count's as the tops of its bars.
fn thumb_points(p: Place) -> &'static [(f32, f32)] {
    static ALL: std::sync::OnceLock<Vec<Vec<(f32, f32)>>> = std::sync::OnceLock::new();
    let all = ALL.get_or_init(|| {
        Place::ALL
            .iter()
            .map(|p| {
                let law = p.thumb();
                let (lo, hi) = match p {
                    Place::Cauchy => (-6.0, 6.0),
                    Place::StudentT => (-6.0, 6.0),
                    Place::Pareto => (1.0, 5.0),
                    Place::Uniform | Place::Beta | Place::Dirichlet => (-0.15, 1.15),
                    _ if law.discrete() => (law.quantile(0.002).min(0.0) - 0.6, law.quantile(0.995).max(1.0) + 0.6),
                    _ => (law.quantile(0.004).min(0.0), law.quantile(0.99)),
                };
                let pts: Vec<(f64, f64)> = if law.discrete() {
                    let (a, b) = (lo.ceil() as i64, hi.floor() as i64);
                    (a..=b).map(|k| (k as f64, law.density(k as f64))).collect()
                } else {
                    (0..=48).map(|i| lo + (hi - lo) * i as f64 / 48.0).map(|x| (x, law.density(x))).collect()
                };
                let top = pts.iter().map(|q| q.1).filter(|v| v.is_finite()).fold(0.0, f64::max).max(1e-9) * 1.08;
                pts.iter().map(|&(x, y)| (((x - lo) / (hi - lo)) as f32, ((y / top).min(1.0)) as f32)).collect()
            })
            .collect()
    });
    &all[p.index()]
}

impl DistMap {
    /// The light of each road and place the state asks for: the road shown and its
    /// places full; the roads of the route walked, or of the place chosen, bright; the
    /// rest dim.
    fn lights_goal(&self) -> Vec<f32> {
        let route: Vec<Road> = self.route.map(|(k, _)| ROUTES[k].steps.iter().map(|(r, _)| *r).collect()).unwrap_or_default();
        let mut out: Vec<f32> = Road::ALL
            .iter()
            .map(|&r| {
                if r == self.road {
                    1.0
                } else if route.contains(&r) || self.place.is_some_and(|p| touches(r, p)) {
                    0.7
                } else {
                    0.22
                }
            })
            .collect();
        let shown = self.road.spec();
        out.extend(Place::ALL.iter().map(|&p| {
            if p == shown.from || p == shown.to || shown.with == Some(p) || self.place == Some(p) {
                1.0
            } else if route.iter().any(|r| touches(*r, p)) || self.place.is_some_and(|q| roads_of(q).iter().any(|r| touches(*r, p))) {
                0.7
            } else {
                0.45
            }
        }));
        out
    }

    fn light(&self, i: usize) -> f32 {
        self.look.lights.get(i).clamp(0.0, 1.0)
    }

    /// The map in its area: the regions, the roads by kind, the places with their small
    /// curves, the route's bar or the chosen place's question, and on a narrow screen
    /// the roads of the place as buttons.
    fn draw_map(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (x0, x1) = (area.0.x, area.1.x);
        let mut top = area.0.y;
        let mut bottom = area.1.y;
        // the route's bar (its room kept when there is no route, so that the map stays put)
        let h = if lay.narrow { 24.0 } else { 26.0 };
        if let Some((k, i)) = self.route {
            let words = ["◂", "▸"];
            let wb = 34.0;
            let r1 = (Vec2::new(x1 - wb, top), Vec2::new(x1, top + h));
            let r0 = (Vec2::new(x1 - 2.0 * wb - 6.0, top), Vec2::new(x1 - wb - 6.0, top + h));
            if plot::button(f, r0, words[0], lay.text, false) {
                self.walk(-1);
            }
            if plot::button(f, r1, words[1], lay.text, false) {
                self.walk(1);
            }
            let route = &ROUTES[k];
            let text = format!("{}: road {} of {}", route.name, i + 1, route.steps.len());
            let room = r0.0.x - x0 - 10.0;
            let size = if f.text_size(&text, lay.text).x <= room { lay.text } else { lay.small };
            f.text_px(Vec2::new(x0, top + 0.5 * h), text, size, pal::TEXT, Align2::LEFT_CENTER);
        } else {
            let text = "Click a box to light its roads, or a badge to run a road.";
            f.text_px(Vec2::new(x0, top + 0.5 * h), text, lay.small, pal::DIM, Align2::LEFT_CENTER);
        }
        top += h + 8.0;
        // the foot: the chosen place's question, or the road shown on the route; on a
        // narrow screen, the roads of the place as buttons above it
        let foot = self.map_foot();
        // (room for the longest the line can be, so that the map stays put when it changes)
        let longest = Place::ALL.iter().map(|p| map_foot_of(None, Some(*p))).map(|t| wrapped_px_height(f, x1 - x0, &t, lay.small)).fold(0.0, f32::max);
        let foot_h = wrapped_px_height(f, x1 - x0, &foot, lay.small).max(longest);
        bottom -= foot_h + 4.0;
        wrapped_px(f, Vec2::new(x0, bottom + 4.0), x1 - x0, &foot, lay.small, pal::DIM);
        if lay.narrow {
            bottom = self.road_buttons(f, lay, (Vec2::new(x0, top), Vec2::new(x1, bottom))) - 6.0;
        }
        if bottom - top < 60.0 {
            return;
        }
        let geo = MapGeo::of(f, (Vec2::new(x0, top), Vec2::new(x1, bottom)), lay.narrow);
        // what the pointer is over, and a click on it
        let pointer = plot::pointer(f).filter(|p| plot::within(*p, geo.area, 0.0));
        self.hover = pointer.and_then(|p| geo.hit(p, lay.narrow));
        if self.hover.is_some() {
            f.handles.claim_clicks();
            f.handles.capture();
            if f.ptr.clicked {
                f.ptr.clicked = false;
                match self.hover {
                    Some(Hit::Road(r)) => {
                        self.choose_road(r);
                        if lay.narrow {
                            self.page = Page::Road;
                        }
                    }
                    Some(Hit::Place(p)) => self.choose_place(p),
                    None => {}
                }
            }
        }
        // the regions
        for r in Region::ALL {
            let (a, b) = geo.region(r);
            if b.x - a.x < 4.0 || b.y - a.y < 4.0 {
                continue;
            }
            hud_rect(f, a, b, Color::hex(0x0E1526).a(0.85));
            plot::path_of(f, AXES, &[a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y), a], 1.0, pal::FAINT.a(0.45));
            f.text_px(a + Vec2::new(6.0, 3.0), r.name(), lay.small - 0.5, pal::MUTED.a(0.85), Align2::LEFT_TOP);
        }
        // the roads, under the badges and the boxes
        let br = badge_r(lay.narrow);
        let route_steps: Vec<Road> = self.route.map(|(k, _)| ROUTES[k].steps.iter().map(|(r, _)| *r).collect()).unwrap_or_default();
        for (n, (road, g)) in Road::ALL.iter().zip(&geo.roads).enumerate() {
            let s = road.spec();
            let lit = self.light(n);
            let hovered = self.hover == Some(Hit::Road(*road));
            let lit = if hovered { lit.max(0.85) } else { lit };
            let color = if *road == self.road { pal::WHITE } else { pal::TEXT.a(0.25 + 0.75 * lit) };
            let width = if *road == self.road { 2.2 } else { 1.0 + 0.6 * lit };
            let dash = s.kind.dash();
            let kind = match s.kind {
                Kind::Special => K_DOTTED,
                Kind::Limit => K_DASHED,
                _ => K_ROADS,
            };
            if let Some((c, rad)) = g.lap {
                // (a loop, drawn as a circle with a gap where its badge is)
                let gap = (br / rad).min(1.0).asin() + 0.12;
                let pts: Vec<Vec2> = (0..=24).map(|i| c + Vec2::from_angle(gap + i as f32 * (TAU - 2.0 * gap) / 24.0) * rad).collect();
                for w in pts.windows(2) {
                    seg(f, kind, dash, w[0], w[1], width, color);
                }
            } else {
                let (a, k, b) = (g.a, g.badge, g.b);
                let (ka, kb) = ((a - k).normalize_or_zero(), (b - k).normalize_or_zero());
                seg(f, kind, dash, a, k + ka * br, width, color);
                seg(f, kind, dash, k + kb * br, b, width, color);
                // the arrowhead at b
                let back = -kb;
                let side = Vec2::new(-back.y, back.x);
                let len = if lay.narrow { 6.0 } else { 7.5 };
                seg(f, K_ROADS, (0.0, 1.0), b, b + (back * 0.92 + side * 0.42) * len, width, color);
                seg(f, K_ROADS, (0.0, 1.0), b, b + (back * 0.92 - side * 0.42) * len, width, color);
            }
            if let Some((from, to)) = g.branch {
                let d = (to - from).normalize_or_zero();
                seg(f, K_ROADS, (0.0, 1.0), from, to - d * br, 1.0, color.a(0.75));
            }
            // the badge: its sign, and on a route its number
            plot::disc(f, g.badge, 2.0 * br, Color::hex(0x161C2B));
            ring(f, AXES, g.badge, br, if *road == self.road { 1.6 } else { 1.0 }, color);
            f.text_px(g.badge + Vec2::new(0.0, -0.5), s.kind.sign(), lay.small - 1.0, color, Align2::CENTER_CENTER);
            if let Some(j) = route_steps.iter().position(|r| r == road) {
                f.text_px(g.badge + Vec2::new(br + 1.0, -br - 1.0), (j + 1).to_string(), lay.small - 1.0, pal::YELLOW.mix(pal::TEXT, 0.4), Align2::LEFT_BOTTOM);
            }
        }
        // the places
        for p in Place::ALL {
            let i = p.index();
            let lit = self.light(Road::ALL.len() + i);
            let hovered = self.hover == Some(Hit::Place(p));
            let (a, b) = geo.rect(p);
            let chosen = self.place == Some(p);
            let backing = if chosen { Color::hex(0x24345A) } else { Color::hex(0x111A2E) };
            hud_rect(f, a, b, backing);
            let edge = if hovered { pal::LINK } else { pal::TEXT.a(0.15 + 0.7 * lit) };
            plot::path_of(f, AXES, &[a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y), a], if chosen { 1.8 } else { 1.0 }, edge);
            let name = if lay.narrow { p.short() } else { p.name() };
            let text_color = pal::TEXT.a(0.45 + 0.55 * lit);
            if geo.thumbs {
                f.text_px(Vec2::new(0.5 * (a.x + b.x), a.y + 3.0), name, geo.size, text_color, Align2::CENTER_TOP);
                // the small curve
                let (ta, tb) = (Vec2::new(a.x + 6.0, a.y + geo.size + 7.0), Vec2::new(b.x - 6.0, b.y - 3.0));
                let pts = thumb_points(p);
                let at = |q: &(f32, f32)| Vec2::new(ta.x + q.0 * (tb.x - ta.x), tb.y - q.1 * (tb.y - ta.y));
                let c = TRUTH.a(0.25 + 0.6 * lit);
                if p.thumb().discrete() {
                    for q in pts {
                        let top = at(q);
                        plot::line_of(f, CURVES, Vec2::new(top.x, tb.y), top, 2.0, c);
                    }
                } else {
                    let line: Vec<Vec2> = pts.iter().map(at).collect();
                    plot::path_of(f, CURVES, &line, 1.3, c);
                }
            } else {
                f.text_px(0.5 * (a + b), name, geo.size, text_color, Align2::CENTER_CENTER);
            }
        }
        // what the pointer is over, named
        if let (Some(Hit::Road(r)), Some(at)) = (self.hover, pointer) {
            let text = format!("{}: {}", road_name(r), r.kind().word());
            let w = f.text_size(&text, lay.small).x;
            let x = (at.x + 14.0).min(geo.area.1.x - w - 8.0).max(geo.area.0.x + 4.0);
            f.caption_px(Vec2::new(x, at.y - 16.0), text, lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        }
    }

    /// The line under the map.
    fn map_foot(&self) -> String {
        map_foot_of(self.route, self.place)
    }

    /// The roads of the chosen place (or of the route) as buttons, from the foot of the
    /// area upwards; returns where they begin.
    fn road_buttons(&mut self, f: &mut Frame, lay: &Layout, area: Rect) -> f32 {
        let roads: Vec<Road> = match (self.route, self.place) {
            (Some((k, _)), _) => ROUTES[k].steps.iter().map(|(r, _)| *r).collect(),
            (None, Some(p)) => roads_of(p),
            (None, None) => roads_of(self.road.spec().to),
        };
        let (x0, x1) = (area.0.x, area.1.x);
        let h = 22.0;
        let cols = 4;
        // (room for the most roads any place or route has, so that the map stays put)
        let most = Place::ALL.iter().map(|p| roads_of(*p).len()).chain(ROUTES.iter().map(|r| r.steps.len())).max().unwrap_or(1);
        let rows = most.div_ceil(cols);
        let y0 = area.1.y - rows as f32 * (h + 4.0);
        if y0 - area.0.y < 120.0 {
            return area.1.y;
        }
        for (j, road) in roads.iter().enumerate() {
            let (row, col) = (j / cols, j % cols);
            let cells = plot::even_row(cols, x0, x1, y0 + row as f32 * (h + 4.0), h, 4.0);
            // (each named by its kind and the place at its other end; a route's by its number too)
            let s = road.spec();
            let text = match (self.route, self.place) {
                (Some(_), _) => format!("{} {} {}", j + 1, s.kind.sign(), s.to.short()),
                (None, Some(p)) if s.to == p && s.from != p => format!("{} {}", s.kind.sign(), s.from.short()),
                _ => format!("{} {}", s.kind.sign(), s.to.short()),
            };
            let size = if f.text_size(&text, lay.small).x + 8.0 <= cells[col].1.x - cells[col].0.x { lay.small } else { lay.small - 1.5 };
            if plot::button(f, cells[col], &text, size, *road == self.road) {
                self.choose_road(*road);
                self.page = Page::Road;
            }
        }
        y0
    }
}

/// The line under the map for a route walked or a place chosen.
fn map_foot_of(route: Option<(usize, usize)>, place: Option<Place>) -> String {
    match (route, place) {
            (Some((k, i)), _) => {
            let (road, _) = ROUTES[k].steps[i];
            format!("Road {}: {}, {}. ▸ walks on.", i + 1, road_name(road), road.kind().word())
        }
        (None, Some(p)) => format!("{}: {}", capitalised(p.name()), p.question()),
        (None, None) => "Click a box: its roads light up, and a line here says what it is the answer to.".to_string(),
        }
}

/// A name with its first letter a capital.
fn capitalised(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(first) => first.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

// ----- what the charts show ----------------------------------------------------------------

/// The range of the road's charts at a value, and the top of its main chart: wide enough
/// for both laws (the draws' and the target's) but not their far tails.
fn chart_range(road: Road, v: f64) -> [f64; 2] {
    use Road::*;
    let (r, t) = (road.result(v), road.target(v));
    let fixed = match road {
        TCauchy | CauchyAvg | NormCauchy => Some([-8.0, 8.0]),
        NormChiT | NormT | TNorm if v <= 2.0 => Some([-8.0, 8.0]),
        ExpPareto => Some([1.0, 6.0]),
        ChiF | TF => Some([0.0, 6.0]),
        BetaUnif | GammaBeta | GammaDir | DirBeta | UnifBeta => Some([0.0, 1.0]),
        _ => None,
    };
    if let Some(x) = fixed {
        return x;
    }
    let lo = r.quantile(0.004).min(t.quantile(0.004));
    let hi = r.quantile(0.995).max(t.quantile(0.995));
    if r.discrete() {
        let (lo, hi) = (lo.floor().min(t.quantile(0.004).floor()), hi.ceil());
        // (a count's chart starts at 0 when 0 is near)
        let lo = if lo <= 0.3 * (hi - lo) { 0.0f64.min(lo) } else { lo };
        [lo - 0.6, hi + 0.6]
    } else {
        let lo = if r.cdf(0.0) == 0.0 && lo < 0.15 * (hi - lo) { 0.0 } else { lo };
        [lo, hi]
    }
}

/// The top of the main chart: a little above the higher of the two laws (a density
/// that runs off to infinity at an end runs off the chart there).
fn chart_top(road: Road, v: f64, range: [f64; 2]) -> f64 {
    let (r, t) = (road.result(v), road.target(v));
    let mut top = 0.0f64;
    if r.discrete() {
        let (a, b) = (range[0].ceil() as i64, range[1].floor() as i64);
        for k in a..=b {
            top = top.max(r.density(k as f64)).max(t.density(k as f64));
        }
    } else {
        for j in 3..CURVE_N - 3 {
            let x = range[0] + (range[1] - range[0]) * j as f64 / (CURVE_N - 1) as f64;
            for d in [r.density(x), t.density(x)] {
                if d.is_finite() {
                    top = top.max(d);
                }
            }
        }
        // (beyond 4 times the mean height, it is a peak at an end: let it run off)
        top = top.min(4.0 / (range[1] - range[0]));
    }
    (top * 1.25).max(1e-6)
}

/// The value at place j of the `CURVE_N` across a range.
fn along(range: [f64; 2], j: usize) -> f64 {
    range[0] + (range[1] - range[0]) * j as f64 / (CURVE_N - 1) as f64
}

/// A law's name with its parameters, for a label.
fn law_name(c: Curve) -> String {
    let n = |v: f64| num_short(v, 3);
    match c {
        Curve::MaxExp(k) => format!(r"the largest of {} less $\ln {}$", num_count(k as u64), num_count(k as u64)),
        Curve::Shift(l, by) => format!(r"{} plus {}", law_name(Curve::Law(l)), n(by)),
        Curve::Law(AnyLaw::Dist(d)) => match d {
            Dist::Normal { mean, sd } => format!(r"normal $(\mu = {}, \sigma = {})$", n(mean), n(sd)),
            Dist::Uniform { lo, hi } => format!(r"uniform on {} to {}", n(lo), n(hi)),
            Dist::Exponential { rate } => format!(r"exponential, rate {}", n(rate)),
            Dist::Gamma { shape, rate } => format!(r"gamma, shape {}, rate {}", n(shape), n(rate)),
            Dist::Beta { a, b } => format!(r"beta $({}, {})$", n(a), n(b)),
            Dist::ChiSquare { df } => format!(r"chi-square, $\nu = {}$", n(df)),
            Dist::StudentT { df } => format!(r"Student's $t$, $\nu = {}$", n(df)),
            Dist::F { d1, d2 } => format!(r"$F({}, {})$", n(d1), n(d2)),
            Dist::Cauchy { .. } => "standard Cauchy".to_string(),
            Dist::LogNormal { mu, sigma } => format!(r"log-normal $({}, {})$", n(mu), n(sigma)),
            Dist::Bernoulli { p } => format!(r"Bernoulli $({})$", n(p)),
            Dist::Binomial { n: k, p } => format!(r"binomial $({}, {})$", k, n(p)),
            Dist::Poisson { mean } => format!(r"Poisson $({})$", n(mean)),
            Dist::Geometric { p } => format!(r"geometric $({})$", n(p)),
        },
        Curve::Law(AnyLaw::More(m)) => match m {
            laws::More::NegativeBinomial(l) => format!(r"negative binomial $({}, {})$", n(l.r), n(l.p)),
            laws::More::Hypergeometric(l) => format!(r"hypergeometric $(N = {}, K = {}, n = {})$", l.population, l.successes, l.draws),
            laws::More::BetaBinomial(l) => format!(r"beta-binomial $({}, {}, {})$", l.n, n(l.a), n(l.b)),
            laws::More::Pareto(l) => format!(r"Pareto, shape {}", n(l.shape)),
            laws::More::Weibull(l) => format!(r"Weibull, shape {}", n(l.shape)),
            laws::More::Gumbel(_) => "Gumbel $(0, 1)$".to_string(),
            _ => "the law".to_string(),
        },
    }
}

/// A number written for a sentence: three figures, as markup between dollars.
fn n3(v: f64) -> String {
    format!("${}$", num_sig(v, 3))
}

/// Terms added, as markup: `0.41 + 1.2 - 0.3` (at most `most` of them, then `\cdots`).
fn terms(values: &[f64], square: bool, most: usize) -> String {
    let mut out = String::new();
    for (i, v) in values.iter().take(most).enumerate() {
        let t = if square { format!("{}^2", paren(*v)) } else { num_sig(v.abs(), 2) };
        if i == 0 {
            out += &if square || *v >= 0.0 { t } else { format!("-{t}") };
        } else if square || *v >= 0.0 {
            out += &format!(" + {t}");
        } else {
            out += &format!(" - {t}");
        }
    }
    if values.len() > most {
        out += r" + \cdots";
    }
    out
}

/// A number in brackets if it is negative.
fn paren(v: f64) -> String {
    if v < 0.0 {
        format!("({})", num_sig(v, 2))
    } else {
        num_sig(v, 2)
    }
}

impl Road {
    /// What the draw in the strip came to, in words and numbers.
    fn formula(self, d: &Draw, v: f64) -> String {
        use Road::*;
        let x = d.result;
        let p = &d.pieces;
        let get = |i: usize| p.get(i).copied().unwrap_or(f64::NAN);
        let n = v.max(0.0) as usize;
        match self {
            BernBin | BinPois | BinNorm => format!("successes: {} of {} tries", x as i64, n),
            BernGeom | GeomExp => format!("the first success on try {}", x as i64),
            GeomNb | NbPois => format!("failures before success number {}: {}", n, x as i64),
            HyperBin => format!("marked: {} of the 10 drawn from {}, {} of them marked", x as i64, num_count(v as u64), num_count((0.3 * v).round() as u64)),
            BinBern | NbGeom | GammaExp | GammaChi | BetaUnif | TCauchy => format!("a draw of {}: {}", law_name(self.result(v)), n3(x)),
            MultBin => format!(r"counts in the {} categories: $({})$; the first: {}", p.len(), p.iter().map(|c| format!("{}", *c as i64)).collect::<Vec<_>>().join(", "), x as i64),
            DirBeta => format!(r"the shares: $({})$; the first: {}", p.iter().map(|c| num_sig(*c, 2)).collect::<Vec<_>>().join(", "), n3(x)),
            ExpPois | PoisNorm => format!("events by time 1: {}", x as i64),
            ExpGamma | GammaNorm => format!("${} = {}$", if n <= 4 { terms(p, false, 4) } else { r"E_1 + \cdots + E_k".to_string() }, num_sig(x, 3)),
            NormChi | ChiNorm => format!("${} = {}$", if n <= 3 { terms(p, true, 3) } else { r"Z_1^2 + \cdots + Z_\nu^2".to_string() }, num_sig(x, 3)),
            NormNorm => format!("${} = {}$", terms(p, false, 4), num_sig(x, 3)),
            PoisPois => format!("${} = {}$", p.iter().take(10).map(|c| format!("{}", *c as i64)).collect::<Vec<_>>().join(" + "), x as i64),
            CauchyAvg => {
                let far = p.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                format!("the average of {}: {}; the farthest of them from 0: {}", num_count(n), n3(x), n3(far))
            }
            NormLogn => format!("$e^{{{}}} = {}$", num_sig(get(0), 3), num_sig(x, 3)),
            UnifExp => format!(r"$-\ln {} / {} = {}$", num_sig(get(0), 3), num_short(v, 2), num_sig(x, 3)),
            ExpWeib => format!("${}^{{1/{}}} = {}$", num_sig(get(0), 3), num_short(v, 2), num_sig(x, 3)),
            ExpPareto => format!("$e^{{{}/{}}} = {}$", num_sig(get(0), 3), num_short(v, 2), num_sig(x, 3)),
            NormCauchy => format!("${} / {} = {}$", num_sig(get(0), 3), paren(get(1)), num_sig(x, 3)),
            NormChiT | TNorm => format!(r"${} / \sqrt{{{} / {}}} = {}$", num_sig(get(0), 3), num_sig(get(1), 3), num_short(v, 3), num_sig(x, 3)),
            ChiF => format!("$({} / {}) / ({} / 10) = {}$", num_sig(get(0), 3), num_short(v, 2), num_sig(get(1), 3), num_sig(x, 3)),
            TF => format!("${}^2 = {}$", paren(get(0)), num_sig(x, 3)),
            GammaBeta => format!("${} / ({} + {}) = {}$", num_sig(get(0), 3), num_sig(get(0), 3), num_sig(get(1), 3), num_sig(x, 3)),
            GammaDir => format!("the first share: ${} / ({} + {} + {}) = {}$", num_sig(get(0), 3), num_sig(get(0), 3), num_sig(get(1), 3), num_sig(get(2), 3), num_sig(x, 3)),
            UnifBeta => format!("number {} of 7 in order: {}", n, n3(x)),
            ExpGumbel => format!(r"the largest of {}: {}; less $\ln {}$: {}", num_count(n), n3(x + v.ln()), num_count(n), n3(x)),
            PoisNb => format!(r"a mean $\lambda = {}$ drawn from the gamma, then a Poisson count: {}", num_sig(d.aside, 3), x as i64),
            BinBetaBin => format!("a chance {} drawn from the beta, then successes in 20 tries: {}", n3(d.aside), x as i64),
            NormT => format!(r"a precision $\tau = {}$ drawn from the gamma, then a normal number of variance $1/\tau$: {}", num_sig(d.aside, 3), n3(x)),
            PoisMult | PoisBin | BinHyper => format!(
                "kept: $({})$, adding up to {}, after {} thrown away",
                p.iter().map(|c| format!("{}", *c as i64)).collect::<Vec<_>>().join(", "),
                num_short(v, 3),
                num_count(d.thrown)
            ),
        }
    }

    /// The range of the strip's own line (where the pieces lie) at a value, for the
    /// styles that lay pieces along one: fixed for the road and value, so that the line
    /// stays put from draw to draw.
    fn strip_range(self, v: f64) -> [f64; 2] {
        use Road::*;
        match self {
            ExpGamma | GammaNorm => [0.0, (Dist::Gamma { shape: v, rate: 1.0 }).quantile(0.998)],
            NormChi | ChiNorm => [0.0, (Dist::ChiSquare { df: v }).quantile(0.998)],
            NormNorm => [(0.5 * v - 3.2 * v.sqrt()).min(-2.5), (0.5 * v + 3.2 * v.sqrt()).max(3.5)],
            PoisPois => [0.0, (Dist::Poisson { mean: 1.5 * v }).quantile(0.998) + 1.0],
            ExpPois | PoisNorm => [0.0, 1.25],
            CauchyAvg => [-10.0, 10.0],
            UnifBeta => [0.0, 1.0],
            ExpGumbel => [0.0, v.ln() + 6.0],
            NormLogn => [-3.0 * v, 3.0 * v],
            UnifExp => [0.0, 1.0],
            ExpWeib | ExpPareto => [0.0, 5.0],
            TF => [-5.0, 5.0],
            GammaBeta => [0.0, (Dist::Gamma { shape: v + 3.0, rate: 1.0 }).quantile(0.995)],
            GammaDir => [0.0, (Dist::Gamma { shape: 6.5, rate: 1.0 }).quantile(0.995)],
            _ => [0.0, 1.0],
        }
    }

    /// The function a transformation of one number applies.
    fn apply(self, x: f64, v: f64) -> f64 {
        use Road::*;
        match self {
            NormLogn => x.exp(),
            UnifExp => -x.ln() / v,
            ExpWeib => x.powf(1.0 / v),
            ExpPareto => (x / v).exp(),
            TF => x * x,
            _ => x,
        }
    }

    /// For a combination of two numbers: their names and the ranges they lie in.
    fn pair(self, v: f64) -> [(&'static str, [f64; 2]); 2] {
        use Road::*;
        let chi = |d: f64| [0.0, Dist::ChiSquare { df: d }.quantile(0.995)];
        match self {
            NormChiT | TNorm => [("$Z$", [-3.2, 3.2]), ("$V$", chi(v))],
            ChiF => [("$U$", chi(v)), ("$V$", chi(10.0))],
            _ => [("$Z_1$", [-3.2, 3.2]), ("$Z_2$", [-3.2, 3.2])],
        }
    }
}

/// A line of numbers across the screen from x0 to x1 at height y: where a value goes.
#[derive(Clone, Copy, Debug)]
struct Rule {
    x0: f32,
    x1: f32,
    y: f32,
    lo: f64,
    hi: f64,
}

impl Rule {
    fn at(&self, v: f64) -> Vec2 {
        let t = ((v - self.lo) / (self.hi - self.lo)) as f32;
        let x = self.x0 + (self.x1 - self.x0) * if t.is_finite() { t } else { 0.0 };
        Vec2::new(x.max(self.x0 - 4.0).min(self.x1 + 4.0), self.y)
    }

    /// The line itself, with its two ends' numbers.
    fn draw(&self, f: &mut Frame, size: f32) {
        plot::line_of(f, K_FAN, Vec2::new(self.x0, self.y), Vec2::new(self.x1, self.y), 1.0, pal::DIM.a(0.6));
        for (x, v, align) in [(self.x0, self.lo, Align2::RIGHT_CENTER), (self.x1, self.hi, Align2::LEFT_CENTER)] {
            let dx = if align == Align2::RIGHT_CENTER { -5.0 } else { 5.0 };
            f.text_px(Vec2::new(x + dx, self.y), format!("${}$", num_short(v, 2)), size - 1.0, pal::DIM, align);
        }
    }
}

// ----- the road beside the map -------------------------------------------------------------

impl DistMap {
    /// The goals of the gliding numbers: the charts' range and top, and the two laws'
    /// densities across it.
    fn goals(&self) -> (Vec<f32>, Vec<f32>) {
        let (road, v) = (self.road, self.road.value(self.at));
        let range = chart_range(road, v);
        let top = chart_top(road, v, range);
        let (r, t) = (road.result(v), road.target(v));
        let mut curves: Vec<f32> = Vec::with_capacity(2 * CURVE_N);
        for c in [t, r] {
            curves.extend((0..CURVE_N).map(|j| {
                let d = if c.discrete() { 0.0 } else { c.density(along(range, j)) };
                if d.is_finite() {
                    d.min(1e6) as f32
                } else {
                    1e6
                }
            }));
        }
        (vec![range[0] as f32, range[1] as f32, top as f32], curves)
    }

    /// The gliding numbers brought `dt` seconds nearer to the settings' (at once with
    /// `snap`). Says whether any is still on its way.
    fn follow(&mut self, dt: f32, snap: bool) -> bool {
        let dt = if snap { 1e3 } else { dt };
        let key = (self.road, self.at);
        if self.look_key != Some(key) {
            self.look_goals = self.goals();
            self.look_key = Some(key);
        }
        let lights = self.lights_goal();
        let mut moving = self.look.lights.follow(&lights, dt, false);
        let (range, curves) = (self.look_goals.0.clone(), self.look_goals.1.clone());
        moving |= self.look.range.follow(&range, dt, false);
        moving |= self.look.curves.follow(&curves, dt, false);
        // the draws' cumulative curve, the largest gap's mark and the strip's numbers
        let goal = [range[0] as f64, range[1] as f64];
        let sorted = &self.run.sorted;
        let n = sorted.len();
        if n > 0 {
            let emp: Vec<f32> = (0..EMP_N)
                .map(|j| {
                    let x = goal[0] + (goal[1] - goal[0]) * j as f64 / (EMP_N - 1) as f64;
                    (sorted.partition_point(|q| q.x <= x) as f64 / n as f64) as f32
                })
                .collect();
            moving |= self.look.emp.follow(&emp, dt, false);
            let (g, at) = self.run.gap;
            let t = self.run.target;
            let after = sorted.partition_point(|q| q.x <= at) as f64 / n as f64;
            let before = sorted.partition_point(|q| q.x < at) as f64 / n as f64;
            let (a, b) = if (after - t.cdf(at)).abs() >= (before - t.below(at)).abs() { (after, t.cdf(at)) } else { (before, t.below(at)) };
            if [g, at, a, b].iter().all(|v| v.is_finite()) {
                moving |= self.look.mark.follow(&[at as f32, a as f32, b as f32, g as f32], dt, false);
            }
        } else {
            moving |= self.look.emp.follow(&[0.0; EMP_N], dt, false);
        }
        let d = &self.on_show;
        let mut nums = vec![d.result as f32, if d.aside.is_finite() { d.aside as f32 } else { 0.0 }];
        nums.extend(d.pieces.iter().take(STRIP_GLIDES).map(|v| *v as f32));
        if nums.iter().all(|v| v.is_finite()) && !self.strip_snap {
            moving |= self.look.strip.follow(&nums, dt, false);
        } else {
            self.look.strip.snap(&nums);
        }
        self.strip_snap = false;
        // a count's bars, each gliding to its new height
        let (road, v) = (self.road, self.road.value(self.at));
        let (r, t) = (road.result(v), road.target(v));
        let range = chart_range(road, v);
        let (a, b) = (range[0].ceil() as i64, range[1].floor() as i64);
        for (bars, c) in [(&mut self.bars_t, t), (&mut self.bars_r, r)] {
            let heights: Vec<f64> = if c.discrete() { (a..=b).map(|k| c.density(k as f64)).collect() } else { Vec::new() };
            moving |= bars.follow(a, &heights, dt);
        }
        moving
    }

    fn draw_demo(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let road = self.road;
        let s = road.spec();
        let (x0, x1) = (area.0.x, area.1.x);
        let w = x1 - x0;
        let mut y = area.0.y;
        // the head: the road, its kind and operation, and what it says
        let tsize = lay.text + 1.5;
        f.text_px(Vec2::new(x0, y), road_name(road), tsize, pal::TEXT, Align2::LEFT_TOP);
        y += tsize + 7.0;
        let kind = format!("{} {}: {}", s.kind.sign(), s.kind.word(), s.title);
        f.text_px(Vec2::new(x0, y), kind, lay.small, pal::MUTED, Align2::LEFT_TOP);
        y += lay.small + 8.0;
        y += wrapped_px(f, Vec2::new(x0, y), w, s.says, lay.small, pal::DIM) + 8.0;
        // the buttons: the parameter's values, and the run's
        let bh = if lay.narrow { 24.0 } else { 26.0 };
        let run_words: [&str; 2] = if lay.narrow { [if self.run.film.playing { "❚❚" } else { "▶" }, "new"] } else { [self.run.film.word(), "new draws"] };
        let rw = [f.text_size(run_words[0], lay.text).x + 18.0, f.text_size(run_words[1], lay.text).x + 18.0];
        let r1 = (Vec2::new(x1 - rw[1], y), Vec2::new(x1, y + bh));
        let r0 = (Vec2::new(r1.0.x - 6.0 - rw[0], y), Vec2::new(r1.0.x - 6.0, y + bh));
        if plot::button(f, r0, run_words[0], lay.text, false) {
            self.play_or_pause();
        }
        if plot::button(f, r1, run_words[1], lay.text, false) {
            self.new_draws();
        }
        if s.values.len() > 1 {
            let lead = format!("{}:", s.param);
            f.text_px(Vec2::new(x0, y + 0.5 * bh), lead.as_str(), lay.text, pal::DIM, Align2::LEFT_CENTER);
            let bx = x0 + f.text_size(&lead, lay.text).x + 8.0;
            let words: Vec<String> = s.values.iter().map(|v| num_short(*v, 4)).map(|t| if t.contains('\\') { format!("${t}$") } else { t }).collect();
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let most = (r0.0.x - 10.0 - bx).max(8.0);
            let cells = plot::even_row(refs.len(), bx, bx + most.min(refs.len() as f32 * 52.0), y, bh, 4.0);
            for (i, r) in cells.iter().enumerate() {
                if plot::button(f, *r, refs[i], lay.text, i == self.at) {
                    self.choose_value(i);
                }
            }
        }
        y += bh + 10.0;
        // the foot, measured first
        let foot = self.demo_foot();
        // (room for the sentence as it will be at the end of the run, so that the charts
        // do not move when its numbers come)
        let longest = self.demo_foot_with(DRAWS, 0.012_3);
        let foot_h = wrapped_px_height(f, w, &foot, lay.small).max(wrapped_px_height(f, w, &longest, lay.small));
        let bottom = area.1.y - foot_h - 6.0;
        wrapped_px(f, Vec2::new(x0, bottom + 6.0), w, &foot, lay.small, pal::DIM);
        // the strip, the main chart and the two below it
        let strip_h = if lay.narrow { 86.0 } else { 104.0 };
        let left = 40.0;
        let rest = bottom - (y + strip_h + 10.0);
        if rest < 120.0 {
            return;
        }
        let main_h = (rest * 0.6).max(80.0);
        let strip = (Vec2::new(x0, y), Vec2::new(x1, y + strip_h));
        let main_rect = (Vec2::new(x0 + left, strip.1.y + 26.0), Vec2::new(x1 - 8.0, strip.1.y + main_h - 26.0));
        let low_top = strip.1.y + main_h + 18.0;
        let has_gaps = s.values.len() > 1 && (s.kind == Kind::Limit || s.special.is_some());
        let low_w = if has_gaps { 0.5 * (w - 14.0) } else { w };
        let cdf_rect = (Vec2::new(x0 + left, low_top), Vec2::new(x0 + low_w - 8.0, bottom - 30.0));
        let gaps_rect = (Vec2::new(x0 + low_w + 14.0 + left, low_top), Vec2::new(x1 - 8.0, bottom - 30.0));
        let range = [self.look.range.get(0) as f64, self.look.range.get(1) as f64];
        let top = self.look.range.get(2) as f64;
        let main = Plot::new(main_rect, range, [0.0, top.max(1e-9)]);
        let from = self.draw_strip(f, lay, strip, &main);
        self.draw_main(f, lay, &main, from);
        if cdf_rect.1.y - cdf_rect.0.y > 40.0 {
            self.draw_cdf(f, lay, Plot::new(cdf_rect, range, [0.0, 1.0]));
            if has_gaps {
                self.draw_gaps(f, lay, gaps_rect);
            }
        }
    }

    /// The sentence under the charts.
    fn demo_foot(&self) -> String {
        self.demo_foot_with(self.run.sorted.len(), self.run.gap.0)
    }

    /// The same for a run of n draws landed whose largest gap is `gap`.
    fn demo_foot_with(&self, n: usize, gap: f64) -> String {
        let road = self.road;
        let v = road.value(self.at);
        let bound = sampling_bound(DRAWS);
        let measured = if n >= 2 { format!("In these {} draws the largest gap to the green curve is {}.", num_count(n), n3(gap)) } else { String::new() };
        if road.exact_at(v) {
            format!("{measured} The road is exact, so that is sampling error alone: 2 000 draws from the green law itself have a gap above ${}$ only one time in twenty.", num_sig(bound, 2))
        } else {
            match self.gap_at(road, self.at) {
                Some(g) => format!(
                    "The exact gap between {} (orange) and {} (green) is {}. {measured}{}",
                    law_name(road.result(v)),
                    law_name(road.target(v)),
                    n3(g),
                    if g < bound { format!(" That is below ${}$, the gap sampling alone passes one time in twenty, so 2 000 draws will not always tell these two laws apart.", num_sig(bound, 2)) } else { String::new() }
                ),
                None => measured,
            }
        }
    }

    /// The strip: one draw being made by the road's operation. Returns where its result
    /// stands in the strip, for its fall into the chart.
    fn draw_strip(&mut self, f: &mut Frame, lay: &Layout, strip: Rect, chart: &Plot) -> Option<Vec2> {
        let (road, v) = (self.road, self.road.value(self.at));
        let s = road.spec();
        hud_rect(f, strip.0, strip.1, Color::hex(0x0C1222).a(0.92));
        let made = self.on_show_n > 0;
        // (the draw on show, its numbers as they glide to it)
        let mut view = self.on_show.clone();
        let g = &self.look.strip;
        if g.shown.len() == 2 + view.pieces.len().min(STRIP_GLIDES) {
            view.result = g.get(0) as f64;
            if view.aside.is_finite() {
                view.aside = g.get(1) as f64;
            }
            for (i, p) in view.pieces.iter_mut().take(STRIP_GLIDES).enumerate() {
                *p = g.get(2 + i) as f64;
            }
        }
        let d = &view;
        let unroll = self.unroll as f64;
        let pad = 10.0;
        let (x0, x1) = (strip.0.x + pad, strip.1.x - pad);
        let head = strip.0.y + 6.0;
        let count = format!("draw {} of {}", num_count(self.on_show_n), num_count(DRAWS));
        f.text_px(Vec2::new(x0, head), "one draw, made by the road:", lay.small, pal::DIM, Align2::LEFT_TOP);
        f.text_px(Vec2::new(x1, head), count, lay.small, pal::DIM, Align2::RIGHT_TOP);
        let foot = strip.1.y - 6.0;
        if made {
            let text = road.formula(&self.on_show, v);
            let size = if f.text_size(&text, lay.small).x <= x1 - x0 { lay.small } else { lay.small - 1.5 };
            f.text_px(Vec2::new(x0, foot), text, size, pal::TEXT, Align2::LEFT_BOTTOM);
        }
        let (top, low) = (head + lay.small + 16.0, foot - lay.small - 10.0);
        if !made || low - top < 8.0 {
            return None;
        }
        // (none of a draw's pieces in the frame it comes on show: so a new draw's never
        // seem to have jumped from where the last one's were)
        let shown = |m: usize| ((unroll * m as f64).ceil() as usize).min(m);
        let mid = 0.5 * (top + low);
        let result_at = |x: f64| Vec2::new(chart.px_x(x).max(chart.rect.0.x).min(chart.rect.1.x), low);
        match s.style {
            Style::Tries => {
                let p = &d.pieces;
                let m = p.len();
                let (wa, ha) = (x1 - x0, low - top + 6.0);
                let mut size = 24.0f32;
                while size > 1.5 {
                    let per = ((wa / size).floor() as usize).max(1);
                    if (m.div_ceil(per)) as f32 * size <= ha {
                        break;
                    }
                    size -= 0.5;
                }
                let per = ((wa / size).floor() as usize).max(1);
                let k = shown(m);
                for (i, &c) in p.iter().enumerate().take(k) {
                    let (row, col) = (i / per, i % per);
                    let a = Vec2::new(x0 + col as f32 * size, top - 3.0 + row as f32 * size);
                    let inset = if size >= 4.0 { 1.0 } else { 0.0 };
                    let color = if c > 0.5 { DATA } else { Color::hex(0x2A3350) };
                    hud_rect(f, a + Vec2::splat(inset), a + Vec2::splat(size - inset), color);
                }
                if d.count > m {
                    f.text_px(Vec2::new(x1, low + 2.0), format!("(the first {} of {} tries)", num_count(m), num_count(d.count)), lay.small - 1.5, pal::DIM, Align2::RIGHT_TOP);
                }
                (unroll >= 1.0).then(|| result_at(d.result))
            }
            Style::Hops | Style::Window => {
                let range = road.strip_range(v);
                let rule = Rule { x0: x0 + 22.0, x1: x1 - 28.0, y: low, lo: range[0], hi: range[1] };
                rule.draw(f, lay.small);
                let square = matches!(road, Road::NormChi | Road::ChiNorm);
                let steps: Vec<f64> = d.pieces.iter().map(|z| if square { z * z } else { *z }).collect();
                let m = steps.len();
                let k = shown(m);
                if s.style == Style::Window {
                    let (a, b) = (rule.at(0.0), rule.at(1.0));
                    plot::fill(f, (Vec2::new(a.x, top), Vec2::new(b.x, low)), DATA.a(0.07));
                    f.text_px(Vec2::new(b.x, top), "time 1", lay.small - 1.0, pal::DIM, Align2::CENTER_BOTTOM);
                }
                let mut at = 0.0;
                let arcs = m <= 40;
                for (i, step) in steps.iter().enumerate().take(k) {
                    let (a, b) = (rule.at(at), rule.at(at + step));
                    at += step;
                    let beyond = s.style == Style::Window && at > 1.0;
                    let color = if beyond { pal::DIM.a(0.5) } else { DATA.a(if i + 1 == k { 1.0 } else { 0.75 }) };
                    if arcs {
                        let lift = ((b.x - a.x).abs() * 0.35).min(low - top).max(3.0);
                        let pts: Vec<Vec2> = (0..=8).map(|j| j as f32 / 8.0).map(|t| a.lerp(b, t) - Vec2::new(0.0, lift * 4.0 * t * (1.0 - t))).collect();
                        plot::path_of(f, K_STRIP, &pts, 1.2, color);
                    }
                    plot::line_of(f, K_STRIP, b - Vec2::new(0.0, 5.0), b + Vec2::new(0.0, 3.0), 1.2, color);
                }
                if unroll >= 1.0 {
                    let end = if s.style == Style::Window { rule.at(1.0) } else { rule.at(at) };
                    plot::disc(f, end, 7.0, DATA);
                    Some(if s.style == Style::Window { result_at(d.result) } else { end })
                } else {
                    None
                }
            }
            Style::Map => {
                let range = road.strip_range(v);
                let up = Rule { x0: x0 + 22.0, x1: x1 - 28.0, y: top + 2.0, lo: range[0], hi: range[1] };
                up.draw(f, lay.small);
                plot::line_of(f, K_FAN, Vec2::new(chart.rect.0.x, low), Vec2::new(chart.rect.1.x, low), 1.0, pal::DIM.a(0.6));
                // the fan: where evenly spaced inputs go
                for j in 0..=10 {
                    let xin = range[0] + (range[1] - range[0]) * (j as f64 + 0.5) / 11.0;
                    let out = road.apply(xin, v);
                    plot::line_of(f, K_FAN, up.at(xin), result_at(out), 1.0, TRUTH.a(0.18));
                }
                let input = d.pieces.first().copied().unwrap_or(f64::NAN);
                let a = up.at(input);
                plot::disc(f, a, 7.0, DATA);
                let b = result_at(d.result);
                let t = (unroll as f32 * 1.4).min(1.0);
                reach(f, a, b, t, 1.4, DATA);
                (unroll >= 1.0).then_some(b)
            }
            Style::Two => {
                let [(na, ra), (nb, rb)] = road.pair(v);
                let half = 0.5 * (x1 - x0);
                let ua = Rule { x0: x0 + 24.0, x1: x0 + half - 44.0, y: top + 2.0, lo: ra[0], hi: ra[1] };
                let ub = Rule { x0: x0 + half + 36.0, x1: x1 - 28.0, y: top + 2.0, lo: rb[0], hi: rb[1] };
                ua.draw(f, lay.small);
                ub.draw(f, lay.small);
                plot::line_of(f, K_FAN, Vec2::new(chart.rect.0.x, low), Vec2::new(chart.rect.1.x, low), 1.0, pal::DIM.a(0.6));
                let (pa, pb) = (ua.at(d.pieces.first().copied().unwrap_or(f64::NAN)), ub.at(d.pieces.get(1).copied().unwrap_or(f64::NAN)));
                plot::disc(f, pa, 7.0, DATA);
                plot::disc(f, pb, 7.0, DATA);
                f.text_px(pa + Vec2::new(5.0, -4.0), na, lay.small, DATA, Align2::LEFT_BOTTOM);
                f.text_px(pb + Vec2::new(5.0, -4.0), nb, lay.small, DATA, Align2::LEFT_BOTTOM);
                let b = result_at(d.result);
                let t = (unroll as f32 * 1.4).min(1.0);
                reach(f, pa, b, t, 1.2, DATA.a(0.7));
                reach(f, pb, b, t, 1.2, DATA.a(0.7));
                (unroll >= 1.0).then_some(b)
            }
            Style::Dots => {
                let range = road.strip_range(v);
                let up = Rule { x0: x0 + 22.0, x1: x1 - 28.0, y: top + 4.0, lo: range[0], hi: range[1] };
                up.draw(f, lay.small);
                plot::line_of(f, K_FAN, Vec2::new(chart.rect.0.x, low), Vec2::new(chart.rect.1.x, low), 1.0, pal::DIM.a(0.6));
                let p = &d.pieces;
                let k = shown(p.len());
                let pick = match road {
                    Road::UnifBeta => Some((v as usize).clamp(1, 7) - 1),
                    Road::ExpGumbel => p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i),
                    _ => None,
                };
                let size = if p.len() > 200 { 2.5 } else if p.len() > 20 { 4.0 } else { 6.0 };
                for (i, x) in p.iter().enumerate().take(k) {
                    let lit = pick == Some(i) && unroll >= 1.0;
                    plot::disc(f, up.at(*x), if lit { 8.0 } else { size }, if lit { DATA } else { DATA.a(0.45) });
                }
                if unroll >= 1.0 {
                    let from = pick.and_then(|i| p.get(i)).map(|x| up.at(*x)).unwrap_or(Vec2::new(0.5 * (x0 + x1), up.y));
                    let b = result_at(d.result);
                    plot::line_of(f, K_STRIP, from, b, 1.3, DATA);
                    Some(b)
                } else {
                    None
                }
            }
            Style::Shares => {
                let p = &d.pieces;
                let total: f64 = p.iter().sum();
                let one = road == Road::DirBeta;
                let range = road.strip_range(v);
                let shade = |i: usize| if i == 0 { DATA } else if i % 2 == 1 { Color::hex(0x3A4970) } else { Color::hex(0x2B3756) };
                if !one {
                    let up = Rule { x0: x0 + 22.0, x1: x1 - 28.0, y: top + 6.0, lo: range[0], hi: range[1] };
                    up.draw(f, lay.small);
                    let mut at = 0.0;
                    for (i, g) in p.iter().enumerate() {
                        let (a, b) = (up.at(at), up.at(at + g));
                        hud_rect(f, a - Vec2::new(0.0, 6.0), Vec2::new(b.x - 1.0, b.y), shade(i));
                        at += g;
                    }
                }
                // the same lengths shrunk to a total of 1, on the chart's own line
                let t = if one { 1.0 } else { unroll as f32 };
                let mut at = 0.0;
                let line = Rule { x0: chart.px_x(0.0), x1: chart.px_x(1.0), y: low, lo: 0.0, hi: 1.0 };
                for (i, g) in p.iter().enumerate() {
                    let share = if total > 0.0 { g / total } else { 0.0 };
                    let (a, b) = (line.at(at), line.at(at + share));
                    let (a, b) = (a.lerp(a, t), b);
                    hud_rect(f, a - Vec2::new(0.0, 8.0 * t), Vec2::new(b.x - 1.0, b.y), shade(i).a(t));
                    at += share;
                }
                (unroll >= 1.0).then(|| result_at(d.result))
            }
            Style::Mixed => {
                let mix = road.source(v);
                let (lo, hi) = mix.map_or((0.0, 1.0), |m| (m.quantile(0.002), m.quantile(0.99)));
                let up = Rule { x0: x0 + 22.0, x1: x1 - 28.0, y: mid - 4.0, lo, hi };
                up.draw(f, lay.small);
                if let Some(m) = mix {
                    let peak = (0..=60).map(|j| m.density(lo + (hi - lo) * j as f64 / 60.0)).filter(|d| d.is_finite()).fold(0.0, f64::max).max(1e-9);
                    let pts: Vec<Vec2> = (0..=60)
                        .map(|j| lo + (hi - lo) * j as f64 / 60.0)
                        .map(|x| up.at(x) - Vec2::new(0.0, ((m.density(x) / peak).min(1.0) as f32) * (up.y - top + 4.0)))
                        .collect();
                    plot::path_of(f, K_FAN, &pts, 1.2, ASSUMED.a(0.8));
                }
                plot::line_of(f, K_FAN, Vec2::new(chart.rect.0.x, low), Vec2::new(chart.rect.1.x, low), 1.0, pal::DIM.a(0.6));
                let a = up.at(d.aside);
                plot::disc(f, a, 8.0, ASSUMED);
                let b = result_at(d.result);
                let t = ((unroll as f32 - 0.3) / 0.7).clamp(0.0, 1.0);
                reach(f, a, b, t, 1.2, DATA.a(0.8));
                (unroll >= 1.0).then_some(b)
            }
            Style::Kept => {
                // each count as a row of squares, the first in the draws' colour
                let p = &d.pieces;
                let rows = p.len().max(1);
                let row_h = ((low + 4.0 - top) / rows as f32).clamp(5.0, 12.0);
                let size = (row_h - 2.0).max(3.0);
                for (i, c) in p.iter().enumerate() {
                    let y = top - 4.0 + i as f32 * row_h;
                    let name = if road == Road::MultBin { format!("category {}", i + 1) } else { format!("$N_{}$", i + 1) };
                    f.text_px(Vec2::new(x0 + 66.0, y + 0.5 * size), name, lay.small - 1.5, pal::DIM, Align2::RIGHT_CENTER);
                    let k = (*c as usize).min(((x1 - x0 - 120.0) / (size + 2.0)).max(0.0) as usize);
                    for j in 0..k {
                        let a = Vec2::new(x0 + 74.0 + j as f32 * (size + 2.0), y);
                        hud_rect(f, a, a + Vec2::splat(size), if i == 0 { DATA } else { pal::MUTED.a(0.7) });
                    }
                    f.text_px(Vec2::new(x0 + 78.0 + k as f32 * (size + 2.0), y + 0.5 * size), format!("{}", *c as i64), lay.small - 1.5, pal::TEXT, Align2::LEFT_CENTER);
                }
                Some(result_at(d.result))
            }
            Style::Plain => {
                plot::line_of(f, K_FAN, Vec2::new(chart.rect.0.x, low), Vec2::new(chart.rect.1.x, low), 1.0, pal::DIM.a(0.6));
                let b = result_at(d.result);
                plot::disc(f, b, 7.0, DATA);
                Some(b)
            }
        }
    }

    /// The histogram of the draws landed under the target's curve (and, where it is
    /// another, the exact law of the draws), with the newest draw falling into it.
    fn draw_main(&mut self, f: &mut Frame, lay: &Layout, p: &Plot, from: Option<Vec2>) {
        if p.tiny() {
            return;
        }
        let (road, v) = (self.road, self.road.value(self.at));
        let goal = chart_range(road, v);
        let (r, t) = (road.result(v), road.target(v));
        backing(f, p);
        if r.discrete() {
            count_axis(f, p, lay.small);
        } else {
            self.axes[0].x(f, p, goal, "", lay.small);
        }
        self.axes[1].y(f, p, [0.0, self.look_goals.0.get(2).copied().unwrap_or(1.0) as f64], "", lay.small);
        // the histogram
        let landed = self.run.sorted.len();
        let phase = self.run.phase();
        let (lo, hi) = (p.x[0], p.x[1]);
        let counting = r.discrete();
        let (first, width, bins) = if counting {
            let first = lo.ceil();
            (first - 0.5, 1.0, ((hi.floor() - first) as usize + 1).min(2000))
        } else {
            let bins = 40;
            (lo, (hi - lo) / bins as f64, bins)
        };
        let mut counts = vec![0.0f64; bins];
        let mut beyond = (0usize, 0usize);
        let mut add = |x: f64, weight: f64, beyond: &mut (usize, usize)| {
            if !x.is_finite() {
                return;
            }
            let k = ((x - first) / width).floor();
            if k < 0.0 {
                beyond.0 += 1;
            } else if k as usize >= bins {
                beyond.1 += 1;
            } else {
                counts[k as usize] += weight;
            }
        };
        for s in &self.run.sorted {
            add(s.x, 1.0, &mut beyond);
        }
        // (the draw in the making counts in part as it lands, so that its bar grows smoothly)
        let partial = ((phase - 0.85) / 0.15).clamp(0.0, 1.0);
        if landed < self.run.made.len() && phase < 1.0 {
            add(self.run.made[landed].x, partial, &mut (0, 0));
        }
        let per = 1.0 / ((landed as f64 + partial).max(30.0) * width);
        let heights: Vec<f64> = counts.iter().map(|c| c * per).collect();
        p.bars(f, first, width, &heights, if counting && p.width() / bins as f32 >= 5.0 { 1.0 } else { 0.0 }, DATA.a(0.42));
        // the two laws
        let range = [p.x[0], p.x[1]];
        if t.discrete() {
            self.stems(f, p, &self.bars_t.heights(), self.bars_t.first(), TRUTH, true);
        } else {
            let pts: Vec<(f64, f64)> = (0..CURVE_N).map(|j| (along(range, j), self.look.curves.get(j) as f64)).collect();
            p.path_even(f, K_TARGET, pts, 320, 2.2, TRUTH);
        }
        let differs = !road.exact_at(v);
        if differs {
            if r.discrete() {
                self.stems(f, p, &self.bars_r.heights(), self.bars_r.first(), OTHER, false);
            } else {
                let pts: Vec<(f64, f64)> = (0..CURVE_N).map(|j| (along(range, j), self.look.curves.get(CURVE_N + j) as f64)).collect();
                p.path_even(f, K_OTHER, pts, 320, 1.8, OTHER);
            }
        } else {
            p.path_even(f, K_OTHER, [(range[0], f64::NAN), (range[1], f64::NAN)], 320, 1.8, OTHER.a(0.0));
        }
        // the draw in the making, falling into its bar
        if let (Some(a), true) = (from, landed < self.run.made.len() && (0.6..1.0).contains(&phase)) {
            let fall = ((phase - 0.6) / 0.3).clamp(0.0, 1.0) as f32;
            let x = self.run.made[landed].x;
            let b = Vec2::new(p.px_x(x).max(p.rect.0.x).min(p.rect.1.x), p.rect.1.y - 4.0);
            let at = a.lerp(b, fall * fall);
            let h = f.hud(at);
            plot::dot_batch(f, 1).push(h, 8.0, DATA);
        } else {
            let h = f.hud(OFF);
            plot::dot_batch(f, 1).push(h, 8.0, DATA.a(0.0));
        }
        // draws beyond the chart, counted
        if beyond.0 > 0 {
            f.text_px(Vec2::new(p.rect.0.x + 4.0, p.rect.0.y + 4.0), format!("← {} beyond", num_count(beyond.0)), lay.small - 1.0, DATA.mix(pal::TEXT, 0.4), Align2::LEFT_TOP);
        }
        if beyond.1 > 0 {
            f.text_px(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), format!("{} beyond →", num_count(beyond.1)), lay.small - 1.0, DATA.mix(pal::TEXT, 0.4), Align2::RIGHT_TOP);
        }
        // the laws named
        let peak_at = |c: Curve| -> (f64, f64) {
            let mut best = (0.5 * (range[0] + range[1]), 0.0);
            for j in 2..CURVE_N - 2 {
                let x = along(range, j);
                let x = if c.discrete() { x.round() } else { x };
                let d = c.density(x);
                if d.is_finite() && d > best.1 && d < p.y[1] {
                    best = (x, d);
                }
            }
            best
        };
        let mut labels = Vec::new();
        let (tx, ty) = peak_at(t);
        let ta = p.at(tx, ty);
        labels.push(Label::new(ta + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, law_name(t), TRUTH).or(ta + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM).key("target").leader(ta));
        if differs {
            let (rx, ry) = peak_at(r);
            let ra = p.at(rx, ry);
            labels.push(Label::new(ra + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, format!("{}, exactly", law_name(r)), OTHER).or(ra + Vec2::new(8.0, 10.0), Align2::LEFT_TOP).key("result").leader(ra));
        }
        let title = format!("{} of {} draws (cyan), and the law the road leads to (green)", num_count(landed), num_count(DRAWS));
        let title = if f.text_size(&title, lay.small).x <= p.width() + 30.0 { title } else { format!("{} draws, and the law (green)", num_count(landed)) };
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 8.0), title, lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        self.labels[0].place(f, p.rect, lay.small, K_LEAD, labels);
    }

    /// A count's law as stems: a thin line up to each chance and a dot on it (`dots`), or
    /// a short level mark across it.
    fn stems(&self, f: &mut Frame, p: &Plot, heights: &[f64], first: i64, color: Color, dots: bool) {
        let (lo, hi) = (p.rect.0, p.rect.1);
        let wide = (p.width() / (p.x[1] - p.x[0]).max(1e-9) as f32).min(30.0);
        for (i, h) in heights.iter().enumerate() {
            let k = (first + i as i64) as f64;
            let (foot, head) = (p.at(k, 0.0), p.at(k, *h));
            let seen = foot.x >= lo.x - 0.5 && foot.x <= hi.x + 0.5 && head.is_finite();
            let head = Vec2::new(head.x, head.y.max(lo.y));
            if dots {
                plot::line_of(f, K_STEMS, foot, head, 1.2, color.a(if seen { 0.7 } else { 0.0 }));
                let h = f.hud(head);
                plot::dot_batch(f, 0).push(h, (0.35 * wide).clamp(3.0, 7.0), color.a(if seen { 1.0 } else { 0.0 }));
            } else {
                let half = (0.32 * wide).clamp(2.0, 10.0);
                plot::line_of(f, K_STEMS, head - Vec2::new(half, 0.0), head + Vec2::new(half, 0.0), 2.0, color.a(if seen { 1.0 } else { 0.0 }));
            }
        }
        let _ = hi;
    }

    /// The cumulative curves: the target's and the draws', and the largest gap between.
    fn draw_cdf(&mut self, f: &mut Frame, lay: &Layout, p: Plot) {
        if p.tiny() {
            return;
        }
        let (road, v) = (self.road, self.road.value(self.at));
        let goal = chart_range(road, v);
        let t = road.target(v);
        backing(f, &p);
        if road.result(v).discrete() {
            count_axis(f, &p, lay.small);
        } else {
            self.axes[2].x(f, &p, goal, "", lay.small);
        }
        self.axes[3].y(f, &p, [0.0, 1.0], "", lay.small);
        let (lo, hi) = (p.x[0], p.x[1]);
        let pts: Vec<(f64, f64)> = if t.discrete() {
            let mut pts = vec![(lo, t.cdf(lo))];
            let mut k = lo.ceil();
            while k <= hi {
                pts.push((k, t.below(k)));
                pts.push((k, t.cdf(k)));
                k += 1.0;
            }
            pts.push((hi, t.cdf(hi)));
            pts
        } else {
            (0..=200).map(|j| lo + (hi - lo) * j as f64 / 200.0).map(|x| (x, t.cdf(x))).collect()
        };
        p.path_even(f, K_TARGET, pts, 300, 1.3, TRUTH);
        // the draws' staircase, as it glides
        let n = self.run.sorted.len();
        let goal = [self.look_goals.0.first().copied().unwrap_or(0.0) as f64, self.look_goals.0.get(1).copied().unwrap_or(1.0) as f64];
        // (before any draw has landed it is 0 everywhere, as it should be)
        let pts: Vec<(f64, f64)> = (0..EMP_N).map(|j| (goal[0] + (goal[1] - goal[0]) * j as f64 / (EMP_N - 1) as f64, self.look.emp.get(j) as f64)).collect();
        p.path_even(f, K_EMP, pts, 400, 2.8, DATA.a(0.85));
        // the largest gap
        let m = &self.look.mark;
        let (at, a, b, g) = (m.get(0) as f64, m.get(1) as f64, m.get(2) as f64, self.run.gap.0);
        let seen = n > 0 && at >= lo && at <= hi && g.is_finite() && m.shown.len() == 4;
        let (pa, pb) = if seen { (p.at(at, a), p.at(at, b)) } else { (OFF, OFF) };
        plot::line_of(f, MARKS, pa, pb, 2.4, ALARM);
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 8.0), "cumulative curves", lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        let labels = if seen {
            vec![Label::new(0.5 * (pa + pb) + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, format!("largest gap {}", n3(g)), ALARM).or(0.5 * (pa + pb) - Vec2::new(8.0, 0.0), Align2::RIGHT_CENTER).key("gap")]
        } else {
            Vec::new()
        };
        self.labels[1].place(f, p.rect, lay.small, K_LEAD, labels);
    }

    /// The exact gap at each value of the parameter, against the gap sampling alone
    /// leaves in 2 000 draws, and this run's.
    fn draw_gaps(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let road = self.road;
        let s = road.spec();
        let vals: Vec<f64> = s.values.to_vec();
        let gaps: Vec<f64> = (0..vals.len()).map(|i| self.gap_at(road, i).unwrap_or(f64::NAN)).collect();
        let bound = sampling_bound(DRAWS);
        let limit = s.kind == Kind::Limit;
        let (xa, xb) = (vals[0].log10(), vals[vals.len() - 1].log10());
        let span = (xb - xa).abs().max(0.3);
        let xr = [xa.min(xb) - 0.12 * span, xa.max(xb) + 0.12 * span];
        let known = || gaps.iter().copied().filter(|g| g.is_finite() && *g > 0.0);
        let most = known().fold(bound, f64::max);
        let least = known().fold(bound, f64::min);
        let yr = if limit { [(least * 0.4).log10(), (most * 2.0).log10()] } else { [0.0, most * 1.25] };
        let y_of = |g: f64| if limit { g.max(1e-12).log10() } else { g };
        let p = Plot::new(rect, xr, yr);
        if p.tiny() {
            return;
        }
        backing(f, &p);
        self.axes[4].log_x(f, &p, xr, s.param, lay.small);
        if limit {
            self.axes[5].log_y(f, &p, yr, "", lay.small);
        } else {
            self.axes[5].y(f, &p, yr, "", lay.small);
        }
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 8.0), "exact gap, by value", lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        // sampling alone
        p.hline(f, MARKS, bound.log10().max(yr[0]).min(yr[1]), 1.2, pal::DIM.a(if limit { 0.8 } else { 0.0 }), true);
        if !limit {
            p.hline(f, MARKS, bound.max(yr[0]).min(yr[1]), 1.2, pal::DIM.a(0.8), true);
        }
        let by = if limit { bound.log10() } else { bound };
        f.text_px(Vec2::new(p.rect.1.x - 3.0, p.px_y(by) - 3.0), "sampling, 1 in 20", lay.small - 1.5, pal::DIM, Align2::RIGHT_BOTTOM);
        // the exact gaps
        let pts: Vec<(f64, f64)> = vals.iter().zip(&gaps).map(|(v, g)| (v.log10(), if g.is_finite() { y_of(*g) } else { f64::NAN })).collect();
        p.path_even(f, K_GAPS, pts.clone(), 120, 1.6, ALARM.a(0.8));
        let dots: Vec<(f64, f64)> = pts.iter().map(|&(x, y)| (x, if y.is_finite() { y } else { yr[0] - 10.0 })).collect();
        p.dots(f, 2, &dots, 6.0, ALARM);
        // the value shown, and this run's gap there
        let here = (vals[self.at.min(vals.len() - 1)].log10(), gaps.get(self.at).copied().filter(|g| g.is_finite()).map(y_of));
        if let Some(y) = here.1 {
            ring(f, K_LEAD, p.at(here.0, y), 7.0, 1.4, ALARM);
        }
        let mine = (self.run.sorted.len() >= 30 && self.look.mark.shown.len() == 4).then(|| self.look.mark.get(3) as f64).filter(|g| g.is_finite() && *g > 0.0);
        let at = mine.map_or(OFF, |g| p.at(here.0, y_of(g).max(yr[0])));
        let h = f.hud(at);
        plot::dot_batch(f, 3).push(h, 7.0, DATA);
    }
}

// ----- the frame ---------------------------------------------------------------------------

impl DistMap {
    fn draw(&mut self, f: &mut Frame) {
        hold(f);
        let lay = Layout::of(f, self.page);
        self.narrow = lay.narrow;
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.size.x < 160.0 || lay.size.y < 160.0;
        let snap = self.canvas != Some(lay.size);
        if !tiny {
            self.canvas = Some(lay.size);
            if lay.narrow {
                if plot::button(f, lay.tabs[0], "the map", lay.text, self.page == Page::Map) {
                    self.page = Page::Map;
                }
                let word = format!("the road: {}", road_short(self.road));
                let size = if f.text_size(&word, lay.text).x + 12.0 <= lay.tabs[1].1.x - lay.tabs[1].0.x { lay.text } else { lay.small - 1.0 };
                if plot::button(f, lay.tabs[1], &word, size, self.page == Page::Road) {
                    self.page = Page::Road;
                }
            }
        }
        // the run moves on only while it is in sight
        if !lay.narrow || self.page == Page::Road {
            let allowance = (0.35 * f.real_dt as f64).clamp(0.001, 0.004);
            self.run.advance(f.dt, allowance);
            self.pick_on_show(f.dt);
        }
        self.work_out_gaps(0.003);
        self.look.moving = self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        if let Some(area) = lay.map {
            self.draw_map(f, &lay, area);
        }
        if let Some(area) = lay.demo {
            self.draw_demo(f, &lay, area);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::stats::{gamma_p, normal_cdf};

    fn rel(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-300)
    }

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The law of a road at a value as a library law (every road but the two with laws of
    /// their own).
    fn law_of(c: Curve) -> AnyLaw {
        match c {
            Curve::Law(l) => l,
            _ => panic!("not a library law"),
        }
    }

    #[test]
    fn every_road_joins_two_places_and_has_its_values() {
        for road in Road::ALL {
            let s = road.spec();
            assert_eq!(SPECS[road.index()].title, s.title);
            assert!(!s.values.is_empty() && s.first < s.values.len(), "{road:?}");
            assert_eq!(s.param.is_empty(), s.values.len() == 1, "{road:?}");
            if let Some(v) = s.special {
                assert!(s.values.contains(&v), "{road:?}");
                assert_eq!(s.kind, Kind::Special);
            }
            if let Some(w) = s.with {
                assert!(w != s.from && w != s.to, "{road:?}");
            }
            for v in s.values {
                assert!(road.target(*v).quantile(0.5).is_finite(), "{road:?} at {v}");
                assert!(road.result(*v).quantile(0.5).is_finite(), "{road:?} at {v}");
            }
        }
        // every place has a road
        for p in Place::ALL {
            assert!(Road::ALL.iter().any(|r| r.spec().from == p || r.spec().to == p), "{p:?}");
        }
        assert_eq!(Road::ALL.iter().map(|r| r.index()).collect::<Vec<_>>(), (0..44).collect::<Vec<_>>());
        assert_eq!(Place::ALL.iter().map(|p| p.index()).collect::<Vec<_>>(), (0..22).collect::<Vec<_>>());
    }

    #[test]
    fn an_exact_road_has_no_gap_and_a_limit_has_one_that_shrinks() {
        for road in Road::ALL {
            let s = road.spec();
            let gaps: Vec<f64> = s.values.iter().map(|&v| road.exact_gap(v)).collect();
            for (v, g) in s.values.iter().zip(&gaps) {
                if road.exact_at(*v) {
                    assert!(*g < 1e-9, "{road:?} at {v}: {g}");
                } else {
                    assert!(*g > 1e-5, "{road:?} at {v}: {g}");
                }
            }
            if s.kind == Kind::Limit {
                eprintln!("{road:?}: {:?}", gaps.iter().map(|g| format!("{g:.3e}")).collect::<Vec<_>>());
                assert!(gaps.windows(2).all(|w| w[1] < w[0]), "{road:?}: {gaps:?}");
            }
        }
    }

    // ----- each road's statement, against an independent computation ----------------------

    /// The probabilities of the sum of independent counts, by convolution.
    fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0; a.len() + b.len() - 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                c[i + j] += x * y;
            }
        }
        c
    }

    #[test]
    fn sums_of_counts_by_convolution() {
        // Bernoulli to binomial
        for n in [1usize, 2, 5, 10, 30] {
            let mut pmf = vec![1.0];
            for _ in 0..n {
                pmf = convolve(&pmf, &[0.7, 0.3]);
            }
            let law = law_of(Road::BernBin.target(n as f64));
            for (k, p) in pmf.iter().enumerate() {
                assert!(rel(*p, law.density(k as f64), 1e-12), "{n} {k}");
            }
        }
        // geometric failures to negative binomial
        for r in [1usize, 2, 3, 5, 10] {
            let one: Vec<f64> = (0..400).map(|k| 0.3 * 0.7f64.powi(k)).collect();
            let mut pmf = vec![1.0];
            for _ in 0..r {
                pmf = convolve(&pmf, &one);
            }
            let law = law_of(Road::GeomNb.target(r as f64));
            for k in 0..150 {
                assert!(rel(pmf[k], law.density(k as f64), 1e-11), "{r} {k}");
            }
        }
        // Poisson counts add
        for n in [2usize, 3, 5, 10] {
            let one: Vec<f64> = (0..80).map(|k| Law::density(&Dist::Poisson { mean: 1.5 }, k as f64)).collect();
            let mut pmf = vec![1.0];
            for _ in 0..n {
                pmf = convolve(&pmf, &one);
            }
            let law = law_of(Road::PoisPois.target(n as f64));
            for k in 0..60 {
                assert!(rel(pmf[k], law.density(k as f64), 1e-11), "{n} {k}");
            }
        }
        // tries until the first success
        for p in [0.5, 0.3, 0.1] {
            let law = law_of(Road::BernGeom.target(p));
            for k in 1..60 {
                assert!(rel((1.0 - p).powi(k - 1) * p, law.density(k as f64), 1e-12));
            }
        }
    }

    #[test]
    fn events_counted_by_time_one_are_poisson() {
        // fewer than k + 1 events by time 1 and at least k: the k-th wait ends by 1 and the
        // (k + 1)-th does not; the sum of k exponential waits of rate λ is below 1 with
        // chance P(k, λ) (the regularised incomplete gamma function)
        for rate in [0.5, 1.0, 3.0, 10.0] {
            let law = law_of(Road::ExpPois.target(rate));
            for k in 0..40 {
                let by = |k: u32| if k == 0 { 1.0 } else { gamma_p(k as f64, rate) };
                let p = by(k) - by(k + 1);
                assert!(near(p, law.density(k as f64), 1e-13), "{rate} {k}: {p}");
            }
        }
    }

    /// The characteristic function of a law by quadrature (as a pair).
    fn cf(law: &AnyLaw, t: f64) -> (f64, f64) {
        laws::cf_by_quadrature(law, t)
    }

    fn cx_pow((re, im): (f64, f64), n: f64) -> (f64, f64) {
        let (r, a) = ((re * re + im * im).sqrt(), im.atan2(re));
        (r.powf(n) * (a * n).cos(), r.powf(n) * (a * n).sin())
    }

    #[test]
    fn continuous_sums_by_their_characteristic_functions() {
        for &t in &[0.3, 1.0, 2.2] {
            // exponential waits to gamma
            let e: AnyLaw = Dist::Exponential { rate: 1.0 }.into();
            for k in [1.0, 2.0, 3.0, 5.0, 10.0] {
                let (a, b) = (cx_pow(cf(&e, t), k), cf(&law_of(Road::ExpGamma.target(k)), t));
                assert!(near(a.0, b.0, 1e-9) && near(a.1, b.1, 1e-9), "{k} {t}");
            }
            // normals add, means and variances adding
            let x: AnyLaw = Dist::Normal { mean: 0.5, sd: 1.0 }.into();
            for n in [2.0, 3.0, 5.0, 10.0] {
                let (a, b) = (cx_pow(cf(&x, t), n), cf(&law_of(Road::NormNorm.target(n)), t));
                assert!(near(a.0, b.0, 1e-9) && near(a.1, b.1, 1e-9), "{n} {t}");
            }
            // squares of standard normals: E[e^{itZ²}] by quadrature over Z
            let z: AnyLaw = Dist::STANDARD_NORMAL.into();
            let square = (laws::expect(&z, |v| (t * v * v).cos()), laws::expect(&z, |v| (t * v * v).sin()));
            for nu in [1.0, 2.0, 3.0, 5.0, 10.0] {
                let (a, b) = (cx_pow(square, nu), cf(&law_of(Road::NormChi.target(nu)), t));
                assert!(near(a.0, b.0, 1e-8) && near(a.1, b.1, 1e-8), "{nu} {t}: {a:?} {b:?}");
            }
            // averages of Cauchy numbers: E[e^{itC}] = e^{−|t|}, so the average's is
            // (e^{−|t|/n})^n, the same (the Cauchy's characteristic function from the
            // library's closed form, which its own tests hold against quadrature)
            let c: AnyLaw = Dist::Cauchy { centre: 0.0, scale: 1.0 }.into();
            for n in [1.0, 2.0, 10.0, 100.0, 1000.0] {
                let (a, b) = (cx_pow(c.cf(t / n), n), c.cf(t));
                assert!(near(a.0, b.0, 1e-12) && near(a.1, b.1, 1e-12), "{n} {t}");
            }
        }
    }

    #[test]
    fn transformations_by_their_cumulative_curves() {
        let xs: [f64; 7] = [0.01, 0.2, 0.5, 1.0, 1.7, 3.0, 6.0];
        for &x in &xs {
            // e^Z: below x when Z is below ln x
            for s in [0.25, 0.5, 1.0] {
                assert!(rel(normal_cdf(x.ln() / s), Road::NormLogn.target(s).cdf(x), 1e-12));
            }
            // −ln U/λ: below x when U is above e^{−λx}
            for l in [0.5, 1.0, 2.0] {
                assert!(rel(-(-l * x).exp_m1(), Road::UnifExp.target(l).cdf(x), 1e-12));
            }
            // E^{1/k}: below x when E is below x^k
            for k in [0.5, 1.0, 2.0, 4.0] {
                assert!(rel(-(-x.powf(k)).exp_m1(), Road::ExpWeib.target(k).cdf(x), 1e-12));
            }
            // e^{E/α}: below x ≥ 1 when E is below α ln x
            for a in [1.0, 2.0, 3.0] {
                let y = 1.0 + x;
                assert!(rel(-(-a * y.ln()).exp_m1(), Road::ExpPareto.target(a).cdf(y), 1e-12));
            }
            // T²: below x when T is between ±√x
            for nu in [2.0, 5.0, 10.0, 30.0] {
                let t: AnyLaw = Dist::StudentT { df: nu }.into();
                let r = x.sqrt();
                assert!(rel(t.cdf(r) - t.cdf(-r), Road::TF.target(nu).cdf(x), 1e-11), "{nu} {x}");
            }
        }
        for &y in &[-20.0, -3.0, -1.0, -0.2, 0.0, 0.4, 1.0, 2.5, 9.0] {
            // Z₁/Z₂: as Z₁/|Z₂|, below y with chance E[Φ(y|Z₂|)]
            let z: AnyLaw = Dist::STANDARD_NORMAL.into();
            let p = laws::expect(&z, |v| normal_cdf(y * v.abs()));
            assert!(near(p, Road::NormCauchy.target(1.0).cdf(y), 1e-10), "{y}");
            // Z/√(V/ν): below y with chance E[Φ(y√(V/ν))] over V
            for nu in [1.0, 2.0, 5.0, 30.0] {
                let v: AnyLaw = Dist::ChiSquare { df: nu }.into();
                let p = laws::expect(&v, |s| normal_cdf(y * (s / nu).sqrt()));
                assert!(near(p, Road::NormChiT.target(nu).cdf(y), 1e-10), "{nu} {y}");
            }
        }
        for &y in &[0.05, 0.3, 0.8, 1.0, 1.6, 3.0, 7.0] {
            // (U/d₁)/(V/d₂): below y with chance E[F_U(y d₁ V/d₂)] over V
            for d1 in [1.0, 2.0, 5.0, 10.0] {
                let (u, v): (AnyLaw, AnyLaw) = (Dist::ChiSquare { df: d1 }.into(), Dist::ChiSquare { df: 10.0 }.into());
                let p = laws::expect(&v, |s| u.cdf(y * d1 * s / 10.0));
                assert!(near(p, Road::ChiF.target(d1).cdf(y), 1e-10), "{d1} {y}");
            }
        }
        for &s in &[0.02, 0.2, 0.45, 0.7, 0.97] {
            // X/(X + Y): below s when X(1 − s) < sY, with chance E[F_X(sY/(1 − s))] over Y
            for a in [0.5, 1.0, 2.0, 5.0] {
                let (x, y): (AnyLaw, AnyLaw) = (Dist::Gamma { shape: a, rate: 1.0 }.into(), Dist::Gamma { shape: 3.0, rate: 1.0 }.into());
                let p = laws::expect(&y, |v| x.cdf(s * v / (1.0 - s)));
                assert!(near(p, Road::GammaBeta.target(a).cdf(s), 1e-10), "{a} {s}");
            }
            // the first of three gammas over their total: the other two add up to a gamma
            // of shape 4.5 (the road above), and the library's Dirichlet says the same
            let (x, y): (AnyLaw, AnyLaw) = (Dist::Gamma { shape: 2.0, rate: 1.0 }.into(), Dist::Gamma { shape: 4.5, rate: 1.0 }.into());
            let p = laws::expect(&y, |v| x.cdf(s * v / (1.0 - s)));
            assert!(near(p, Road::GammaDir.target(1.0).cdf(s), 1e-10), "{s}");
            assert!(near(p, Law::cdf(&Dirichlet::new(&[2.0, 3.0, 1.5]).marginal(0), s), 1e-10), "{s}");
            // the k-th smallest of 7 uniforms is below s when at least k of them are
            for k in [1.0, 2.0, 4.0, 7.0] {
                let b: AnyLaw = Dist::Binomial { n: 7, p: s }.into();
                assert!(near(b.survival(k - 1.0), Road::UnifBeta.target(k).cdf(s), 1e-12), "{k} {s}");
            }
        }
    }

    #[test]
    fn mixtures_spread_more_and_shares_ignore_the_rate() {
        // the negative binomial has the Poisson's mean and more variance; the
        // beta-binomial's variance falls as a + b grows
        for &r in Road::PoisNb.spec().values {
            let nb = law_of(Road::PoisNb.target(r));
            assert!(near(nb.mean().unwrap_or(f64::NAN), 3.0, 1e-12) && nb.variance().unwrap_or(0.0) > 3.0, "{r}");
        }
        let vars: Vec<f64> = Road::BinBetaBin.spec().values.iter().map(|&c| law_of(Road::BinBetaBin.target(c)).variance().unwrap_or(f64::NAN)).collect();
        assert!(vars.windows(2).all(|w| w[1] < w[0]), "{vars:?}");
        // a gamma's share of a total of two with one rate does not depend on the rate
        for rate in [0.3, 1.0, 4.0] {
            let (x, y): (AnyLaw, AnyLaw) = (Dist::Gamma { shape: 2.0, rate }.into(), Dist::Gamma { shape: 3.0, rate }.into());
            for &s in &[0.1, 0.4, 0.8] {
                let p = laws::expect(&y, |v| x.cdf(s * v / (1.0 - s)));
                assert!(near(p, Road::GammaBeta.target(2.0).cdf(s), 1e-10), "{rate} {s}");
            }
        }
    }

    #[test]
    fn mixtures_by_averaging_over_the_parameter() {
        for r in [0.5, 1.0, 3.0, 10.0] {
            let mix: AnyLaw = Dist::Gamma { shape: r, rate: r / 3.0 }.into();
            let law = law_of(Road::PoisNb.target(r));
            for k in 0..25 {
                let p = laws::expect(&mix, |m| Law::density(&Dist::Poisson { mean: m }, k as f64));
                assert!(rel(p, law.density(k as f64), 1e-9), "{r} {k}: {p}");
            }
        }
        for c in [1.0, 3.0, 10.0, 50.0] {
            let mix: AnyLaw = Dist::Beta { a: 0.3 * c, b: 0.7 * c }.into();
            let law = law_of(Road::BinBetaBin.target(c));
            for k in 0..=20 {
                let p = laws::expect(&mix, |t| Law::density(&Dist::Binomial { n: 20, p: t }, k as f64));
                assert!(rel(p, law.density(k as f64), 1e-8), "{c} {k}: {p}");
            }
        }
        for nu in [1.0, 2.0, 5.0, 30.0] {
            let mix: AnyLaw = Dist::Gamma { shape: 0.5 * nu, rate: 0.5 * nu }.into();
            let law = law_of(Road::NormT.target(nu));
            for &y in &[-6.0, -1.5, -0.3, 0.0, 0.8, 2.0, 10.0] {
                let p = laws::expect(&mix, |tau| normal_cdf(y * tau.sqrt()));
                assert!(near(p, law.cdf(y), 1e-10), "{nu} {y}");
            }
        }
    }

    #[test]
    fn conditioning_on_a_total() {
        let pois = |m: f64, k: u32| Law::density(&Dist::Poisson { mean: m }, k as f64);
        let bin = |n: u32, p: f64, k: u32| Law::density(&Dist::Binomial { n, p }, k as f64);
        for n in [3u32, 6, 10] {
            let law = law_of(Road::PoisMult.target(n as f64));
            // P(N₁ = k | total n): the joint chances with N₁ = k over all of them
            let joint = |k: u32| (0..=n - k).map(|b| pois(1.0, k) * pois(2.0, b) * pois(3.0, n - k - b)).sum::<f64>();
            let all: f64 = (0..=n).map(joint).sum();
            for k in 0..=n {
                assert!(rel(joint(k) / all, law.density(k as f64), 1e-12), "{n} {k}");
            }
            // and the whole multinomial, against the library's, for one outcome of each kind
            let m = Multinomial::new(n, &[1.0, 2.0, 3.0]);
            let (a, b) = (n / 3, n / 2 - n / 3);
            let given = pois(1.0, a) * pois(2.0, b) * pois(3.0, n - a - b) / Law::density(&Dist::Poisson { mean: 6.0 }, n as f64);
            assert!(rel(given, m.prob(&[a, b, n - a - b]), 1e-12));
        }
        for n in [2u32, 5, 10] {
            let law = law_of(Road::PoisBin.target(n as f64));
            let all: f64 = (0..=n).map(|k| pois(2.0, k) * pois(3.0, n - k)).sum();
            for k in 0..=n {
                assert!(rel(pois(2.0, k) * pois(3.0, n - k) / all, law.density(k as f64), 1e-12), "{n} {k}");
            }
        }
        for t in [5u32, 10, 15] {
            let law = law_of(Road::BinHyper.target(t as f64));
            // whatever the chance
            for p in [0.4, 0.1, 0.77] {
                let all: f64 = (0..=t.min(10)).filter(|k| t - k <= 15).map(|k| bin(10, p, k) * bin(15, p, t - k)).sum();
                for k in 0..=t.min(10) {
                    if t - k > 15 {
                        continue;
                    }
                    assert!(rel(bin(10, p, k) * bin(15, p, t - k) / all, law.density(k as f64), 1e-11), "{t} {k} {p}");
                }
            }
        }
    }

    #[test]
    fn one_count_of_a_multinomial_and_one_share_of_a_dirichlet() {
        // the multinomial's probabilities added over the other counts
        for k in [2usize, 3, 5] {
            let mut w = vec![0.3];
            w.extend(std::iter::repeat_n(0.7 / (k - 1) as f64, k - 1));
            let m = Multinomial::new(10, &w);
            let law = law_of(Road::MultBin.target(k as f64));
            for first in 0..=10u32 {
                // every way of sharing the rest among the other k − 1
                fn share(left: u32, slots: usize, now: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
                    if slots == 1 {
                        now.push(left);
                        out.push(now.clone());
                        now.pop();
                        return;
                    }
                    for c in 0..=left {
                        now.push(c);
                        share(left - c, slots - 1, now, out);
                        now.pop();
                    }
                }
                let mut ways = Vec::new();
                share(10 - first, k - 1, &mut vec![first], &mut ways);
                let p: f64 = ways.iter().map(|c| m.prob(c)).sum();
                assert!(rel(p, law.density(first as f64), 1e-11), "{k} {first}");
            }
        }
        // the Dirichlet's density on three shares, the others integrated out
        let dir = Dirichlet::new(&[2.0, 1.5, 1.5]);
        let law = law_of(Road::DirBeta.target(3.0));
        for &x in &[0.05, 0.3, 0.6, 0.9] {
            let p = laws::integrate(|y| dir.ln_density(&[x, y, 1.0 - x - y]).exp(), 0.0, 1.0 - x);
            assert!(rel(p, law.density(x), 1e-9), "{x}");
        }
        for k in [2usize, 3, 5] {
            let mut alpha = vec![2.0];
            alpha.extend(std::iter::repeat_n(3.0 / (k - 1) as f64, k - 1));
            assert_eq!(Dirichlet::new(&alpha).marginal(0), Dist::Beta { a: 2.0, b: 3.0 });
        }
    }

    #[test]
    fn the_largest_of_exponentials_has_its_own_law() {
        // against the library's order statistic, shifted by ln n
        let e = Dist::Exponential { rate: 1.0 };
        for n in [2u32, 5, 10, 100, 1000] {
            let m = laws::OrderStat::largest(&e, n);
            let c = Curve::MaxExp(n as f64);
            let shift = (n as f64).ln();
            for &x in &[-0.6, -0.1, 0.3, 1.0, 2.5, 6.0] {
                assert!(rel(c.cdf(x), m.cdf(x + shift), 1e-11), "{n} {x}");
                assert!(rel(c.density(x), m.density(x + shift), 1e-11), "{n} {x}");
            }
            for &p in &[0.01, 0.5, 0.95] {
                assert!(rel(c.cdf(c.quantile(p)), p, 1e-12));
            }
            assert!(near(c.mean().unwrap_or(f64::NAN), m.mean().unwrap_or(f64::NAN) - shift, 1e-9), "{n}");
        }
    }

    // ----- the draws ---------------------------------------------------------------------

    /// 2 000 draws of a road at a value, sorted, with the result law's curve at each.
    fn sample(road: Road, v: f64, seed: u64, n: usize, against: Curve) -> Vec<Seen> {
        let mut rng = Rng::new(seed);
        let mut d = Draw::default();
        let mut out: Vec<Seen> = (0..n)
            .map(|_| {
                road.draw(v, &mut rng, &mut d);
                Seen { x: d.result, at: against.cdf(d.result), below: against.below(d.result) }
            })
            .collect();
        out.sort_by(|a, b| a.x.total_cmp(&b.x));
        out
    }

    #[test]
    fn the_draws_follow_the_law_of_their_operation() {
        // each road's draws at every value against the exact law of what its operation
        // gives (the target's for an exact road): within the 0.999 point of the gap
        // for samples of 2 000 (1.95/√n)
        let n = 2000;
        for road in Road::ALL {
            for &v in road.spec().values {
                let s = sample(road, v, 7, n, road.result(v));
                assert!(s.iter().all(|q| q.x.is_finite() && q.at.is_finite() && q.below.is_finite()), "{road:?} at {v}");
                let (g, _) = sample_gap(&s);
                assert!(g < 1.95 / (n as f64).sqrt(), "{road:?} at {v}: {g}");
            }
        }
    }

    // ----- the scene: its runs and its things to try ---------------------------------------

    /// The scene set up for thing to try k, at step `step` of its route, its run finished.
    fn walked(k: usize, step: usize) -> DistMap {
        let mut s = DistMap::create();
        s.set_up(k);
        for _ in 0..step {
            s.walk(1);
        }
        s.run.finish();
        s
    }

    #[test]
    #[ignore]
    fn measure_the_routes() {
        for (k, route) in ROUTES.iter().enumerate() {
            for (i, (road, at)) in route.steps.iter().enumerate() {
                let s = walked(k, i);
                assert_eq!((s.road, s.at), (*road, *at));
                let v = road.value(*at);
                let exact: Vec<String> = road.spec().values.iter().map(|v| format!("{v}: {:.4}", road.exact_gap(*v))).collect();
                eprintln!("route {k} step {i}: {road:?} at {v}: sample gap {:.4} thrown {} exact {:?}", s.run.gap.0, s.run.thrown, exact);
            }
        }
    }

    /// Whether a number written with `figures` significant figures is `shown`.
    fn reads(v: f64, shown: f64) -> bool {
        let digits = format!("{shown}").trim_start_matches("0.").trim_start_matches('0').len().max(1) as i32;
        let scale = 10f64.powi(digits - 1 - shown.abs().log10().floor() as i32);
        (v * scale).round() == (shown * scale).round()
    }

    #[test]
    fn things_to_try_set_everything_up() {
        for k in 0..ROUTES.len() {
            let mut s = DistMap::create();
            // (whatever was done before)
            s.choose_place(Place::Gumbel);
            s.choose_value(3);
            s.new_draws();
            s.page = Page::Road;
            s.run.finish();
            s.set_up(k);
            let (road, at) = ROUTES[k].steps[0];
            assert_eq!((s.route, s.road, s.at, s.seed, s.place, s.page), (Some((k, 0)), road, at, SEED, None, Page::Map));
            assert!(s.run.made.is_empty() && s.run.film.playing);
            // the route walks on and back, and stops at its ends
            for i in 1..ROUTES[k].steps.len() + 2 {
                s.walk(1);
                let j = i.min(ROUTES[k].steps.len() - 1);
                assert_eq!((s.road, s.at), ROUTES[k].steps[j]);
            }
            s.walk(-100);
            assert_eq!((s.road, s.at), ROUTES[k].steps[0]);
        }
    }

    #[test]
    fn from_a_coin_to_the_bell() {
        let s = walked(0, 0);
        assert!(reads(s.run.gap.0, 0.020), "{}", s.run.gap.0);
        let g = |r: Road, v: f64| r.exact_gap(v);
        assert!(reads(g(Road::BinNorm, 10.0), 0.15) && reads(g(Road::BinNorm, 1000.0), 0.016));
        assert!(reads(g(Road::BinPois, 10.0), 0.050) && reads(g(Road::BinPois, 1000.0), 0.00045));
        assert!(reads(g(Road::PoisNorm, 3.0), 0.15) && reads(g(Road::PoisNorm, 1000.0), 0.0084));
        // like 1/√n and like 1/n
        for &n in &[10.0, 30.0, 100.0, 1000.0] {
            let a = g(Road::BinNorm, n) * f64::sqrt(n);
            let b = g(Road::BinPois, n) * n;
            assert!((0.46..0.5).contains(&a) && (0.44..0.51).contains(&b), "{n}: {a} {b}");
        }
    }

    #[test]
    fn from_a_uniform_number_to_everything_on_zero_to_one() {
        let route = &ROUTES[1];
        let mut gaps = Vec::new();
        for (i, (road, at)) in route.steps.iter().enumerate() {
            assert!(road.exact_gap(road.value(*at)) < 1e-9);
            let s = walked(1, i);
            gaps.push(s.run.gap.0);
        }
        let (lo, hi) = gaps.iter().fold((1.0f64, 0.0f64), |(a, b), g| (a.min(*g), b.max(*g)));
        assert!(reads(lo, 0.009) && reads(hi, 0.024) && hi < sampling_bound(DRAWS), "{gaps:?}");
        assert!(reads(Road::BetaUnif.exact_gap(2.0), 0.096));
    }

    #[test]
    fn the_waits() {
        for &v in Road::GeomExp.spec().values {
            let p = 1.0 / v;
            assert!(near(Road::GeomExp.exact_gap(v), -(-p).exp_m1(), 1e-9), "{v}");
        }
        assert!(reads(Road::GeomExp.exact_gap(10.0), 0.095) && reads(Road::GeomExp.exact_gap(100.0), 0.00995));
        assert!(near(Road::GammaExp.exact_gap(2.0), (-1.0f64).exp(), 1e-9));
        assert!(Road::GammaExp.exact_gap(1.0) < 1e-12);
        // the Weibull of shape 2's hazard, 2x, grows
        let w: AnyLaw = Weibull { scale: 1.0, shape: 2.0 }.into();
        let h: Vec<f64> = [0.1, 0.5, 1.0, 2.0].iter().map(|&x| w.hazard(x)).collect();
        assert!(h.windows(2).all(|p| p[1] > p[0]) && near(h[2], 2.0, 1e-9), "{h:?}");
    }

    #[test]
    fn the_bells_kin() {
        assert!(reads(Road::TNorm.exact_gap(5.0), 0.030) && reads(Road::TNorm.exact_gap(100.0), 0.0016));
        for &nu in Road::TNorm.spec().values {
            let a = Road::TNorm.exact_gap(nu) * nu;
            assert!((0.12..0.16).contains(&a), "{nu}: {a}");
        }
        for (road, at) in ROUTES[3].steps.iter().take(6) {
            assert!(road.exact_gap(road.value(*at)) < 1e-9, "{road:?}");
        }
    }

    #[test]
    fn from_counts_to_waits() {
        assert!(reads(Road::BinPois.exact_gap(30.0), 0.015) && reads(Road::GeomExp.exact_gap(10.0), 0.095));
        assert!(Road::ExpPois.exact_gap(3.0) < 1e-12);
        // the k-th event after time t exactly when fewer than k events by t
        for k in 1..8 {
            for &t in &[0.2, 1.0, 2.5] {
                let wait: AnyLaw = Dist::Gamma { shape: k as f64, rate: 3.0 }.into();
                let count: AnyLaw = Dist::Poisson { mean: 3.0 * t }.into();
                assert!(rel(wait.survival(t), count.cdf(k as f64 - 1.0), 1e-11), "{k} {t}");
            }
        }
    }

    #[test]
    fn a_run_comes_slowly_then_fast_and_rests() {
        let mut run = Run::new(Road::BernBin, 3, SEED);
        let dt = 1.0f32 / 60.0;
        let mut t = 0.0f64;
        while t < 1.0 {
            run.advance(dt, 1.0);
            t += dt as f64;
        }
        // (the first draw lands after about 1.5 s)
        assert!(run.made.len() <= 2 && run.sorted.is_empty(), "{}", run.made.len());
        while t < RUN_SECONDS + 1.0 {
            run.advance(dt, 1.0);
            t += dt as f64;
        }
        assert_eq!((run.made.len(), run.sorted.len()), (DRAWS, DRAWS));
        assert!(!run.busy() && !run.advance(dt, 1.0));
        // the same draws as made at once
        let mut at_once = Run::new(Road::BernBin, 3, SEED);
        at_once.finish();
        assert_eq!(at_once.gap, run.gap);
    }

    #[test]
    fn every_place_stands_in_its_region() {
        for p in Place::ALL {
            let (x0, y0, x1, y1) = match p.region() {
                Region::Counts => (0.0, 0.0, 1.0, 0.36),
                Region::Waits => (0.0, 0.36, 0.5, 0.62),
                Region::Unit => (0.5, 0.36, 1.0, 0.62),
                Region::Tails => (0.0, 0.62, 0.32, 1.0),
                Region::Bell => (0.32, 0.62, 1.0, 1.0),
            };
            let a = p.at();
            assert!(a.x > x0 && a.x < x1 && a.y > y0 && a.y < y1, "{p:?}");
        }
    }

    #[test]
    fn choosing_a_place_or_a_road() {
        let mut s = DistMap::create();
        s.choose_place(Place::Poisson);
        assert_eq!((s.place, s.route), (Some(Place::Poisson), None));
        assert!(touches(s.road, Place::Poisson));
        s.choose_road(Road::GammaBeta);
        assert_eq!((s.road, s.at, s.place), (Road::GammaBeta, Road::GammaBeta.spec().first, Some(Place::Beta)));
        // on a route, a road of the route is walked to; another leaves the route
        s.set_up(0);
        s.choose_road(Road::BinPois);
        assert_eq!(s.route, Some((0, 2)));
        s.choose_road(Road::NormLogn);
        assert_eq!((s.route, s.place), (None, Some(Place::LogNormal)));
    }

    #[test]
    #[ignore] // (a few seconds: every road at every value, its run made)
    fn every_text_of_every_road_is_typeset() {
        let check = |t: &str| {
            assert!(crate::typeset::inspect(t).error.is_none() && crate::headless::mathlint::lint("distmap", t).is_empty(), "{t}");
        };
        for p in Place::ALL {
            check(p.name());
            check(p.short());
            check(p.question());
        }
        let mut s = DistMap::create();
        for road in Road::ALL {
            let spec = road.spec();
            for t in [spec.title, spec.says, spec.param, &road_name(road), &road_short(road), &format!("{} {}", spec.kind.sign(), spec.kind.word())] {
                check(t);
            }
            for at in 0..spec.values.len() {
                let v = road.value(at);
                check(&law_name(road.result(v)));
                check(&law_name(road.target(v)));
                s.route = None;
                s.place = Some(spec.to);
                s.show(road, at);
                s.run.finish();
                let _ = s.work_out_gaps(10.0);
                check(&s.demo_foot());
                check(&s.map_foot());
                check(&road.formula(&s.run.newest, v));
            }
        }
    }

    #[test]
    fn the_sampling_bound_is_kolmogorovs() {
        // 1 − 2 Σ (−1)^(k−1) e^(−2k²x²) at the 0.95 point
        let x = KOLMOGOROV_95;
        let tail: f64 = (1..50).map(|k| (if k % 2 == 1 { 1.0 } else { -1.0 }) * (-2.0 * (k * k) as f64 * x * x).exp()).sum();
        assert!(near(1.0 - 2.0 * tail, 0.95, 1e-4), "{}", 1.0 - 2.0 * tail);
        assert!(near(sampling_bound(2000), 0.0303, 1e-4), "{}", sampling_bound(2000));
    }
}
