//! Where the eigenvalues of a matrix can lie: a chart of the complex plane with the
//! eigenvalues on it and a region that a theorem says must hold them all. Three such
//! theorems are drawn, for a matrix of any size (the benches use it for 2 × 2 and
//! 3 × 3):
//!
//! - Gershgorin's circles: a disc for each row (or each column), centred on the
//!   diagonal entry, as wide as the sizes of the row's other entries add up to. Every
//!   eigenvalue lies in a disc; discs that hang together hold as many eigenvalues as
//!   there are discs among them.
//! - The ring of the singular values: no eigenvalue is larger in size than the greatest
//!   singular value, or smaller than the least.
//! - The rectangle of the two parts: an eigenvalue's real part lies between the least
//!   and the greatest eigenvalue of the symmetric part, and its imaginary part is no
//!   larger in size than the greatest of the skew-symmetric part's (Bendixson, Hirsch).
//!
//! Each is held, for matrices at random, by the tests at the foot of this file.

use super::*;
use crate::math::maps::{Eigen2, Facts2};
use crate::math::maps3::{self, Facts3};
use crate::scenes::stats::plot;
use glam::DVec3;

/// What the chart needs to know of a matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum {
    /// The matrix, row by row.
    pub rows: Vec<Vec<f64>>,
    /// Its eigenvalues as (real part, imaginary part), each as often as it counts.
    pub eigen: Vec<(f64, f64)>,
    /// Its greatest and its least singular value.
    pub sigma: [f64; 2],
    /// The least and the greatest eigenvalue of its symmetric part.
    pub sym: [f64; 2],
    /// The size of the largest eigenvalue of its skew-symmetric part (they are
    /// imaginary: this many times i, and minus it).
    pub skew: f64,
}

/// A region a theorem says holds every eigenvalue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// Gershgorin's discs, one for each row.
    Rows,
    /// The same for each column.
    Columns,
    /// Both sets of discs: the eigenvalues lie in the one union and in the other.
    Both,
    /// Between the circles of the least and the greatest singular value.
    Ring,
    /// The rectangle of the symmetric and the skew-symmetric part.
    Rectangle,
}

/// How far outside a region an eigenvalue may be found and still count as in it
/// (rounding, for a matrix of size 1).
const GRACE: f64 = 1e-7;

impl Spectrum {
    pub fn of2(f: &Facts2) -> Spectrum {
        let m = f.m;
        let eigen = match f.eigen {
            Eigen2::Two { l, .. } => vec![(l[0], 0.0), (l[1], 0.0)],
            Eigen2::One { l, .. } | Eigen2::Every { l } => vec![(l, 0.0), (l, 0.0)],
            Eigen2::Pair { re, im } => vec![(re, im), (re, -im)],
        };
        let (t, rho) = (f.parts.t, f.parts.rho());
        Spectrum {
            rows: vec![vec![m.x_axis.x, m.y_axis.x], vec![m.x_axis.y, m.y_axis.y]],
            eigen,
            sigma: f.sigma,
            sym: [t - rho, t + rho],
            skew: f.parts.r.abs(),
        }
    }

    pub fn of3(f: &Facts3) -> Spectrum {
        let m = f.m;
        let mut eigen: Vec<(f64, f64)> = f.eigen.real.iter().flat_map(|r| std::iter::repeat_n((r.l, 0.0), r.times)).collect();
        if let Some(p) = f.eigen.pair {
            eigen.extend([(p.re, p.im), (p.re, -p.im)]);
        }
        eigen.truncate(3);
        let (sym, skew) = f.sym_skew();
        let (l, _) = maps3::eig_sym(sym);
        // (a skew-symmetric matrix of space is the cross product with an arrow, and its
        // eigenvalues are 0 and plus and minus i times that arrow's length)
        let arrow = DVec3::new(skew.y_axis.z, skew.z_axis.x, skew.x_axis.y);
        Spectrum {
            rows: (0..3).map(|i| m.row(i).to_array().to_vec()).collect(),
            eigen,
            sigma: [f.sigma[0], f.sigma[2]],
            sym: [l[2], l[0]],
            skew: arrow.length(),
        }
    }

    fn n(&self) -> usize {
        self.rows.len()
    }

    /// How large the matrix is, for what counts as rounding.
    fn scale(&self) -> f64 {
        self.sigma[0].max(1.0)
    }

    /// Gershgorin's discs, as (centre, radius): one for each row, or for each column.
    pub fn discs(&self, by_columns: bool) -> Vec<(f64, f64)> {
        let n = self.n();
        (0..n).map(|i| (self.rows[i][i], (0..n).filter(|j| *j != i).map(|j| if by_columns { self.rows[j][i] } else { self.rows[i][j] }.abs()).sum())).collect()
    }

    /// The discs in the groups that hang together (two discs do if they touch or
    /// overlap), each group with the number of eigenvalues that lie in it.
    pub fn groups(&self, by_columns: bool) -> Vec<(Vec<usize>, usize)> {
        let discs = self.discs(by_columns);
        let n = discs.len();
        let mut group: Vec<usize> = (0..n).collect();
        for i in 0..n {
            for j in 0..i {
                if (discs[i].0 - discs[j].0).abs() <= discs[i].1 + discs[j].1 + GRACE * self.scale() {
                    let (a, b) = (group[i], group[j]);
                    for g in group.iter_mut().filter(|g| **g == a || **g == b) {
                        *g = a.min(b);
                    }
                }
            }
        }
        let inside = |(re, im): (f64, f64), k: usize| (re - discs[k].0).hypot(im) <= discs[k].1 + GRACE * self.scale();
        let mut out: Vec<(Vec<usize>, usize)> = Vec::new();
        for g in 0..n {
            let members: Vec<usize> = (0..n).filter(|i| group[*i] == g).collect();
            if !members.is_empty() {
                let count = self.eigen.iter().filter(|z| members.iter().any(|k| inside(**z, *k))).count();
                out.push((members, count));
            }
        }
        out
    }

    /// How far the eigenvalue (re, im) is outside the region (0 or less: inside it).
    pub fn outside(&self, bound: Bound, (re, im): (f64, f64)) -> f64 {
        let discs = |by_columns: bool| self.discs(by_columns).iter().map(|(c, r)| (re - c).hypot(im) - r).fold(f64::MAX, f64::min);
        match bound {
            Bound::Rows => discs(false),
            Bound::Columns => discs(true),
            Bound::Both => discs(false).max(discs(true)),
            Bound::Ring => (re.hypot(im) - self.sigma[0]).max(self.sigma[1] - re.hypot(im)),
            Bound::Rectangle => (self.sym[0] - re).max(re - self.sym[1]).max(im.abs() - self.skew),
        }
    }

    /// Every eigenvalue is found where the theorem says (as it must be: this is what
    /// the chart measures, and the tests hold it to).
    pub fn holds(&self, bound: Bound) -> bool {
        self.eigen.iter().all(|z| self.outside(bound, *z) <= GRACE * self.scale())
    }

    /// What the region reaches to: the least and the greatest real part, and the
    /// greatest imaginary part.
    fn reach(&self, bound: Bound) -> (f64, f64, f64) {
        let of_discs = |by_columns: bool| {
            self.discs(by_columns).iter().fold((f64::MAX, f64::MIN, 0.0f64), |(lo, hi, up), (c, r)| (lo.min(c - r), hi.max(c + r), up.max(*r)))
        };
        match bound {
            Bound::Rows => of_discs(false),
            Bound::Columns => of_discs(true),
            Bound::Both => {
                let (a, b) = (of_discs(false), of_discs(true));
                (a.0.min(b.0), a.1.max(b.1), a.2.max(b.2))
            }
            Bound::Ring => (-self.sigma[0], self.sigma[0], self.sigma[0]),
            Bound::Rectangle => (self.sym[0], self.sym[1], self.skew),
        }
    }

    /// The ranges of the real part (across) and the imaginary part (up) that show the
    /// region and the eigenvalues on a rectangle `width` by `height` pixels, with the
    /// same scale both ways (so that a circle is round) and a margin round them. A
    /// function of the matrix with no jump in it.
    pub fn ranges(&self, bound: Bound, width: f32, height: f32) -> ([f64; 2], [f64; 2]) {
        let (mut lo, mut hi, mut up) = self.reach(bound);
        for (re, im) in &self.eigen {
            (lo, hi, up) = (lo.min(*re), hi.max(*re), up.max(im.abs()));
        }
        if !(lo.is_finite() && hi.is_finite() && up.is_finite()) {
            return ([-1.0, 1.0], [-1.0, 1.0]);
        }
        let (w, h) = (width.max(1.0) as f64, height.max(1.0) as f64);
        // units to a pixel: what fits the width, or the height, whichever asks for more
        let per_pixel = (1.16 * (hi - lo) / w).max(2.32 * up / h).max(1.2 / h);
        let mid = 0.5 * (lo + hi);
        ([mid - 0.5 * per_pixel * w, mid + 0.5 * per_pixel * w], [-0.5 * per_pixel * h, 0.5 * per_pixel * h])
    }

    /// The chart's two lines of words for a region: what is drawn, and what is found.
    pub fn says(&self, bound: Bound) -> (&'static str, String) {
        let apart = |by_columns: bool| self.groups(by_columns).iter().all(|g| g.0.len() == 1);
        match bound {
            Bound::Rows | Bound::Columns => {
                let by_columns = bound == Bound::Columns;
                let title = if by_columns { "Gershgorin: a disc for each column" } else { "Gershgorin: a disc for each row" };
                (
                    title,
                    if apart(by_columns) { "the discs stand apart: one eigenvalue in each".to_string() } else { "every eigenvalue lies in a disc".to_string() },
                )
            }
            Bound::Both => ("Gershgorin: by rows, and by columns", "every eigenvalue lies in a disc of each sort".to_string()),
            Bound::Ring => {
                ("between the singular values", format!(r"${} \le |\lambda| \le {}$ for every eigenvalue", num(self.sigma[1], 2), num(self.sigma[0], 2)))
            }
            Bound::Rectangle => (
                "the rectangle of the two parts",
                format!(r"real parts from ${}$ to ${}$, imaginary within $\pm {}$", num(self.sym[0], 2), num(self.sym[1], 2), num(self.skew, 2)),
            ),
        }
    }
}

/// How many corners a circle is drawn with.
const ROUND: usize = 96;
/// The batches the chart's dots are drawn in.
const RIMS: u8 = 26;
const DOTS: u8 = 27;

/// The first of `texts` that is no wider than `room` at `size` (the last if none is).
fn fitting<'t>(f: &Frame, texts: &[&'t str], size: f32, room: f32) -> &'t str {
    texts.iter().find(|t| f.text_size(t, size).x <= room).or(texts.last()).copied().unwrap_or("")
}

/// A disc of the complex plane on a chart: filled faintly, with its rim.
fn disc(f: &mut Frame, chart: &plot::Plot, (centre, radius): (f64, f64), color: Color, fill: f32, width: f32) {
    let half = |x: f64| (radius * radius - (x - centre) * (x - centre)).max(0.0).sqrt();
    if radius > 0.0 {
        chart.band(f, centre - radius, centre + radius, 48, color.a(fill), |x| -half(x), half);
    }
    let rim = (0..=ROUND).map(|i| (i as f64 / ROUND as f64 * std::f64::consts::TAU).sin_cos()).map(|(s, c)| (centre + radius * c, radius * s));
    chart.path(f, plot::CURVES, rim, width, color);
}

/// Draw the chart in the box from `min` to `max` (logical pixels of the picture): the
/// complex plane, the region of `bound` in `color` (the columns' discs, when both sorts
/// are drawn, in `other`), and the eigenvalues as named dots in `dots`.
pub fn draw(f: &mut Frame, (min, max): plot::Rect, s: &Spectrum, bound: Bound, color: Color, other: Color, dots: Color) {
    hud_panel(f, min, max);
    let rect = (min + Vec2::new(34.0, 50.0), max - Vec2::new(14.0, 40.0));
    let (x, y) = s.ranges(bound, rect.1.x - rect.0.x, rect.1.y - rect.0.y);
    let chart = plot::Plot::new(rect, x, y);
    let room = max.x - min.x - 20.0;
    let (title, found) = s.says(bound);
    f.text_px(min + Vec2::new(10.0, 8.0), title, 12.0, pal::TEXT, Align2::LEFT_TOP);
    // (the theorem holds for every matrix; were the arithmetic ever to say otherwise,
    // the chart says so and does not repeat the theorem)
    let found = if s.holds(bound) { found } else { "an eigenvalue is outside: the arithmetic has failed".to_string() };
    let short = found.split(':').next_back().unwrap_or("").trim().to_string();
    f.text_px(min + Vec2::new(10.0, 25.0), fitting(f, &[found.as_str(), short.as_str()], 11.0, room), 11.0, color.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.x_axis(f, r"real part of $\lambda$", 10.5);
    chart.y_axis(f, "", 10.5);
    chart.hline(f, plot::MARKS, 0.0, 1.0, pal::DIM.a(0.6), false);
    chart.vline(f, plot::MARKS, 0.0, 1.0, pal::DIM.a(0.6), false);
    chart.text(f, chart.x[0], chart.y[1], Vec2::new(4.0, 2.0), "imaginary part", 10.0, pal::DIM, Align2::LEFT_TOP);

    let n = s.rows.len();
    match bound {
        Bound::Rows | Bound::Columns | Bound::Both => {
            let sets: &[(bool, Color)] = match bound {
                Bound::Rows => &[(false, color)],
                Bound::Columns => &[(true, color)],
                _ => &[(true, other), (false, color)],
            };
            for (by_columns, tone) in sets {
                for d in s.discs(*by_columns) {
                    disc(f, &chart, d, *tone, 0.09, 1.5);
                }
            }
            // the centres: the diagonal entries, each named where there is room under it
            let mut named: Vec<(f32, f32)> = Vec::new();
            for i in 0..n {
                let c = s.rows[i][i];
                let at = chart.at(c, 0.0);
                let p = f.hud(at);
                plot::dot_batch(f, RIMS).push(p, 6.0, color);
                let name = format!("$a_{{{}{}}}$", i + 1, i + 1);
                let wide = f.text_size(&name, 10.0).x;
                if named.iter().all(|(x, w)| (x - at.x).abs() > 0.5 * (w + wide) + 3.0) {
                    f.text_px(at + Vec2::new(0.0, 7.0), name, 10.0, color.mix(pal::TEXT, 0.4), Align2::CENTER_TOP);
                    named.push((at.x, wide));
                }
            }
        }
        Bound::Ring => {
            let (outer, inner) = (s.sigma[0], s.sigma[1].min(s.sigma[0]));
            let circle = |r: f64, x: f64| (r * r - x * x).max(0.0).sqrt();
            chart.band(f, -outer, outer, 64, color.a(0.09), |x| circle(inner, x), |x| circle(outer, x));
            chart.band(f, -outer, outer, 64, color.a(0.09), |x| -circle(outer, x), |x| -circle(inner, x));
            for (k, (r, name)) in [(outer, r"$\sigma_{\max}$"), (inner, r"$\sigma_{\min}$")].into_iter().enumerate() {
                let rim = (0..=ROUND).map(|i| (i as f64 / ROUND as f64 * std::f64::consts::TAU).sin_cos()).map(|(s, c)| (r * c, r * s));
                chart.path(f, plot::CURVES, rim, 1.5, color);
                // (named up and to the left: outside the outer circle, and inside the
                // inner one where the two are far enough apart for both names)
                let h = std::f64::consts::FRAC_1_SQRT_2;
                let apart = chart.width() as f64 / (chart.x[1] - chart.x[0]) * (outer - inner);
                if k == 0 {
                    chart.text(f, -r * h, r * h, Vec2::new(-5.0, -5.0), name, 10.0, color.mix(pal::TEXT, 0.4), Align2::RIGHT_BOTTOM);
                } else if apart > 26.0 {
                    chart.text(f, -r * h, r * h, Vec2::new(5.0, 5.0), name, 10.0, color.mix(pal::TEXT, 0.4), Align2::LEFT_TOP);
                }
            }
        }
        Bound::Rectangle => {
            let ([lo, hi], up) = (s.sym, s.skew);
            chart.band(f, lo, hi, 2, color.a(0.11), |_| -up, |_| up);
            chart.path(f, plot::CURVES, [(lo, -up), (hi, -up), (hi, up), (lo, up), (lo, -up)], 1.5, color);
        }
    }
    // the eigenvalues: a fixed number of dots, each named beside it (one that is there
    // twice is named once; of a pair, the upper above its dot and the lower below)
    let mut named: Vec<Vec2> = Vec::new();
    for (k, (re, im)) in s.eigen.iter().enumerate() {
        let at = chart.at(*re, *im);
        if !at.is_finite() {
            continue;
        }
        let p = f.hud(at);
        plot::dot_batch(f, RIMS).push(p, 12.0, Color::hex(0x0D111B));
        plot::dot_batch(f, DOTS).push(p, 8.5, dots);
        if named.iter().any(|q| (*q - at).length() < 3.0) {
            continue;
        }
        named.push(at);
        let name = if *im > 0.0 {
            r"$\lambda$".to_string()
        } else if *im < 0.0 {
            r"$\bar\lambda$".to_string()
        } else {
            format!(r"$\lambda_{}$", k + 1)
        };
        let up = *im >= 0.0;
        f.text_px(
            at + Vec2::new(0.0, if up { -8.0 } else { 8.0 }),
            name,
            10.5,
            dots.mix(pal::TEXT, 0.5),
            if up { Align2::CENTER_BOTTOM } else { Align2::CENTER_TOP },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps;
    use glam::{DMat2, DMat3};

    const BOUNDS: [Bound; 5] = [Bound::Rows, Bound::Columns, Bound::Both, Bound::Ring, Bound::Rectangle];

    fn random2(rng: &mut Rng) -> DMat2 {
        DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 1.5))
    }

    fn random3(rng: &mut Rng) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 1.5))
    }

    /// What every theorem of the chart says is so, for matrices at random and for
    /// ones chosen to be awkward: every eigenvalue in the region; and discs that hang
    /// together hold as many eigenvalues as there are discs among them.
    #[test]
    fn every_eigenvalue_lies_where_the_theorems_say() {
        let mut rng = Rng::new(17);
        let mut spectra: Vec<Spectrum> = Vec::new();
        for _ in 0..400 {
            spectra.push(Spectrum::of2(&Facts2::of(random2(&mut rng))));
            spectra.push(Spectrum::of3(&Facts3::of(random3(&mut rng))));
            // nearly diagonal: the discs small and apart
            let d = DMat3::from_diagonal(DVec3::new(-2.0, 0.5, 3.0)) + random3(&mut rng) * 0.1;
            spectra.push(Spectrum::of3(&Facts3::of(d)));
            spectra.push(Spectrum::of2(&Facts2::of(maps::rows(1.0, 0.0, 0.0, -1.5) + random2(&mut rng) * 0.1)));
        }
        for m in [
            maps::rows(1.0, 0.0, 0.0, 1.0),
            maps::rows(0.0, 0.0, 0.0, 0.0),
            maps::rows(0.0, -1.0, 1.0, 0.0),
            maps::rows(1.0, 1.0, 0.0, 1.0),
            maps::rows(1.0, 2.0, 2.0, 4.0),
        ] {
            spectra.push(Spectrum::of2(&Facts2::of(m)));
        }
        for m in [DMat3::IDENTITY, DMat3::ZERO, maps3::turn(DVec3::ONE.normalize(), 1.0), maps3::rows([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])] {
            spectra.push(Spectrum::of3(&Facts3::of(m)));
        }
        let mut apart = 0;
        for s in &spectra {
            assert_eq!(s.eigen.len(), s.rows.len());
            for bound in BOUNDS {
                assert!(s.holds(bound), "{bound:?} {s:?}");
                // and the chart shows all of it: the region and the eigenvalues
                let ([x0, x1], [y0, y1]) = s.ranges(bound, 250.0, 150.0);
                assert!(((x1 - x0) / 250.0 - (y1 - y0) / 150.0).abs() < 1e-9 * (x1 - x0), "the scale is not the same both ways");
                assert!(s.eigen.iter().all(|(re, im)| *re >= x0 && *re <= x1 && *im >= y0 && *im <= y1), "{bound:?} {s:?}");
                assert!(
                    crate::typeset::inspect(&s.says(bound).1).error.is_none() && crate::headless::mathlint::lint("linmap2", &s.says(bound).1).is_empty(),
                    "{}",
                    s.says(bound).1
                );
            }
            for by_columns in [false, true] {
                let groups = s.groups(by_columns);
                assert_eq!(groups.iter().map(|g| g.0.len()).sum::<usize>(), s.rows.len());
                for (members, count) in &groups {
                    assert_eq!(members.len(), *count, "{members:?} of {s:?}");
                }
                apart += groups.iter().all(|g| g.0.len() == 1) as usize;
            }
        }
        // (the case the chart has words of its own for does come up)
        assert!(apart > 300, "{apart}");
    }

    /// The numbers the chart is given are the matrix's own: the discs of a matrix
    /// written out by hand, the eigenvalues of the two parts.
    #[test]
    fn the_discs_and_the_parts_are_the_matrixs_own() {
        let s = Spectrum::of3(&Facts3::of(maps3::rows([[4.0, 1.0, -0.5], [0.2, -1.0, 0.3], [0.0, 2.0, 1.0]])));
        assert_eq!(s.discs(false), vec![(4.0, 1.5), (-1.0, 0.5), (1.0, 2.0)]);
        assert_eq!(s.discs(true), vec![(4.0, 0.2), (-1.0, 3.0), (1.0, 0.8)]);
        let mut rng = Rng::new(3);
        for _ in 0..100 {
            let m = random3(&mut rng);
            let s = Spectrum::of3(&Facts3::of(m));
            let (sym, skew) = ((m + m.transpose()) * 0.5, (m - m.transpose()) * 0.5);
            // the symmetric part less its least or greatest eigenvalue has no volume
            for l in s.sym {
                assert!((sym - DMat3::IDENTITY * l).determinant().abs() < 1e-8, "{l} {m}");
            }
            // the skew part squared is minus its eigenvalue's size squared, across its axis
            let x = DVec3::new(skew.y_axis.z, skew.z_axis.x, skew.x_axis.y).normalize().any_orthonormal_vector();
            assert!((skew * (skew * x) + x * s.skew * s.skew).length() < 1e-9);
            let m2 = random2(&mut rng);
            let s2 = Spectrum::of2(&Facts2::of(m2));
            let (sym2, skew2) = ((m2 + m2.transpose()) * 0.5, (m2 - m2.transpose()) * 0.5);
            assert!(s2.sym.iter().all(|l| (sym2 - DMat2::IDENTITY * *l).determinant().abs() < 1e-9) && (skew2.x_axis.y.abs() - s2.skew).abs() < 1e-12);
            assert!(s2.sym[0] <= s2.sym[1] && s.sym[0] <= s.sym[1] && s.sigma[1] <= s.sigma[0]);
        }
    }
}
