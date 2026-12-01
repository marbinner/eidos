//! A multiple of a special matrix taken off the map: `A − cB`, with `c` on a slider.
//! What both benches share of it: the slider's state and its easing, the special
//! matrices, and the chart of `det(A − cB)` against `c`, whose zeros are where the map
//! goes flat (for `B = I` they are the eigenvalues of `A`: the chart is then the
//! characteristic polynomial).
//!
//! The matrix on the bench is always `A − cB` itself: moving the slider by so much
//! takes that many more `B` off it, and everything the bench shows follows. `A`, the
//! matrix at `c = 0`, is what the bench's matrix plus `cB` comes to.

use super::*;
use crate::scenes::stats::plot;

/// The colour of what belongs to the slider: the curve, the tracks of the arrow tips.
pub const SHIFT: Color = Color::hex(0xC8F03C);

/// How far the slider goes either way.
pub const RANGE: f32 = 4.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    pub on: bool,
    /// Which special matrix is taken off (its place in the bench's list).
    pub b: usize,
    /// How many of it have been taken off.
    pub c: f32,
    /// Where `c` is on its way to, after a button: from where, and how far along (0 to 1).
    pub to: Option<(f32, f32, f32)>,
}

impl State {
    /// Send `c` to a value: it glides there.
    pub fn send(&mut self, to: f32) {
        if to.is_finite() && to != self.c {
            self.to = Some((self.c, to, 0.0));
        }
    }
}

/// Move `c` on towards where a button sent it (half a second's glide, eased at both
/// ends). Says by how much it moved: the bench takes that many more of the special
/// matrix off its own.
pub fn advance(state: &mut State, dt: f32) -> f32 {
    let Some((from, to, t)) = state.to else { return 0.0 };
    let before = state.c;
    let t = t + dt.max(0.0) / 0.5;
    if t >= 1.0 {
        (state.c, state.to) = (to, None);
    } else {
        (state.c, state.to) = (from + (to - from) * smoothstep(t), Some((from, to, t)));
    }
    state.c - before
}

/// The special matrices of the plane, each with what the list calls it: its rows.
pub const SPECIAL2: [(&str, [[f32; 2]; 2]); 9] = [
    ("the identity, $I$", [[1.0, 0.0], [0.0, 1.0]]),
    ("the quarter turn", [[0.0, -1.0], [1.0, 0.0]]),
    ("the mirror in the $x$ axis", [[1.0, 0.0], [0.0, -1.0]]),
    ("the swap of the two coordinates", [[0.0, 1.0], [1.0, 0.0]]),
    ("all ones", [[1.0, 1.0], [1.0, 1.0]]),
    ("a single 1, top left", [[1.0, 0.0], [0.0, 0.0]]),
    ("a single 1, top right", [[0.0, 1.0], [0.0, 0.0]]),
    ("a single 1, bottom left", [[0.0, 0.0], [1.0, 0.0]]),
    ("a single 1, bottom right", [[0.0, 0.0], [0.0, 1.0]]),
];

/// The special matrices of space.
pub const SPECIAL3: [(&str, [[f32; 3]; 3]); 9] = [
    ("the identity, $I$", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ("all ones", [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
    ("the cross product with $e_3$", [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ("the three coordinates moved round", [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    ("the swap of $x$ and $y$", [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ("a single 1, top left", [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ("a single 1, in the middle", [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    ("a single 1, bottom right", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ("a single 1, first row, second column", [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
];

pub const OPT_SHIFT: bench::Control = (
    "$A - cB$: take a multiple of a matrix off",
    "A slider for $c$, and a special matrix $B$ from a list: the matrix on the bench becomes $A - cB$, where $A$ is what it was at $c = 0$, and everything the bench shows follows. The chart draws the determinant of $A - cB$ against $c$: where it crosses 0 the map is flat. With $B = I$ those places are the eigenvalues of $A$. The white dot on the chart is where $c$ is now: it can be dragged along, as the slider can.",
);

/// What taking multiples of the identity off shows, and of any other matrix.
pub const OF_IDENTITY: &str = "Taking $c$ times the identity off lowers every eigenvalue by $c$ and leaves the eigenvector lines where they are. So $A - cI$ is flat exactly when $c$ is an eigenvalue of $A$, and what it then sends to 0 is that eigenvalue's eigenvector line.";
pub const OF_ANOTHER: &str = "The determinant of $A - cB$ is a polynomial in $c$: where it is 0, the map is flat. The dashed lines are the tracks the arrow tips move along as $c$ changes.";

/// The places between `lo` and `hi` where `p` is 0: where it changes sign, and where
/// it comes down (or up) to 0 and turns back. Found on a grid of 400 steps and then
/// closed in on; in order, none twice.
pub fn roots(p: &dyn Fn(f64) -> f64, lo: f64, hi: f64) -> Vec<f64> {
    const STEPS: usize = 400;
    let x = |i: usize| lo + (hi - lo) * i as f64 / STEPS as f64;
    let values: Vec<f64> = (0..=STEPS).map(|i| p(x(i))).collect();
    let scale = values.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    let mut found: Vec<f64> = Vec::new();
    for i in 0..STEPS {
        let (a, b) = (values[i], values[i + 1]);
        if !(a.is_finite() && b.is_finite()) {
            continue;
        }
        if a == 0.0 {
            found.push(x(i));
        } else if a * b < 0.0 {
            // a change of sign: halved until it is closed in on
            let (mut left, mut right, mut at_left) = (x(i), x(i + 1), a);
            for _ in 0..60 {
                let mid = 0.5 * (left + right);
                let value = p(mid);
                if value == 0.0 {
                    (left, right) = (mid, mid);
                } else if value * at_left < 0.0 {
                    right = mid;
                } else {
                    (left, at_left) = (mid, value);
                }
            }
            found.push(0.5 * (left + right));
        } else if i > 0 && a.abs() <= values[i - 1].abs() && a.abs() <= b.abs() && a.abs() < 1e-3 * scale {
            // a dip towards 0 between two points of one sign: closed in on by thirds,
            // and counted if it gets there
            let (mut left, mut right) = (x(i - 1), x(i + 1));
            for _ in 0..80 {
                let (m1, m2) = (left + (right - left) / 3.0, right - (right - left) / 3.0);
                if p(m1).abs() < p(m2).abs() {
                    right = m2;
                } else {
                    left = m1;
                }
            }
            let at = 0.5 * (left + right);
            if p(at).abs() < 1e-9 * scale {
                found.push(at);
            }
        }
    }
    if values[STEPS] == 0.0 {
        found.push(hi);
    }
    found.dedup_by(|b, a| (*b - *a).abs() < 1e-6 * (hi - lo));
    found
}

/// The chart, in the box from `min` to `max` (logical pixels of the picture): the
/// determinant `p(c)` of `A − cB` against `c`, the places where it is 0, and where
/// `c` is now. `of_identity`: the special matrix is the identity, and the zeros are
/// the eigenvalues. With `handle`, the dot at `c` can be dragged along the chart: says
/// where `c` has been dragged to, while it is.
pub fn chart(f: &mut Frame, (min, max): plot::Rect, p: &dyn Fn(f64) -> f64, c: f64, roots: &[f64], of_identity: bool, handle: Option<u32>) -> Option<f64> {
    hud_panel(f, min, max);
    let rect = (min + Vec2::new(40.0, 50.0), max - Vec2::new(14.0, 38.0));
    let range = RANGE as f64;
    // the determinant's range: what it reaches near the middle (far out, a cubic runs
    // away), 0 always in it, and a margin
    let near = (0..=120).map(|i| p(-2.5 + 5.0 * i as f64 / 120.0)).filter(|v| v.is_finite());
    let (low, high) = near.fold((0.0f64, 0.0f64), |(low, high), v| (low.min(v), high.max(v)));
    let margin = 0.12 * (high - low).max(1.0);
    let chart = plot::Plot::new(rect, [-range, range], [low - margin, high + margin]);
    let room = max.x - min.x - 20.0;
    let titles: [&str; 2] = if of_identity {
        [r"$\det(A - cI)$: 0 at the eigenvalues of $A$", r"$\det(A - cI)$ against $c$"]
    } else {
        [r"$\det(A - cB)$ against $c$", r"$\det(A - cB)$"]
    };
    let title = titles.iter().find(|t| f.text_size(t, 12.0).x <= room).unwrap_or(&titles[1]);
    f.text_px(min + Vec2::new(10.0, 8.0), *title, 12.0, pal::TEXT, Align2::LEFT_TOP);
    let now = p(c);
    let flat = roots.iter().any(|r| (r - c).abs() < 2e-3);
    let says = if flat {
        format!("$c = {}$: the map is flat", num(c, 2))
    } else if handle.is_some() && f.text_size(&format!(r"$c = {}$: the determinant is ${}$ (drag the dot)", num(c, 2), num(now, 2)), 11.0).x <= room {
        format!(r"$c = {}$: the determinant is ${}$ (drag the dot)", num(c, 2), num(now, 2))
    } else {
        format!(r"$c = {}$: the determinant is ${}$", num(c, 2), num(now, 2))
    };
    f.text_px(min + Vec2::new(10.0, 25.0), says, 11.0, SHIFT.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.y_grid(f);
    chart.x_axis(f, "$c$", 10.5);
    chart.y_axis(f, "", 10.5);
    chart.hline(f, plot::MARKS, 0.0, 1.2, pal::DIM, false);
    chart.vline(f, plot::MARKS, c, 1.0, SHIFT.a(0.45), true);
    chart.curve(f, plot::CURVES, 161, 1.8, SHIFT, p);
    // where it is 0: a fixed number of marks at most, the rest left out
    for r in roots.iter().take(3) {
        let at = chart.at(*r, 0.0);
        if at.is_finite() && plot::within(at, chart.rect, 0.5) {
            let point = f.hud(at);
            plot::dot_batch(f, 28).push(point, 7.0, SHIFT.mix(pal::WHITE, 0.3));
            f.text_px(at + Vec2::new(0.0, 7.0), format!("${}$", num(*r, 2)), 10.0, SHIFT.mix(pal::TEXT, 0.5), Align2::CENTER_TOP);
        }
    }
    let at = chart.at(c, now.max(chart.y[0]).min(chart.y[1]));
    if !at.is_finite() {
        return None;
    }
    match handle {
        // (dragged along: only where it is across the chart counts)
        Some(id) => bench::knob(f, id, at, pal::WHITE).map(|to| chart.x_at(to.x).max(-range).min(range)),
        None => {
            let point = f.hud(at);
            plot::dot_batch(f, 29).push(point, 12.0, Color::hex(0x0D111B));
            plot::dot_batch(f, 29).push(point, 8.5, pal::WHITE);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The zeros found are the zeros there are: of polynomials whose zeros are known,
    /// those that cross and those that only touch.
    #[test]
    fn the_zeros_of_a_polynomial_are_found() {
        let close = |found: Vec<f64>, want: &[f64]| found.len() == want.len() && found.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(close(roots(&|x| (x - 1.0) * (x + 2.5), -4.5, 4.5), &[-2.5, 1.0]));
        assert!(close(roots(&|x| (x - 0.3) * (x - 0.3), -4.5, 4.5), &[0.3]), "{:?}", roots(&|x| (x - 0.3) * (x - 0.3), -4.5, 4.5));
        assert!(close(roots(&|x| x * x + 1.0, -4.5, 4.5), &[]));
        assert!(close(roots(&|x| -(x - 2.0) * (x + 1.0) * (x - 0.1), -4.5, 4.5), &[-1.0, 0.1, 2.0]));
        assert!(close(roots(&|x| (x - 2.0) * (x - 2.0) * (x + 3.0), -4.5, 4.5), &[-3.0, 2.0]));
        assert!(close(roots(&|x| 2.0 - x, -4.5, 4.5), &[2.0]));
        assert!(close(roots(&|_| 1.7, -4.5, 4.5), &[]));
        assert!(close(roots(&|x| x, -4.5, 4.5), &[0.0]));
    }

    /// What is said of taking multiples of the identity off: every eigenvalue comes
    /// down by `c`, the eigenvector lines stay, and the map is flat exactly where `c`
    /// is an eigenvalue: which is where the chart's curve is found to be 0.
    #[test]
    fn the_identity_taken_off_lowers_the_eigenvalues_and_keeps_their_lines() {
        use crate::math::maps::{Eigen2, Facts2};
        use crate::math::maps3::Facts3;
        use glam::{DMat2, DMat3, DVec3};
        let mut rng = Rng::new(15);
        let (mut two, mut three) = (0, 0);
        for _ in 0..300 {
            let c = rng.normal() as f64;
            let m = DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 1.2));
            if let (Eigen2::Two { l, v }, Eigen2::Two { l: lowered, v: kept }) = (Facts2::of(m).eigen, Facts2::of(m - DMat2::IDENTITY * c).eigen) {
                two += 1;
                for k in 0..2 {
                    assert!((lowered[k] - (l[k] - c)).abs() < 1e-9 && v[k].perp_dot(kept[k]).abs() < 1e-7, "{m} {c}");
                    assert!((m - DMat2::IDENTITY * l[k]).determinant().abs() < 1e-9);
                }
                // the chart's zeros are the eigenvalues (those the slider reaches)
                let found = roots(&|x| (m - DMat2::IDENTITY * x).determinant(), -RANGE as f64, RANGE as f64);
                let within: Vec<f64> = l.iter().copied().filter(|x| x.abs() < RANGE as f64).collect();
                assert!(found.len() == within.len() && within.iter().all(|x| found.iter().any(|r| (r - x).abs() < 1e-6)), "{m}: {found:?} {l:?}");
            }
            let m = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            let (before, after) = (Facts3::of(m), Facts3::of(m - DMat3::IDENTITY * c));
            if before.eigen.pair.is_none() && after.eigen.pair.is_none() && before.eigen.real.len() == 3 && after.eigen.real.len() == 3 {
                three += 1;
                for (r, lowered) in before.eigen.real.iter().zip(&after.eigen.real) {
                    assert!((lowered.l - (r.l - c)).abs() < 1e-7 && r.along[0].cross(lowered.along[0]).length() < 1e-5, "{m} {c}");
                    assert!((m - DMat3::IDENTITY * r.l).determinant().abs() < 1e-7);
                }
            }
            // and a column of A − cB is A's column less c times B's: the tips' tracks
            let b = DMat3::from_cols_array_2d(&SPECIAL3[1].1.map(|row| row.map(f64::from))).transpose();
            assert!(((m - b * c).y_axis - (m.y_axis - b.y_axis * c)).length() < 1e-12 && b.y_axis == DVec3::ONE);
        }
        assert!(two > 80 && three > 20, "{two} {three}");
    }

    /// A button sends `c` somewhere and it gets there, the steps on the way adding up
    /// to the whole way: so the bench has taken exactly that many more off.
    #[test]
    fn the_slider_arrives_where_it_is_sent() {
        let mut state = State { on: true, b: 0, c: 0.4, to: None };
        state.send(-1.3);
        let (mut moved, mut frames) = (0.0, 0);
        while state.to.is_some() {
            moved += advance(&mut state, 1.0 / 60.0);
            frames += 1;
            assert!(frames < 100);
        }
        // (half a second, near enough)
        assert!((28..=32).contains(&frames), "{frames}");
        assert!(state.to.is_none() && state.c == -1.3 && (moved - (-1.3 - 0.4)).abs() < 1e-5, "{state:?} {moved}");
        assert_eq!(advance(&mut state, 1.0 / 60.0), 0.0);
        // every special matrix has a name that is set as it should be, and no two are one
        for (i, (name, rows)) in SPECIAL2.iter().enumerate() {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::headless::mathlint::lint("linmap2", name).is_empty(), "{name}");
            assert!(SPECIAL2[..i].iter().all(|o| o.0 != *name && o.1 != *rows));
        }
        for (i, (name, rows)) in SPECIAL3.iter().enumerate() {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::headless::mathlint::lint("linmap3", name).is_empty(), "{name}");
            assert!(SPECIAL3[..i].iter().all(|o| o.0 != *name && o.1 != *rows));
        }
        for text in [OPT_SHIFT.0, OPT_SHIFT.1, OF_IDENTITY, OF_ANOTHER] {
            assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
        }
    }
}
