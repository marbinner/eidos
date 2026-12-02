//! The flow layer: the matrix read as a rule for velocities.
//!
//! A matrix `A` moves the plane in one go, `x` to `Ax`. Read another way it sets the
//! plane flowing: every point `x` moves with the velocity `Ax`, along a path
//! `x(t) = e^{tA} x(0)`. This layer draws such paths, with an arrowhead on each for
//! the way it runs, and says what kind of flow it is: which the trace and the
//! determinant settle, as they settle the kind of the eigenvalues.

use super::*;
use crate::math::maps::Flow;

/// The colour of the paths.
pub const FLOW: Color = Color::hex(0xE8C39E);

pub const OPT_FLOW: bench::Control = (
    "flow: the paths of $x' = Ax$",
    "The matrix read another way: as a rule that gives every point $x$ the velocity $Ax$. The curves are the paths points then follow, with an arrowhead for the way they run. (Where a point is after time 1 is $e^A x$: \"its exponential\" in the list of things to do to the matrix.)",
);

/// The batch the paths are drawn in (see `eigen::own`).
const PATHS: u8 = 14;
/// How many steps a path is followed each way from where it is begun.
const STEPS: usize = 64;

/// The kind of flow in a word or two, and what the paths do, with what of the trace
/// and the determinant says so.
pub fn says(m: DMat2) -> (&'static str, &'static str) {
    match Flow::of(m) {
        _ if m == DMat2::ZERO => ("nothing moves", "$A = 0$: every point stays where it is."),
        Flow::Saddle => ("a saddle", r"$\det A < 0$: the paths come in beside one eigenvector line and leave beside the other."),
        Flow::Sink => ("a sink", r"$\det A > 0$ and $\tr A < 0$, with real eigenvalues: every path runs into $0$."),
        Flow::Source => ("a source", r"$\det A > 0$ and $\tr A > 0$, with real eigenvalues: every path runs out of $0$."),
        Flow::SpiralSink => ("a spiral sink", r"A complex pair of eigenvalues and $\tr A < 0$: the paths wind into $0$."),
        Flow::SpiralSource => ("a spiral source", r"A complex pair of eigenvalues and $\tr A > 0$: the paths wind out of $0$."),
        Flow::Centre => ("a centre", r"A complex pair of eigenvalues and $\tr A = 0$: every path closes up round $0$."),
        Flow::Resting => ("a line at rest", r"$\det A = 0$: every point of one line through $0$ stays where it is, and the others move along lines parallel to one another."),
    }
}

/// The path through `seed`: where the point was, step by step back, and where it goes,
/// step by step on (`back` and `on` are a step of the flow each way), `STEPS` each
/// way, as far as `far` from 0 and no further (a path that has left, or has all but
/// reached 0, stays where it stopped).
fn path(seed: DVec2, on: DMat2, back: DMat2, far: f64) -> Vec<Vec2> {
    let walk = |step: DMat2| {
        let mut x = seed;
        let mut stopped = false;
        (0..STEPS)
            .map(|_| {
                if !stopped {
                    let next = step * x;
                    if next.is_finite() && next.length() <= far && next.length() >= 0.015 {
                        x = next;
                    } else {
                        stopped = true;
                    }
                }
                x.as_vec2()
            })
            .collect::<Vec<Vec2>>()
    };
    let mut points: Vec<Vec2> = walk(back);
    points.reverse();
    points.push(seed.as_vec2());
    points.extend(walk(on));
    points
}

/// Where the paths are begun: on rings round 0, a few more on each wider one, each
/// ring turned a little against the last.
fn seeds() -> impl Iterator<Item = DVec2> {
    [(0.55, 7, 0.0), (1.3, 10, 0.3), (2.3, 14, 0.1), (3.6, 18, 0.25)].into_iter().flat_map(|(r, n, turn): (f64, usize, f64)| (0..n).map(move |k| maps::unit(std::f64::consts::TAU * (k as f64 + turn) / n as f64) * r))
}

pub fn draw(f: &mut Frame, cx: &mut Cx) {
    let a = cx.a.as_dmat2();
    let out = cx.lay.out;
    let (heading, what) = says(a);
    cx.plaque(f, (&format!("the flow $x' = Ax$: {heading}"), FLOW), &[(what, pal::TEXT)]);
    if !a.is_finite() || a == DMat2::ZERO {
        return;
    }
    // a step moves a point about a twentieth of its own distance from 0
    let h = 0.05 / maps::size(a).max(1e-6);
    let (on, back) = (maps::exp(a * h), maps::exp(a * -h));
    let far = ((out.max - out.min).length() as f64 * 0.75).max(4.0);
    let head = 7.0 * cx.lay.wpp;
    for seed in seeds() {
        let points = path(seed, on, back, far);
        super::eigen::path_in(f, &out, PATHS, true, &points, 1.1, FLOW.a(0.5));
        // the arrowhead, at where the path was begun: two short strokes back from it
        let (at, velocity) = (seed.as_vec2(), (a * seed).as_vec2());
        if let Some(way) = velocity.try_normalize().filter(|_| out.sees(at)) {
            for side in [-1.0, 1.0] {
                out.line(f, at, at - way * head + way.perp() * (0.5 * head * side), 1.3, FLOW.a(0.85));
            }
        }
    }
}

pub fn numbers(ui: &mut egui::Ui, facts: &Facts2) {
    let (heading, what) = says(facts.m);
    ui::readout_colored(ui, "the flow $x' = Ax$", heading, FLOW);
    ui::note(ui, what);
}

pub fn key() -> Vec<(Color, String)> {
    vec![(FLOW, "sand: paths of the flow $x' = Ax$, each with an arrowhead for the way it runs".to_string())]
}

pub fn about(ui: &mut egui::Ui) {
    ui::note(ui, "The kind of flow goes by the trace and the determinant, as the kind of the eigenvalues does: a negative determinant makes a saddle; a positive one a sink or a source, as the trace is negative or positive, which winds if the eigenvalues are a complex pair. The flow belongs to the matrix read as velocities: it is not the path the picture takes to the map (for that, see \"through its powers\" under \"Take it apart\").");
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Flow:", "every point moving at once, each with a velocity that depends on where it is. Here the velocity at $x$ is $Ax$.");
    ui::term(ui, "Sink, source, saddle:", "a flow whose paths all run into $0$; one whose paths all run out of it; one whose paths come in from two sides and leave on the two others.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::rows;

    /// A path is a path of the flow: each point of it is where the flow takes the one
    /// before in one step, and so its direction there is the velocity's; it runs
    /// through where it was begun, has as many points whatever the matrix, and none
    /// beyond the bound. And what the layer says is set as it should be.
    #[test]
    fn a_path_follows_the_velocities() {
        let mut rng = Rng::new(61);
        for _ in 0..200 {
            let a = rows(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64, rng.normal() as f64);
            let h = 0.05 / maps::size(a).max(1e-6);
            let (on, back) = (maps::exp(a * h), maps::exp(a * -h));
            for seed in seeds().step_by(5) {
                let points = path(seed, on, back, 9.0);
                assert!(points.len() == 2 * STEPS + 1 && points[STEPS] == seed.as_vec2());
                assert!(points.iter().all(|p| p.is_finite() && p.length() <= 9.001));
                for pair in points.windows(2) {
                    let (p, q) = (pair[0].as_dvec2(), pair[1].as_dvec2());
                    if p == q {
                        continue;
                    }
                    // one step of the flow, to the single precision the points are kept in
                    assert!((on * p - q).length() < 1e-4 * (1.0 + p.length()), "{a}: {p} to {q}");
                    // and along the velocity half way, to the size of a step
                    let (step, velocity) = (q - p, a * ((p + q) * 0.5));
                    assert!(step.perp_dot(velocity).abs() <= 0.02 * step.length() * velocity.length() + 1e-9, "{a}");
                    assert!(step.dot(velocity) > 0.0, "{a}");
                }
            }
        }
        let mut names = std::collections::HashSet::new();
        for m in [rows(1.0, 0.0, 0.0, -1.0), rows(-1.0, 0.0, 0.0, -2.0), rows(1.0, 0.0, 0.0, 2.0), rows(-0.2, -1.0, 1.0, -0.2), rows(0.2, -1.0, 1.0, 0.2), rows(0.0, -1.0, 1.0, 0.0), rows(1.0, 2.0, 2.0, 4.0), DMat2::ZERO] {
            let (heading, what) = says(m);
            names.insert(heading);
            for text in [heading, what, &format!("the flow $x' = Ax$: {heading}")] {
                assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
            }
        }
        assert_eq!(names.len(), 8);
        for text in [OPT_FLOW.0, OPT_FLOW.1] {
            assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
        }
    }
}
