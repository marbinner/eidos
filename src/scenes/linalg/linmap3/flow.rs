//! The flow layer: the matrix read as a rule for velocities.
//!
//! A matrix `A` moves space in one go, `x` to `Ax`. Read another way it sets space
//! flowing: every point `x` moves with the velocity `Ax`, along a path
//! `x(t) = e^{tA} x(0)`. This layer draws such paths, with an arrowhead on each for
//! the way it runs, and says what kind of flow it is, which the real parts of the
//! eigenvalues settle.

use super::*;
use crate::math::maps3::Flow;

/// The colour of the paths.
pub const FLOW: Color = Color::hex(0xE8C39E);

pub const OPT_FLOW: bench::Control = (
    "flow: the paths of $x' = Ax$",
    "The matrix read another way: as a rule that gives every point $x$ the velocity $Ax$. The curves are the paths points then follow, with an arrowhead for the way they run. (Where a point is after time 1 is $e^A x$: \"its exponential\" in the list of things to do to the matrix.)",
);

/// How many steps a path is followed each way from where it is begun.
const STEPS: usize = 56;

/// The kind of flow in a word or two, and what the paths do, with what of the
/// eigenvalues says so.
pub fn says(m: DMat3) -> (&'static str, String) {
    let (kind, winds) = Flow::of(m);
    if m == DMat3::ZERO {
        return ("nothing moves", "$A = 0$: every point stays where it is.".to_string());
    }
    let (name, what) = match kind {
        Flow::Sink => ("a sink", "Every eigenvalue has a negative real part: every path runs into $0$."),
        Flow::Source => ("a source", "Every eigenvalue has a positive real part: every path runs out of $0$."),
        Flow::Saddle => ("a saddle", "Some eigenvalues have negative real parts and some positive ones: the paths come in from some sides and leave on others."),
        Flow::Resting => ("points at rest", "An eigenvalue is $0$: every point of a line through $0$ (or of more) stays where it is."),
        Flow::Circling => ("circling", "A complex pair of eigenvalues with real part $0$: the paths circle a line for ever, moving along it."),
    };
    let winding = if winds && kind != Flow::Circling { " Two of them are a complex pair: the paths wind as they go." } else { "" };
    (name, format!("{what}{winding}"))
}

/// The path through `seed`: where the point was, step by step back, and where it goes,
/// step by step on (`back` and `on` are a step of the flow each way), `STEPS` each
/// way, as far as `far` from 0 and no further (a path that has left, or has all but
/// reached 0, stays where it stopped).
fn path(seed: DVec3, on: DMat3, back: DMat3, far: f64) -> Vec<Vec3> {
    let walk = |step: DMat3| {
        let mut x = seed;
        let mut stopped = false;
        (0..STEPS)
            .map(|_| {
                if !stopped {
                    let next = step * x;
                    if next.is_finite() && next.length() <= far && next.length() >= 0.02 {
                        x = next;
                    } else {
                        stopped = true;
                    }
                }
                x.as_vec3()
            })
            .collect::<Vec<Vec3>>()
    };
    let mut points: Vec<Vec3> = walk(back);
    points.reverse();
    points.push(seed.as_vec3());
    points.extend(walk(on));
    points
}

/// Where the paths are begun: spread evenly over two spheres round 0 (in the order
/// of a sunflower's seeds).
fn seeds() -> impl Iterator<Item = DVec3> {
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    [(0.9, 14usize), (2.0, 20)].into_iter().flat_map(move |(r, n)| {
        (0..n).map(move |k| {
            let z = 1.0 - 2.0 * (k as f64 + 0.5) / n as f64;
            let (ring, turn) = ((1.0 - z * z).sqrt(), golden * k as f64 + r);
            DVec3::new(ring * turn.cos(), ring * turn.sin(), z) * r
        })
    })
}

pub fn draw(f: &mut Frame, cx: &mut Cx) {
    let a = cx.a.as_dmat3();
    let now = cx.now;
    let (heading, what) = says(a);
    cx.plaque(f, (&format!("the flow $x' = Ax$: {heading}"), FLOW), &[(&what, pal::TEXT)]);
    if !a.is_finite() || a == DMat3::ZERO {
        return;
    }
    // a step moves a point about a twentieth of its own distance from 0
    let h = 0.05 / maps3::size(a).max(1e-6);
    let (on, back) = (maps3::exp(a * h), maps3::exp(a * -h));
    let toward = -f.cam.fwd;
    for seed in seeds() {
        now.path(f, path(seed, on, back, 6.0), 1.1, FLOW.a(0.5));
        // the arrowhead, at where the path was begun: two short strokes back from it,
        // spread in the plane that faces the viewer
        let (at, velocity) = (seed.as_vec3(), (a * seed).as_vec3());
        if let (Some(way), Some(across)) = (velocity.try_normalize(), velocity.cross(toward).try_normalize()) {
            for side in [-1.0, 1.0] {
                now.line(f, at, at - way * 0.13 + across * (0.065 * side), 1.3, FLOW.a(0.85));
            }
        }
    }
}

pub fn numbers(ui: &mut egui::Ui, facts: &Facts3) {
    let (heading, what) = says(facts.m);
    ui::readout_colored(ui, "the flow $x' = Ax$", heading, FLOW);
    ui::note(ui, &what);
}

pub fn key() -> Vec<(Color, String)> {
    vec![(FLOW, "sand: paths of the flow $x' = Ax$, each with an arrowhead for the way it runs".to_string())]
}

pub fn about(ui: &mut egui::Ui) {
    ui::note(ui, "The kind of flow goes by the real parts of the eigenvalues: all negative, a sink; all positive, a source; some of each, a saddle; and a complex pair makes the paths wind. The flow belongs to the matrix read as velocities: it is not the path the picture takes to the map (for that, see \"through its powers\" under \"Take it apart\").");
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Flow:", "every point moving at once, each with a velocity that depends on where it is. Here the velocity at $x$ is $Ax$.");
    ui::term(ui, "Sink, source, saddle:", "a flow whose paths all run into $0$; one whose paths all run out of it; one whose paths come in from some sides and leave on others.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::rows;

    /// A path is a path of the flow: each point of it is where the flow takes the one
    /// before in one step, and it runs the way the velocity points; it runs through
    /// where it was begun, has as many points whatever the matrix, and none beyond
    /// the bound. The seeds are spread over their spheres. And what the layer says
    /// is set as it should be.
    #[test]
    fn a_path_follows_the_velocities() {
        let mut rng = Rng::new(67);
        let all: Vec<DVec3> = seeds().collect();
        assert!(all.len() == 34 && all.iter().all(|s| (s.length() - 0.9).abs() < 1e-9 || (s.length() - 2.0).abs() < 1e-9));
        // (no two on a sphere close together, and none of a half left empty)
        for (i, s) in all.iter().enumerate() {
            assert!(all.iter().enumerate().all(|(j, t)| i == j || (s.length() - t.length()).abs() > 0.5 || s.angle_between(*t) > 0.3), "{s}");
        }
        for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
            assert!(all.iter().filter(|s| s.dot(axis) > 0.0).count() >= 12 && all.iter().filter(|s| s.dot(axis) < 0.0).count() >= 12);
        }
        for _ in 0..120 {
            let a = rows(std::array::from_fn(|_| std::array::from_fn(|_| rng.normal() as f64)));
            let h = 0.05 / maps3::size(a).max(1e-6);
            let (on, back) = (maps3::exp(a * h), maps3::exp(a * -h));
            for seed in seeds().step_by(5) {
                let points = path(seed, on, back, 6.0);
                assert!(points.len() == 2 * STEPS + 1 && points[STEPS] == seed.as_vec3());
                assert!(points.iter().all(|p| p.is_finite() && p.length() <= 6.001));
                for pair in points.windows(2) {
                    let (p, q) = (pair[0].as_dvec3(), pair[1].as_dvec3());
                    if p == q {
                        continue;
                    }
                    assert!((on * p - q).length() < 1e-4 * (1.0 + p.length()), "{a}: {p} to {q}");
                    let (step, velocity) = (q - p, a * ((p + q) * 0.5));
                    assert!(step.cross(velocity).length() <= 0.02 * step.length() * velocity.length() + 1e-9 && step.dot(velocity) > 0.0, "{a}");
                }
            }
        }
        let mut names = std::collections::HashSet::new();
        let diagonal = |a: f64, b: f64, c: f64| rows([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]);
        let turning = |re: f64, third: f64| rows([[re, -1.0, 0.0], [1.0, re, 0.0], [0.0, 0.0, third]]);
        for m in [diagonal(-1.0, -2.0, -3.0), diagonal(1.0, 2.0, 3.0), diagonal(1.0, -2.0, 3.0), diagonal(1.0, 0.0, 3.0), turning(0.0, -0.5), turning(-0.2, -0.5), turning(0.3, -0.5), DMat3::ZERO] {
            let (heading, what) = says(m);
            names.insert(heading);
            for text in [heading.to_string(), what, format!("the flow $x' = Ax$: {heading}")] {
                assert!(crate::typeset::inspect(&text).error.is_none() && crate::headless::mathlint::lint("linmap3", &text).is_empty(), "{text}");
            }
        }
        assert_eq!(names.len(), 6);
        assert!(says(turning(-0.2, -0.5)).1.contains("wind") && !says(diagonal(-1.0, -2.0, -3.0)).1.contains("wind"));
        for text in [OPT_FLOW.0, OPT_FLOW.1] {
            assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap3", text).is_empty(), "{text}");
        }
    }
}
