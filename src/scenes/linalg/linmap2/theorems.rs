//! Theorems, each as a picture of the map on the bench: chosen from a list in the
//! panel, one at a time, a theorem draws what it says on the planes or on a chart, with
//! the numbers of the map as it stands. The visitor changes the map and sees the
//! theorem go on holding.
//!
//! What a theorem says is held by a test here (or, for the chart of where the
//! eigenvalues can be, in `linalg::spectrum`) for matrices at random: nothing is drawn
//! on the strength of the theorem's name alone.
//!
//! To add one: a variant of [`Which`], an entry in [`GROUPS`], an arm in [`draw`],
//! [`numbers`] and [`key`], and a test of what it says.

use super::*;
use crate::scenes::linalg::spectrum::{self, Bound, Spectrum};

/// The colour of what a theorem draws.
const THEOREM: Color = bench::THEOREM;

/// The theorems there are pictures of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Gershgorin,
    Ring,
    Rectangle,
    CayleyHamilton,
}

/// A theorem as the panel lists it.
pub struct Theorem {
    pub which: Which,
    /// What the list calls it.
    pub name: &'static str,
    /// What it says, as a formula.
    pub says: &'static str,
    /// What the picture of it shows, and what to try.
    pub look: &'static str,
    /// Why it is so, in a few sentences: for the foot of the panel.
    pub why: &'static str,
}

/// The theorems, in the groups the list shows them in.
pub const GROUPS: &[(&str, &[Theorem])] = &[
    (
        "where the eigenvalues can be",
        &[
            Theorem {
                which: Which::Gershgorin,
                name: "Gershgorin's circles",
                says: r"|\lambda - a_{ii}| \le \sum_{j \ne i} |a_{ij}| \quad \text{for some row } i",
                look: "The chart draws a disc for each row of $A$: centred on the row's diagonal entry, as wide as the sizes of its other entries add up to. Every eigenvalue (a dot) lies in a disc. Change an entry off the diagonal and a disc grows or shrinks; discs that stand apart hold one eigenvalue each.",
                why: r"Take an eigenvector $x$ and its largest component, $x_i$. Row $i$ of $Ax = \lambda x$ reads $(\lambda - a_{ii})\,x_i = \sum_{j \ne i} a_{ij}\,x_j$, and no $x_j$ is larger in size than $x_i$: so $|\lambda - a_{ii}|$ is at most the sum of the $|a_{ij}|$. The columns give discs too, since $A^\top$ has the same eigenvalues.",
            },
            Theorem {
                which: Which::Ring,
                name: "eigenvalues between the singular values",
                says: r"\sigma_{\min} \le |\lambda| \le \sigma_{\max}",
                look: "The chart draws the circles whose radii are the least and the greatest singular value of $A$. Every eigenvalue lies in the ring between them. For a symmetric matrix the eigenvalues lie on the circles themselves.",
                why: r"An eigenvector is stretched by exactly $|\lambda|$, and no arrow is stretched by more than $\sigma_{\max}$ or by less than $\sigma_{\min}$. (For a complex pair the eigenvector is complex, and the same holds of it.)",
            },
            Theorem {
                which: Which::Rectangle,
                name: "the rectangle of the two parts",
                says: r"\lambda_{\min}(S) \le \operatorname{Re} \lambda \le \lambda_{\max}(S), \qquad |\operatorname{Im} \lambda| \le \rho(K)",
                look: r"Write $A = S + K$, its symmetric part plus its skew-symmetric part. The chart draws the rectangle that reaches across from the least to the greatest eigenvalue of $S$, and up and down by the size of the eigenvalues of $K$. Every eigenvalue of $A$ lies in it. A symmetric $A$ flattens it onto the real line.",
                why: r"For an eigenvector $x$ of length 1 (complex, if need be), $\lambda = x^* A x = x^* S x + x^* K x$. The first term is real and lies between the least and the greatest eigenvalue of $S$; the second is imaginary and no larger in size than the largest eigenvalue of $K$. This is Bendixson's and Hirsch's theorem.",
            },
        ],
    ),
    (
        "the matrix in its own equation",
        &[Theorem {
            which: Which::CayleyHamilton,
            name: "Cayley–Hamilton",
            says: r"A^2 - (\tr A)\,A + (\det A)\,I = 0",
            look: r"The eigenvalues are the roots of $\lambda^2 - (\tr A)\,\lambda + \det A$, and $A$ itself satisfies the same equation. So for every arrow $v$, $A^2v = (\tr A)\,Av - (\det A)\,v$: the picture goes along $Av$ by $\tr A$ and then along $v$ by $-\det A$, and ends on $A^2v$. Drag $v$, or change the map: the path always closes.",
            why: r"For an eigenvector $x$, the left side sends $x$ to $(\lambda^2 - (\tr A)\,\lambda + \det A)\,x = 0$, as $\lambda$ is a root. With two eigenvector lines that settles every arrow. A complex pair has complex eigenvectors, which do as well; and a matrix with one eigenvector line is as close as one likes to matrices with two, while the left side changes without a jump.",
        }],
    ),
];

/// Every theorem, in the order of the list.
fn all() -> impl Iterator<Item = &'static Theorem> {
    GROUPS.iter().flat_map(|g| g.1.iter())
}

fn entry(which: Which) -> &'static Theorem {
    all().find(|t| t.which == which).expect("every theorem is in the list")
}

#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    /// The theorem on the picture, if one is.
    pub which: Option<Which>,
    /// Gershgorin's discs: 0 by rows, 1 by columns, 2 both.
    pub discs: usize,
}

const DISCS: [bench::Control; 3] = [
    ("by rows", "A disc for each row: centred on its diagonal entry, as wide as the sizes of the row's other entries add up to."),
    ("by columns", r"A disc for each column instead: $A^\top$ has the same eigenvalues as $A$."),
    ("both", "Both sorts of disc at once. Every eigenvalue lies in a disc of each sort, so in the part the two sorts share."),
];

/// The theorem needs the input $v$ on the picture.
pub fn needs_v(state: &State) -> bool {
    matches!(state.which, Some(Which::CayleyHamilton))
}

/// The list of theorems, the buttons that step through it, and for the one chosen
/// what it says, what its picture shows and its own choices.
pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    let groups: Vec<(&str, Vec<&str>)> = GROUPS.iter().map(|(heading, theorems)| (*heading, theorems.iter().map(|t| t.name).collect())).collect();
    let shown = state.which.map_or("a theorem to see ...", |w| entry(w).name);
    if let Some((g, e)) = bench::dropdown(ui, "theorems", shown, &groups) {
        state.which = Some(GROUPS[g].1[e].which);
    }
    let order: Vec<Which> = all().map(|t| t.which).collect();
    let at = state.which.and_then(|w| order.iter().position(|o| *o == w));
    match ui::buttons(ui, &["none", "the one before", "the next"]) {
        Some(0) => state.which = None,
        Some(1) => state.which = Some(order[at.map_or(order.len() - 1, |k| (k + order.len() - 1) % order.len())]),
        Some(2) => state.which = Some(order[at.map_or(0, |k| (k + 1) % order.len())]),
        _ => {}
    }
    let Some(which) = state.which else { return };
    let theorem = entry(which);
    ui::equation(ui, theorem.says);
    if which == Which::Gershgorin {
        bench::choice(ui, &DISCS, &mut state.discs);
    }
    ui::note(ui, theorem.look);
}

pub fn about(ui: &mut egui::Ui) {
    ui::term(ui, "Theorems:", "the list holds theorems that can be seen on the picture, one at a time. Choose one and it draws what it says, with the numbers of the map as it stands; change the map, and watch it go on holding. The buttons under the list step through it, and \"none\" takes the theorem off the picture.");
    bench::about(ui, &DISCS);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let Some(which) = state.which else { return Vec::new() };
    match which {
        Which::Gershgorin => {
            let mut key = vec![(THEOREM, "orchid, on the chart: Gershgorin's discs, one for each row (or column)".to_string())];
            if state.discs == 2 {
                key.push((bench::THEOREM_OTHER, "teal: the discs of the columns".to_string()));
            }
            key.push((EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string()));
            key
        }
        Which::Ring => vec![
            (THEOREM, "orchid, on the chart: the ring between the circles of the least and the greatest singular value".to_string()),
            (EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string()),
        ],
        Which::Rectangle => vec![
            (THEOREM, "orchid, on the chart: the rectangle of the symmetric and the skew-symmetric part".to_string()),
            (EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string()),
        ],
        Which::CayleyHamilton => vec![(THEOREM, r"orchid: the path along $Av$ by $\tr A$ and then along $v$ by $-\det A$, and the arrow $A^2v$ it ends on".to_string())],
    }
}

/// Why the theorem on the picture is so.
pub fn words(state: &State, ui: &mut egui::Ui) {
    if let Some(which) = state.which {
        let theorem = entry(which);
        ui::term(ui, &format!("Why it is so ({}):", theorem.name), theorem.why);
    }
}

/// A number with its sign set apart, to follow another term: "+ 2.05" or "− 2.05".
fn signed(x: f64, decimals: usize) -> String {
    format!("{} {}", if x < 0.0 { "-" } else { "+" }, num(x.abs(), decimals))
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts2, v: DVec2) {
    let Some(which) = state.which else { return };
    let m = facts.m;
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let s = Spectrum::of2(facts);
            let eigen = match facts.eigen {
                Eigen2::Pair { re, im } => format!(r"${} \pm {}\,i$", num(re, 3), num(im, 3)),
                _ => format!("${}$, ${}$", num(s.eigen[0].0, 3), num(s.eigen[1].0, 3)),
            };
            ui::readout(ui, "the eigenvalues", eigen);
            match which {
                Which::Gershgorin => {
                    for (by_columns, sort) in [(false, "row"), (true, "column")] {
                        if state.discs == 2 || (state.discs == 1) == by_columns {
                            for (i, (c, r)) in s.discs(by_columns).iter().enumerate() {
                                ui::readout(ui, &format!("disc of {sort} ${}$: centre, radius", i + 1), format!("${}$, ${}$", num(*c, 3), num(*r, 3)));
                            }
                        }
                    }
                }
                Which::Ring => {
                    ui::readout(ui, r"$\sigma_{\min}$, $\sigma_{\max}$", format!("${}$, ${}$", num(s.sigma[1], 3), num(s.sigma[0], 3)));
                    ui::readout(ui, r"$|\lambda|$", format!("${}$, ${}$", num(s.eigen[0].0.hypot(s.eigen[0].1), 3), num(s.eigen[1].0.hypot(s.eigen[1].1), 3)));
                }
                _ => {
                    ui::readout(ui, "least, greatest eigenvalue of the symmetric part", format!("${}$, ${}$", num(s.sym[0], 3), num(s.sym[1], 3)));
                    ui::readout(ui, "eigenvalues of the skew-symmetric part", format!(r"$\pm {}\,i$", num(s.skew, 3)));
                }
            }
        }
        Which::CayleyHamilton => {
            let left = m * m - m * facts.trace + DMat2::IDENTITY * facts.det;
            let rows = |n: DMat2| bmatrix(&[[n.x_axis.x, n.y_axis.x], [n.x_axis.y, n.y_axis.y]], 2);
            ui::equation(ui, &format!(r"A^2 - (\tr A)\,A + (\det A)\,I = {} - {}\,{} {}\,{}", rows(m * m), num(facts.trace, 2), rows(m), signed(facts.det, 2), rows(DMat2::IDENTITY)));
            ui::readout(ui, "the largest entry of that sum, in size", format!("${}$", num(left.to_cols_array().iter().fold(0.0f64, |a, e| a.max(e.abs())), 6)));
            let [_, along, end] = cayley_path(m, v);
            ui::readout(ui, r"$(\tr A)\,Av$", format!("${}$", tuple(&[along.x, along.y], 2)));
            ui::readout(ui, r"$A^2v$, where the path ends", format!("${}$", tuple(&[end.x, end.y], 2)));
        }
    }
}

/// The corners of the path Cayley–Hamilton lays for `v`: from 0, along `A v` by the
/// trace, then along `v` by minus the determinant. It ends on `A² v`.
fn cayley_path(m: DMat2, v: DVec2) -> [DVec2; 3] {
    let (trace, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
    let along = m * v * trace;
    [DVec2::ZERO, along, along - v * det]
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let Some(which) = state.which else { return };
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let bound = match which {
                Which::Ring => Bound::Ring,
                Which::Rectangle => Bound::Rectangle,
                _ => [Bound::Rows, Bound::Columns, Bound::Both][state.discs.min(2)],
            };
            let height = if f.view_size().x < 700.0 { 214.0 } else { 250.0 };
            let Some(rect) = eigen::chart_room(f, cx, Vec2::new(300.0, height)) else { return };
            spectrum::draw(f, rect, &Spectrum::of2(&cx.facts), bound, THEOREM, bench::THEOREM_OTHER, EIGEN.mix(pal::WHITE, 0.45));
        }
        Which::CayleyHamilton => cayley(f, cx),
    }
}

/// Cayley–Hamilton on the plane after the map: the path along `A v` and then along
/// `v`, and `A² v`, on which it ends.
fn cayley(f: &mut Frame, cx: &mut Cx) {
    let facts = cx.facts;
    let (m, v) = (facts.m, cx.v.as_dvec2());
    let [_, along, end] = cayley_path(m, v).map(|p| p.as_vec2());
    let out = cx.lay.out;
    if along.is_finite() && end.is_finite() {
        out.line(f, Vec2::ZERO, along, 2.2, THEOREM.a(0.6));
        out.arrow(f, along, end, 2.2, THEOREM.a(0.85));
        cx.busy(f, Plane::Out, Vec2::ZERO, along);
        cx.busy(f, Plane::Out, along, end);
        cx.arrow(f, Plane::Out, end, 3.0, THEOREM);
        out.dot(f, along, 5.5, THEOREM.a(0.85));
        cx.name(Plane::Out, ("theorem", 0u32), along, r"$(\tr A)\,Av$", 13.0, THEOREM, along);
        cx.name(Plane::Out, ("theorem", 1u32), (along + end) * 0.5, r"$-(\det A)\,v$", 13.0, THEOREM, along - end);
        cx.name(Plane::Out, ("theorem", 2u32), end, "$A^2v$", 15.0, THEOREM, end);
    }
    let here = format!(r"Here $A^2v = {}\,Av {}\,v$, whatever $v$ is: drag it.", num(facts.trace, 2), signed(-facts.det, 2));
    cx.plaque(f, ("Cayley–Hamilton", THEOREM), &[(r"$A^2 - (\tr A)\,A + (\det A)\,I = 0$: a matrix satisfies its own characteristic equation.", pal::TEXT), (&here, pal::TEXT)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The path of Cayley–Hamilton ends on A² v, for every map and every v: which is
    /// the theorem.
    #[test]
    fn the_path_ends_on_the_map_applied_twice() {
        let mut rng = Rng::new(41);
        for _ in 0..500 {
            let m = DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 2.0));
            let v = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0;
            let [start, along, end] = cayley_path(m, v);
            assert!(start == DVec2::ZERO && (end - m * (m * v)).length() < 1e-10 * (1.0 + maps::size(m).powi(2) * v.length()), "{m} {v}");
            // the first leg lies along A v, the second along v
            assert!(along.perp_dot(m * v).abs() < 1e-9 * (1.0 + along.length() * (m * v).length()) && (end - along).perp_dot(v).abs() < 1e-9 * (1.0 + (end - along).length() * v.length()));
            // and the matrix satisfies its own equation
            let left = m * m - m * (m.x_axis.x + m.y_axis.y) + DMat2::IDENTITY * m.determinant();
            assert!(maps::size(left) < 1e-10 * (1.0 + maps::size(m).powi(2)));
        }
    }

    /// Every theorem of the list has its words set as they should be, and no two have
    /// one name.
    #[test]
    fn the_list_is_fit_to_show() {
        let theorems: Vec<&Theorem> = all().collect();
        for (i, t) in theorems.iter().enumerate() {
            assert!(theorems[..i].iter().all(|o| o.name != t.name && o.which != t.which), "{}", t.name);
            assert_eq!(entry(t.which).name, t.name);
            let formula = format!("${}$", t.says);
            for text in [t.name, formula.as_str(), t.look, t.why] {
                assert!(crate::typeset::inspect(text).error.is_none(), "{text}");
            }
            for text in [t.name, t.look, t.why] {
                let found = crate::headless::mathlint::lint("linmap2", text);
                assert!(found.is_empty(), "{text}: {} finding(s)", found.len());
            }
            // the key and the numbers have something to say of each
            let state = State { which: Some(t.which), discs: 2 };
            assert!(!key(&state).is_empty());
        }
        assert_eq!(signed(-2.0, 1), "- 2.0");
        assert_eq!(signed(0.25, 2), "+ 0.25");
    }
}
