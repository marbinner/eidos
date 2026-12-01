//! Theorems, each as a picture of the map on the bench: chosen from a list in the
//! panel, one at a time, a theorem draws what it says in space or on a chart, with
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
pub const GROUPS: &[(&str, &[Theorem])] = &[(
    "where the eigenvalues can be",
    &[
        Theorem {
            which: Which::Gershgorin,
            name: "Gershgorin's circles",
            says: r"|\lambda - a_{ii}| \le \sum_{j \ne i} |a_{ij}| \quad \text{for some row } i",
            look: "The chart draws a disc for each row of $A$: centred on the row's diagonal entry, as wide as the sizes of its other entries add up to. Every eigenvalue (a dot) lies in a disc. Change an entry off the diagonal and a disc grows or shrinks; discs that stand apart from the rest hold as many eigenvalues as there are discs among them.",
            why: r"Take an eigenvector $x$ and its largest component, $x_i$. Row $i$ of $Ax = \lambda x$ reads $(\lambda - a_{ii})\,x_i = \sum_{j \ne i} a_{ij}\,x_j$, and no $x_j$ is larger in size than $x_i$: so $|\lambda - a_{ii}|$ is at most the sum of the $|a_{ij}|$. The columns give discs too, since $A^\top$ has the same eigenvalues.",
        },
        Theorem {
            which: Which::Ring,
            name: "eigenvalues between the singular values",
            says: r"\sigma_{\min} \le |\lambda| \le \sigma_{\max}",
            look: "The chart draws the circles whose radii are the least and the greatest singular value of $A$. Every eigenvalue lies in the ring between them. For a symmetric matrix the greatest and the least of the eigenvalues, in size, lie on the circles themselves.",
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
)];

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
pub fn needs_v(_: &State) -> bool {
    false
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
    let dots = (EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string());
    match which {
        Which::Gershgorin => {
            let mut key = vec![(THEOREM, "orchid, on the chart: Gershgorin's discs, one for each row (or column)".to_string())];
            if state.discs == 2 {
                key.push((bench::THEOREM_OTHER, "teal: the discs of the columns".to_string()));
            }
            key.push(dots);
            key
        }
        Which::Ring => vec![(THEOREM, "orchid, on the chart: the ring between the circles of the least and the greatest singular value".to_string()), dots],
        Which::Rectangle => vec![(THEOREM, "orchid, on the chart: the rectangle of the symmetric and the skew-symmetric part".to_string()), dots],
    }
}

/// Why the theorem on the picture is so.
pub fn words(state: &State, ui: &mut egui::Ui) {
    if let Some(which) = state.which {
        let theorem = entry(which);
        ui::term(ui, &format!("Why it is so ({}):", theorem.name), theorem.why);
    }
}

/// An eigenvalue as the panel writes it: a real one as a number, one of a pair with
/// its imaginary part.
fn complex((re, im): (f64, f64)) -> String {
    if im == 0.0 {
        format!("${}$", num(re, 3))
    } else {
        format!(r"${} {} {}\,i$", num(re, 3), if im < 0.0 { "-" } else { "+" }, num(im.abs(), 3))
    }
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts3, _v: DVec3) {
    let Some(which) = state.which else { return };
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let s = Spectrum::of3(facts);
            ui::readout(ui, "the eigenvalues", s.eigen.iter().map(|z| complex(*z)).collect::<Vec<_>>().join(", "));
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
                    ui::readout(ui, r"$|\lambda|$", s.eigen.iter().map(|z| format!("${}$", num(z.0.hypot(z.1), 3))).collect::<Vec<_>>().join(", "));
                }
                Which::Rectangle => {
                    ui::readout(ui, "least, greatest eigenvalue of the symmetric part", format!("${}$, ${}$", num(s.sym[0], 3), num(s.sym[1], 3)));
                    ui::readout(ui, "eigenvalues of the skew-symmetric part", format!(r"$0$, $\pm {}\,i$", num(s.skew, 3)));
                }
            }
        }
    }
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let Some(which) = state.which else { return };
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let bound = match which {
                Which::Ring => Bound::Ring,
                Which::Rectangle => Bound::Rectangle,
                Which::Gershgorin => [Bound::Rows, Bound::Columns, Bound::Both][state.discs.min(2)],
            };
            let narrow = f.view_size().x < 700.0;
            // (on a narrow picture with the two spaces one above the other, the chart
            // would hide the half of space after the map it lies over)
            if narrow && cx.split {
                return;
            }
            let Some(rect) = eigen::chart_room(f, cx, Vec2::new(300.0, if narrow { 214.0 } else { 250.0 })) else { return };
            spectrum::draw(f, rect, &Spectrum::of3(&cx.facts), bound, THEOREM, bench::THEOREM_OTHER, EIGEN.mix(pal::WHITE, 0.45));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                let found = crate::headless::mathlint::lint("linmap3", text);
                assert!(found.is_empty(), "{text}: {} finding(s)", found.len());
            }
            // the key has something to say of each
            let state = State { which: Some(t.which), discs: 2 };
            assert!(!key(&state).is_empty());
        }
        assert_eq!(complex((1.5, 0.0)), "$1.500$");
        assert_eq!(complex((1.5, -0.25)), r"$1.500 - 0.250\,i$");
    }
}
