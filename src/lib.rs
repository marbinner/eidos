//! eidos: interactive, GPU-rendered explorations of mathematics.

pub mod app;
pub mod background;
pub mod clock;
pub mod frame;
pub mod gfx;
pub mod glossary;
#[cfg(not(target_arch = "wasm32"))]
pub mod headless;
pub mod keep;
pub mod math;
pub mod primer;
pub mod scenes;
pub mod typeset;
pub mod ui;

/// Adapter between the application and eframe (window / browser canvas).
pub struct EframeApp {
    app: app::App,
    /// What the address bar currently says after the `#` (browser only): a scene's
    /// name and, for some scenes, its state.
    linked: String,
    /// A state of the same scene that is not yet in the address, and since when.
    waiting: Option<(String, f64)>,
}

impl EframeApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Result<Self, String> {
        let rs = cc.wgpu_render_state.as_ref().ok_or_else(|| "eidos needs the wgpu renderer (WebGPU or WebGL2)".to_string())?;
        // (the fonts in place before the first frame, so that its formulas are typeset:
        // in the first frame itself they would be shown as written)
        app::apply_style(&cc.egui_ctx);
        // (a visitor is watching: text below what is in sight may be set a frame late)
        ui::defer_unseen_text(true);
        let app = app::App::new(rs.device.clone(), rs.queue.clone(), &rs.adapter, rs.renderer.clone());
        Ok(EframeApp { app, linked: String::new(), waiting: None })
    }

    /// Start on a particular scene (`eidos --scene <id>`).
    pub fn with_scene(mut self, id: &str) -> Self {
        self.app.select(id);
        self
    }

    /// Keep the page address and the picture in step: `.../#hermite_orth` opens that
    /// scene, and switching scenes updates the address, so links can be shared and
    /// Back and Forward walk through the scenes visited. A scene that says what state
    /// it is in ([`scenes::Scene::link`]) has it in the address too, after a `?`: such
    /// a link leads back to that very state. A change of state within a scene
    /// replaces the address (Back still leads to the scene before), and only once
    /// the state has stood still for a moment: browsers allow an address to be
    /// rewritten only so often, and a dragged handle changes the state every frame.
    #[cfg(target_arch = "wasm32")]
    fn sync_link(&mut self, ctx: &egui::Context) {
        let Some(location) = web_sys::window().map(|w| w.location()) else { return };
        let hash = location.hash().unwrap_or_default();
        let named = hash.trim_start_matches('#');
        if named != self.linked {
            // the address changed (first load, a link, or back / forward)
            self.linked = named.to_string();
            self.waiting = None;
            if !named.is_empty() {
                self.app.open_link(named);
            }
        }
        let current = self.app.link();
        if current == self.linked {
            self.waiting = None;
            return;
        }
        let scene_of = |link: &str| link.split('?').next().unwrap_or("").to_string();
        let was = scene_of(&self.linked);
        if was != self.app.current_id() {
            // another scene. An address that named no scene (the bare address, a
            // mistyped one) is replaced, not added to: otherwise Back would lead to
            // it, and from it straight back here, and the visitor could never leave.
            let named_a_scene = self.app.scene_ids().contains(&was.as_str());
            self.linked = current.clone();
            self.waiting = None;
            let _ = if named_a_scene { location.set_hash(&current) } else { location.replace(&format!("#{current}")) };
            return;
        }
        // the same scene in another state: written once it has stood still
        let now = ctx.input(|i| i.time);
        match &self.waiting {
            Some((link, since)) if *link == current => {
                if now - since >= 0.5 {
                    self.linked = current.clone();
                    self.waiting = None;
                    let _ = location.replace(&format!("#{current}"));
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_millis(120));
                }
            }
            _ => {
                self.waiting = Some((current, now));
                ctx.request_repaint_after(std::time::Duration::from_millis(520));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sync_link(&mut self, _: &egui::Context) {
        let _ = (&self.linked, &self.waiting);
    }
}

impl eframe::App for EframeApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.sync_link(ui.ctx());
        self.app.ui(ui);
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.03, 0.035, 0.05, 1.0]
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use wasm_bindgen::prelude::*;

    /// Training speed in this build, as text (called by `tools/wasm-bench.mjs`).
    #[wasm_bindgen]
    pub fn bench_training() -> String {
        crate::scenes::training_benchmark()
    }

    /// The frame timings of the running program, as JSON (called by `tools/webshot.mjs
    /// --stats`; empty the first time it is asked).
    #[wasm_bindgen]
    pub fn stats() -> String {
        crate::app::stats()
    }

    #[wasm_bindgen(start)]
    pub fn start() {
        // In a Web Worker there is no page to draw on: the same program is loaded
        // there to do background work, and `worker_start` takes over.
        if web_sys::window().is_none() {
            return;
        }
        eframe::WebLogger::init(log::LevelFilter::Info).ok();
        wasm_bindgen_futures::spawn_local(async {
            let document = web_sys::window().expect("no window").document().expect("no document");
            let canvas = document
                .get_element_by_id("eidos")
                .expect("missing <canvas id=\"eidos\">")
                .dyn_into::<web_sys::HtmlCanvasElement>()
                .expect("#eidos is not a canvas");
            let result = eframe::WebRunner::new()
                .start(
                    canvas,
                    eframe::WebOptions::default(),
                    Box::new(|cc| match crate::EframeApp::new(cc) {
                        Ok(app) => Ok(Box::new(app) as Box<dyn eframe::App>),
                        Err(e) => Err(e.into()),
                    }),
                )
                .await;
            if let Some(el) = document.get_element_by_id("loading") {
                match result {
                    Ok(()) => el.remove(),
                    Err(e) => el.set_inner_html(&format!("<p>eidos could not start.</p><p>{e:?}</p><p>It needs a browser with WebGPU or WebGL2.</p>")),
                }
            }
        });
    }
}
