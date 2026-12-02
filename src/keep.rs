//! What is remembered between visits: a few choices of the visitor's own about how
//! the site is laid out (which parts of a panel are folded away). In the browser they
//! are kept in the page's local storage, on the visitor's own machine and nowhere
//! else; a browser that refuses (private browsing) simply forgets them. Natively they
//! last as long as the program runs.

/// What was kept under `key`, if anything.
pub fn get(key: &str) -> Option<String> {
    store::get(key)
}

/// Keep `value` under `key`.
pub fn set(key: &str, value: &str) {
    store::set(key, value);
}

#[cfg(target_arch = "wasm32")]
mod store {
    fn storage() -> Option<web_sys::Storage> {
        web_sys::window()?.local_storage().ok()?
    }

    pub fn get(key: &str) -> Option<String> {
        storage()?.get_item(&format!("eidos.{key}")).ok()?
    }

    pub fn set(key: &str, value: &str) {
        if let Some(storage) = storage() {
            let _ = storage.set_item(&format!("eidos.{key}"), value);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod store {
    use std::cell::RefCell;
    use std::collections::HashMap;

    thread_local! {
        static KEPT: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
    }

    pub fn get(key: &str) -> Option<String> {
        KEPT.with(|k| k.borrow().get(key).cloned())
    }

    pub fn set(key: &str, value: &str) {
        KEPT.with(|k| k.borrow_mut().insert(key.to_string(), value.to_string()));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn what_is_kept_is_given_back() {
        assert_eq!(super::get("a test's key"), None);
        super::set("a test's key", "closed");
        assert_eq!(super::get("a test's key").as_deref(), Some("closed"));
        super::set("a test's key", "open");
        assert_eq!(super::get("a test's key").as_deref(), Some("open"));
    }
}
