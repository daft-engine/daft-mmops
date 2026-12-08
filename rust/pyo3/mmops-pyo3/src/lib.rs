//! PyO3 smoke module: verifies the `mmops._pyo3` extension builds, packages,
//! and imports from Python.
//!
//! This is a framework-landing "hello-world" smoke and contains **no business
//! operators**. Operator integration is planned as a later, separate stage
//! after framework landing (see the landing plan document).

use pyo3::prelude::*;

/// Smoke function: returns a recognizable string to confirm the extension is
/// loaded and Python <-> Rust argument marshalling works.
#[pyfunction]
fn hello(name: &str) -> String {
    format!("hello from mmops pyo3, {name}")
}

#[pymodule]
fn _pyo3(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    Ok(())
}