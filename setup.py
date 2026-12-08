from setuptools import setup
from setuptools_rust import Binding, RustExtension

setup(
    rust_extensions=[
        RustExtension(
            "mmops._pyo3",
            "rust/pyo3/mmops-pyo3/Cargo.toml",
            binding=Binding.PyO3,
        ),
    ],
    zip_safe=False,
)