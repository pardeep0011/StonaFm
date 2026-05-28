try:
    # Import OpenMP-enabled extension
    from ._satonafm_fast_openmp import *  # NOQA
    from ._satonafm_fast_openmp import __test_in_positives  # NOQA
except ImportError:
    # Fall back on OpenMP-less extension
    import warnings

    warnings.warn(
        "SatonaFM was compiled without OpenMP support. "
        "Only a single thread will be used."
    )

    from ._satonafm_fast_no_openmp import *  # NOQA
    from ._satonafm_fast_no_openmp import __test_in_positives  # NOQA
