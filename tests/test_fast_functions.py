import numpy as np

import scipy.sparse as sp


from satonafm import _satonafm_fast


def test_in_positives():

    mat = sp.csr_matrix(np.array([[0, 1], [1, 0]])).astype(np.float32)

    assert not _satonafm_fast.__test_in_positives(0, 0, _satonafm_fast.CSRMatrix(mat))
    assert _satonafm_fast.__test_in_positives(0, 1, _satonafm_fast.CSRMatrix(mat))

    assert _satonafm_fast.__test_in_positives(1, 0, _satonafm_fast.CSRMatrix(mat))
    assert not _satonafm_fast.__test_in_positives(1, 1, _satonafm_fast.CSRMatrix(mat))
