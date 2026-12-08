"""Counts: the two native forms give the same mapping and the same array views."""

import json

import numpy as np
import pytest

from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.runners import Counts

BITS = np.array([[0, 1, 1], [1, 0, 0], [1, 1, 1]], dtype=np.uint8)
OCC = np.array([5, 2, 9])
DICT = {"011": 5, "100": 2, "111": 9}


@pytest.mark.parametrize("counts", [Counts(DICT), Counts(bits=BITS, occ=OCC)], ids=["dict", "bits"])
def test_both_forms_same_views(counts):
    assert list(counts.items()) == list(DICT.items())  # same order
    assert counts == DICT and DICT == counts
    assert len(counts) == 3 and counts["100"] == 2 and "111" in counts and "000" not in counts
    np.testing.assert_array_equal(counts.bits, BITS)
    np.testing.assert_array_equal(counts.occ, OCC)
    assert counts.to_dict() == DICT and type(counts.to_dict()) is dict


def test_bits_form_builds_no_strings_for_len_bits_occ():
    counts = Counts(bits=BITS, occ=OCC)
    assert len(counts) == 3 and counts.bits is BITS and counts.occ is OCC
    assert counts._dict is None


def test_empty():
    for counts in (Counts(), Counts({}), Counts(bits=np.zeros((0, 3), np.uint8), occ=np.zeros(0))):
        assert len(counts) == 0 and counts == {} and counts.to_dict() == {}


def test_read_only_and_invalid_arguments():
    counts = Counts(DICT)
    with pytest.raises(TypeError):
        counts["011"] = 1
    with pytest.raises(ValueError):
        Counts(bits=BITS)
    with pytest.raises(ValueError):
        Counts(DICT, bits=BITS, occ=OCC)
    with pytest.raises(ValueError):
        Counts(bits=BITS, occ=OCC[:2])


def test_results_keep_plain_dicts():
    counts = Counts(bits=BITS, occ=OCC)
    res = OptimizationResult("011", 1.0, counts, histories={"counts_history": [counts]})
    assert type(res.final_counts) is dict and type(res.histories["counts_history"][0]) is dict
    assert json.loads(json.dumps(res.final_counts)) == DICT
