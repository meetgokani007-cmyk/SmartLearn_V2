from smartlearn.evaluation import precision_at_k, recall_at_k, reciprocal_rank


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], ["a", "c"], k=3) == 2 / 3


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "c", "d"], k=3) == 2 / 3


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b", "a"], ["a", "b"]) == 0.5


def test_no_relevant_result():
    assert reciprocal_rank(["x", "y"], ["z"]) == 0.0
