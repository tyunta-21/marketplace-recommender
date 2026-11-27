import numpy as np
import pandas as pd

from src.evaluate import i2i_truth, ndcg_recall, u2i_truth


def test_ndcg_perfect_and_zero():
    rel = {1: {10: 4, 11: 1}}
    assert ndcg_recall({1: [10, 11]}, rel)[0] == 1.0
    assert ndcg_recall({1: [99, 98]}, rel) == (0.0, 0.0)


def test_ndcg_graded_order_matters():
    rel = {1: {10: 4, 11: 1}}
    good = ndcg_recall({1: [10, 11]}, rel)[0]
    bad = ndcg_recall({1: [11, 10]}, rel)[0]
    assert bad < good
    # manual: gains 15 and 1
    ideal = 15 + 1 / np.log2(3)
    assert abs(bad - (1 + 15 / np.log2(3)) / ideal) < 1e-9


def test_truth_excludes_seen_and_takes_max_weight():
    w = {"view": 1, "wishlist": 2, "add_to_cart": 3, "purchase": 4}
    train = pd.DataFrame(dict(user_id=[1], product_id=[5]))
    test = pd.DataFrame(dict(user_id=[1, 1, 1], product_id=[5, 6, 6],
                             event_type=["purchase", "view", "add_to_cart"]))
    assert u2i_truth(train, test, w) == {1: {6: 3}}


def test_i2i_truth_same_session_without_self():
    test = pd.DataFrame(dict(session_id=[1, 1, 2], product_id=[5, 6, 5]))
    assert i2i_truth(test) == {5: {6: 1}, 6: {5: 1}}
