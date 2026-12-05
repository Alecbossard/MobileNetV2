from preprod.pilot import review_summary, rule_scores


def test_color_rule_recognizes_aliases_and_requires_one_color_per_source():
    cases = [
        {"title": "Navy rug", "attributes": {"color": "blue"}},
        {"title": "Navy rug", "attributes": {"color": "gray"}},
        {"title": "Blue and red rug", "attributes": {"color": "gray"}},
        {"title": "Wooden chair", "attributes": {"color": "brown"}},
        {"title": "Blue rug", "attributes": {}},
    ]
    assert rule_scores(cases) == [0.0, 1.0, 0.0, 0.0, 0.0]


def test_annotation_bounds_respect_unknowns_inside_and_outside_review_queue():
    result = review_summary({"hit", "possible_hit", "false_positive"},
                            {"hit", "miss"}, {"possible_hit", "possible_miss"})
    assert result["known_hits"] == result["queue_indeterminate_or_unreviewed"] == 1
    assert result["precision_known_lower"] == result["recall_possible_lower"] == 1 / 3
    assert result["precision_possible_upper"] == result["recall_possible_upper"] == 2 / 3
    assert result["recall_known"] == 1 / 2


def test_annotation_recall_remains_undefined_if_no_positive_is_known():
    result = review_summary({"possible_hit"}, set(), {"possible_hit"})
    assert result["recall_known"] is None
    assert result["recall_possible_upper"] == 1.0
