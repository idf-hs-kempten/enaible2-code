from __future__ import annotations

import pytest

from enaible2_train.evaluation import metrics

CLASSES = (3, 12, 41)


class TestClassification:
    def test_perfect_prediction_scores_one_everywhere(self) -> None:
        truth = [3, 3, 12, 41]
        result = metrics.classification(truth, truth, CLASSES)
        assert result.balanced_accuracy == 1.0
        assert result.macro_f1 == 1.0
        assert result.accuracy == 1.0

    def test_balanced_accuracy_is_not_fooled_by_a_large_class(self) -> None:
        truth = [3] * 90 + [12] * 10
        predicted = [3] * 100  # every rare-class instance missed
        result = metrics.classification(truth, predicted, CLASSES)
        assert result.accuracy == pytest.approx(0.90)
        assert result.balanced_accuracy == pytest.approx(0.50)

    def test_per_class_numbers_come_with_their_support(self) -> None:
        truth = [3] * 60 + [12] * 30 + [41] * 10
        result = metrics.classification(truth, list(truth), CLASSES)
        assert result.support == {3: 60, 12: 30, 41: 10}

    def test_a_class_absent_from_the_set_still_belongs_to_the_metric(self) -> None:
        truth = [3, 3, 12]
        result = metrics.classification(truth, list(truth), CLASSES)
        assert result.class_ids == CLASSES
        assert result.support[41] == 0

    def test_an_undeclared_class_raises(self) -> None:
        with pytest.raises(KeyError, match="not in the declared class set"):
            metrics.classification([3, 99], [3, 3], CLASSES)


class TestCoverage:
    def test_a_class_neither_true_nor_predicted_is_simply_excluded(self) -> None:
        truth = [3, 3, 12, 12]
        declared = (3, 12, 41, 55, 66)
        result = metrics.classification(truth, list(truth), declared)
        assert result.balanced_accuracy == pytest.approx(1.0)
        assert result.balanced_accuracy_present == pytest.approx(1.0)
        assert result.classes_with_support == 2

    def test_a_class_predicted_but_never_true_counts_as_zero(self) -> None:
        truth = [3, 3, 12, 12]
        predicted = [3, 41, 12, 55]
        declared = (3, 12, 41, 55, 66)
        result = metrics.classification(truth, predicted, declared)
        assert result.balanced_accuracy == pytest.approx(0.25)
        assert result.balanced_accuracy_present == pytest.approx(0.5)
        assert result.classes_with_support == 2

    def test_full_coverage_makes_the_two_averages_agree(self) -> None:
        truth = [3, 12, 41]
        result = metrics.classification(truth, list(truth), CLASSES)
        assert result.balanced_accuracy == result.balanced_accuracy_present


class TestConfusion:
    def test_pairs_are_ranked_by_count_with_the_share_of_the_true_class(self) -> None:
        truth = [3, 3, 3, 3, 12, 12]
        predicted = [12, 12, 41, 3, 3, 12]
        found = metrics.confusion(truth, predicted, CLASSES)
        assert found.pairs[0][:3] == (3, 12, 2) and found.pairs[0][3] == pytest.approx(0.5)
        assert {pair[:3] for pair in found.pairs} == {(3, 12, 2), (3, 41, 1), (12, 3, 1)}
        assert found.support == {3: 4, 12: 2, 41: 0}

    def test_the_csv_has_one_row_and_column_per_class(self) -> None:
        found = metrics.confusion([3, 12], [3, 41], CLASSES)
        lines = found.to_csv().splitlines()
        assert lines[0] == "true\\predicted,3,12,41"
        assert lines[2] == "12,0,0,1"
