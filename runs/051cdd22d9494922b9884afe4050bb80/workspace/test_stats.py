from stats import mean, add


def test_import():
    assert callable(mean)


def test_add():
    assert add(2, 3) == 5


def test_mean_known_values():
    assert mean([1, 2, 3]) == 2
    assert mean([1, 2, 3, 4]) == 2.5
