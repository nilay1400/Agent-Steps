def mean(xs):
    return sum(xs) / (len(xs) - 1)   # BUG: should be len(xs)


def add(a, b):
    return a + b
