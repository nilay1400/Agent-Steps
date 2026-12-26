# Coding agent report

Status: **failed**

## Request

Check reference tests

## Changes

No source changes.

## Agent summary (model-generated)

No final model summary.

## Independent verification

Exit code: 1

Steps: 0; tool calls: 0; reported tokens: 0

Error: none

~~~text
..F                                                                      [100%]
Reference checks: 2 passed; 0 skipped/xfail (must be zero).

=================================== FAILURES ===================================
____________________________ test_mean_known_values ____________________________

    def test_mean_known_values():
>       assert mean([1, 2, 3]) == 2
E       assert 3.0 == 2
E        +  where 3.0 = mean([1, 2, 3])

/reference/test_stats.py:13: AssertionError
=========================== short test summary info ============================
FAILED ../reference/test_stats.py::test_mean_known_values - assert 3.0 == 2
1 failed, 2 passed in 0.04s

~~~
