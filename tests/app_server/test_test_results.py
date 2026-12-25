from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from vibe.app_server._test_results import (
    MAX_STORED_LINE_CHARS,
    MAX_STORED_RESULT_LINES,
    ResultFormat,
    TestResults,
    parse_test_results,
)


def test_empty_and_unknown_output_are_all_false() -> None:
    assert parse_test_results("") == TestResults()
    assert parse_test_results("   \n\n") == TestResults()
    assert parse_test_results("Build succeeded\nAll artifacts ready\n") == TestResults()


def test_result_is_frozen_with_all_false_defaults() -> None:
    result = parse_test_results("3 passed in 0.01s")

    field_name = "ran"
    with pytest.raises(FrozenInstanceError):
        setattr(result, field_name, False)
    assert TestResults() == TestResults((), (), False, False, False)


def test_pytest_verbose_lines() -> None:
    result = parse_test_results(
        "tests/test_add.py::test_add PASSED [ 33%]\n"
        "tests/test_add.py::test_sub PASSED [ 66%]\n"
        "tests/test_add.py::test_later SKIPPED [ 99%]\n"
        "tests/test_add.py::test_bad FAILED [100%]\n"
    )

    assert result.passed == (
        "tests/test_add.py::test_add PASSED [ 33%]",
        "tests/test_add.py::test_sub PASSED [ 66%]",
    )
    assert result.skipped == ("tests/test_add.py::test_later SKIPPED [ 99%]",)
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_pytest_short_summary_lines() -> None:
    result = parse_test_results(
        "PASSED tests/test_add.py::test_add\n"
        "SKIPPED [1] tests/test_add.py::test_later: later\n"
        "FAILED tests/test_add.py::test_bad - assert 1 == 2\n"
    )

    assert result.passed == ("PASSED tests/test_add.py::test_add",)
    assert result.skipped == ("SKIPPED [1] tests/test_add.py::test_later: later",)
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_pytest_summary_totals_without_individual_lines() -> None:
    result = parse_test_results("....s\n==== 3 passed, 1 skipped in 0.12s ====\n")

    assert result.passed == ()
    assert result.skipped == ()
    assert result.failed is False
    assert result.ran is True
    assert result.empty is False


def test_pytest_summary_failed_and_errors() -> None:
    failed = parse_test_results("1 failed, 2 passed in 0.03s\n")
    assert failed.failed is True
    assert failed.ran is True
    assert failed.empty is False

    errors = parse_test_results("2 errors in 0.01s\n")
    assert errors.failed is True
    assert errors.ran is False
    assert errors.empty is False
    assert errors.passed == ()


def test_pytest_no_tests_ran_is_empty() -> None:
    result = parse_test_results("===== no tests ran in 0.01s =====\n")

    assert result == TestResults((), (), False, True, False)


def test_pytest_skipped_only_summary_is_empty() -> None:
    result = parse_test_results("===== 2 skipped in 0.01s =====\n")

    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_pytest_deselected_only_is_empty() -> None:
    result = parse_test_results("===== 3 deselected in 0.01s =====\n")

    assert result.empty is True
    assert result.ran is False


def test_pytest_xfail_is_executed_but_not_passed_or_failed() -> None:
    result = parse_test_results(
        "tests/test_a.py::test_known_bug XFAIL [100%]\n1 xfailed in 0.01s\n"
    )

    assert result.passed == ()
    assert result.skipped == ()
    assert result.failed is False
    assert result.ran is False
    assert result.empty is False


def test_unittest_verbose_lines() -> None:
    result = parse_test_results(
        "test_add (tests.test_add.TestAdd.test_add) ... ok\n"
        "test_later (tests.test_add.TestAdd.test_later) ... skipped 'later'\n"
        "test_bad (tests.test_add.TestAdd.test_bad) ... FAIL\n"
        "test_err (tests.test_add.TestAdd.test_err) ... ERROR\n"
    )

    assert result.passed == ("test_add (tests.test_add.TestAdd.test_add) ... ok",)
    assert result.skipped == (
        "test_later (tests.test_add.TestAdd.test_later) ... skipped 'later'",
    )
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_unittest_totals_infer_passed() -> None:
    result = parse_test_results(
        "----------------------------------------------------------------------\n"
        "Ran 3 tests in 0.001s\n\nOK\n"
    )

    assert result.passed == ()
    assert result.ran is True
    assert result.failed is False
    assert result.empty is False


def test_unittest_failed_totals_infer_passed() -> None:
    result = parse_test_results(
        "Ran 4 tests in 0.002s\n\nFAILED (failures=1, skipped=1)\n"
    )

    assert result.ran is True
    assert result.failed is True
    assert result.empty is False


def test_unittest_zero_tests_is_empty() -> None:
    result = parse_test_results("Ran 0 tests in 0.000s\n\nOK\n")

    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_unittest_skipped_only_is_empty() -> None:
    result = parse_test_results("Ran 2 tests in 0.000s\n\nOK (skipped=2)\n")

    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_unittest_expected_failure_is_executed_only() -> None:
    result = parse_test_results(
        "test_known (tests.test_a.TestA.test_known) ... expected failure\n"
        "Ran 1 test in 0.000s\n\nOK (expected failures=1)\n"
    )

    assert result.passed == ()
    assert result.skipped == ()
    assert result.failed is False
    assert result.ran is False
    assert result.empty is False


def test_cargo_lines_and_summary() -> None:
    result = parse_test_results(
        "running 3 tests\n"
        "test tests::test_add ... ok\n"
        "test tests::test_sub ... ok\n"
        "test tests::test_later ... ignored\n"
        "\n"
        "test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; "
        "0 filtered out; finished in 0.00s\n"
    )

    assert result.passed == (
        "test tests::test_add ... ok",
        "test tests::test_sub ... ok",
    )
    assert result.skipped == ("test tests::test_later ... ignored",)
    assert result.failed is False
    assert result.ran is True
    assert result.empty is False


def test_cargo_failed_line_and_summary() -> None:
    result = parse_test_results(
        "running 2 tests\n"
        "test tests::test_add ... ok\n"
        "test tests::test_bad ... FAILED\n"
        "\n"
        "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.01s\n"
    )

    assert result.passed == ("test tests::test_add ... ok",)
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_cargo_doc_test_line_is_a_passed_line() -> None:
    result = parse_test_results("test src/lib.rs - add_one (line 3) ... ok\n")

    assert result.passed == ("test src/lib.rs - add_one (line 3) ... ok",)
    assert result.ran is True


def test_cargo_zero_doc_tests_plus_positive_suite_is_not_empty() -> None:
    result = parse_test_results(
        "running 1 test\n"
        "test tests::test_add ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.00s\n"
        "\n"
        "     Doc-tests crate\n"
        "\n"
        "running 0 tests\n"
        "\n"
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.00s\n"
    )

    assert result.ran is True
    assert result.empty is False
    assert result.failed is False


def test_cargo_all_zero_suites_is_empty() -> None:
    result = parse_test_results(
        "running 0 tests\n"
        "\n"
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.00s\n"
    )

    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_cargo_ignored_only_is_empty() -> None:
    result = parse_test_results(
        "running 2 tests\n"
        "test tests::test_a ... ignored\n"
        "test tests::test_b ... ignored\n"
        "\n"
        "test result: ok. 0 passed; 0 failed; 2 ignored; 0 measured; "
        "0 filtered out; finished in 0.00s\n"
    )

    assert result.skipped == (
        "test tests::test_a ... ignored",
        "test tests::test_b ... ignored",
    )
    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_tap_mixed_results_and_counts() -> None:
    result = parse_test_results(
        "TAP version 13\n"
        "# Subtest: add\n"
        "ok 1 - adds numbers\n"
        "ok 2 - later # SKIP not yet\n"
        "not ok 3 - known bug # TODO fix later\n"
        "not ok 4 - breaks\n"
        "1..4\n"
        "# tests 4\n"
        "# pass 1\n"
        "# fail 1\n"
        "# skipped 1\n"
        "# todo 1\n"
    )

    assert result.passed == ("ok 1 - adds numbers",)
    assert result.skipped == (
        "ok 2 - later # SKIP not yet",
        "not ok 3 - known bug # TODO fix later",
    )
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_tap_lowercase_skip_directive_is_skipped_only() -> None:
    result = parse_test_results("ok 1 - later # skip reason\n")

    assert result.passed == ()
    assert result.skipped == ("ok 1 - later # skip reason",)
    assert result.empty is True
    assert result.ran is False


def test_tap_counts_only_drive_ran() -> None:
    result = parse_test_results(
        "1..2\n# tests 2\n# pass 2\n# fail 0\n# skipped 0\n# todo 0\n"
    )

    assert result.passed == ()
    assert result.ran is True
    assert result.failed is False
    assert result.empty is False


def test_tap_zero_is_empty() -> None:
    result = parse_test_results(
        "TAP version 13\n1..0\n# tests 0\n# pass 0\n# fail 0\n"
        "# cancelled 0\n# skipped 0\n# todo 0\n"
    )

    assert result.empty is True
    assert result.ran is False
    assert result.failed is False
    assert parse_test_results("1..0\n").empty is True


def test_jest_verbose_lines() -> None:
    result = parse_test_results(
        " PASS  src/add.test.ts\n"
        "  ✓ adds (2 ms)\n"
        "  ○ later todo\n"
        "  ✕ breaks (5 ms)\n"
        "\n"
        "Test Suites: 1 failed, 1 total\n"
        "Tests:       1 failed, 1 skipped, 1 passed, 3 total\n"
    )

    assert result.passed == ("✓ adds (2 ms)",)
    assert result.skipped == ("○ later todo",)
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_jest_summary_only_drives_ran() -> None:
    result = parse_test_results(
        "Test Suites: 1 passed, 1 total\n"
        "Tests:       2 passed, 1 skipped, 3 total\n"
        "Snapshots:   0 total\n"
        "Time:        1.23 s\n"
    )

    assert result.passed == ()
    assert result.skipped == ()
    assert result.ran is True
    assert result.failed is False
    assert result.empty is False


def test_jest_skipped_only_and_no_tests_found_are_empty() -> None:
    skipped = parse_test_results("Tests:       2 skipped, 2 total\n")
    assert skipped.empty is True
    assert skipped.ran is False

    none_found = parse_test_results("No tests found, exiting with code 1\n")
    assert none_found.empty is True
    assert none_found.failed is False
    assert none_found.ran is False


def test_vitest_file_line_is_suite_evidence_not_a_passed_line() -> None:
    result = parse_test_results(
        " ✓ tests/add.test.ts (2 tests) 4ms\n"
        "\n"
        " Test Files  1 passed (1)\n"
        "      Tests  2 passed (2)\n"
        "   Start at  10:00:00\n"
        "   Duration  120ms\n"
    )

    assert result.passed == ()
    assert result.ran is True
    assert result.failed is False
    assert result.empty is False


def test_vitest_verbose_lines() -> None:
    result = parse_test_results(" ✓ adds numbers 1ms\n × breaks 3ms\n ↓ later test\n")

    assert result.passed == ("✓ adds numbers 1ms",)
    assert result.skipped == ("↓ later test",)
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_vitest_failed_file_line_counts() -> None:
    result = parse_test_results(
        " × tests/bad.test.ts (2 tests | 1 failed) 9ms\n"
        " Test Files  1 failed (1)\n"
        "      Tests  1 failed | 1 passed (2)\n"
    )

    assert result.passed == ()
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_vitest_skipped_only_is_empty() -> None:
    result = parse_test_results(
        " ↓ tests/later.test.ts (2 tests)\n"
        " Test Files  1 skipped (1)\n"
        "      Tests  2 skipped (2)\n"
    )

    assert result.passed == ()
    assert result.skipped == ()
    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_go_verbose_lines() -> None:
    result = parse_test_results(
        "=== RUN   TestAdd\n"
        "--- PASS: TestAdd (0.00s)\n"
        "=== RUN   TestAdd/sub\n"
        "    --- PASS: TestAdd/sub (0.00s)\n"
        "=== RUN   TestLater\n"
        "--- SKIP: TestLater (0.00s)\n"
        "=== RUN   TestBad\n"
        "--- FAIL: TestBad (0.01s)\n"
        "FAIL\n"
        "FAIL\tgithub.com/example/pkg\t0.123s\n"
        "FAIL\n"
    )

    assert result.passed == (
        "--- PASS: TestAdd (0.00s)",
        "--- PASS: TestAdd/sub (0.00s)",
    )
    assert result.skipped == ("--- SKIP: TestLater (0.00s)",)
    assert result.failed is True
    assert result.ran is True
    assert result.empty is False


def test_go_package_ok_is_weak_passed_evidence() -> None:
    result = parse_test_results("ok  \tgithub.com/example/pkg\t0.123s\n")

    assert result.passed == ()
    assert result.ran is True
    assert result.failed is False
    assert result.empty is False


def test_go_package_fail_only() -> None:
    result = parse_test_results("FAIL\tgithub.com/example/pkg\t0.123s\nFAIL\n")

    assert result.passed == ()
    assert result.failed is True
    assert result.ran is False
    assert result.empty is False


def test_go_no_tests_to_run_is_empty() -> None:
    result = parse_test_results(
        "testing: warning: no tests to run\n"
        "PASS\n"
        "ok  \tgithub.com/example/pkg\t0.001s\n"
    )

    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_go_no_test_files_plus_passing_package_is_not_empty() -> None:
    result = parse_test_results(
        "?   \tgithub.com/example/no-tests\t[no test files]\n"
        "ok  \tgithub.com/example/pkg\t0.001s\n"
    )

    assert result.empty is False
    assert result.ran is True
    assert result.failed is False


def test_go_skipped_only_is_empty() -> None:
    result = parse_test_results(
        "=== RUN   TestLater\n"
        "--- SKIP: TestLater (0.00s)\n"
        "PASS\n"
        "ok  \tgithub.com/example/pkg\t0.001s\n"
    )

    assert result.skipped == ("--- SKIP: TestLater (0.00s)",)
    assert result.empty is True
    assert result.ran is False
    assert result.failed is False


def test_scans_across_a_long_output() -> None:
    filler = [f"compiling module {index}" for index in range(20_000)]
    output = "\n".join([
        *filler,
        "tests/test_a.py::test_add PASSED",
        "1 failed in 0.01s",
        "",
    ])

    result = parse_test_results(output)

    assert result.passed == ("tests/test_a.py::test_add PASSED",)
    assert result.failed is True
    assert result.ran is True


def test_storage_is_bounded_but_scanning_continues() -> None:
    lines = [
        f"tests/test_a.py::test_{index} PASSED"
        for index in range(MAX_STORED_RESULT_LINES + 5)
    ]
    result = parse_test_results("\n".join(lines) + "\n1 failed in 0.01s\n")

    assert len(result.passed) == MAX_STORED_RESULT_LINES
    assert result.passed[0] == lines[0]
    assert result.failed is True
    assert result.ran is True


def test_overlong_line_is_not_stored_but_counts_as_ran() -> None:
    line = "--- PASS: Test" + "x" * MAX_STORED_LINE_CHARS + " (0.00s)"

    result = parse_test_results(line)

    assert result.passed == ()
    assert result.ran is True


def test_ansi_codes_are_stripped_from_stored_lines() -> None:
    result = parse_test_results(
        "\x1b[32mtests/test_a.py::test_add PASSED\x1b[0m\n"
        "\x1b[31mtests/test_a.py::test_bad FAILED\x1b[0m\n"
    )

    assert result.passed == ("tests/test_a.py::test_add PASSED",)
    assert result.failed is True


def test_duplicate_passing_lines_are_kept_in_order() -> None:
    line = "test_add (tests.test_a.TestAdd.test_add) ... ok"

    result = parse_test_results(f"{line}\n{line}\n")

    assert result.passed == (line, line)


def test_playwright_summary_lines() -> None:
    result = parse_test_results("  4 passed, 1 skipped (3.4s)\n")

    assert result.ran is True
    assert result.failed is False
    assert result.empty is False
    assert result.passed_formats == frozenset({ResultFormat.PLAYWRIGHT})


def test_playwright_failed_and_timed_out_lines() -> None:
    failed = parse_test_results("1 failed, 1 passed (1.2s)\n")
    assert failed.failed is True
    assert failed.ran is True

    timed_out = parse_test_results("1 timed out (30.0s)\n1 passed (31.2s)\n")
    assert timed_out.failed is True


def test_playwright_zero_passed_and_skipped_only_are_empty() -> None:
    zero = parse_test_results("0 passed (0.1s)\n")
    assert zero.empty is True
    assert zero.ran is False
    assert zero.passed_formats == frozenset()

    skipped = parse_test_results("2 skipped (0.2s)\n")
    assert skipped.empty is True
    assert skipped.ran is False


def test_playwright_flaky_alone_never_passes() -> None:
    result = parse_test_results("1 flaky (2.0s)\n")

    assert result.ran is False
    assert result.failed is False
    assert result.empty is False
    assert result.passed_formats == frozenset()


def test_mocha_summary_lines() -> None:
    result = parse_test_results("  2 passing (1.5s)\n  1 pending\n")

    assert result.ran is True
    assert result.failed is False
    assert result.empty is False
    assert result.passed_formats == frozenset({ResultFormat.MOCHA})

    failing = parse_test_results("  1 passing (1.5s)\n  1 failing\n")
    assert failing.failed is True


def test_passed_formats_attribute_each_runner_family() -> None:
    assert parse_test_results("1 passed in 0.02s\n").passed_formats == frozenset({
        ResultFormat.PYTEST
    })
    assert parse_test_results(
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
    ).passed_formats == frozenset({ResultFormat.CARGO})
    assert parse_test_results("--- PASS: TestFlow (0.00s)\n").passed_formats == (
        frozenset({ResultFormat.GO})
    )
    assert parse_test_results("ok 1 - flow\n").passed_formats == frozenset({
        ResultFormat.TAP
    })
    assert parse_test_results(
        "test_a (tests.test_a) ... ok\nRan 1 test\nOK\n"
    ).passed_formats == frozenset({ResultFormat.UNITTEST})
    assert parse_test_results("Tests:       2 passed, 2 total\n").passed_formats == (
        frozenset({ResultFormat.JEST})
    )
    assert parse_test_results("Tests  4 passed (4)\n").passed_formats == frozenset({
        ResultFormat.VITEST
    })


def test_skipped_only_and_zero_runs_have_no_passed_formats() -> None:
    for output in (
        "1 skipped in 0.02s\n",
        "no tests ran in 0.01s\n",
        "collected 0 items\n",
        "--- SKIP: TestFlow (0.00s)\nPASS\nok  \tpkg\t0.001s\n",
        "testing: warning: no tests to run\nPASS\nok  \tpkg\t0.001s\n",
        "1..0\n# tests 0\n# pass 0\n# fail 0\n",
        "test result: ok. 0 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out\n",
    ):
        result = parse_test_results(output)
        assert result.passed_formats == frozenset(), output
        assert result.ran is False, output


def test_pytest_xdist_and_failure_like_param_ids_parse_as_passed() -> None:
    output = "\n".join([
        "[gw0] [ 50%] PASSED tests/test_a.py::test_case[1 failed, 1 passed in 0.12s]",
        "tests/test_a.py::test_case[test result: FAILED. 1 passed] PASSED [100%]",
        "2 passed in 0.10s",
    ])
    result = parse_test_results(output)
    assert result.ran is True
    assert result.failed is False
    assert result.empty is False
    assert len(result.passed) == 2


def test_cargo_short_failed_summary_is_recognized_as_failed() -> None:
    result = parse_test_results(
        "test_atomic ... ok\ntest result: FAILED. 1 passed; 1 failed\n"
    )
    assert result.failed is True
