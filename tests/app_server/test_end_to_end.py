from __future__ import annotations

import pytest

from vibe.app_server._end_to_end import is_flow_command, verifies_flow


@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("pytest tests/e2e/test_flow.py -q", "1 passed in 0.02s"),
        (
            "uv run pytest tests/integration/test_checkout.py -q",
            "2 passed, 1 skipped in 0.45s",
        ),
        (
            "poetry run pytest tests/app_server/backend_contract/test_api.py",
            "===== 3 passed in 1.12s =====",
        ),
        ("python3 -m pytest -m e2e -q", "\x1b[32m1 passed in 0.08s\x1b[0m"),
        ("pytest -k contract -q", "1 passed, 2 deselected in 0.05s"),
        (
            "pytest tests/e2e/test_flow.py -v",
            "tests/e2e/test_flow.py::test_login_flow PASSED [100%]",
        ),
        (
            "pytest tests/e2e/test_flow.py -vv",
            (
                "tests/e2e/test_flow.py::TestCheckout::test_flow[card payment] PASSED [ 50%]\n"
                "tests/e2e/test_flow.py::TestCheckout::test_refund PASSED [100%]"
            ),
        ),
        ("npm run test:e2e", "1 passed (1.2s)"),
        ("pnpm run test:integration", "3 passed (450ms)"),
        ("yarn test:contract", "Tests:       2 passed, 2 total"),
        ("bun run test:e2e", "Tests  4 passed (4)"),
        ("npm run e2e:smoke", "  2 passing (1.5s)"),
        ("npx playwright test", "1 passed (1.2s)"),
        ("playwright test tests/checkout.spec.ts", "4 passed, 1 skipped (3.4s)"),
        ("pnpm exec playwright test", "2 passed (800ms)"),
        ("yarn playwright test", "1 passed (1.2m)"),
        (
            "cargo test --test e2e_flow",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s",
        ),
        (
            "cargo test -p client-e2e --test=checkout_flow -- --nocapture",
            "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out",
        ),
    ],
)
def test_verifies_flow_accepts_explicit_passing_e2e_evidence(
    command: str, output: str
) -> None:
    assert verifies_flow(command, output) is True


@pytest.mark.parametrize(
    ("command", "output"),
    [
        # General test suites without an explicit E2E/integration/contract scenario
        ("pytest", "10 passed in 0.50s"),
        ("pytest -q", "1 passed in 0.02s"),
        (
            "pytest tests/ -v",
            "tests/e2e/test_flow.py::test_flow PASSED [100%]\n1 passed in 0.02s",
        ),
        ("npm test", "1 passed (1.2s)"),
        ("npm run test", "1 passed (1.2s)"),
        (
            "cargo test",
            "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s",
        ),
        (
            "cargo test --tests",
            "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        # Unit test paths and scripts
        ("pytest tests/unit/test_flow.py -q", "1 passed in 0.02s"),
        ("pytest tests/unit/test_e2e_helper.py -q", "1 passed in 0.02s"),
        ("pytest -v -k e2e", "tests/unit/test_e2e_helper.py::test_e2e PASSED [100%]"),
        ("npm run test:unit", "1 passed (1.2s)"),
        ("npx playwright test tests/unit/helper.spec.ts", "1 passed (1.2s)"),
        (
            "cargo test --lib",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        (
            "cargo test --test unit_helpers",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        # Negated or non-target flags containing e2e
        ('pytest -m "not e2e" -q', "3 passed in 0.10s"),
        ('pytest -k "not contract" -q', "3 passed in 0.10s"),
        ("pytest --junitxml=e2e.xml tests/test_math.py -q", "1 passed in 0.02s"),
        ("pytest --ignore=tests/e2e tests/test_math.py -q", "1 passed in 0.02s"),
        # Lint, build, typecheck, and dry-run commands
        ("ruff check tests/e2e/test_flow.py", "1 passed in 0.02s"),
        ("pyright tests/e2e/test_flow.py", "1 passed in 0.02s"),
        ("npm run build:e2e", "1 passed (1.2s)"),
        ("npm run lint:e2e", "1 passed (1.2s)"),
        (
            "cargo build --test e2e_flow",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        (
            "cargo check --test e2e_flow",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        ("pytest tests/e2e/test_flow.py --collect-only", "1 passed in 0.02s"),
        ("pytest tests/e2e/test_flow.py --co", "1 passed in 0.02s"),
        ("npx playwright test --list", "1 passed (1.2s)"),
        (
            "cargo test --test e2e_flow --no-run",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        (
            "cargo test --test '*'",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        # Skipped, empty, or zero-passed results
        ("pytest tests/e2e/test_flow.py -q", "1 skipped in 0.02s"),
        ("pytest tests/e2e/test_flow.py -q", "0 passed, 2 skipped in 0.02s"),
        ("pytest tests/e2e/test_flow.py -q", "no tests ran in 0.01s"),
        ("pytest tests/e2e/test_flow.py -q", "collected 0 items"),
        (
            "pytest tests/e2e/test_flow.py -v",
            "tests/e2e/test_flow.py::test_flow SKIPPED [100%]",
        ),
        ("npm run test:e2e", "0 passed (0.1s)"),
        ("npx playwright test", "2 skipped (0.2s)"),
        (
            "cargo test --test e2e_flow",
            "test result: ok. 0 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s",
        ),
        # Failures and errors
        ("pytest tests/e2e/test_flow.py -q", "1 failed, 1 passed in 0.12s"),
        ("pytest tests/e2e/test_flow.py -q", "1 passed, 1 error in 0.12s"),
        (
            "pytest tests/e2e/test_flow.py -v",
            (
                "tests/e2e/test_flow.py::test_ok PASSED [ 50%]\n"
                "tests/e2e/test_flow.py::test_bad FAILED [100%]"
            ),
        ),
        (
            "pytest tests/e2e/test_flow.py -v",
            (
                "tests/e2e/test_flow.py::test_ok PASSED [ 50%]\n"
                "tests/e2e/test_flow.py::test_bad ERROR [100%]"
            ),
        ),
        ("npm run test:e2e", "1 failed, 1 passed (1.2s)"),
        ("npx playwright test", "1 timed out (30.0s)\n1 passed (31.2s)"),
        (
            "cargo test --test e2e_flow",
            "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s",
        ),
        # Echo, shell chaining, and spoofing
        ('echo "pytest tests/e2e/test_flow.py -q"', "1 passed in 0.02s"),
        ("printf '1 passed in 0.02s\\n'", "1 passed in 0.02s"),
        (
            'pytest tests/e2e/test_flow.py -q; echo "1 passed in 0.02s"',
            "1 passed in 0.02s",
        ),
        ("pytest tests/e2e/test_flow.py -q || true", "1 passed in 0.02s"),
        ("pytest tests/e2e/test_flow.py -q && echo ok", "1 passed in 0.02s"),
        ("python -c 'print(\"1 passed in 0.02s\")'", "1 passed in 0.02s"),
        # Output without structured evidence or mismatched runner output
        ("pytest tests/e2e/test_flow.py -q", ""),
        ("pytest tests/e2e/test_flow.py -q", "all e2e tests passed successfully"),
        ("npm run test:e2e", "e2e flow completed, 1 passed"),
        ("cargo test --test e2e_flow", "1 passed in 0.02s"),
        (
            "pytest tests/e2e/test_flow.py -q",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        ),
        ("", "1 passed in 0.02s"),
        ('pytest "tests/e2e/test_flow.py', "1 passed in 0.02s"),
    ],
)
def test_verifies_flow_rejects_non_e2e_or_unverified_evidence(
    command: str, output: str
) -> None:
    assert verifies_flow(command, output) is False


@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("cd client && npx vitest run tests/e2e/flow.test.ts", "Tests  2 passed (2)"),
        (
            ".venv/bin/python -m pytest tests/e2e/test_flow.py -v",
            "tests/e2e/test_flow.py::test_full_flow PASSED [100%]\n1 passed in 0.42s",
        ),
    ],
)
def test_cd_and_venv_prefixed_flow_commands_verify(command: str, output: str) -> None:
    assert is_flow_command(command) is True
    assert verifies_flow(command, output) is True


_GO_PASS_OUTPUT = (
    "=== RUN   TestFlow\n"
    "--- PASS: TestFlow (0.00s)\n"
    "PASS\n"
    "ok  \texample.com/tests/e2e\t0.123s\n"
)
_TAP_PASS_OUTPUT = "TAP version 13\nok 1 - flow\n1..1\n# tests 1\n# pass 1\n# fail 0\n"


@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("go test -v ./tests/e2e/...", _GO_PASS_OUTPUT),
        ("go test ./tests/e2e/...", "ok  \texample.com/tests/e2e\t0.123s\n"),
        ("go test -run E2E ./tests/e2e/...", _GO_PASS_OUTPUT),
        ("go test -run=E2E ./tests/e2e/...", _GO_PASS_OUTPUT),
        ("go test ./tests/integration/...", _GO_PASS_OUTPUT),
        ("node --test tests/e2e/", _TAP_PASS_OUTPUT),
        ("node --test tests/integration/", _TAP_PASS_OUTPUT),
        ("node --test --test-name-pattern=e2e tests/e2e/", _TAP_PASS_OUTPUT),
        ("node --test --test-name-pattern e2e tests/e2e/", _TAP_PASS_OUTPUT),
        (
            "node --test tests/e2e/",
            "TAP version 13\n# Subtest: flow\nok 1 - flow\n1..1\n# tests 1\n# pass 1\n# fail 0\n",
        ),
    ],
)
def test_go_and_node_test_flow_commands_verify(command: str, output: str) -> None:
    assert is_flow_command(command) is True
    assert verifies_flow(command, output) is True


@pytest.mark.parametrize(
    ("command", "output"),
    [
        # No flow target in the command
        ("go test ./...", "ok  \texample.com/pkg\t0.123s\n"),
        ("go test", "ok  \texample.com/pkg\t0.123s\n"),
        ("node --test", _TAP_PASS_OUTPUT),
        # Unit-test targets
        ("go test -v ./tests/unit/...", _GO_PASS_OUTPUT),
        ("node --test tests/unit/", _TAP_PASS_OUTPUT),
        # Flow exclusions
        ("go test -skip E2E ./tests/e2e/...", "ok  \texample.com/tests/e2e\t0.123s\n"),
        ("go test -skip=E2E ./tests/e2e/...", "ok  \texample.com/tests/e2e\t0.123s\n"),
        ("node --test --test-skip-pattern=e2e tests/e2e/", _TAP_PASS_OUTPUT),
        # Skipped-only runs never accredit a flow
        (
            "go test -v ./tests/e2e/...",
            "=== RUN   TestFlow\n"
            "--- SKIP: TestFlow (0.00s)\n"
            "PASS\n"
            "ok  \texample.com/tests/e2e\t0.123s\n",
        ),
        (
            "node --test tests/e2e/",
            "TAP version 13\n"
            "ok 1 - flow # SKIP disabled\n"
            "1..1\n"
            "# tests 1\n"
            "# pass 0\n"
            "# fail 0\n"
            "# skipped 1\n",
        ),
        # Zero-test runs never accredit a flow
        (
            "go test -run TestFlow ./tests/e2e/...",
            "testing: warning: no tests to run\n"
            "PASS\n"
            "ok  \texample.com/tests/e2e\t0.001s\n",
        ),
        (
            "node --test tests/e2e/",
            "TAP version 13\n1..0\n# tests 0\n# pass 0\n# fail 0\n",
        ),
        # Failures
        (
            "go test -v ./tests/e2e/...",
            "--- FAIL: TestFlow (0.01s)\nFAIL\nFAIL\texample.com/tests/e2e\t0.123s\n",
        ),
        (
            "node --test tests/e2e/",
            "TAP version 13\nnot ok 1 - flow\n1..1\n# tests 1\n# pass 0\n# fail 1\n",
        ),
        # Mismatched runner output
        ("go test -v ./tests/e2e/...", "1 passed in 0.02s"),
        ("node --test tests/e2e/", "1 passed in 0.02s"),
        ("go test -v ./tests/e2e/...", _TAP_PASS_OUTPUT),
        ("node --test tests/e2e/", _GO_PASS_OUTPUT),
    ],
)
def test_go_and_node_test_flow_commands_reject_unverified_evidence(
    command: str, output: str
) -> None:
    assert verifies_flow(command, output) is False
