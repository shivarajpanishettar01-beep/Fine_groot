#!/usr/bin/env bash
# Run the test suite with third-party pytest plugins disabled.
#
# Shared machines often carry ROS 2's `launch_testing`, whose pytest hook
# signatures no longer match modern pytest. It auto-loads through setuptools
# entry points and raises PluginValidationError before a single test is
# collected -- a traceback that points at pluggy and never mentions this repo.
#
# This suite needs no pytest plugins, so turning autoload off costs nothing.
# Arguments are passed straight through:
#
#     ./run_tests.sh                 pure logic only (the default)
#     ./run_tests.sh -m needs_data   real-data tests
#     ./run_tests.sh -m ""           everything
#
# `pytest` on its own works fine on a clean environment; this is only needed
# where a conflicting plugin is installed.
set -euo pipefail
cd "$(dirname "$0")"
exec env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest "$@"
