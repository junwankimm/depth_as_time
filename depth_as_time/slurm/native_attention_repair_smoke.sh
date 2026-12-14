#!/usr/bin/env bash
set -euo pipefail
python -m unittest depth_as_time.tests.test_native_attention_repair
python -m depth_as_time.smoke_native_attention_repair
