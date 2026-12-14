#!/usr/bin/env bash
set -euo pipefail
python -m unittest discover -s depth_as_time/tests -v
python -m py_compile depth_as_time/component_share.py depth_as_time/elf/probe_paired_handoff.py \
    depth_as_time/eval_component_share.py depth_as_time/summarize_component_transition.py \
    depth_as_time/summarize_lexical_retention.py
python depth_as_time/eval_component_share.py "$@"
