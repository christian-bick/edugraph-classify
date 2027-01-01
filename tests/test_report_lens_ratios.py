"""Exercise the browser report's numeric helpers without starting a browser."""

from importlib.resources import files
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is optional for report tests")
def test_lens_ratios_and_micro_aggregation():
    assets = files("edugraph_classify").joinpath("report_assets")
    report = assets.joinpath("report.js").read_text(encoding="utf-8")
    # Load the shared arithmetic helper without running the DOM setup in report.js.
    ratio = next(line for line in report.splitlines() if line.startswith("const ratio "))
    rules = assets.joinpath("rules.js").read_text(encoding="utf-8")
    checks = """
    const assert = require("node:assert/strict");
    const stats = d => [d.recall, d.expected_per_fp, d.linked_per_unlinked, d.linked_share, d.expected_share];
    const zero = {tp:0, gold:0, rejected:0, extras:0, backed:0, outside:0, inactive:0};
    assert.deepEqual(stats(lensStats(zero)), [null, null, null, null, null]);
    const first = {...zero, gold:2, backed:2, inactive:2};
    const second = {tp:6, gold:8, rejected:3, extras:1, backed:1, outside:3, inactive:4};
    assert.deepEqual(stats(lensStats(first)), [0, null, null, 1, 1]);
    assert.deepEqual(stats(lensStats(second)), [6/8, 8/4, 1/3, 1/4, 8/12]);
    assert.deepEqual(stats(lensStats({...zero, rejected:2, outside:3, inactive:3})),
                     [null, 0, 0, 0, 0]);
    // Sum label counts before dividing, even for families with undefined individual ratios.
    assert.deepEqual(stats(combined({first, second})), [6/10, 10/4, 3/3, 3/6, 10/14]);
    """
    result = subprocess.run(["node", "--input-type=commonjs", "-"], input="\n".join((ratio, rules, checks)),
                            capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
