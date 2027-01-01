"""Exercise the browser report's numeric helpers without starting a browser."""

from importlib.resources import files
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is optional for report tests")
def test_lens_ratios_and_micro_aggregation():
    assets = files("edugraph_classify").joinpath("report_assets")
    report = assets.joinpath("report.js").read_text(encoding="utf-8")
    # Load shared arithmetic and formatting without running the DOM setup in report.js.
    helpers = "\n".join(line for line in report.splitlines()
                        if line.startswith(("const ratio ", "const num ", "const pct ", "const fraction ")))
    rules = assets.joinpath("rules.js").read_text(encoding="utf-8")
    checks = """
    const assert = require("node:assert/strict");
    const stats = d => [d.recall, d.fp_per_expected, d.unlinked_per_linked];
    const zero = {tp:0, gold:0, rejected:0, extras:0, backed:0, outside:0, inactive:0};
    assert.deepEqual(stats(lensStats(zero)), [null, null, null]);
    const first = {...zero, gold:2, backed:2, inactive:2};
    const second = {tp:6, gold:8, rejected:3, extras:1, backed:1, outside:3, inactive:4};
    const third = {...zero, rejected:3, outside:3, inactive:3};
    assert.deepEqual(stats(lensStats(first)), [0, 0, 0]);
    assert.deepEqual(stats(lensStats(second)), [6/8, 4/8, 3/1]);
    assert.deepEqual(stats(lensStats(third)), [null, null, null]);
    // Sum label counts before dividing, even for families with undefined individual ratios.
    assert.deepEqual(stats(combined({first, second, third})), [6/10, 7/10, 6/3]);

    const bars = [];
    function bar(width) { bars.push(width); return ""; }
    assert.ok(lensRate(3, 4, "found").includes(pct(0.75)));
    assert.deepEqual(bars, [0.75]);
    for (const kind of ["fp", "unlinked"]) {
      bars.length = 0;
      assert.ok(lensRate(3, 2, kind).includes(pct(1.5)));
      assert.deepEqual(bars, [1]);
    }
    for (const kind of ["found", "fp", "unlinked"]) {
      bars.length = 0;
      assert.doesNotMatch(lensRate(0, 0, kind), /NaN|Infinity/);
      assert.doesNotMatch(lensRate(3, 0, kind), /NaN|Infinity/);
      assert.ok(bars.every(Number.isFinite));
    }
    assert.ok(lensRate(5, 0, "unlinked").includes("All"));
    assert.ok(lensRate(0, 0, "unlinked").includes("—"));
    """
    result = subprocess.run(["node", "--input-type=commonjs", "-"], input="\n".join((helpers, rules, checks)),
                            capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
