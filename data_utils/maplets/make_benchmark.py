"""Write a benchmark yaml with one single-scenario benchmark per maplet:
python make_benchmark.py <suite_dir> <out_yaml> [settings_benchmark, e.g. selfplay: copy its eval settings]."""

import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
# keys that define the scenario itself; every other env key of the settings benchmark is copied
SCENARIO_KEYS = ("simulation_mode", "num_maps", "max_agents_per_env", "max_scenarios_per_batch", "scenario_length",
                 "control_mode", "map_dir", "min_goal_spacing", "max_goal_spacing")


def main():
    suite_dir = Path(sys.argv[1]).resolve()
    out_yaml = Path(sys.argv[2])
    base = yaml.safe_load((REPO_ROOT / "opengigaflow/config/evaluation/benchmark.yaml").read_text())
    settings = {}
    if len(sys.argv) > 3:
        source = next(b for b in base["benchmarks"] if b["name"] == sys.argv[3])
        settings = {key: value for key, value in source["env"].items() if key not in SCENARIO_KEYS}
    benchmarks = []
    for spec_path in sorted(suite_dir.glob("*.json")):
        spec = json.loads(spec_path.read_text())
        if "scenario_length" not in spec:
            continue
        env = {
            "simulation_mode": "replay",
            "dt": spec["dt"],
            "num_maps": 1,
            "scenario_length": spec["scenario_length"],
            "max_scenarios_per_batch": 1,
            "control_mode": "control_sdc_only",
            "map_dir": str(suite_dir / f"{spec['name']}.bin"),
            "min_goal_spacing": spec["goal_spacing_m"],
            "max_goal_spacing": spec["goal_spacing_m"],
            "disable_red_light_infractions": not spec.get("uses_lights", False),
            "disable_stop_sign_infractions": True,
            "goal_reach_requires_speed": False,
        }
        if settings:
            assert abs(spec["dt"] - settings.get("dt", base["env"]["dt"])) < 1e-6, (spec["name"], spec["dt"])
        env.update(settings)
        env.update(spec.get("env_overrides", {}))
        benchmarks.append({"name": f"maplet_{spec['name']}", "seed": 42, "num_scenarios": 1, "env": env})
    out_yaml.write_text(yaml.safe_dump({"env": base["env"], "benchmarks": benchmarks}, sort_keys=False))
    print(f"wrote {len(benchmarks)} benchmarks to {out_yaml}")
    print(",".join(b["name"] for b in benchmarks))


if __name__ == "__main__":
    main()
