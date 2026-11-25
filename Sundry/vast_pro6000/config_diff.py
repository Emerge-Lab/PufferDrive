"""Run on Torch: compare a box run's resolved config.yaml with the entdecay_sps run's; every difference must be expected, with the expected value."""

import argparse
import subprocess
import sys

import yaml

REFERENCE = ("/scratch/ag11023/experiments/s20brcpents_spline_werling_goal_sourcemap_lattice_light_in_viewtrue_obs_light_facing_onlytrue"
             "_lattice_oncomi_81afe3a/config.yaml")
ALWAYS_DIFFERENT = {"run_name", "tag", "train.data_dir"}


def flatten(node, prefix=""):
    if not isinstance(node, dict):
        return {prefix[:-1]: node}
    flat = {}
    for key, value in node.items():
        flat.update(flatten(value, f"{prefix}{key}."))
    return flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ssh_target", help="root@host:port")
    parser.add_argument("remote_config")
    parser.add_argument("--expect", action="append", default=[], help="key=value that must differ from the reference with this value")
    args = parser.parse_args()
    user_host, port = args.ssh_target.rsplit(":", 1)
    remote_text = subprocess.run(["ssh", "-p", port, "-o", "BatchMode=yes", user_host, f"cat {args.remote_config}"],
                                 capture_output=True, text=True, check=True).stdout
    reference, candidate = flatten(yaml.safe_load(open(REFERENCE))), flatten(yaml.safe_load(remote_text))
    expected = {key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in args.expect)}
    differing = {key for key in set(reference) | set(candidate) if reference.get(key, "<missing>") != candidate.get(key, "<missing>")}
    problems = []
    for key in sorted(differing | set(expected)):
        old, new = reference.get(key, "<missing>"), candidate.get(key, "<missing>")
        if key in ALWAYS_DIFFERENT:
            verdict = "ok (name/place)"
        elif key in expected and new == expected[key]:
            verdict = "ok (expected)"
        else:
            verdict = f"PROBLEM (expected {expected[key]!r})" if key in expected else "PROBLEM (unexpected difference)"
            problems.append(key)
        print(f"  {key}: {old!r} -> {new!r}  {verdict}")
    print(f"{len(differing)} keys differ from entdecay_sps; " + ("CONFIG OK" if not problems else f"CONFIG PROBLEMS: {problems}"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
