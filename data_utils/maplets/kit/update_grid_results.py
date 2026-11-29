"""Analyze only the named maplets' grid runs and merge them into results_grid_<traffic>.json."""
import glob, json, os, sys
from pathlib import Path
sys.path.insert(0, "data_utils/maplets")
from analyze_maplets import ego_outcome, scene_outcome
K = Path(os.environ.get("OGF_WORK", "/scratch/ag11023/tmp/claude/og3maplets")); E = "/scratch/ag11023/experiments_og3"
names = sys.argv[1:]
for traffic in ("scripted", "idm", "pdm", "selfplay"):
    suite = K / ("suite_v5" if traffic == "scripted" else "suite_v5_allpol")
    res_path = K / f"results_grid_{traffic}.json"
    res = json.loads(res_path.read_text())
    for name in names:
        spec = json.loads((suite / f"{name}.json").read_text())
        res[name] = {}
        for run in sorted(glob.glob(f"{E}/*/grid_v5_{traffic}/maplet_{name}/run")):
            tag = Path(run).parts[-4]
            zl = sorted(glob.glob(f"{run}/replays_zlib/*.zlib"))
            if not zl:
                continue
            htmls = [h for h in sorted(glob.glob(f"{run}/rendered_replays/*.html")) if not h.endswith("index.html")]
            entry = {"html": htmls[0] if htmls else None}
            entry.update(ego_outcome(zl[0], spec, spec["dt"]))
            entry["scene"] = scene_outcome(zl[0], spec["dt"], suite / f"{name}.bin")
            res[name][tag] = entry
        print(traffic, name, len(res[name]), "runs")
    res_path.write_text(json.dumps(res, indent=1))
