"""Local conversion helpers for Fleet 50."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree

# ---------------------------------------------------------------- config ----

FH6_CARS = Path(os.environ["FH6_CARS"])
GAME = Path(os.environ["GTA_GAME"])
LARP = Path(os.environ["LARP_ROOT"])
MODS = LARP / "mods"                                        # Larp's mods\ loader folder
TOOLS = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Vice City Studio" / "tools"
if os.environ.get("FLEET_TOOLS"): TOOLS = Path(os.environ["FLEET_TOOLS"])
CORE = TOOLS / "gta6ts-core.exe"
VICERPF = Path(os.environ["FLEET_VICERPF"])
HERE = Path(__file__).resolve().parent
WORK = HERE / "work"

IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

# The plain surfaces of the game's vehicles, by the id in their vertex colours
# (ported from Vice City Studio's PartsPage.Finishes).
FINISHES = [
    ("Body paint", ["00"]),
    ("Black plastic", ["07", "09", "0a"]),
    ("Metal", ["17", "0f", "12", "11", "1f"]),
    ("Rubber", ["1e"]),
]
PAINT_FINISH = "#00"
FALLBACK_SURFACES = ["09", "07", "0a", "00"]

MECH_WORDS = ["deform_", "lookat", "_target", "spacer_", "suspension", "sus_", "hub_", "strut",
              "shock", "drive_shaft", "driveshaft", "axle", "caliper", "wheel_", "link_", "steer_",
              "pushrod", "archliner"]


def say(msg):
    print(msg, flush=True)


def fail(msg):
    print("ERROR: " + msg, file=sys.stderr, flush=True)
    sys.exit(1)


# ------------------------------------------------------------- subprocess --

def run(exe, args, what):
    """Run a tool, show its progress, return its stdout."""
    say(f"  > {what}")
    proc = subprocess.run([str(exe)] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        # gta6ts-core prints {"error": "..."} on stdout
        try:
            err = json.loads(proc.stdout.strip() or "{}").get("error", err)
        except Exception:
            pass
        fail(f"{what} failed:\n{err}")
    return proc.stdout


def run_core(args, what):
    out = run(CORE, args, what)
    try:
        return json.loads(out.strip())
    except Exception:
        fail(f"{what}: the backend did not answer with JSON:\n{out[:2000]}")


def run_vicerpf(args, what):
    return run(VICERPF, args, what)


# ------------------------------------------------------------- FH6 side ----

def find_fh6_zip(name):
    """Find the FH6 car zip whose name matches `name` (case-insensitive, substring)."""
    want = name.lower().strip()
    zips = sorted(FH6_CARS.glob("*.zip"))
    exact = [z for z in zips if z.stem.lower() == want]
    if exact:
        return exact[0]
    hits = [z for z in zips if want in z.stem.lower()]
    if len(hits) == 1:
        return hits[0]
    if hits:
        say("Several cars match; pick one:")
        for i, z in enumerate(hits[:20]):
            say(f"  {i + 1}. {z.stem}")
        try:
            pick = int(input("Number: ").strip())
            return hits[pick - 1]
        except Exception:
            fail("no such number")
    fail(f"no FH6 car matching '{name}' in {FH6_CARS} (use: list)")


def fh6_car_name(zip_path):
    """The car's display name from its Manifest.xml, else the file name."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            man = [n for n in zf.namelist() if n.lower().endswith("manifest.xml")]
            if man:
                root = ElementTree.fromstring(zf.read(man[0]))
                for el in root.iter():
                    if el.tag.lower().endswith("car") or el.tag.lower().endswith("vehicle"):
                        for k, v in el.attrib.items():
                            if k.lower() in ("name", "title", "displayname") and v.strip():
                                return v.strip()
    except Exception:
        pass
    return zip_path.stem


def list_cars():
    zips = sorted(FH6_CARS.glob("*.zip"))
    say(f"{len(zips)} cars in {FH6_CARS}:")
    for z in zips:
        say(f"  {z.stem}")


# ------------------------------------------------------------ GTA6 side ----

_vehicles_cache = {}


def vehicles():
    """The game's vehicles, cached for the session."""
    if not _vehicles_cache:
        node = run_core(["vehicles", "--game", str(GAME)], "Listing the game's vehicles")
        _vehicles_cache.update({v["name"]: v for v in node["vehicles"]})
    return _vehicles_cache


def find_donor(name):
    v = vehicles().get(name.lower())
    if not v:
        fail(f"no game vehicle named '{name}' (use: donors <car> to see the matches)")
    return v


def donor_models(donor):
    return [donor[k] for k in ("high", "medium", "low") if donor.get(k)]


def convert_entry(entry, outdir):
    """vicerpf's glTF of one entry, cached until the archive is newer."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # vicerpf writes <out>\<entry path>.glb, mirroring the entry's folders
    glb = outdir / entry.replace("/", "\\")
    glb = glb.with_suffix(glb.suffix + ".glb")
    archive = GAME / entry.split("/")[0]
    if glb.exists() and archive.exists() and glb.stat().st_mtime > archive.stat().st_mtime:
        return str(glb)
    if glb.exists():
        glb.unlink()
    full = str(GAME / entry.replace("/", "\\"))
    run_vicerpf(["convert", full, "-o", str(outdir)], f"Converting {entry}")
    if not glb.exists():
        found = sorted(outdir.rglob("*.glb"), key=lambda p: p.stat().st_mtime)
        if not found:
            fail(f"vicerpf convert produced no glTF for {entry}")
        return str(found[-1])
    return str(glb)


def donor_scene(donor, work):
    """The donor's most detailed model in pieces, with its surfaces (ported from Vehicles.SceneAsync)."""
    entry = donor_models(donor)[0]
    glb = Path(work) / "vehicles" / "pieces" / f"{donor['name']}.glb"
    report = Path(str(glb) + ".json")
    archive = GAME / entry.split("/")[0]
    newest = max(archive.stat().st_mtime if archive.exists() else 0, CORE.stat().st_mtime)
    if glb.exists() and report.exists() and report.stat().st_mtime >= newest:
        return json.loads(report.read_text(encoding="utf-8"))
    # the whole vehicle as one glb, finished (paint applied)
    raw = convert_entry(entry, Path(work) / "vehicles" / "models")
    whole = Path(work) / "vehicles" / "whole" / f"{Path(entry).stem}.glb"
    whole.parent.mkdir(parents=True, exist_ok=True)
    run_core(["vehicle-finish", "--game", str(GAME), raw, "--entry", entry, "--out", str(whole)],
             f"Assembling {donor['name']}")
    node = run_core(["part-scene", "--game", str(GAME), str(whole), "--entry", entry,
                     "--vehicle", donor["name"], "--out", str(glb)],
                    f"Reading the parts of {donor['name']}")
    report.write_text(json.dumps(node), encoding="utf-8")
    return node


# ---------------------------------------------------------- the plan -------

def is_mechanical(bone):
    b = bone.lower()
    return any(w in b for w in MECH_WORDS)


def keep_piece(p):
    """The vehicle keeps its wheels and what holds them (Vice City Studio's PutCar rule)."""
    name = p["name"]
    return is_mechanical(name) and not name.startswith("deform") and "liner" not in name


def body_bone(stock_pieces):
    for n in ("bodyshell", "chassis", "body"):
        if any(p["name"] == n for p in stock_pieces):
            return n
    non_wheel = [p for p in stock_pieces if not p.get("wheel")]
    if not non_wheel:
        fail("the donor has no body pieces")
    return max(non_wheel, key=lambda p: p.get("triangles", 0))["name"]


def window_bone(on):
    """A door's glass is its own window's (ported from PartsPage.PutCarAsync.Window)."""
    if not on:
        return "windscreen"
    parts = on.split("_")
    table = {("door", "dside", "f"): "window_lf", ("door", "dside", "r"): "window_lr",
             ("door", "pside", "f"): "window_rf", ("door", "pside", "r"): "window_rr"}
    for n in (3, 2):
        key = tuple(x.lower() for x in parts[:n])
        if key in table:
            return table[key]
    return "windscreen"


def look_for(finish, on, stock_pieces, surfaces):
    """The finish a converted part takes (ported from PartsPage.PutCarAsync.Look)."""
    def like(*pieces):
        for n in pieces:
            best = None
            for p in stock_pieces:
                if p["name"].startswith(n) and (best is None or len(p["name"]) < len(best)):
                    best = p["name"]
            if best:
                return best
        return None

    def surface(*ids):
        for i in ids:
            if i.lstrip("#") in surfaces:
                return "#" + i.lstrip("#")
        return None

    f = finish.lower()
    if f == "paint":
        return PAINT_FINISH
    if f == "glass":
        return like(window_bone(on), "windscreen", "window")
    if f == "headlight":
        return like("headlight", "drlight")
    if f == "taillight":
        return like("taillight", "brakelight")
    for name, ids in FINISHES:
        if name.lower().endswith(f):
            got = surface(*ids)
            if got:
                return got
    return surface(*FALLBACK_SURFACES)


def build_plan(split_report, donor, scene):
    """The plan of gta6ts-core part-build (ported from PartProject.PutCar + PartProject.Plan)."""
    pieces = scene.get("pieces") or scene.get("Pieces") or []
    stock_pieces = [p for p in pieces if not p.get("wheel")]
    body = body_bone(stock_pieces)
    surfaces = scene.get("surfaces") or scene.get("Surfaces") or {}
    if isinstance(surfaces, dict):
        surface_ids = {str(k).lstrip("#") for k in surfaces}
    else:
        surface_ids = set()

    added = []
    for part in split_report["parts"]:
        bone = part.get("on") or body
        added.append({
            "bone": bone,
            "file": part["file"],
            "finish": look_for(part["finish"], part.get("on"), stock_pieces, surface_ids),
        })
    added_bones = {a["bone"] for a in added}

    hidden = [p for p in stock_pieces if not keep_piece(p)]
    gone = [p["name"] for p in hidden if p["name"] not in added_bones]

    edits = {}

    def edit(bone):
        if bone not in edits:
            edits[bone] = {"bones": [bone]}
        return edits[bone]

    if gone:
        edits["\n"] = {"bones": gone, "remove": True}
    for p in hidden:
        if p["name"] in added_bones:
            e = edit(p["name"])
            e["remove"] = True
    for a in added:
        add = {"from": a["file"], "fromBones": [], "matrix": list(IDENTITY), "bone": a["bone"], "whole": True}
        if a["finish"]:
            add["look"] = a["finish"]
        e = edit(a["bone"])
        e.setdefault("add", []).append(add)

    plan = {
        "models": [{"entries": donor_models(donor), "edits": list(edits.values())}],
        "empty": donor.get("parts", []) if added else [],
    }
    return plan, added, hidden


def save_vcs_parts(folder, donor, added, hidden, paint=None):
    """vcs-parts.json beside the mod, so Vice City Studio can open it later."""
    parts = []
    _id = 1
    for p in hidden:
        parts.append({"Id": _id, "Bone": p["name"], "Label": p["name"], "Hidden": True,
                      "Pose": {"Move": [0, 0, 0], "Turn": [0, 0, 0, 1], "Size": [1, 1, 1]},
                      "Source": None, "Fit": IDENTITY, "Finish": None, "Whole": False, "Replaces": []})
        _id += 1
    for a in added:
        parts.append({"Id": _id, "Bone": a["bone"], "Label": a["bone"], "Hidden": False,
                      "Pose": {"Move": [0, 0, 0], "Turn": [0, 0, 0, 1], "Size": [1, 1, 1]},
                      "Source": {"From": a["file"], "Pieces": [], "Label": a["bone"], "FromGame": False},
                      "Fit": IDENTITY, "Finish": a["finish"], "Whole": True, "Replaces": []})
        _id += 1
    data = {"Vehicle": donor["name"], "Paint": paint, "Parts": parts}
    (Path(folder) / "vcs-parts.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


# ------------------------------------------------------------- commands ----

def cmd_list(_args):
    list_cars()


def cmd_donors(args):
    zip_path = find_fh6_zip(args.car)
    say(f"Car: {zip_path.stem}")
    glb = Path(WORK) / "cars" / f"{zip_path.stem}.glb"
    glb.parent.mkdir(parents=True, exist_ok=True)
    if not glb.exists():
        run_core(["forza-car", str(zip_path), "--out", str(glb)], f"Reading {zip_path.stem} from Forza")
    node = run_core(["car-donors", str(glb), "--game", str(GAME)], "Comparing the cars")
    allv = vehicles()
    say(f"{'GTA6 car':<24} {'match':>6}  {'length':>7}  {'wheelbase':>9}")
    for d in node["donors"][:12]:
        v = allv.get(d["name"], {})
        match = max(0.0, min(100.0, 100 - d["off"] * 50))
        say(f"{d['name']:<24} {match:5.0f}%  {d.get('length', 0):6.1f} m  {d.get('wheelbase', 0):8.2f} m")


def addon_problem(name, donor):
    """What is wrong with `name` as the model name of an add-on copied from `donor`, or None.
    Mirrors Vice City Studio's Vehicles.AddOnProblem and vicerpf `mod addon`'s rules."""
    if not name:
        return "Give the new car a model name: you spawn it by that name."
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        return "Use lower-case letters, digits and _, starting with a letter."
    if len(name) > len(donor):
        return f"At most {len(donor)} letters, as many as the {donor}'s model name has."
    if name.endswith("_hi") or name.endswith("_mid"):
        return "_hi and _mid are the endings of a model's other details."
    if name == donor:
        return f"That is the {donor}'s own name."
    return None


def fit_name(want, donor):
    """Shorten `want` so it fits as an add-on model name on `donor` (vicerpf writes it in place of the
    donor's name, so it can be no longer). Returns the shortened name, or None if it cannot fit."""
    want = re.sub(r"[^0-9A-Za-z]+", "_", want).strip("_").lower()
    if not want:
        return None
    if len(want) > len(donor):
        want = want[:len(donor)].rstrip("_")
    # a name may not end in _hi / _mid (those are the donor's detail suffixes) and must differ from it
    while want.endswith("_hi") or want.endswith("_mid"):
        want = want[:-4].rstrip("_")
    if not want or want == donor:
        return None
    return want


def flat_addon_models(build_dir, donor, out_dir):
    """Copy the part-built fragments that belong to the new car into a FLAT folder for
    `mod addon --models`: the donor's own body (donor, donor_mid, donor_hi) and every add-on
    part (<donor>_<part>.zft). The donor's untouched files stay in the game, so only these move.
    (Ported from Vice City Studio's Vehicles.MakeAddOnAsync.)"""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    own = {donor.lower(), (donor + "_mid").lower(), (donor + "_hi").lower()}
    moved = 0
    for f in sorted(Path(build_dir).rglob("*.zft")):
        stem = f.stem.lower()
        if stem in own or stem.startswith(donor.lower() + "_"):
            shutil.copy2(f, out_dir / f.name.lower())
            moved += 1
    return moved


def import_car(car, donor=None, fit="wheels", yaw=0, name=None, install=True, play=False):
    """Convert one FH6 car and (by default) install it as an add-on. Returns the model name."""
    zip_path = find_fh6_zip(car)
    car_stem = zip_path.stem
    mod_name = (name or re.sub(r"[^0-9A-Za-z]+", "_", car_stem).strip("_").lower())
    if not re.fullmatch(r"[a-z][a-z0-9_]*", mod_name):
        fail(f"mod name '{mod_name}' must be lower-case letters, digits and _, starting with a letter")

    say(f"FH6 car:   {zip_path}")
    WORK.mkdir(exist_ok=True)
    glb = Path(WORK) / "cars" / f"{car_stem}.glb"
    glb.parent.mkdir(parents=True, exist_ok=True)
    run_core(["forza-car", str(zip_path), "--out", str(glb)], f"Reading {car_stem} from Forza")

    # 2. the donor
    if donor:
        dv = find_donor(donor)
        say(f"Donor:     {dv['name']} (chosen)")
    else:
        node = run_core(["car-donors", str(glb), "--game", str(GAME)], "Comparing the cars")
        if not node["donors"]:
            fail("no donor found: pick one with --donor")
        best = node["donors"][0]
        dv = find_donor(best["name"])
        match = max(0.0, min(100.0, 100 - best["off"] * 50))
        say(f"Donor:     {dv['name']} ({match:.0f}% match)")

    # the model name must be no longer than the donor's (vicerpf writes it in place of the donor's);
    # shorten an auto-generated name to fit, unless the user picked one explicitly.
    if not name:
        fitted = fit_name(mod_name, dv["name"])
        if fitted is None:
            fail(f"cannot make a model name for {car_stem} that fits on {dv['name']} ({len(dv['name'])} letters)")
        if fitted != mod_name:
            say(f"  name: '{mod_name}' shortened to '{fitted}' to fit on {dv['name']}")
        mod_name = fitted

    models = donor_models(dv)
    if not models:
        fail(f"{dv['name']} has no models")

    # 3. the donor as vicerpf's glTF (with its wheels)
    donor_glb = convert_entry(models[0], Path(WORK) / "vehicles" / "models")

    # 4. fit the FH6 car onto the donor, sorted into parts
    tag = f"{mod_name}-on-{dv['name']}-{fit}{yaw}"
    parts_dir = Path(WORK) / "parts" / "cars" / tag
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    split_args = ["car-split", str(glb), "--game", str(GAME), "--entry", models[0],
                  "--donor-glb", donor_glb, "--fit", fit, "--out", str(parts_dir)]
    if yaw:
        split_args += ["--yaw", str(yaw)]
    split_report = run_core(split_args, f"Fitting {car_stem} onto {dv['name']}")
    if not split_report.get("parts"):
        fail("car-split produced no parts")
    for w in split_report.get("fit", {}).get("warnings", []):
        say(f"  note: {w}")

    # 5. the donor's surfaces, for the looks of the new parts
    scene = donor_scene(dv, WORK)

    # 6. the plan
    plan, added, hidden = build_plan(split_report, dv, scene)
    plan_file = Path(WORK) / "parts" / "plan.json"
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    plan_file.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    say(f"  plan: {len(added)} new parts, {len(hidden)} stock pieces hidden")

    # 7. build the mod folder
    build_dir = Path(WORK) / "parts" / "build" / mod_name
    if build_dir.exists():
        shutil.rmtree(build_dir)
    node = run_core(["part-build", "--game", str(GAME), "--plan", str(plan_file), "--out", str(build_dir)],
                    "Building the mod")
    for e in node.get("entries", []):
        for n in e.get("notes", []):
            say(f"  note: {Path(e['entry']).name}: {n}")
    save_vcs_parts(build_dir, dv, added, hidden)

    if not install:
        say(f"\nBuilt {build_dir} (not installed).")
        return mod_name

    # 7b. make it an ADD-ON car: a copy of the donor under a new name, so the donor stays intact.
    #     `mod addon --like <donor> --name <new> --models <flat folder>` writes the new car's files
    #     beside the donor's and merges the vehicle index / class manifest via .vcsadd files. The
    #     part-built fragments (the donor's body + every <donor>_<part>) go in a FLAT --models folder.
    addon_dir = Path(WORK) / "parts" / "addon-models" / mod_name
    moved = flat_addon_models(build_dir, dv["name"], addon_dir)
    say(f"  addon: {moved} fragments staged for {mod_name} (on {dv['name']})")

    problem = addon_problem(mod_name, dv["name"])
    if problem:
        fail(f"model name '{mod_name}' is not valid as an add-on: {problem}")

    # 8. write the add-on package, check it, install it
    pkg_dir = Path(WORK) / "parts" / "pkg" / mod_name
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.parent.mkdir(parents=True, exist_ok=True)
    run_vicerpf(["mod", "addon", str(GAME), "--like", dv["name"], "--name", mod_name,
                 "--models", str(addon_dir), "-o", str(pkg_dir)],
                f"Writing the add-on package for {mod_name}")
    # `mod addon` does not write a manifest, but `mod install` needs one: list the package's files.
    run_vicerpf(["mod", "init", str(pkg_dir), "--name", mod_name, "--game", str(GAME)],
                f"Writing the manifest of {mod_name}")
    run_vicerpf(["mod", "check", str(GAME), str(pkg_dir)], f"Checking {mod_name}")
    MODS.mkdir(parents=True, exist_ok=True)
    loader = MODS / "vicerpf_mods.dll"
    if not loader.exists():
        run_vicerpf(["mod", "loader", "--mods", str(MODS)], "Installing the mod loader into Larp")
    run_vicerpf(["mod", "install", str(GAME), str(pkg_dir), "--mods", str(MODS)],
                f"Installing {mod_name} into {MODS}")

    say(f"\nDone: {mod_name} is installed as an add-on (on {dv['name']}).")
    say(f"Spawn it in-game by the model name:  {mod_name}")
    if play:
        cmd_play(None)
    return mod_name


