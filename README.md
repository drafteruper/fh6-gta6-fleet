# FH6 → GTA6 Fleet 50

Build a 50-car garage on Windows using your own local installations. The importer converts the cars, fits them to donor vehicles, generates gallery cards and builds a garage plugin. [See the car list](garage-catalog.tsv).

**Single-player, offline only.** This is an unofficial experimental mod for LarpCity. It does not include either game, converted models, textures, archives, keys or prebuilt plugins. Use only material you have permission to use. Keep your generated work folder private.

## Before you start

- Use Windows x64 with a working LarpCity single-player setup, an existing `mods` folder and a compatible ASI loader. Check that your unmodified setup starts first.
- Install FH6 with readable Steam `media\Cars` archives and GTA6 with the supported `game` folder. The capacity patch checks the exact stock gameconfig for build 1.0.2.1 and stops on an unknown version.
- Install [Vice City Studio](https://github.com/DVS-code/Vice-City-Studio) in the default location. The script expects `gta6ts-core.exe` and `vicerpf_mods.dll` under `%LOCALAPPDATA%\Programs\Vice City Studio\tools`.
- Install Git, Python 3.12 x64 with the py launcher, Visual Studio 2022 Build Tools with Desktop development with C++, Windows SDK and CMake, and [Rust stable MSVC](https://rustup.rs/). Open Developer PowerShell for VS 2022. Check that `cmake --version` and `cargo --version` work.
- Close the game. Back up saves, the LarpCity mods folder and `%LOCALAPPDATA%\ViceSuite\VImenu`. Start with a clean mod setup. Avoid competing vehicle packs or gameconfig overrides. Allow space for the build plus a full archive rebuild on the mods drive. One tested levels archive alone was about 94 GB.

## Install

Edit the four example paths. Keep the work folder separate from the checkout and both games. Run each step only after the previous one succeeds.

```powershell
git clone https://github.com/drafteruper/fh6-gta6-fleet.git
cd fh6-gta6-fleet
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r native_import\requirements.txt

$paths = @(
  '--cars', 'E:\SteamLibrary\steamapps\common\ForzaHorizon6\media\Cars',
  '--game', 'E:\Games\Grand Theft Auto VI\game',
  '--larp', 'E:\Larp',
  '--work', 'E:\FleetBuild'
)
.\.venv\Scripts\python.exe -B fleet.py check @paths
.\.venv\Scripts\python.exe -B fleet.py build @paths
.\.venv\Scripts\python.exe -B fleet.py install @paths
```

**Check** resolves the 50 source archives and checks input paths. **Build** downloads pinned tool sources, applies the included patches, compiles the tools and creates local packages. It needs internet for dependencies. **Install** checks the build again, installs `vehiclecapacity` and `cars20` (the historical package name for all 50 cars), and deploys VImenu and its garage data. It replaces any existing VImenu.asi and saves previous UI files under the work directory. Package installation is not atomic.

## Use

Start LarpCity normally and load into free roam. Press **backslash (\\)** to open the garage. Use the arrow keys to browse, **Enter** to spawn in a clear area, **F3** to sort, **Q/E** to filter, **Delete** to toggle favorites and **Esc** to close. Manufacturer is the default sort.

## Troubleshooting and removal

- Check `fleet\report.csv`, individual model logs and `fleet\fleet-audit.csv` inside the work directory. For a retry use a fresh work directory. Never bypass a failed capacity check.
- For missing cars check `%LOCALAPPDATA%\ViceSuite\VImenu\garage-events.log` for `Garage loaded 50`. Check the ASI and RPF loaders if the menu or models are absent.
- Handling, wheel selection, lights and seating are approximations. Automatic validation cannot guarantee every animation or visual fit. The public workflow has been smoke-tested on one car. A full clean installation on another PC is still unverified.
- To remove, close the game and restore the pre-install mods and UI backups, including the previous archive load order. A UI backup alone does not restore archives.
- Share only redacted error text when reporting problems. Do not upload build outputs, extracted content, local logs or game files.

## Credits

Uses [Vice City Studio](https://github.com/DVS-code/Vice-City-Studio) and its bundled vicerpf, plus [VImenu](https://github.com/PEVsufferer/VImenu) with the included [GPLv3 garage changes](LICENSE-VImenu). Stock performance references come from [Forza6 DB](https://forza6-db.milleni.me/). The repository includes configuration, numeric wheel descriptors and matching rules. All vehicle geometry and previews are generated locally.
