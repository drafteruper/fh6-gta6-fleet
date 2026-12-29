# FH6 → GTA6 Fleet 50

Build a 55-car garage on Windows using your own local installations. The importer converts the cars, fits them to donor vehicles, generates gallery cards and builds a garage plugin. [See the car list](#car-list).

**Single-player, offline only.** This is an unofficial experimental mod for LarpCity. It does not include either game, converted models, textures, archives, keys or prebuilt plugins. Use only material you have permission to use. Keep your generated work folder private.

## Windows quick install

[Download Fleet50-Windows-x64.zip](https://github.com/drafteruper/fh6-gta6-fleet/releases/download/v0.3.1-beta/Fleet50-Windows-x64.zip) from Releases. The green Code button downloads source without the two compiled tools.

1. Start with an existing, working **LarpCity** setup with ASI loading and a mods folder. This release targets Windows x64, the supported GTA6 gameconfig (1.0.2.1) and readable Steam FH6 car archives. Installing the games alone is insufficient. The runtime is not supplied.
2. Exit the game. Back up your mods folder, saves and `%LOCALAPPDATA%\ViceSuite\VImenu`. Allow 20 GiB of local workspace plus roughly 90 GiB or more for rebuilding archives on the LarpCity drive.
3. Extract the entire ZIP. Double-click **Install Fleet 50.cmd**. Check the detected paths, choose missing folders if asked, and confirm. The installer downloads verified Python, NumPy, mmh3 and Studio components. No developer tools or separate Studio installation are needed. Let it finish before launching the game.
4. Launch through LarpCity. Press **backslash** in free roam. See controls below.

**Beta, offline only.** Driving crashes have occurred with multiple vehicles. The release retains all 55 registrations and excludes the experimental traffic limiter. Back up first. Setup replaces VImenu, including its single-player trainer, and rebuilds mod archives. The download is unsigned. Review scripts before running.

From a terminal in the extracted folder run `& '.\Install Fleet 50.cmd' --check` to check setup without installing. Use `--report` to write a local summary of recent matching crashes. Nothing is uploaded. Review it before sharing. Builds and diagnostics are under `%LOCALAPPDATA%\Fleet50\runtime-v1`. Keep them private. Source builds use the paths below.

## Developer prerequisites

- Use Windows x64 with a working LarpCity single-player setup, an existing `mods` folder and a compatible ASI loader. Check that your unmodified setup starts first.
- Install FH6 with readable Steam `media\Cars` archives and GTA6 with the supported `game` folder. The capacity patch checks the exact stock gameconfig for build 1.0.2.1 and stops on an unknown version.
- Install [Vice City Studio](https://github.com/DVS-code/Vice-City-Studio) in the default location. The script expects `gta6ts-core.exe` and `vicerpf_mods.dll` under `%LOCALAPPDATA%\Programs\Vice City Studio\tools`.
- Install Git, Python 3.12 x64 with the py launcher, Visual Studio 2022 Build Tools with Desktop development with C++, Windows SDK and CMake, and [Rust stable MSVC](https://rustup.rs/). Open Developer PowerShell for VS 2022. Check that `cmake --version` and `cargo --version` work.
- Close the game. Back up saves, the LarpCity mods folder and `%LOCALAPPDATA%\ViceSuite\VImenu`. Start with a clean mod setup. Avoid competing vehicle packs or gameconfig overrides. Allow space for the build plus a full archive rebuild on the mods drive. One tested levels archive alone was about 94 GB.

## Build from source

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

**Check** resolves the 55 source archives and checks input paths. **Build** downloads pinned tool sources, applies the included patches, compiles the tools and creates local packages. It needs internet for dependencies. **Install** checks the build again, installs `vehiclecapacity` and `cars20` (the historical package name for all 55 cars), and deploys VImenu and its garage data. It replaces any existing VImenu.asi and saves previous UI files under the work directory. Package installation is not atomic.

## Use

Start LarpCity normally and load into free roam. Press **backslash (\\)** to open the garage. Use the arrow keys to browse, **Enter** to spawn in a clear area, **F3** to sort, **Q/E** to filter, **Delete** to toggle favorites and **Esc** to close. Manufacturer is the default sort.

### Fleet Lab (experimental)

In free roam, press **F6** to start a separate airborne inspection session. Follow the on-screen controls and press **F6** to exit. F6 replaces the right bracket key, which raises mouse sensitivity in LarpCity. Use a separate test save. Long sessions can leave vehicles loaded. Restart the game if performance drops.

## Car list

All 55 cars across 26 manufacturers, ordered by model year within each make.

| Manufacturer | Cars |
| --- | --- |
| Acura | 2022 NSX Type S |
| Aston Martin | 2023 Valkyrie |
| Audi | 2020 R8<br>2021 RS 6 Avant |
| Bentley | 2025 Continental GT |
| BMW | 2005 M3 E46<br>2008 M3 E92<br>2015 i8<br>2021 M4 G82 |
| Chevrolet | 2019 Corvette ZR1<br>2020 Corvette C8<br>2024 Camaro ZL1 |
| Dodge | 2016 Viper ACR |
| Ferrari | 1987 F40<br>2002 Enzo<br>2019 488 Pista<br>2022 296 GTB<br>2025 F80 |
| Ford | 2020 Mustang GT500<br>2024 Mustang GT |
| Honda | 2018 Civic Type R |
| Koenigsegg | 2017 Agera RS<br>2020 Jesko |
| Lamborghini | 1988 Countach<br>2011 Sesto Elemento<br>2019 Aventador SVJ<br>2020 Huracan EVO<br>2024 Revuelto |
| Lexus | 2010 LFA |
| Lotus | 1999 Elise |
| Maserati | 2004 MC12<br>2022 MC20 |
| Mazda | 1992 RX-7<br>1994 MX-5 Miata NA |
| McLaren | 2013 P1<br>2021 765LT |
| Mercedes-AMG | 2015 GT<br>2016 C 63 S Coupe<br>2021 AMG One |
| Mitsubishi | 1995 Eclipse GSX<br>2004 Lancer Evolution VIII MR |
| Nissan | 1992 Skyline GT-R<br>2000 Skyline GT-R R34<br>2002 Silvia Spec-R S15<br>2017 GT-R R35<br>2019 GT-R Nismo |
| Pagani | 2010 Zonda R |
| Porsche | 2019 911 Carrera S |
| Rimac | 2021 Nevera |
| Subaru | 2015 WRX STI |
| Toyota | 1995 Supra Mk IV #34<br>1998 Supra RZ Mk IV<br>2020 GR Supra<br>2022 GR86 |
| Volkswagen | 2019 Golf R |

## Troubleshooting and removal

- Check `fleet\report.csv`, individual model logs and `fleet\fleet-audit.csv` inside the work directory. For a retry use a fresh work directory. Never bypass a failed capacity check.
- For missing cars check `%LOCALAPPDATA%\ViceSuite\VImenu\garage-events.log` for `Garage loaded 55`. Check the ASI and RPF loaders if the menu or models are absent.
- Handling, wheel selection, lights and seating are approximations. Automatic validation cannot guarantee every animation or visual fit. The development build registers 55 cars. An isolated setup check and RX-7 conversion passed. Deployment on another PC and long drives remain unverified.
- To remove, close the game and restore the pre-install mods and UI backups, including the previous archive load order. A UI backup alone does not restore archives.
- Share only redacted error text when reporting problems. Do not upload build outputs, extracted content, local logs or game files.

## Credits

Uses [Vice City Studio](https://github.com/DVS-code/Vice-City-Studio) and its bundled vicerpf, plus [VImenu](https://github.com/PEVsufferer/VImenu) with the included [GPLv3 garage changes](LICENSE-VImenu). Stock performance references come from [Forza6 DB](https://forza6-db.milleni.me/). The repository includes configuration, numeric wheel descriptors and matching rules. All vehicle geometry and previews are generated locally.

## Release sources

The Windows ZIP contains the importer sources plus two compiled tools. VImenu is built from [this revision](https://github.com/PEVsufferer/VImenu/tree/4f437aac41410edbe94366ac04524a43cccafa45) with garage.patch. The matching tests are included in garage.patch. Skip the legacy tests.patch. vicerpf uses [this Studio revision](https://github.com/DVS-code/Vice-City-Studio/tree/4547f6f9949770db4bb69e2ff402519cf293ab48) with addon.patch. See fleet.py for exact build commands, runtime.py for dependency hashes and the ZIP licenses folder for notices. Build tools are compiled locally for release. The verified Studio installer is read as an archive for its command-line converter, loader and public name index.
