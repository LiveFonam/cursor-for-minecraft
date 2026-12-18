# Fighter weights and mod builds

Every trained fighter we have kept, from the strongest to the weak early ones, for UHC (Ultra Hardcore) and for the axe duel, plus the built Fabric mod. They are on the [release page](../../releases/tag/weights-v1), one zip per fighter. Each zip holds the weights and a `README.txt`: what the fighter is, its tier, its best known results and how to load it. `MANIFEST.txt` on the same page lists the size and SHA-256 of every file.

Unzip a pack in the root of this repository, so its folder sits next to `bridge/` and `fighter/`.

Results are per cent of rounds won, or won and lost counts. "Live" means a real Minecraft 1.21.11 server, "sim" our simulator. Dominance is a third party PvP bot with a hard and a machine setting, and the Dominance and SynthSarcasm copies are our simulator clones of those bots.

## UHC

MaskablePPO networks (sb3-contrib) with the 247 inputs and 12 action heads of `fighter/src/fighter/uhc_obs.py`. They run with the code in this repository: `bridge/uhc_bench.js` on a live server, `fighter.cross_match` in the simulator. Loading one needs the `fighter` package (`fighter/`) installed.

| Tier | Name | What it beats | File | Size | How to load |
|---|---|---|---|---|---|
| best | fAW (UHC-G93-X4 with the evolved melee slot) | Live vs Dominance: hard 35 won 5 lost, machine 21 won 19 lost | [uhc-best-faw.zip](../../releases/download/weights-v1/uhc-best-faw.zip) | 10.7 MB | `bash uhc-best-faw/run-faw.sh --dry`, every switch is in this repository |
| good | UHC-G93-X4 with the rule profile | Live vs Dominance hard: 25 won 15 lost with the full profile. The plain network: hard 21-19, machine 20-20 | [uhc-good-g93-rules.zip](../../releases/download/weights-v1/uhc-good-g93-rules.zip) | 10.7 MB | `bash uhc-good-g93-rules/run-rules.sh --dry`. The rule set itself comes with a later code release, its switches are listed in the pack |
| mid | UHC-G81-X6 | Sim, flat ground, 125 rounds a row: SynthSarcasm copy 97.6, kit_fighter 74.2, archer 41.6 | [uhc-mid-g81-x6.zip](../../releases/download/weights-v1/uhc-mid-g81-x6.zip) | 10.9 MB | `uhc_bench.js --model ../uhc-mid-g81-x6/UHC-G81-X6.zip --experts melee=scripted-guard --flat` |
| mid | UHC-G91-X2 | Sim, 125 rounds a row: SynthSarcasm copy 125 won of 125, kit_fighter 124, archer 116 | [uhc-mid-g91-x2.zip](../../releases/download/weights-v1/uhc-mid-g91-x2.zip) | 10.8 MB | same as above, also in `weights/uhc/` |
| weak | UHC-G81-X1 | Sim, decided rounds: SynthSarcasm copy 43.1 (53 won, 70 lost) | [uhc-weak-g81-x1.zip](../../releases/download/weights-v1/uhc-weak-g81-x1.zip) | 10.9 MB | same as above |
| human | UHC-HA1-X1 (human profile) | Sim with the profile: panel mean 80.8, Dominance copy 144 won 56 lost | [human-uhc-ha1.zip](../../releases/download/weights-v1/human-uhc-ha1.zip) | 10.7 MB | `UHC_HUMAN=1` in the simulator (`fighter/src/fighter/human.py`). The live human view comes with a later code release |

The base switches every UHC fighter was trained and measured with:

```sh
export UHC_SCRIPTS_WIN=1 UHC_EAT_RANGE=0 UHC_CLOSE_IN=64 UHC_ANTI_TOWER=1 UHC_UNSTICK=1 UHC_SMART_AXE=1 UHC_NO_COVER=1
```

A check with no server, from `bridge/`:

```sh
node uhc_bench.js --model ../uhc-mid-g91-x2/UHC-G91-X2.zip --experts melee=scripted-guard --flat --dry
```

## Axe

MaskablePPO checkpoints (sb3-contrib) of the axe fighter, 126 inputs and 11 action heads: `checkpoint/model.zip`, `checkpoint/vecnormalize.pkl` (the input scaling), `checkpoint/stage.json` (training settings) and `strategies.json` (the strategy it plays). The [Fabric mod](mods/fabric/README.md) plays G70, G22 and G20 as its hard, medium and easy levels. The Python axe bot client that feeds the other versions in a live game comes with a later code release. Until then every checkpoint loads and answers in Python as its `README.txt` shows.

| Tier | Name | What it beats | File | Size | How to load |
|---|---|---|---|---|---|
| best | generation 12 m37 | Sim vs the Dominance copy, decided rounds: hard 54.5, machine 49.0 | [axe-best-gen12-m37.zip](../../releases/download/weights-v1/axe-best-gen12-m37.zip) | 2.4 MB | `MaskablePPO.load` plus the scaling pickle |
| best | generation 12 m39 | Sim vs the Dominance copy: hard 51.2, machine 50.2 | [axe-best-gen12-m39.zip](../../releases/download/weights-v1/axe-best-gen12-m39.zip) | 2.4 MB | same |
| best | pbt08m13 | Live vs Dominance: hard 15 won 25 lost, machine 15 won 24 lost | [axe-best-pbt08m13.zip](../../releases/download/weights-v1/axe-best-pbt08m13.zip) | 2.4 MB | same |
| good | AXE-G70-X145 | Live: mineflayer-pvp 40-0, a sweat-sword bot 37-3, a custom-pvp bot 36-4 | [axe-good-g70.zip](../../releases/download/weights-v1/axe-good-g70.zip) | 2.9 MB | in the mod as `hard`, or `MaskablePPO.load` |
| good | ra2 | Live vs Dominance, decided rounds: hard 13 won 18 lost, machine 7 won 29 lost | [axe-good-ra2.zip](../../releases/download/weights-v1/axe-good-ra2.zip) | 2.4 MB | `MaskablePPO.load` |
| mid | AXE-G22-X97 | Live vs the SynthSarcasm client: 14 to 18 won of 40. Sim: 54 vs G20 | [axe-mid-g22.zip](../../releases/download/weights-v1/axe-mid-g22.zip) | 2.9 MB | in the mod as `medium`, or `MaskablePPO.load` |
| weak | AXE-G20-X97 | Live vs the SynthSarcasm client: 10 won of 40 | [axe-weak-g20.zip](../../releases/download/weights-v1/axe-weak-g20.zip) | 2.9 MB | in the mod as `easy`, or `MaskablePPO.load` |
| human | hev1 v0002 (human profile) | Sim, both sides under the human profile, 400 rounds a row: Dominance copy hard 71.0, machine 75.0, panel 88.0 | [human-axe-hev1.zip](../../releases/download/weights-v1/human-axe-hev1.zip) | 3.2 MB | `MaskablePPO.load`, the human settings and the shooter network are in the pack |
| human | AXE-H70-X175 (human profile) | Sim, both sides human: sweat-sword bot 85.0, SynthSarcasm copy 58.2, Dominance copy 41.5 | [human-axe-h70.zip](../../releases/download/weights-v1/human-axe-h70.zip) | 3.2 MB | same |

```python
import pickle
from sb3_contrib import MaskablePPO

model = MaskablePPO.load("checkpoint/model.zip", device="cpu")
with open("checkpoint/vecnormalize.pkl", "rb") as f:
    scaling = pickle.load(f)
action, _ = model.predict(scaling.normalize_obs(raw_obs), action_masks=masks, deterministic=True)
```

## Mod builds

The Fabric mod of [mods/fabric](mods/fabric/README.md) and [mods/fabric-mc26.4](mods/fabric-mc26.4/README.md), built. Put the jar in the `mods` folder of a Fabric server or a Fabric client next to Fabric API.

| Minecraft | File | Size |
|---|---|---|
| 1.21.11 | [fighting-neural-networks-0.1.0+mc1.21.11.jar](../../releases/download/weights-v1/fighting-neural-networks-0.1.0+mc1.21.11.jar) | 1.9 MB |
| 26.4 | [fighting-neural-networks-0.1.0+mc26.4.jar](../../releases/download/weights-v1/fighting-neural-networks-0.1.0+mc26.4.jar) | 1.9 MB |

The 26.4 build of the join feature has not been tested on a live server yet.
