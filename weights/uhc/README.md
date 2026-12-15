# UHC fighter weights

2 saved UHC fight networks, both MaskablePPO models from sb3-contrib with the 247 inputs and 12 action heads of `fighter/src/fighter/uhc_obs.py`.

| File | What it is |
|---|---|
| `UHC-G91-X2.zip` | The UHC fighter trained on flat ground with the tier test kit, the SynthSarcasm copy in its mix. About 91 million steps in total. |
| `UHC-G93-X4.zip` | `UHC-G91-X2` trained 4 million steps further with extra hazard opponents in the mix (a lava dropper, a water runner and far tower archers), about 95 million steps in total. Those opponents are not part of this package, but the inputs and heads are the same, so it loads and plays with the code here. |

## The settings they play with

Both were trained and measured with the scripted survival layer, the scripted melee slot in its `scripted-guard` form, flat ground, and these switches.

```sh
export UHC_SCRIPTS_WIN=1 UHC_EAT_RANGE=0 UHC_CLOSE_IN=64 UHC_ANTI_TOWER=1 UHC_UNSTICK=1 UHC_SMART_AXE=1 UHC_NO_COVER=1
```

Without them the network still loads, but it fights with layers it never trained with, and its numbers mean something else.

The kit is the tier test UHC kit, `TIER_KIT_RULES` in `fighter/src/fighter/uhc.py` on the simulator side and `KIT` in `bridge/uhc_bench.js` on a live server: a diamond sword and axe, a shield in the off hand, golden apples, 128 planks, 4 water buckets, 2 lava buckets, 8 cobwebs, a bow, a crossbow and 10 arrows, under diamond armour. A live server also hands out a diamond pickaxe, which the simulator does not model.

## Loading one

On a live server, from `bridge/`, with the fighter package installed for the Python that `UHC_PYTHON` names (default `python3`):

```sh
RCON_PASSWORD=<rcon.password of the server> node uhc_bench.js --model ../weights/uhc/UHC-G93-X4.zip \
  --experts melee=scripted-guard --flat \
  --host 127.0.0.1 --port <server port> --user uhcfighter --opponent <player name> --rounds 25
```

`--dry` runs the same loop against a fake client with no server, which is the quickest check that a model loads and answers every decision.

```sh
node uhc_bench.js --model ../weights/uhc/UHC-G91-X2.zip --experts melee=scripted-guard --flat --dry
```

In the simulator, from `fighter/`:

```sh
PYTHONPATH=src python -m fighter.cross_match --model ../weights/uhc/UHC-G93-X4.zip \
  --scripted pvp_sweat --case "full kit" --experts melee=scripted-guard --scripts
```
