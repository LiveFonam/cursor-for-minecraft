# Training stages

Earlier saved versions of the FNNs fighter, for checking how it improved. Each one has the same network shape and the same blocking network as `weights/best_aggressive_1v1_demo`, so only the main network's training differs.

| Stage | Training steps |
|---|---|
| `early` | 71,568,128 |
| `middle` | 91,572,480 |
| `late` | 94,573,056 |
| best, in `weights/best_aggressive_1v1_demo` | 97,573,632 |

Fight one with `./play.sh <your Minecraft name> early`.
