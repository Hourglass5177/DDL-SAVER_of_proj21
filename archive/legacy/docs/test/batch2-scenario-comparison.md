# Batch2 分场景逐组对比

每组展示全部8项比赛指标，不同驱逐策略在同一场景下直接对比。

## LongDocQA — burst

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 68 | 389 | 82.4% | 41 | 1.2 | 0.0 | 3 | 0.2 | 12/0 |
| AdaptiveHybrid | AlwaysLoad | 65 | 383 | 82.4% | 40 | 1.2 | 0.0 | 6 | 0.2 | 12/0 |
| AdaptiveHybrid | HybridLoad | 60 | 366 | 82.4% | 42 | 1.2 | 0.0 | 3 | 0.2 | 12/0 |
| Greedy | AdaptiveLoad | 77 | 398 | 82.4% | 39 | 1.2 | 0.0 | 3 | 0.0 | 12/0 |
| Greedy | AlwaysLoad | 62 | 372 | 82.4% | 42 | 1.2 | 0.0 | 3 | 0.2 | 12/0 |
| Greedy | HybridLoad | 62 | 349 | 82.4% | 45 | 1.2 | 0.0 | 3 | 0.2 | 12/0 |
| Hybrid | AdaptiveLoad | 59 | 356 | 82.4% | 45 | 1.2 | 0.0 | 3 | 0.2 | 12/0 |
| Hybrid | AlwaysLoad | 76 | 355 | 82.4% | 45 | 1.2 | 0.0 | 7 | 0.0 | 12/0 |
| Hybrid | HybridLoad | 57 | 340 | 82.4% | 46 | 1.2 | 0.0 | 3 | 0.0 | 12/0 |
| LRU | AdaptiveLoad | 72 | 407 | 82.4% | 38 | 1.2 | 0.0 | 3 | 0.0 | 12/0 |
| LRU | AlwaysLoad | 93 | 404 | 82.4% | 39 | 1.2 | 0.0 | 4 | 0.0 | 12/0 |
| LRU | HybridLoad | 75 | 310 | 82.4% | 52 | 1.2 | 0.0 | 3 | 0.2 | 12/0 |
  **Best**: TTFT=Hybrid+HybridLoad (57ms) | E2EL=LRU+HybridLoad (310ms) | tok/s=LRU+HybridLoad (52) | CPU=LRU+HybridLoad (3%)

## LongDocQA — fixed

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 55 | 320 | 82.4% | 49 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| AdaptiveHybrid | AlwaysLoad | 59 | 334 | 82.4% | 47 | 1.2 | 0.0 | 5 | 0.2 | 12/0 |
| AdaptiveHybrid | HybridLoad | 63 | 366 | 82.4% | 43 | 1.2 | 0.0 | 4 | 0.0 | 12/0 |
| Greedy | AdaptiveLoad | 68 | 379 | 82.4% | 41 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | AlwaysLoad | 59 | 346 | 82.4% | 45 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | HybridLoad | 58 | 329 | 82.4% | 48 | 1.2 | 0.0 | 4 | 0.0 | 12/0 |
| Hybrid | AdaptiveLoad | 58 | 337 | 82.4% | 46 | 1.2 | 0.0 | 5 | 0.2 | 12/0 |
| Hybrid | AlwaysLoad | 78 | 317 | 82.4% | 50 | 1.2 | 0.0 | 7 | 0.0 | 12/0 |
| Hybrid | HybridLoad | 63 | 345 | 82.4% | 45 | 1.2 | 0.0 | 4 | 0.0 | 12/0 |
| LRU | AdaptiveLoad | 61 | 347 | 82.4% | 45 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| LRU | AlwaysLoad | 78 | 369 | 82.4% | 43 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| LRU | HybridLoad | 85 | 437 | 82.4% | 36 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
  **Best**: TTFT=AdaptiveHybrid+AdaptiveLoad (55ms) | E2EL=Hybrid+AlwaysLoad (317ms) | tok/s=Hybrid+AlwaysLoad (50) | CPU=Greedy+AdaptiveLoad (4%)

## LongDocQA — burst-idle

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 70 | 384 | 82.4% | 40 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| AdaptiveHybrid | AlwaysLoad | 82 | 359 | 82.4% | 44 | 1.2 | 0.0 | 6 | 0.2 | 12/0 |
| AdaptiveHybrid | HybridLoad | 58 | 342 | 82.4% | 46 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | AdaptiveLoad | 74 | 360 | 82.4% | 44 | 1.2 | 0.0 | 4 | 0.0 | 12/0 |
| Greedy | AlwaysLoad | 64 | 360 | 82.4% | 43 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | HybridLoad | 66 | 386 | 82.4% | 41 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| Hybrid | AdaptiveLoad | 56 | 327 | 82.4% | 48 | 1.2 | 0.0 | 6 | 0.2 | 12/0 |
| Hybrid | AlwaysLoad | 75 | 346 | 82.4% | 46 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| Hybrid | HybridLoad | 70 | 428 | 82.4% | 36 | 1.2 | 0.0 | 7 | 0.0 | 12/0 |
| LRU | AdaptiveLoad | 74 | 357 | 82.4% | 44 | 1.2 | 0.0 | 4 | 0.2 | 12/0 |
| LRU | AlwaysLoad | 65 | 305 | 82.4% | 52 | 1.2 | 0.0 | 7 | 0.2 | 12/0 |
| LRU | HybridLoad | 73 | 325 | 82.4% | 48 | 1.2 | 0.0 | 7 | 0.2 | 12/0 |
  **Best**: TTFT=Hybrid+AdaptiveLoad (56ms) | E2EL=LRU+AlwaysLoad (305ms) | tok/s=LRU+AlwaysLoad (52) | CPU=LRU+AdaptiveLoad (4%)

## MultiChat — burst

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 74 | 350 | 74.2% | 44 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| AdaptiveHybrid | AlwaysLoad | 75 | 369 | 74.2% | 42 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| AdaptiveHybrid | HybridLoad | 72 | 334 | 74.2% | 47 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| Greedy | AdaptiveLoad | 86 | 381 | 74.2% | 41 | 3.7 | 0.0 | 4 | 0.3 | 20/0 |
| Greedy | AlwaysLoad | 88 | 441 | 74.2% | 36 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| Greedy | HybridLoad | 86 | 384 | 74.2% | 40 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| Hybrid | AdaptiveLoad | 77 | 423 | 74.2% | 37 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| Hybrid | AlwaysLoad | 72 | 364 | 74.2% | 43 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| Hybrid | HybridLoad | 87 | 404 | 74.2% | 39 | 3.7 | 0.0 | 5 | 0.3 | 20/0 |
| LRU | AdaptiveLoad | 92 | 384 | 74.2% | 41 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| LRU | AlwaysLoad | 121 | 456 | 74.2% | 35 | 3.7 | 0.0 | 4 | 0.3 | 20/0 |
| LRU | HybridLoad | 121 | 459 | 74.2% | 34 | 3.7 | 0.0 | 4 | 0.3 | 20/0 |
  **Best**: TTFT=AdaptiveHybrid+HybridLoad (72ms) | E2EL=AdaptiveHybrid+HybridLoad (334ms) | tok/s=AdaptiveHybrid+HybridLoad (47) | CPU=AdaptiveHybrid+AdaptiveLoad (4%)

## MultiChat — fixed

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 69 | 358 | 74.2% | 44 | 3.7 | 0.0 | 5 | 0.0 | 20/0 |
| AdaptiveHybrid | AlwaysLoad | 68 | 346 | 74.2% | 45 | 3.7 | 0.0 | 5 | 0.2 | 20/0 |
| AdaptiveHybrid | HybridLoad | 66 | 332 | 74.2% | 47 | 3.7 | 0.0 | 5 | 0.2 | 20/0 |
| Greedy | AdaptiveLoad | 86 | 433 | 74.2% | 36 | 3.7 | 0.0 | 5 | 0.0 | 20/0 |
| Greedy | AlwaysLoad | 79 | 371 | 74.2% | 42 | 3.7 | 0.0 | 5 | 0.0 | 20/0 |
| Greedy | HybridLoad | 76 | 348 | 74.2% | 45 | 3.7 | 0.0 | 6 | 0.3 | 20/0 |
| Hybrid | AdaptiveLoad | 72 | 347 | 74.2% | 45 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| Hybrid | AlwaysLoad | 68 | 345 | 74.2% | 45 | 3.7 | 0.0 | 5 | 0.2 | 20/0 |
| Hybrid | HybridLoad | 67 | 347 | 74.2% | 45 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| LRU | AdaptiveLoad | 76 | 352 | 74.2% | 44 | 3.7 | 0.0 | 5 | 0.0 | 20/0 |
| LRU | AlwaysLoad | 78 | 346 | 74.2% | 46 | 3.7 | 0.0 | 5 | 0.2 | 20/0 |
| LRU | HybridLoad | 80 | 333 | 74.2% | 47 | 3.7 | 0.0 | 4 | 0.3 | 20/0 |
  **Best**: TTFT=AdaptiveHybrid+HybridLoad (66ms) | E2EL=AdaptiveHybrid+HybridLoad (332ms) | tok/s=LRU+HybridLoad (47) | CPU=Hybrid+AdaptiveLoad (4%)

## MultiChat — burst-idle

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 70 | 354 | 74.2% | 45 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| AdaptiveHybrid | AlwaysLoad | 71 | 354 | 74.2% | 44 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| AdaptiveHybrid | HybridLoad | 69 | 357 | 74.2% | 44 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| Greedy | AdaptiveLoad | 84 | 391 | 74.2% | 40 | 3.7 | 0.0 | 6 | 0.3 | 20/0 |
| Greedy | AlwaysLoad | 78 | 352 | 74.2% | 44 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| Greedy | HybridLoad | 84 | 360 | 74.2% | 43 | 3.7 | 0.0 | 4 | 0.3 | 20/0 |
| Hybrid | AdaptiveLoad | 76 | 394 | 74.2% | 39 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| Hybrid | AlwaysLoad | 69 | 349 | 74.2% | 44 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| Hybrid | HybridLoad | 82 | 386 | 74.2% | 41 | 3.7 | 0.0 | 5 | 0.2 | 20/0 |
| LRU | AdaptiveLoad | 95 | 365 | 74.2% | 43 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
| LRU | AlwaysLoad | 89 | 348 | 74.2% | 46 | 3.7 | 0.0 | 4 | 0.2 | 20/0 |
| LRU | HybridLoad | 96 | 412 | 74.2% | 38 | 3.7 | 0.0 | 4 | 0.0 | 20/0 |
  **Best**: TTFT=Hybrid+AlwaysLoad (69ms) | E2EL=LRU+AlwaysLoad (348ms) | tok/s=LRU+AlwaysLoad (46) | CPU=AdaptiveHybrid+HybridLoad (4%)

## AgentTool — burst

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 88 | 400 | 88.6% | 39 | 1.7 | 0.0 | 4 | 0.3 | 12/0 |
| AdaptiveHybrid | AlwaysLoad | 94 | 400 | 88.6% | 39 | 1.7 | 0.0 | 3 | 0.0 | 12/0 |
| AdaptiveHybrid | HybridLoad | 66 | 382 | 88.6% | 42 | 1.7 | 0.0 | 4 | 0.3 | 12/0 |
| Greedy | AdaptiveLoad | 68 | 389 | 88.6% | 41 | 1.7 | 0.0 | 3 | 0.2 | 12/0 |
| Greedy | AlwaysLoad | 63 | 360 | 88.6% | 43 | 1.7 | 0.0 | 5 | 0.2 | 12/0 |
| Greedy | HybridLoad | 66 | 370 | 88.6% | 42 | 1.7 | 0.0 | 3 | 0.3 | 12/0 |
| Hybrid | AdaptiveLoad | 62 | 354 | 88.6% | 44 | 1.7 | 0.0 | 6 | 0.0 | 12/0 |
| Hybrid | AlwaysLoad | 61 | 327 | 88.6% | 48 | 1.7 | 0.0 | 3 | 0.2 | 12/0 |
| Hybrid | HybridLoad | 57 | 314 | 88.6% | 50 | 1.7 | 0.0 | 3 | 0.2 | 12/0 |
| LRU | AdaptiveLoad | 84 | 360 | 88.6% | 43 | 1.7 | 0.0 | 3 | 0.5 | 12/0 |
| LRU | AlwaysLoad | 88 | 354 | 88.6% | 45 | 1.7 | 0.0 | 3 | 0.0 | 12/0 |
| LRU | HybridLoad | 60 | 321 | 88.6% | 49 | 1.7 | 0.0 | 3 | 0.3 | 12/0 |
  **Best**: TTFT=Hybrid+HybridLoad (57ms) | E2EL=Hybrid+HybridLoad (314ms) | tok/s=Hybrid+HybridLoad (50) | CPU=Hybrid+AlwaysLoad (3%)

## AgentTool — fixed

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 66 | 349 | 88.6% | 45 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| AdaptiveHybrid | AlwaysLoad | 61 | 345 | 88.6% | 46 | 1.7 | 0.0 | 4 | 0.0 | 12/0 |
| AdaptiveHybrid | HybridLoad | 62 | 349 | 88.6% | 45 | 1.7 | 0.0 | 4 | 0.0 | 12/0 |
| Greedy | AdaptiveLoad | 64 | 361 | 88.6% | 44 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | AlwaysLoad | 61 | 319 | 88.6% | 49 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | HybridLoad | 66 | 351 | 88.6% | 45 | 1.7 | 0.0 | 4 | 0.0 | 12/0 |
| Hybrid | AdaptiveLoad | 69 | 382 | 88.6% | 41 | 1.7 | 0.0 | 6 | 0.2 | 12/0 |
| Hybrid | AlwaysLoad | 58 | 325 | 88.6% | 48 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| Hybrid | HybridLoad | 80 | 462 | 88.6% | 34 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| LRU | AdaptiveLoad | 64 | 347 | 88.6% | 46 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| LRU | AlwaysLoad | 82 | 316 | 88.6% | 51 | 1.7 | 0.0 | 4 | 0.0 | 12/0 |
| LRU | HybridLoad | 70 | 363 | 88.6% | 43 | 1.7 | 0.0 | 4 | 0.0 | 12/0 |
  **Best**: TTFT=Hybrid+AlwaysLoad (58ms) | E2EL=LRU+AlwaysLoad (316ms) | tok/s=LRU+AlwaysLoad (51) | CPU=Greedy+HybridLoad (4%)

## AgentTool — burst-idle

| Eviction | Load | TTFT | E2EL | Cache% | tok/s | CTX | AccLat | CPU% | RSS | ok |
|----------|------|------|------|--------|-------|-----|--------|------|-----|----|
| AdaptiveHybrid | AdaptiveLoad | 59 | 337 | 88.6% | 46 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| AdaptiveHybrid | AlwaysLoad | 60 | 348 | 88.6% | 45 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| AdaptiveHybrid | HybridLoad | 67 | 379 | 88.6% | 41 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| Greedy | AdaptiveLoad | 68 | 358 | 88.6% | 44 | 1.7 | 0.0 | 4 | 0.3 | 12/0 |
| Greedy | AlwaysLoad | 64 | 350 | 88.6% | 45 | 1.7 | 0.0 | 6 | 0.0 | 12/0 |
| Greedy | HybridLoad | 73 | 358 | 88.6% | 44 | 1.7 | 0.0 | 7 | 0.3 | 12/0 |
| Hybrid | AdaptiveLoad | 62 | 358 | 88.6% | 43 | 1.7 | 0.0 | 7 | 0.2 | 12/0 |
| Hybrid | AlwaysLoad | 70 | 375 | 88.6% | 42 | 1.7 | 0.0 | 6 | 0.2 | 12/0 |
| Hybrid | HybridLoad | 58 | 324 | 88.6% | 49 | 1.7 | 0.0 | 4 | 0.2 | 12/0 |
| LRU | AdaptiveLoad | 62 | 338 | 88.6% | 46 | 1.7 | 0.0 | 4 | 0.3 | 12/0 |
| LRU | AlwaysLoad | 82 | 348 | 88.6% | 45 | 1.7 | 0.0 | 4 | 0.3 | 12/0 |
| LRU | HybridLoad | 67 | 361 | 88.6% | 42 | 1.7 | 0.0 | 6 | 0.2 | 12/0 |
  **Best**: TTFT=Hybrid+HybridLoad (58ms) | E2EL=Hybrid+HybridLoad (324ms) | tok/s=Hybrid+HybridLoad (49) | CPU=Hybrid+HybridLoad (4%)
