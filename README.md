# octo

An inference engine for one model on one machine: DeepSeek-V4.1-Flash-1214 at DeepSeek's own precision (FP4 experts, FP8 dense weights, FP8 n-gram tables, its DSpark
drafter) on four RTX 5060 Ti 16 GB with eight PCIe lanes each ("trunk", ranks 0-3), four RTX 3060 12 GB with sixteen ("helpers", ranks 4-7), 251 GB of RAM and a
twelve-core Threadripper PRO 3945WX.

**This is here to be read, not to be installed.** The split of the work, the kernels and the bus timings are made for exactly this set of cards, and it needs a driver patched for
peer-to-peer access between them. It reads the weights from a pack in Maya's ds4 layout (`src/slices.hpp` describes it); neither the pack nor the converter is in this repository.
It locks about 212 GB of RAM. All of it was written by Claude Code, working for the owner of the machine.

## Numbers

Greedy, 300 tokens written, 128K window, measured 2026-12-25. Maya is version 1.1.41, not its newest, and ran without the drafter because that was slower for it here.

| | octo | Maya 1.1.41 |
|---|---|---|
| Writing an essay / code / JSON, first run | 60 / 69 / 73 tok/s | 23 / 22 / 22 tok/s |
| the same, second run | 63 / 70 / 72 | 26 / 25 / 28 |
| First token, new prompt of 0.9K / 6.8K / 27K / 101K tokens | 1.1 / 4.7 / 17 / 62 s | 7.3 / 21 / 45 / 135 s |
| An agent's next turn (1.3K new tokens on 10K) | 1.0 s | 5.5 s |

The long prompts of this table are random words from a short list, which pick few different experts. Real text and code are read at about 1,100 tok/s instead of 1,600.

One request at a time, no pictures, about three minutes to start.

## What it does differently

- **One long kernel a card for a whole decode step.** The cards talk to each other and to the CPU through mailboxes (peer memory, page-locked RAM) while the kernel
  runs; nothing is launched, scheduled or synchronized by the driver between layers. A word nobody has written yet is a certain NaN, so every reader knows what is there.
- **Every dense matrix is split four ways** over the trunk cards inside that kernel; **every expert is split over all eight cards** in proportion to what their memory
  can do (320 rows on a trunk card, 256 on a helper). A miss therefore comes in over eight buses at once.
- **Products on the tensor cores** with FP4 weights as they are on disk: inputs of fifteen bits cut in digits, sums in FP32 (`tc.cuh`). Nothing is requantized.
- **VRAM and RAM hold one copy of the experts between them.** What leaves VRAM goes back to RAM: from the trunk cards between windows, ahead of time; from the helpers just
  before the load that takes its place. The CPU routes, plans, and guesses the next layer's experts from the layer before.
- **Prompts are read in chunks of 4,096 tokens, a layer at a time** (`batch.*`): an expert crosses the bus once a chunk, and only to the helpers, whose buses are twice as
  wide; they compute the trunk cards' rows of it too. Card-to-card copies are slow here (5 GB/s a card), so everything goes through RAM.
- **Speculation** with the model's own drafter, as many tokens as pay at the moment (`session.cpp`).
- Conversations stay in RAM: going back to an old one, or branching off it, costs a copy instead of reading it again.

## Files

`engine.*` cards, weights, mailboxes, the conductor of a window; `trunk.cu`, `helper.cu`, `experts.cuh`, `rows.cuh`, `kernels.cuh`, `tc.cuh` the decode kernels; `cache.*` where every
expert lies and how it moves; `reader.hpp`, `batch.*`, `batch_t.cu`, `batch_x.cu`, `sweep.cuh` the prompt reader; `engram.*` the n-gram tables; `session.*` prompts, drafts, sampling,
conversations; `serve.cpp` the line protocol for [Maya](https://github.com/mw00/project-maya)'s HTTP server, which it runs behind (`serve/octo.example.json`); `slices.*` files to tiles; `main.cpp` tests and measurements. The branch `crew` has the CPU as a ninth card: exact, but slower.

## Build and check

`make -j8` (CUDA 13.1). Then, with nothing else on the cards and 215 GB of RAM free :

- `build/octo --verify` compares every weight on the cards and in RAM with the files. **Run it after every change to `cache.*` or to the loading.**
- `build/octo --ids ref/ids_c.json --ref ref/f32_c --mix WWrWwW` compares the logits with those of `tools/ref_forward.py`, a slow PyTorch forward pass written after DeepSeek's published
  `inference/model.py`. **That is our own rewrite, not DeepSeek's code**, so a misunderstanding common to both would not show. On one text of 1,264 tokens the KL is about 4.5e-3 and the first
  choice is the same in 97% of 744 places. For scale: the PyTorch pass differs by 1e-2 from itself between activations left in FP32, as here, and rounded to FP8, as DeepSeek's kernels do.
  The number is the same for all ways of reading. **A higher one that stays all through a run and changes from start to start means damaged weights.**
- `tools/serve_test.py PORT`, `tools/soak.py PORT MINUTES` against a running server: tool calls, follow-ups, branches, given-up requests, answers that can be checked.

## Learned the hard way

- A round queue that several cards read must wait for the slowest. It waited for card 0 only: in some starts hundreds of experts' rows stayed zero, and the text still looked fine.
- The driver's own page-locked memory (`cudaHostAlloc`) is copied a quarter faster than registered pages. Lock it before the experts fill the RAM: afterwards 3 GB take 48 s.
- Buses: a trunk card 14 GB/s, a helper 26, all eight together 115 (then RAM is the limit). RAM alone reads at 76-80 GB/s from the CPU, 47 while the helpers load.
- Tensor cores with FP32 sums reach 27 T products/s on the 5060 Ti and 26 T on the 3060. Arrays kept in registers must be indexed with constant loop bounds, or they land in slow memory: four times slower.
- A write to another card's memory that needs a new address translation holds up everything behind it: what the cards write to each other lies in as few 2 MB pages as possible.
- Writing waits for the trunk cards' eight lanes: 10% of the experts wanted are not in VRAM, and their part takes 185 us each. What did not help: the CPU computing that part (branch `crew`),
  the helpers saving what leaves ahead of time (their loads got 40% shorter, the total did not), cleverer eviction (`tools/evict_sim.cpp`: least recently used is within 2% of the best rule).
- A mailbox used twice needs two copies in turn, also from one window to the next.
