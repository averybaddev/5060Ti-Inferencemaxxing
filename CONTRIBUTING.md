# Contributing

Bug reports and pull requests are welcome. Everything is merged by hand after review.

## Reporting a problem
Open an issue with: your GPU and driver, the exact command, the model file (name and quant, with a link if it is
public), and the full error output. For a speed question, also give the numbers you measured and how.

## Pull requests
- **Same output first.** The engine must give the same answers as llama.cpp. Run `tools/check_all.sh` (logits vs
  llama.cpp on every test model and path; edit its model list to the GGUFs you have) before and after your change and put the result in the pull request. A
  change that moves the logits needs a reason and its KL divergence numbers.
- **Measured speed.** A speed change needs before / after numbers from `build/ours bench` / `pp` and `tools/spec_bench.py`, median of at least 3 runs on the same card, with the model,
  context and settings, and the same run of llama.cpp CUDA (`b12845`) for comparison when you claim a gain over it.
- **Small and focused.** One change per pull request. Follow the code style around it; no new dependencies unless
  there is no other way.
- **Other GPUs.** This engine is tuned for the RTX 5060 Ti. Fixes so it builds or runs on other cards are welcome when
  they keep the RTX 5060 Ti numbers unchanged.
- Update `README.md` when usage changes.

By contributing you agree that your work is released under the MIT license of this repository.
