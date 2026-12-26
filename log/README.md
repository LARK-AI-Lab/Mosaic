# Mosaic Training Logs

This directory contains logs of the training runs behind the results reported in the Mosaic paper. Each file records a metric's value at each logged training step.

## Notes on the Logs

- **Checkpoint selection.** Across all settings, we used the checkpoint from iteration 59 for every experiment reported in the paper's tables and figures.
- **Metric names.** Some metric keys and filenames contain `ms_grpo` because we called Mosaic *Ms.GRPO* during the experiments. Both names refer to the same method and implementation. No gap between them.
- **Missing steps.** A very small number of data points were omitted from the previous version, as these points are failures in the search, visit, or judge API disrupted the corresponding training steps. But this did not affect the checkpoints we obtained or any of the conclusions.
- **Data source.** All data in this directory come exclusively from the logs of our actual training runs and are consistent with the results presented in the revised paper.

## Checkpoints

All six checkpoints are available in the [Mosaic collection on Hugging Face](https://huggingface.co/collections/sapphirex/mosaic-multi-session-agentic-rl).

| Setting | Method | Hugging Face checkpoint (iteration 59) |
| --- | --- | --- |
| Single session | GRPO | [qwen3.5-4b-ft-grpo](https://huggingface.co/sapphirex/qwen3.5-4b-ft-grpo) |
| Single session | IGPO | [qwen3.5-4b-ft-igpo](https://huggingface.co/sapphirex/qwen3.5-4b-ft-igpo) |
| Context compaction | Broadcasting | [qwen3.5-4b-ft-broadcast-compact](https://huggingface.co/sapphirex/qwen3.5-4b-ft-broadcast-compact) |
| Context compaction | Mosaic | [qwen3.5-4b-ft-mosaic-compact](https://huggingface.co/sapphirex/qwen3.5-4b-ft-mosaic-compact) |
| Subagent forking | Broadcasting | [qwen3.5-4b-ft-broadcast-subagent](https://huggingface.co/sapphirex/qwen3.5-4b-ft-broadcast-subagent) |
| Subagent forking | Mosaic | [qwen3.5-4b-ft-mosaic-subagent](https://huggingface.co/sapphirex/qwen3.5-4b-ft-mosaic-subagent) |

## How to Reproduce the Results

For both training and evaluation, start with the setup and data preparation instructions in the [repository README](../README.md). Its [How to run](../README.md#how-to-run) section lists the training commands for context compaction and subagent forking.

## Erratum for Figure 4(d) in the Original Paper

The current public versions of the Mosaic paper, including those on arXiv and OpenReview, contain an error in Figure 4(d). The curves labeled **“Broadcasting mean”** and **“Mosaic mean”** were placeholders. We used them because an earlier version of our multi-session RL code for the subagent setting logged session counts incorrectly in TensorBoard. We did not export either curve directly from the training logs. The first author failed to check the figure carefully enough before submission, allowing both wrong curves to appear in the public versions. An attentive reader spotted the error and brought it to our attention. In response, we have made a [revised version of the paper (PDF)](../paper/paper_revised.pdf) available in this repository. We commit to including the correct curves in all future public revisions of the paper. We have already started rerunning training in the subagent setting.

We, the authors, affirm that **these two incorrect curves have no bearing on the effectiveness of Mosaic or on the evidence, reasoning, and conclusions for any of the paper's research questions**. This includes the results presented in Tables 1 and 2, Figures 4(a) and 4(c), Figure 5 and other contents of the original public versions. The sole purpose of the two mean curves was to illustrate how session counts changed over the course of training, a trend also visible in the maximum session count curves. We used neither mean curve to compare methods or to claim that one method outperformed another.

We therefore remain fully confident that the method presented in the paper and this repository is effective and reproducible. We sincerely apologize to our readers who have followed our work. We have also made the original training metrics and checkpoints publicly available, and we warmly invite the community to discuss our work, reproduce our results, and audit our experiments.
