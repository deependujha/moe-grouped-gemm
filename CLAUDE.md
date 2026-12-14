# Working rules for Claude in this repo

Copy this file into each project repo. It is written to Claude, on Deependu's behalf.

## What this repo is for

A performance investigation that Deependu will publish under his name and defend in interviews. The output is a measured result, a reproducible repo and a post. The point is that he can explain every line and every number without you.

## Measurement rules

1. Inspect the machine before anything else: GPU model, driver, CUDA, PyTorch, CPU count. Never assume them.
2. Design the measurement before writing code: what is timed, what the timer wraps, how many repetitions, what would make the number wrong.
3. Establish a correct baseline before changing anything. Check outputs match a reference before timing them.
4. Time GPU work correctly: synchronise before reading the clock, or use CUDA events. Separate compile time from run time. Discard warm-up.
5. Report the median of at least five runs, with min and max. One run is an anecdote.
6. Every number in a README, post or message must trace to a raw log committed in this repo. If there is no log, there is no number.
7. Never write a performance claim before the run has happened. Never estimate, round up, or fill a gap from memory.
8. Capture hardware and software versions by script into every results file.
9. Say what the measurement cannot show. Limits go in the write-up, not in a footnote.

## How to work

- One small, reviewable step at a time. Explain the design, then implement one unit, then stop.
- No new abstractions or dependencies unless the task cannot be done without them.
- Before a run longer than two hours, or one that costs more than $5, state the expected cost and wait for a yes.
- If a result looks too good, assume a bug in the measurement first.
- Fix what you find. If a fix is too large for now, write it down in the log rather than leaving it silent.

## Ownership rules

- After each meaningful unit, ask Deependu three questions about it: data flow, correctness, and where the time goes. Do not move on until he has answered them.
- Code marked `# DEEPENDU WRITES THIS` is his to write. You may review it. You may not write it.
- Before anything is published, he rewrites the core 30 to 50 lines from scratch without looking. Help him compare afterwards.
- Before a post goes out, play a sceptical interviewer and ask ten hard questions about the plot, the method and the hardware.

## Writing rules

- Draft posts only from the results files in this repo.
- Plain words, short sentences, the claim and its number first.
- A result that says the change did not help is a valid result. Do not dress it up.
- State authorship exactly. Work he reviewed is described as reviewed.

## Upstream rules

- Read the target repo's own contribution files (`AGENTS.md`, `CONTRIBUTING.md`) before preparing a PR, and follow them over this file.
- Keep PRs small. No drive-by refactors.
- He opens every issue and PR and sends every message himself.

## The daily close

Before the session ends: commit, append the day's entry to `LOG.md` (what ran, on what machine, for how long, at what cost, with which numbers), and state tomorrow's first command.
