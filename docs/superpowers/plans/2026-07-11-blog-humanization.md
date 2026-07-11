# RustNet Blog Humanization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite the RustNet blog series in an original, friendly, step-by-step tutorial voice while preserving all technical content.

**Architecture:** Treat each Markdown article as an independent editorial unit, beginning with the index and introductory posts, continuing through the implementation posts, and ending with integration and lessons learned. After all prose edits, run repository-wide structural and punctuation checks and manually review the resulting diff.

**Tech Stack:** Markdown, PowerShell, ripgrep, Git

## Global Constraints

- Preserve the existing technical depth, facts, examples, formulas, code samples, commands, headings, and links.
- Use shorter sentences, direct transitions, plain language, and step-by-step tutorial pacing.
- Do not copy thenewboston's distinctive wording or catchphrases.
- Remove em dashes and prose double dashes.
- Preserve command flags, Markdown table separators, and diagram lines whose hyphens are structural.

---

### Task 1: Rewrite the series introduction

**Files:**
- Modify: `docs/blog/README.md`
- Modify: `docs/blog/part-01-the-idea.md`
- Modify: `docs/blog/part-02-tensors.md`

- [ ] Rewrite the prose with conversational tutorial pacing while preserving headings, links, technical claims, and code.
- [ ] Replace prose em dashes with punctuation suited to each sentence.
- [ ] Run `rg -n "—" docs/blog/README.md docs/blog/part-01-the-idea.md docs/blog/part-02-tensors.md` and expect no matches.
- [ ] Review `git diff -- docs/blog/README.md docs/blog/part-01-the-idea.md docs/blog/part-02-tensors.md` for content preservation.

### Task 2: Rewrite the data pipeline posts

**Files:**
- Modify: `docs/blog/part-03-exporting-weights.md`
- Modify: `docs/blog/part-04-the-loader.md`

- [ ] Rewrite explanations so each new format or loader concept is introduced before implementation details.
- [ ] Preserve file-format facts, tensor counts, byte sizes, code, and validation behavior.
- [ ] Run `rg -n "—" docs/blog/part-03-exporting-weights.md docs/blog/part-04-the-loader.md` and expect no matches.
- [ ] Review the two-file diff for factual drift.

### Task 3: Rewrite the layer implementation posts

**Files:**
- Modify: `docs/blog/part-05-convolution.md`
- Modify: `docs/blog/part-06-supporting-layers.md`

- [ ] Rewrite dense mathematical passages as guided, step-by-step explanations.
- [ ] Preserve formulas, code blocks, tensor shapes, test tolerances, and test results.
- [ ] Run `rg -n "—" docs/blog/part-05-convolution.md docs/blog/part-06-supporting-layers.md` and expect no matches.
- [ ] Review the two-file diff for changed mathematical meaning.

### Task 4: Rewrite model assembly and verification

**Files:**
- Modify: `docs/blog/part-07-mobilenetv2.md`
- Modify: `docs/blog/part-08-matching-pytorch.md`

- [ ] Rewrite model construction and debugging as a clear sequence of actions and discoveries.
- [ ] Preserve architecture details, commands, flags, performance figures, and checkpoint behavior.
- [ ] Run `rg -n "—" docs/blog/part-07-mobilenetv2.md docs/blog/part-08-matching-pytorch.md` and expect no matches.
- [ ] Review every remaining `--` occurrence and retain required command flags only.

### Task 5: Rewrite the finished workflow and retrospective

**Files:**
- Modify: `docs/blog/part-09-jpeg-to-samoyed.md`
- Modify: `docs/blog/part-10-lessons-learned.md`

- [ ] Rewrite the CLI walkthrough and lessons as friendly, direct guidance.
- [ ] Preserve preprocessing details, output, commands, conclusions, and future-work items.
- [ ] Run `rg -n "—" docs/blog/part-09-jpeg-to-samoyed.md docs/blog/part-10-lessons-learned.md` and expect no matches.
- [ ] Review the two-file diff for technical and narrative continuity.

### Task 6: Verify the complete series

**Files:**
- Verify: `docs/blog/*.md`

- [ ] Run `rg -n "—" docs/blog` and expect no matches.
- [ ] Run `rg -n -- "--" docs/blog` and inspect every match as a command flag or Markdown structure.
- [ ] Count fenced code delimiters per file and confirm each count is even.
- [ ] Run `git diff --check` and expect no whitespace errors.
- [ ] Run `git diff --stat` and confirm all eleven intended Markdown files changed.
- [ ] Read the complete diff once for accidental technical changes, broken links, or inconsistent voice.
