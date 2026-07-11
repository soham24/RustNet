# RustNet Blog Humanization Design

## Goal

Rewrite the RustNet blog series in a friendly, conversational tutorial voice inspired by the approachable teaching qualities of thenewboston, without copying any distinctive wording or catchphrases.

## Scope

The rewrite covers `docs/blog/README.md` and all ten posts in `docs/blog/part-01-the-idea.md` through `docs/blog/part-10-lessons-learned.md`.

## Content Rules

- Preserve the existing technical depth, facts, examples, formulas, code samples, commands, headings, and links.
- Explain ideas with shorter sentences, direct transitions, and step-by-step tutorial pacing.
- Prefer plain language and briefly orient the reader before dense technical sections.
- Keep the author's first-person account where it helps the narrative.
- Do not imitate thenewboston's exact voice, signature phrases, or catchphrases.

## Punctuation Rules

- Remove em dashes and double dashes used as prose punctuation.
- Replace them with periods, commas, colons, parentheses, or rewritten sentences, depending on meaning.
- Preserve double hyphens that are required inside commands and flags, including `--release`, `--ignored`, and `--manifest-path`.
- Preserve diagram lines and Markdown table separators where hyphens have structural meaning.

## Verification

- Search all rewritten Markdown files for remaining em dashes and review every match.
- Search for `--` and confirm every remaining match is a command flag or Markdown structure.
- Confirm fenced code blocks remain balanced.
- Confirm all ten posts and the series index remain present and linked.
- Review the diff to ensure no technical claims or code samples were accidentally changed.
