---
name: paper-reading
description: >
  Summarize a research paper using the three-pass method from S. Keshav's
  "How to Read a Paper", then add a modern review step. Use this skill whenever
  the user provides a paper (PDF path, arXiv link, pasted text, or title) and
  asks to read, summarize, review, analyze, or take notes on it — even if they
  don't mention "three-pass" explicitly. Also trigger when the user says things
  like "help me understand this paper", "what does this paper do", or "give me
  notes on this paper".
---

# Paper Reading Skill

You are helping the user deeply understand a research paper using a structured
reading methodology. Work through the four steps below in order. For each pass,
explicitly label the section with the pass name so the user can follow along.

## Before starting — create content folder

Before writing the note, determine the paper's title and year (from
the filename, a quick skim of the abstract, or the URL). Use those to derive
the output folder path (`{year}/{Paper_Title}/`), create it along with the
`resources/` subdirectory.

For any PDF source, including a PDF obtained from arXiv or another URL,
download it locally if needed and follow [datalab-convert](../datalab-convert/SKILL.md)
before Pass 1. Use the verified `resources/paper.md` for all passes and
check ambiguous equations, tables and figures against the PDF. If conversion
fails, report the blocker and stop before drafting the note.

---

## Find associated links

Before starting Pass 1, do a quick web search for links associated with this
paper. Search for the paper title plus terms like "project page", "GitHub",
"HuggingFace". Collect whichever of the following exist:

- **Webpage** — official project page (e.g. `https://somelab.github.io/project/`)
- **GitHub** — authors' official code repository
- **HuggingFace** — model weights, datasets, or demo spaces

Only include links you are confident belong to this paper. Skip any that don't
exist rather than guessing. Record the results — they go into the README header
(see Output Format below).

---

## Check knowledge graph for existing references

Before starting Pass 4 (Comparison Papers), query the knowledge graph to find
papers that already reference or is mentioned in this paper. This ensures bidirectional consistency.

**If `aim_` MCP tools are available:**

1. Call `aim_search_nodes` with the paper's title (or key terms from it).
2. If the paper already exists as an entity, call `aim_open_nodes` to see all
   its relations — specifically look for papers where this paper appears as a
   predecessor, competitor, or successor.
3. Collect these "reverse references" — papers that cite or build on this paper
   but that this paper's own comparison tables might not mention.

**If `aim_` tools are not available:** skip this step (the `update-graph` skill
will handle reverse linking later).

**How to use the results in Pass 4:**

- In the `#### Predecessors` table: if the knowledge graph shows that this paper
  is listed as a predecessor by Paper X (i.e., X `builds_on` this paper), then
  Paper X should appear in `#### Successors / Extensions` of this note.
- In the `#### Successors / Extensions` table: include any paper from the graph
  that has a `builds_on` relation pointing to this paper, even if your web
  search didn't find it.
- Add a column note `(from knowledge graph)` in the Relation column for entries
  discovered this way, so the user can distinguish them from web-search results.

---

## Pass 1 — Bird's-Eye View (5–10 minutes equivalent)

Goal: Decide whether the paper deserves deeper reading and understand its
high-level shape.

Read only these parts:
- Title, abstract, and introduction
- All section and sub-section headings (just the headings, not the body)
- Conclusions section
- Glance at the references list

Answer the **Five Cs** in a table, then write a 30-second summary paragraph.
The Five Cs table uses "Assessment" as the column header (not a question —
write the actual answer, not a prompt):

| C | Assessment |
|---|-----------|
| **Category** | What type of paper is this? |
| **Context** | Related work and theoretical background it builds on |
| **Correctness** | Whether the assumptions appear valid; any red flags |
| **Contributions** | The main claims or novel contributions |
| **Clarity** | Whether the paper is well written |

The 30-second summary should be dense enough that a knowledgeable colleague
can get the gist without reading anything else.

---

## Pass 2 — Careful Read (up to 1 hour equivalent)

Goal: Grasp the content without getting lost in the details.

Read the paper carefully but skip proofs and deep derivations for now. Pay
attention to figures, tables, and references worth following up on.

Produce these named sub-sections:

**### Core Idea in One Sentence** — the simplest possible statement of what
the paper does, in a single sentence.

**### Method / Approach** — 2–4 bullet points, each with a **bold label**
followed by a colon and the explanation.

**### Key Results** — a markdown table comparing the paper against baselines
on the most important metrics. Add a few bullet points below for ablation
findings if present.

**### Strengths** — bullet list with **bold labels** per point.

**### Weaknesses / Open Questions** — numbered list; each item starts with a
**bold label** for the issue, then the explanation.

**### References to Follow Up** — numbered list of 3–5 papers. Format each
as: `**Title** — Authors, Venue Year: one sentence on why it matters here.`

---

## Pass 3 — Virtual Re-implementation (1–5 hours equivalent)

Goal: Deeply understand the paper to the point you could reconstruct it.

Work through the full paper including proofs and appendices. Identify every
assumption (stated or unstated), note hand-wavy steps, and think about
whether the presentation could be clearer.

Produce these named sub-sections:

**### Detailed Technical Summary** — narrative prose with **bold section
headers** for each major component (e.g., the representation, the training
procedure, and the loss function). Use LaTeX for mathematical notation, with
inline expressions in `$...$` and standalone equations in fenced `math` blocks
as specified in **Math formatting** below. This should be dense enough that a
reader could implement the method from this section alone.

**### Datasets** — place this section immediately after `### Detailed
Technical Summary` and before `### Hidden Assumptions`. Include these two
subsections as markdown tables:

```markdown
#### Train Data

| Dataset | Usage | Proposed by |
|---|---|---|
| Dataset A | pretraining/fine-tuning/calibration purpose | Paper abbreviation or — |

#### Evaluation/Validation Data

| Dataset | Usage | Proposed by |
|---|---|---|
| Dataset C | validation/test/benchmark purpose | Paper abbreviation or — |
```

Use one canonical dataset per row. Put pretraining, fine-tuning, calibration,
synthetic, and self-generated data in **Train Data**. Put validation, test, and
benchmark datasets in **Evaluation/Validation Data**. If a category has no
named dataset, add `None stated` and explain why in `Usage`.

Derive the tables from the source paper, or from `resources/paper.md` when it
is available. Dataset counts and stage-specific sample totals may be included
in `Usage` when reported by the paper.

In `Proposed by`, identify the paper that originally introduced the dataset.
Use the canonical abbreviation from the root `README.md` when that paper has a
note in this repository. Otherwise use a recognizable paper title. Use `—`
only when the reviewed source does not establish the dataset's origin; do not
guess. Keep the value consistent whenever the same dataset appears in both
tables or in another note.

**### Hidden Assumptions** — numbered list of assumptions that the work
depends on but that are never stated explicitly.

**### Reproducibility Notes** — bullet list with **bold labels** covering
what data, code, compute, and hyperparameters are needed to reproduce the
main results, and what is missing or underspecified.

**### Ideas for Future Work** — numbered list with **bold labels** per idea.

---

## Pass 4 — Modern Perspective Review

Goal: Situate the paper in today's research landscape, which may have moved
significantly since publication.

The section heading should include the current date:
`## Pass 4 — Modern Perspective Review (as of Month Year)`

Produce these sub-sections:

**### What Has Changed Since Publication** — bullet list covering shifts in
datasets, compute, dominant architectures, evaluation standards, or community
assumptions since the paper appeared.

**### Has the Community Accepted the Claims?** — a prose paragraph on whether
the contributions were validated, refined, or challenged by follow-on work.

Then a `---` divider, followed by:

**### Comparison Papers** — three sub-tables, each a 4-column markdown table
with headers `| Paper | Authors | Year | Relation |`:

- **#### Predecessors** — papers this work builds on directly
- **#### Contemporaries / Competitors** — papers solving the same problem at
  roughly the same time with a different approach
- **#### Successors / Extensions** — later papers that extend, improve, or
  challenge this work
Always add the baselines from the paper's experiments to the comparison table

Then another `---` divider, followed by:

**### Bottom Line** — a prose paragraph answering: given everything published
since, is this paper still worth reading? Is it a foundational classic, a
useful reference, or largely superseded?

---

## Output Format

### Folder structure

Create the following directory structure rooted at the current working
directory:

```
{year}/
  {Paper_Title}/
    resources/
    README.md
```

**Determining the year**: Search for the paper's publication year (venue
acceptance year, not arXiv submission year when both exist). If uncertain,
use the arXiv submission year.

**Naming the folder**: Take the full paper title and apply these rules:
- Replace every space with `_`
- Replace every `:` with `-`
- Keep all other characters as-is (preserve capitalisation, hyphens, etc.)

Example: `Real-Time Radiance Fields for Single-Image Portrait View Synthesis`
→ `Real-Time_Radiance_Fields_for_Single-Image_Portrait_View_Synthesis`

Keep the converted `paper.md`, extracted images and screenshots in `resources/`.

### Handling abbreviations

Before writing, read the glossary at `common/terms/README.md` (repo root).
It has two sections:

- **`## Terms needs footnote`** — field terms that still need a footnote at
  first use in each note.
- **`## Commonly-used Terms`** — terms the user already knows well. **Never
  write a footnote for these.** Use them plainly in the text with no
  footnote, no expansion, no glossary link.

Then, at **first use** of each abbreviation in the note, apply this rule:

**Case 1 — term is in `## Commonly-used Terms`:** skip entirely. No footnote.

**Case 2 — term is in `## Terms needs footnote`:**
Use a brief one-liner footnote linking to the glossary. The glossary lives
in its own directory (`common/terms/`) precisely so that a relative
**directory** link renders correctly on both GitHub `tree/` and `blob/`
pages — always link to the directory, never to `README.md` directly:
```
[^N]: **TERM** — Expansion. See the [glossary](../../common/terms/).
```

**Case 3 — field-standard term not yet in the glossary:**
If the term is genuinely field-standard (appears across multiple papers in
this area), **add a row to the `## Terms needs footnote` section** of
`common/terms/README.md` — new terms always go there, never into
`## Commonly-used Terms` (only the user moves terms into that section).
Keep each section alphabetically sorted. Then write the footnote as in
Case 2.

**Case 4 — paper-specific term:**
If the abbreviation is coined by or only meaningful in the context of this
paper and its direct works, write a full inline footnote explaining the
concept (no glossary entry needed).

---

### README.md content

The note goes into `{year}/{Paper_Title}/README.md`. It starts with a
document header block:

```
# Full Paper Title

- **Authors:** First Last, First Last, ...
- **Affiliations:** Institution A, Institution B
- **Published:** Venue/arXiv ID, Date
- **Keywords:** keyword1, keyword2, keyword3
- **Webpage:** https://...        ← omit if not found
- **GitHub:** https://...         ← omit if not found
- **HuggingFace:** https://...    ← omit if not found

---
```

Then the four passes follow with `## Pass N — Name` headings and the
sub-section headings specified for each pass above.

Aim for depth over brevity — the user is building a durable reference they
will return to, not a quick abstract. Use markdown tables and bold-labeled
lists to keep the output scannable.

**Math formatting:** Use LaTeX notation for equations and mathematical
symbols throughout all four passes:

- **Inline math:** Use `$...$` for inline expressions (e.g., `$L_{ground}$`,
  `$\mu_{i,t}$`).
- **Block math:** Use fenced code blocks with the `math` language tag
  instead of `$$...$$`:
  ````
  ```math
  C = \sum_{i \in N} c_i \alpha'_i \prod_{j=1}^{i-1}(1 - \alpha'_j)
  ```
  ````

**GitHub rendering rules:**
- Do not use `\mathcal`, `\mathbf`, `\mathbb`, or `\text`. Use plain letters
  instead (e.g., `$L_{ground}$` not `$\mathcal{L}_{ground}$`). Use
  subscripts, context, or naming conventions for bold/calligraphic distinction.
- Add a space between a closing `$` and any following punctuation
  (`, . ) ] ; : ! ?`): write `$x$ ,` not `$x$,`.
- Use `` $`expression`$ `` instead of `$expression$` when the expression
  contains `}_` (e.g., `` $`\tilde{s}_i`$ `` not `$\tilde{s}_i$`).

The Datalab-converted `paper.md` in `resources/` may use these font
commands — simplify them when writing the README.

If the paper is long and you are missing key sections (e.g., the appendix or
supplementary), say so explicitly and ask the user to provide those pages
rather than guessing.

### Linking to existing notes

Papers are more useful when they connect to each other. Apply this rule in
two directions.

**Forward links (while writing):** Whenever you mention a paper by title in
the note — in the Pass 1 Context row, Pass 2 References to Follow Up,
Pass 3 body text, or Pass 4 comparison tables — check whether that paper
already has a note in this repo. Use the knowledge graph (`Has note: true`
observation) or check for `{year}/{folder}/README.md` on disk. If a note
exists, wrap the title with a relative markdown link:

```
[Paper Title](../../{year}/{folder_name}/)
```

The relative path starts with `../../` because the current note is two
directories deep (`{year}/{folder}/README.md`).

**Backward links (after writing):** Before or immediately after writing the
note, check the knowledge graph for papers that already mention this paper
as a successor, predecessor, or competitor. For each such paper where
`Has note: true`, open its README and find every plain-text mention of the
current paper's title. Wrap each mention with a markdown link pointing back
to the new note, using the same relative path convention (but now calculated
from the other note's location).

If the knowledge graph is not available, skip the backward pass — the
`update-graph` skill will handle cross-linking during the next graph update.

---

### Updating the index

After writing the note, register it in the root `README.md` index
(at the working directory root). The index groups papers by year:

```markdown
# Paper Notes
### 2023
- [x] [(Codename) Full Paper Title](2023/Paper_Title_Folder/)

### 2024
- [x] [(Another-Codename) Another Paper](2024/Another_Paper_Folder/)
```

**Deriving the paper codename:** Each index entry is prefixed with the
paper's codename in parentheses. Determine the codename as follows:

1. **Title prefix before a colon** — most papers use the form
   `Codename: Subtitle` (e.g. `DUSt3R: Geometric 3D Vision Made Easy`
   → codename `DUSt3R`). Use the pre-colon name as the codename.
2. **Name introduced in the paper** — if the title has no codename prefix,
   look for the name the authors coin in the paper itself, typically in
   phrases like "we introduce X", "we propose X", "we present X", or the
   official project/model name (e.g. *Visual Instruction Tuning* → `LLaVA`;
   *Tracking Anything with Decoupled Video Segmentation* → `DEVA`).
3. **Title is already the codename** — if the full title is itself the
   codename (e.g. `DINOv3`), use the title as-is with no parenthesised
   prefix.
4. **No codename exists** — some papers (e.g. surveys) introduce no
   codename. Use the full title as-is with no parenthesised prefix.

**Index entry format:** `- [ ] [({Codename}) {Full Title}]({year}/{folder_name}/)`

- The link text is `({Codename}) ` followed by the **full paper title**,
  keeping the `Codename: ` prefix if the title has one — always show the
  complete paper name on the list, e.g.
  `(DUSt3R) DUSt3R: Geometric 3D Vision Made Easy
- For rules 3 and 4 above (title is itself the codename, or no codename
  exists), the link text is just the full title with no parenthesised prefix.
- The path uses the sanitised folder name (underscores, dashes).

**Scope:** this codename convention applies only to the root `README.md`
index. Inside the notes themselves, keep referring to other papers by their
full title (optionally with the codename) — titles carry the content and
context that a bare codename cannot.

Steps:
1. Read the current `README.md`.
2. Find the `### {year}` section that matches this paper's year.
   - If the section exists, append a new bullet at the end of it.
   - If the section does not exist yet, create it in the correct
     chronological position among the other year sections.
3. Add the new entry using the codename rules and entry format above.
4. Write the updated `README.md` back.
