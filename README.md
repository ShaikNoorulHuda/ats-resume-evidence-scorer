# ATS Resume Intelligence Analyzer

A local, offline-capable, evidence-based analyzer for tailored resumes. Each resume
is scored only against the one job it was written for — the analyzer never ranks a
resume against every job on file — producing a defensible **ATS Simulation Score**
with full traceability for every point awarded or lost.

It is not a keyword counter, not a generic LLM resume reviewer, and not a
keyword-stuffing tool. A resume earns credit because it provides **credible evidence**
for a genuine requirement, and loses points only when a real requirement is genuinely
unmet.

---

## What it does

1. Discovers every resume in `data/resumes/` (PDF, DOCX, TXT). Each filename must be
   `{seq}_{Company}_{Role words}.ext` (e.g. `01_iwoca_Data_Scientist_Acquisition_Technology.pdf`)
   — the `{seq}` is a generation-order number and is never used for lookup.
2. Reads a job dataset from `data/jobs.xlsx` (or any `.xlsx` / `.xls` / `.csv` in `data/`).
3. Resolves each resume to the **single job it was tailored for** by matching the
   company embedded in the filename against the jobs dataset (longest-prefix match,
   since company names can contain underscores too), then disambiguating by role-title
   word overlap when a company has multiple postings. A resume that can't be resolved
   is reported unmatched, never guessed.
4. Parses each resume into sections, roles, dates, education, certifications and skills,
   keeping the source text for every extracted fact.
5. Breaks the allocated job description into role identity, required qualifications,
   preferred qualifications, responsibilities, experience thresholds, education,
   certifications, domain, seniority — and **noise**.
6. Separates genuine candidate requirements from employer-specific terminology,
   boilerplate, benefits wording and generic corporate language.
7. Matches requirements against resume evidence using an explicit match-type ladder and a
   0–5 evidence strength scale, with source section and page.
8. Scores deterministically — one resume, one allocated job, one genuine score — and
   writes HTML, CSV and Excel reports.
9. Optionally uses a local Ollama model to adjudicate ambiguous cases only. The LLM
   never produces the final score.

### The four separate scores

| Score | Meaning |
|---|---|
| **ATS Simulation Score** | Overall evidence-weighted fit, 0–100 |
| **Parser Safety Score** | How cleanly the document is likely to machine-parse |
| **Evidence Quality Score** | How strong the evidence behind the matches is |
| **Recruiter Relevance Score** | Human-reader relevance: title, seniority, domain, headline skills |

These are deliberately **not** collapsed into a single number.

---

## Architecture

```mermaid
flowchart LR
    RS["Resumes<br/>PDF · DOCX · TXT"] --> P["Resume parser<br/>sections · roles · dates · skills"]
    JD["Jobs dataset<br/>xlsx · csv"] --> M["Job resolver<br/>one resume = one job"]
    P --> M
    JD --> X["Requirement extractor<br/>required · preferred · noise"]
    M --> E["Evidence matcher<br/>match ladder · 0–5 strength · embeddings"]
    X --> E
    E -.ambiguous only.-> O["Local LLM via Ollama"]
    E --> S["Deterministic scorer<br/>4 separate scores"]
    S --> RP["Reports<br/>Excel · HTML · CSV"]
    style E fill:#0b5d63,color:#fff,stroke:#08454a
```

The LLM never sets the score: it only adjudicates borderline matches, and every point
awarded traces back to a source line in the resume.

## Tools and technology

| Area | Technology |
|---|---|
| Language | Python 3 (single-module engine `ats_analyzer.py`) |
| Document parsing | PyMuPDF (PDF), python-docx (Word) |
| Semantic matching | sentence-transformers embeddings, rule- and taxonomy-based requirement extraction |
| LLM (optional) | Local Ollama model, hardware-aware model choice, capped call budget |
| Data and reports | pandas, numpy, openpyxl (Excel workbook), HTML and CSV reports |
| Runs offline | No cloud APIs required |

---

## Limitations (read this)

- **There is no universal ATS algorithm.** Workday, Greenhouse, Taleo, iCIMS, SuccessFactors
  and others behave differently, and every employer configures their own filters. This tool
  produces an *ATS simulation*, never "the score Workday will give you".
- Parser safety is a **risk assessment**, not a verdict. No formatting choice is rejected by
  every ATS.
- Requirement extraction is rule- and taxonomy-driven. Skills outside the built-in taxonomy
  are handled as `UNCERTAIN` terms rather than being silently ignored or silently penalised.
- Date parsing depends on the resume being readable; undated roles are reported as uncertain
  and never invented.
- The tool never fabricates skills, employers, projects, certifications, years or metrics,
  and its recommendations are constrained to safe categories (see below).

---

## Installation

Python 3.10 or newer (developed and tested on Python 3.14, Windows 11).

```bash
# 1. create a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Windows (cmd)
.\.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt
```

`sentence-transformers` pulls in PyTorch (a large download). If you skip it, the analyzer
still runs and automatically falls back to a deterministic lexical similarity model.

### Embedding model

The default local embedding model is `BAAI/bge-m3`. It is downloaded once from Hugging Face
and cached in `~/.cache/huggingface`. After that the tool runs fully offline.

```bash
# optional: pre-download, or pick a lighter model
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# faster, much smaller alternative (recommended for large batches)
python ats_analyzer.py --fast          # uses sentence-transformers/all-MiniLM-L6-v2
```

Override permanently with `ATS_EMBEDDING_MODEL`, or per run with `--embedding-model NAME`.

### Ollama (optional)

Ollama adds a local reasoning layer for ambiguous cases only. Everything works without it.

```bash
# install from https://ollama.com, then:
ollama serve
ollama pull qwen2.5:7b      # good default for 16 GB RAM machines
ollama pull qwen3:30b       # if you have ~24 GB VRAM or 48 GB+ RAM
```

**Model selection is automatic.** At startup the analyzer lists the models installed in
Ollama, estimates a practical memory budget from your detected GPU/VRAM and RAM, and picks
the best installed model that fits. Force a specific one with `--ollama-model NAME` or the
`OLLAMA_MODEL` environment variable; disable the layer entirely with `--no-ollama`.

---

## Folder structure

```
ats_analyzer/
├── ats_analyzer.py         all application logic
├── requirements.txt
├── README.md
├── data/
│   ├── resumes/            put your PDF / DOCX / TXT resumes here
│   └── jobs.xlsx           your job dataset
├── reports/                generated output
│   ├── summary.html
│   ├── matches.csv
│   ├── matches.xlsx
│   ├── ats_results.xlsx    the master results workbook (4 sheets)
│   └── details/            per-pair detailed HTML reports
└── .ats_cache/             parse + embedding caches (safe to delete)
```

## Adding resumes

Drop `.pdf`, `.docx` or `.txt` files into `data/resumes/` (subfolders are scanned too).
Each file is parsed once and cached by content hash.

## Adding jobs

Put a spreadsheet at `data/jobs.xlsx`. **No fixed schema is required.** Column headers are
normalised and matched to roles, so all of these work:

`Job Title` / `Title` / `Role` / `Position`, `Job Description` / `description` / `JD` /
`Full_JD_Text`, `Company` / `Employer`, `Location` / `City`, `URL` / `Job Link` /
`Application URL`, `Job ID` / `Reference`.

If no description column is recognised, the longest text column is used and the assumption
is reported. Genuine ambiguity is reported rather than guessed at silently. `.csv` and
`.xls` are also accepted.

---

## Running

```bash
python ats_analyzer.py
```

If `data/` is empty the tool writes a runnable sample set (3 resumes in PDF/DOCX/TXT plus a
6-job workbook) and analyses that, so a first run always produces output.

### Options

```bash
python ats_analyzer.py --resume resume1.pdf     # only resumes whose name contains this
python ats_analyzer.py --job SDE-001            # a job id, title, company or row number
python ats_analyzer.py --no-ollama              # deterministic only
python ats_analyzer.py --ollama-model qwen3:30b # force a model instead of auto-selecting
python ats_analyzer.py --rebuild-cache          # ignore and rebuild all caches
python ats_analyzer.py --fast                   # small/fast embedding model
python ats_analyzer.py --no-embeddings          # lexical similarity fallback only
python ats_analyzer.py --details 50             # number of detailed HTML reports
python ats_analyzer.py --self-test              # synthetic behaviour + calibration suite
python ats_analyzer.py --make-sample            # (re)write the sample data and exit
python ats_analyzer.py --jobs-file path.csv --resumes-dir path/ --reports-dir out/
```

---

## How scoring works

### Match types (credit multiplier)

| Match type | Credit | Meaning |
|---|---|---|
| `EXACT` / `NORMALIZED` | 1.00 | the requested term itself |
| `ALIAS` | 0.98 | a recognised alias (`Amazon Web Services` → `AWS`) |
| `ACRONYM` | 0.95 | a recognised acronym |
| `CONTEXTUAL` | 0.70 | implied by directly adjacent context |
| `SEMANTIC` | 0.60 | embedding similarity, mainly for responsibilities |
| `RELATED` | 0.45 | a related but different technology, always labelled as such |
| `WEAK` | 0.25 | low-confidence inference |
| `NONE` | 0.00 | no evidence |

Related is never reported as a match. `Azure Synapse` never satisfies `Azure Data Factory`;
`SQL` never satisfies `Snowflake`. Preferring honest uncertainty over a false qualification
is the tool's most important rule.

### Evidence strength (0–5)

| Level | Meaning |
|---|---|
| 0 | no evidence |
| 1 | weak mention — appears only in a skills list |
| 2 | contextual mention |
| 3 | demonstrated usage in a role or project |
| 4 | strong demonstrated evidence (repeated / sustained) |
| 5 | quantified or long-term demonstrated evidence |

A skill that appears **only** in a skills list can never reach `MATCHED` — it is reported as
present with weak evidence and surfaced under *Potential Gaps*.

Requirement satisfaction = `match credit × evidence factor × years factor`, where the years
factor reflects `CONFIRMED` / `PROBABLE` / `UNCERTAIN` / `NOT_EVIDENCED` status derived from
the employment timeline. Repetition uses diminishing returns, so keyword stuffing cannot buy
points.

### Score components and weights

| Component | Weight |
|---|---|
| Mandatory requirement coverage | 0.40 |
| Preferred requirement coverage | 0.10 |
| Responsibility alignment | 0.15 |
| Experience (years) alignment | 0.10 |
| Skill coverage | 0.10 |
| Education | 0.05 |
| Certification | 0.03 |
| Domain | 0.02 |
| Evidence quality | 0.05 |

Parser safety then scales the result (`×0.85–1.00`), and penalties are subtracted for
keyword stuffing, potential timeline/claim inconsistencies, parser risk and unmet
high-weight mandatory requirements. Each requirement's individual contribution is exported
so any score can be reconstructed line by line.

### Noise handling

Terms are classified as `CANDIDATE_REQUIREMENT`, `UNCERTAIN`, `SOFT_SKILL`, `BOILERPLATE`,
`GENERIC_CORPORATE_LANGUAGE`, `ADMINISTRATIVE_LANGUAGE`, `COMPANY_SPECIFIC_LOW_VALUE` or
`INCIDENTAL`, using section placement, requirement wording, term shape and employer-name
proximity. **Unknown is never automatically noise** — unrecognised terms in a requirements
context become `UNCERTAIN` and are weighted down rather than penalised.

`Missing Keywords` in the Excel export therefore contains only meaningful, candidate-relevant,
unsatisfied terminology. `Project Orion`, `CompanyX Way`, `ZX-17 governance framework`,
`fast-paced environment` and `operational excellence` never appear there.

### Recommendations

Every recommendation belongs to one of `SAFE_REPHRASE`, `OPTIONAL_TERM_ALIGNMENT`,
`MISSING_EVIDENCE`, `POSSIBLE_GAP`, `REQUIRES_USER_CONFIRMATION`, `DO_NOT_ADD`. The tool
suggests emphasis, wording and terminology alignment *for things you actually did*. It never
tells you to add a skill you do not have.

---

## Output

### `reports/ats_results.xlsx` — the master workbook

One row per job, four sheets:

1. **Job Summary** — one row per allocated job, sorted by ATS score then confidence: rank,
   job id, company, title, location, resume, ATS score, confidence, required requirements,
   missing keywords, missing required/preferred skills, potential gaps, uncertain terms,
   parseability, noise ratio, recruiter relevance, status and error reason.
2. **Resume Rankings** — the allocated resume's full score breakdown for its job
   (required/skill/experience/responsibility match, evidence quality, top and critical gaps).
3. **Requirement Details** — one row per requirement of the best-matching resume: match type,
   evidence strength, resume evidence, section, page, weight, contribution, status.
4. **Missing Skills** — meaningful, candidate-relevant gaps only, with importance, reason and
   noise probability.

Scores are stored as numbers (e.g. `91.4`, not `"91.4%"`), the header row is frozen,
autofilter is on, and the ATS score column has a colour scale.

### Other outputs

- `reports/summary.html` — ranked overview with links to detailed reports.
- `reports/details/*.html` — per pair: score breakdown, every requirement with its evidence
  and contribution, noise and uncertain terminology, recommendations, timeline and parser
  diagnostics.
- `reports/matches.csv` and `reports/matches.xlsx` — every resume × job comparison.

Excel and HTML always show the **same** deterministic score for the same resume + job +
scoring profile + analysis version.

---

## Offline operation

| Internet | Ollama | Result |
|---|---|---|
| off | on | full functionality |
| off | off | parsing, normalisation, deterministic matching, embeddings (if the model is already cached) and ATS scoring all work; only LLM adjudication is unavailable |

Nothing is ever sent to OpenAI, Anthropic, Google or any external resume-scoring service.
Ollama traffic stays on `localhost`.

---

## Performance

Resumes and jobs are parsed once, embeddings are cached on disk by content hash, and the LLM
is invoked only for a capped number of genuinely ambiguous cases.

Measured on a 16-core CPU-only machine (no GPU), `--fast` embeddings:

| Workload | Time |
|---|---|
| 3 resumes × 6 jobs (18 comparisons) | ~10 s including model load |
| 5 resumes × 502 jobs (2,510 comparisons) | ~37 s including model load |

100 resumes × 1,000 jobs is expected to take roughly 10–15 minutes CPU-only with `--fast`.
Use `--no-ollama` for the largest batches, or leave it enabled — `OLLAMA_MAX_CALLS`
(default 60) caps how many adjudications ever run.

---

## Testing

```bash
python ats_analyzer.py --self-test --no-ollama --fast
```

23 checks covering exact/normalized/alias/related matching, semantic responsibility
matching, keyword-only vs demonstrated evidence, missing required vs preferred separation,
company-specific noise, unknown acronyms, keyword stuffing, parsing problems, timeline
inconsistency, the anti-noise scenario, calibration ordering, mandatory-vs-preferred
weighting, false-positive prevention and score reproducibility.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No resumes found` | put files in `data/resumes/`, or pass `--resumes-dir` |
| `No job dataset found` | put a spreadsheet at `data/jobs.xlsx`, or pass `--jobs-file` |
| `No usable job description column detected` | rename your description column to something like `Job Description` |
| Embedding model download fails | run `--fast`, `--no-embeddings`, or pre-download the model while online |
| `Ollama not reachable` | run `ollama serve`, or pass `--no-ollama` |
| Ollama picked a small model | it fits your detected RAM/VRAM; override with `--ollama-model NAME` |
| A PDF produces almost no text | it is likely image-only; export a text-based PDF (reported as `CRITICAL` parser risk) |
| Scores changed unexpectedly | you changed the embedding model or scoring profile; run `--rebuild-cache` |
| Excel file is locked | close `ats_results.xlsx` before re-running |

Environment variables: `ATS_EMBEDDING_MODEL`, `ATS_EMBEDDING_FALLBACK`, `OLLAMA_URL`,
`OLLAMA_MODEL`, `OLLAMA_TIMEOUT`, `OLLAMA_MAX_CALLS`.
