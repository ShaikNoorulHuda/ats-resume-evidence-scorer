"""Run the ATS analyzer from Sublime Text with Ctrl+B.

Edit the three paths below to point at YOUR resume folder and YOUR jobs file,
then press Ctrl+B (Tools > Build). Nothing else to configure.
"""
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# EDIT THESE THREE
# ---------------------------------------------------------------------------

RESUMES_DIR = r"D:\\Downloads\\Noorul_S_Tailored_Resumes_All"      # folder holding your PDF/DOCX/TXT resumes
JOBS_FILE = r"D:\\Downloads\\100_Funded_Companies_AI_Jobs_Verified.xlsx"      # your .xlsx / .xls / .csv job list
REPORTS_DIR = r"E:\\ats_analyzer\\reports"           # where reports get written

# ---------------------------------------------------------------------------
# OPTIONS
# ---------------------------------------------------------------------------

FAST_EMBEDDINGS = True     # True = small fast model (recommended for big job lists)
USE_OLLAMA = True         # True = also use a local Ollama model for ambiguous cases
DETAILED_REPORTS = 25      # how many per-pair HTML reports to write
ONLY_RESUME = ""           # e.g. "resume1.pdf" to analyse just one resume
ONLY_JOB = ""              # e.g. "SDE-001" or a job title to analyse just one job

# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ats_analyzer  # noqa: E402

argv = [
    "--resumes-dir", RESUMES_DIR,
    "--jobs-file", JOBS_FILE,
    "--reports-dir", REPORTS_DIR,
    "--details", str(DETAILED_REPORTS),
]
if FAST_EMBEDDINGS:
    argv.append("--fast")
if not USE_OLLAMA:
    argv.append("--no-ollama")
if ONLY_RESUME:
    argv += ["--resume", ONLY_RESUME]
if ONLY_JOB:
    argv += ["--job", ONLY_JOB]

sys.exit(ats_analyzer.main(argv))
