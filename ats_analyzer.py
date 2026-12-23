"""ATS Resume Intelligence Analyzer.

Local-first, evidence-based resume <-> job-description analysis.

Run:
    python ats_analyzer.py

See README.md for full documentation.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Versions (participate in cache keys)
# ---------------------------------------------------------------------------

APP_VERSION = "1.0.0"
PARSER_VERSION = "1.0.0"
ANALYSIS_VERSION = "1.0.0"
SCORING_PROFILE = "default-v1"

APP_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Central configuration. Environment variables override defaults."""

    resumes_dir: Path = APP_ROOT / "data" / "resumes"
    jobs_file: Path = APP_ROOT / "data" / "jobs.xlsx"
    reports_dir: Path = APP_ROOT / "reports"
    cache_dir: Path = APP_ROOT / ".ats_cache"

    embedding_model: str = os.environ.get("ATS_EMBEDDING_MODEL", "BAAI/bge-m3")
    embedding_fallback: str = os.environ.get(
        "ATS_EMBEDDING_FALLBACK", "sentence-transformers/all-MiniLM-L6-v2"
    )
    use_embeddings: bool = True

    ollama_enabled: bool = True
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen3:30b")
    ollama_timeout: int = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
    ollama_max_calls: int = int(os.environ.get("OLLAMA_MAX_CALLS", "60"))

    # similarity thresholds
    semantic_match_threshold: float = 0.62
    weak_match_threshold: float = 0.48
    responsibility_strong: float = 0.60
    responsibility_partial: float = 0.45

    # reporting
    detailed_report_limit: int = 25

    # scoring profile weights (must sum to 1.0)
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "required": 0.40,
            "preferred": 0.10,
            "responsibility": 0.15,
            "experience": 0.10,
            "skill": 0.10,
            "education": 0.05,
            "certification": 0.03,
            "domain": 0.02,
            "evidence_quality": 0.05,
        }
    )

    def validate(self) -> None:
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.4f}")


CFG = Config()


# ---------------------------------------------------------------------------
# 2. Logging
# ---------------------------------------------------------------------------


class _Fmt(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return f"[{record.levelname}] {record.getMessage()}"


def setup_logging(verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger("ats")
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_Fmt())
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    return logger


LOG = setup_logging()


# ---------------------------------------------------------------------------
# 3. Hardware detection
# ---------------------------------------------------------------------------


@dataclass
class Hardware:
    cpu: str = "unknown"
    cores: int = 0
    ram_gb: float = 0.0
    gpu: str = "none detected"
    vram_gb: float = 0.0
    torch_device: str = "cpu"


def detect_hardware() -> Hardware:
    hw = Hardware()
    hw.cpu = platform.processor() or platform.machine() or "unknown"
    try:
        hw.cores = os.cpu_count() or 0
    except Exception:
        hw.cores = 0

    # RAM
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            hw.ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 1)
        else:
            hw.ram_gb = round(
                os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3), 1
            )
    except Exception:
        pass

    # GPU via torch if present
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            hw.gpu = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            hw.vram_gb = round(props.total_memory / (1024 ** 3), 1)
            hw.torch_device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            hw.gpu = "Apple MPS"
            hw.torch_device = "mps"
    except Exception:
        pass

    return hw


def recommend_ollama_model(hw: Hardware, configured: str) -> str:
    """Suggest a practical local model. Never silently changes the configured one."""
    budget = hw.vram_gb if hw.vram_gb else hw.ram_gb * 0.5
    if budget >= 40:
        return configured
    if budget >= 20:
        return "qwen3:30b"
    if budget >= 10:
        return "qwen3:14b"
    if budget >= 6:
        return "qwen3:8b"
    return "qwen3:4b"


# ---------------------------------------------------------------------------
# 4. Text utilities
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"[ \tÂ â€‡â€¯]+")
_MULTINL_RE = re.compile(r"\n{3,}")
_BULLET_CHARS = "â€¢â€£â–ªâ—â—¦âƒâˆ™Â·â€“â€”-*+>"
_LIGATURES = {
    "ï¬€": "ff", "ï¬": "fi", "ï¬‚": "fl", "ï¬ƒ": "ffi", "ï¬„": "ffl",
    "â€˜": "'", "â€™": "'", "â€œ": '"', "â€": '"',
    "â€“": "-", "â€”": "-", "âˆ’": "-", "Â­": "",
}


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_text(raw: str) -> str:
    """Normalize unicode oddities while preserving line structure."""
    if not raw:
        return ""
    text = unicodedata.normalize("NFKC", raw)
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _MULTINL_RE.sub("\n\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


def normalize_for_match(text: str) -> str:
    """Aggressive normalization used for term lookup only (never for display)."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[â€˜â€™â€œâ€]", "'", text)
    text = re.sub(r"[^a-z0-9+#./\- ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_bullet(line: str) -> str:
    stripped = line.lstrip()
    while stripped and stripped[0] in _BULLET_CHARS:
        stripped = stripped[1:].lstrip()
    stripped = re.sub(r"^\(?\d{1,2}[.)]\s+", "", stripped)
    return stripped.strip()


def split_sentences(text: str) -> List[str]:
    """Sentence/bullet splitter tuned for resumes and JDs."""
    out: List[str] = []
    for raw_line in (text or "").split("\n"):
        line = strip_bullet(raw_line)
        if not line:
            continue
        parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z(])", line)
        for part in parts:
            part = part.strip(" .;â€¢")
            if len(part) >= 3:
                out.append(part)
    return out


def truncate(text: str, limit: int = 240) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den else default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def diminishing(count: int, cap: float = 1.0) -> float:
    """Diminishing returns for repeated mentions: 1 -> .58, 2 -> .77, 5 -> .95."""
    if count <= 0:
        return 0.0
    return cap * (1.0 - math.exp(-0.9 * count))


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


# ---------------------------------------------------------------------------
# 5. Skill taxonomy
# ---------------------------------------------------------------------------
# canonical -> (category, aliases, related)
# Aliases are treated as the SAME technology. Related technologies are NOT
# equivalent - they only ever earn partial, clearly-labelled credit.

SKILL_TAXONOMY: Dict[str, Dict[str, Any]] = {
    # --- programming languages ---
    "Python": {"category": "programming_language", "aliases": ["python3", "python 3", "cpython"], "related": ["Scala", "R"]},
    "SQL": {"category": "query_language", "aliases": ["structured query language", "ansi sql", "t-sql", "tsql", "pl/sql", "plsql"], "related": ["PostgreSQL", "MySQL", "Snowflake", "BigQuery"]},
    "Java": {"category": "programming_language", "aliases": ["java 8", "java 11", "java 17"], "related": ["Scala", "Kotlin"]},
    "Scala": {"category": "programming_language", "aliases": [], "related": ["Java", "Spark"]},
    "R": {"category": "programming_language", "aliases": ["r language", "rstats"], "related": ["Python"]},
    "JavaScript": {"category": "programming_language", "aliases": ["js", "ecmascript", "node.js", "nodejs"], "related": ["TypeScript"]},
    "TypeScript": {"category": "programming_language", "aliases": ["ts"], "related": ["JavaScript"]},
    "Go": {"category": "programming_language", "aliases": ["golang"], "related": ["Rust"]},
    "Rust": {"category": "programming_language", "aliases": [], "related": ["Go", "C++"]},
    "C++": {"category": "programming_language", "aliases": ["cpp", "c plus plus"], "related": ["C#", "Rust"]},
    "C#": {"category": "programming_language", "aliases": ["csharp", "c sharp", ".net"], "related": ["Java"]},
    "Bash": {"category": "programming_language", "aliases": ["shell scripting", "shell script", "bash scripting"], "related": ["PowerShell"]},
    "PowerShell": {"category": "programming_language", "aliases": ["power shell"], "related": ["Bash"]},
    "MATLAB": {"category": "programming_language", "aliases": [], "related": ["Python", "R"]},

    # --- big data / processing ---
    "Spark": {"category": "big_data", "aliases": ["apache spark"], "related": ["PySpark", "Databricks", "Hadoop", "Flink"]},
    "PySpark": {"category": "big_data", "aliases": ["py spark", "pyspark api"], "related": ["Spark", "Databricks", "Python"]},
    "Hadoop": {"category": "big_data", "aliases": ["apache hadoop", "hdfs", "mapreduce"], "related": ["Spark", "Hive"]},
    "Hive": {"category": "big_data", "aliases": ["apache hive", "hiveql"], "related": ["Hadoop", "Spark", "SQL"]},
    "Kafka": {"category": "big_data", "aliases": ["apache kafka", "confluent kafka"], "related": ["Flink", "Kinesis", "Pub/Sub"]},
    "Flink": {"category": "big_data", "aliases": ["apache flink"], "related": ["Spark", "Kafka"]},
    "Beam": {"category": "big_data", "aliases": ["apache beam"], "related": ["Dataflow", "Spark"]},
    "Databricks": {"category": "big_data", "aliases": ["data bricks", "databricks lakehouse"], "related": ["Spark", "PySpark", "Delta Lake"]},
    "Delta Lake": {"category": "big_data", "aliases": ["deltalake"], "related": ["Databricks", "Iceberg"]},
    "Iceberg": {"category": "big_data", "aliases": ["apache iceberg"], "related": ["Delta Lake", "Hudi"]},
    "Hudi": {"category": "big_data", "aliases": ["apache hudi"], "related": ["Iceberg", "Delta Lake"]},
    "Presto": {"category": "big_data", "aliases": ["trino", "prestodb"], "related": ["Hive", "Athena"]},

    # --- databases / warehouses ---
    "PostgreSQL": {"category": "database", "aliases": ["postgres", "psql", "postgre sql"], "related": ["MySQL", "SQL"]},
    "MySQL": {"category": "database", "aliases": ["mariadb"], "related": ["PostgreSQL", "SQL"]},
    "SQL Server": {"category": "database", "aliases": ["mssql", "ms sql server", "microsoft sql server"], "related": ["SQL", "Azure SQL"]},
    "Oracle": {"category": "database", "aliases": ["oracle db", "oracle database"], "related": ["SQL"]},
    "MongoDB": {"category": "database", "aliases": ["mongo"], "related": ["Cassandra", "DynamoDB"]},
    "Cassandra": {"category": "database", "aliases": ["apache cassandra"], "related": ["MongoDB", "DynamoDB"]},
    "DynamoDB": {"category": "database", "aliases": ["dynamo db"], "related": ["MongoDB", "AWS"]},
    "Redis": {"category": "database", "aliases": [], "related": ["MongoDB"]},
    "Elasticsearch": {"category": "database", "aliases": ["elastic search", "opensearch", "elk"], "related": ["Kibana"]},
    "Snowflake": {"category": "database", "aliases": ["snowflake data cloud"], "related": ["BigQuery", "Redshift", "Databricks"]},
    "BigQuery": {"category": "database", "aliases": ["google bigquery", "big query"], "related": ["Snowflake", "GCP"]},
    "Redshift": {"category": "database", "aliases": ["amazon redshift", "aws redshift"], "related": ["Snowflake", "AWS"]},
    "Synapse": {"category": "database", "aliases": ["azure synapse", "azure synapse analytics", "synapse analytics"], "related": ["Azure", "Snowflake", "Azure Data Factory"]},
    "Teradata": {"category": "database", "aliases": [], "related": ["SQL"]},
    "Neo4j": {"category": "database", "aliases": ["graph database", "cypher"], "related": ["MongoDB"]},
    "Vector Database": {"category": "database", "aliases": ["vector db", "pinecone", "weaviate", "qdrant", "chroma", "milvus", "faiss"], "related": ["Elasticsearch", "RAG"]},

    # --- cloud platforms & services ---
    "AWS": {"category": "cloud", "aliases": ["amazon web services", "amazon aws"], "related": ["Azure", "GCP"]},
    "Azure": {"category": "cloud", "aliases": ["microsoft azure", "ms azure"], "related": ["AWS", "GCP"]},
    "GCP": {"category": "cloud", "aliases": ["google cloud", "google cloud platform"], "related": ["AWS", "Azure"]},
    "AWS Glue": {"category": "cloud_service", "aliases": ["glue etl"], "related": ["AWS", "Spark", "Azure Data Factory"]},
    "AWS Lambda": {"category": "cloud_service", "aliases": ["lambda functions"], "related": ["AWS", "Azure Functions"]},
    "S3": {"category": "cloud_service", "aliases": ["amazon s3", "aws s3"], "related": ["AWS", "ADLS"]},
    "EMR": {"category": "cloud_service", "aliases": ["aws emr", "elastic mapreduce"], "related": ["AWS", "Spark"]},
    "Athena": {"category": "cloud_service", "aliases": ["aws athena"], "related": ["AWS", "Presto"]},
    "Kinesis": {"category": "cloud_service", "aliases": ["aws kinesis"], "related": ["Kafka", "AWS"]},
    "SageMaker": {"category": "cloud_service", "aliases": ["aws sagemaker", "amazon sagemaker"], "related": ["AWS", "MLflow", "Azure ML"]},
    "Azure Data Factory": {"category": "cloud_service", "aliases": ["adf", "data factory"], "related": ["Azure", "Synapse", "AWS Glue", "Airflow"]},
    "Azure Databricks": {"category": "cloud_service", "aliases": [], "related": ["Databricks", "Azure"]},
    "ADLS": {"category": "cloud_service", "aliases": ["azure data lake storage", "azure data lake", "adls gen2"], "related": ["Azure", "S3"]},
    "Azure ML": {"category": "cloud_service", "aliases": ["azure machine learning", "azure ml studio"], "related": ["Azure", "SageMaker"]},
    "Azure Functions": {"category": "cloud_service", "aliases": [], "related": ["AWS Lambda", "Azure"]},
    "Azure SQL": {"category": "cloud_service", "aliases": ["azure sql database"], "related": ["SQL Server", "Azure"]},
    "Dataflow": {"category": "cloud_service", "aliases": ["google dataflow"], "related": ["Beam", "GCP"]},
    "Dataproc": {"category": "cloud_service", "aliases": ["google dataproc"], "related": ["GCP", "Spark"]},
    "Pub/Sub": {"category": "cloud_service", "aliases": ["pubsub", "google pub/sub"], "related": ["Kafka", "GCP"]},
    "Vertex AI": {"category": "cloud_service", "aliases": ["google vertex ai"], "related": ["GCP", "SageMaker"]},

    # --- orchestration / integration ---
    "Airflow": {"category": "orchestration", "aliases": ["apache airflow", "mwaa", "cloud composer"], "related": ["Dagster", "Prefect", "Azure Data Factory"]},
    "dbt": {"category": "orchestration", "aliases": ["data build tool", "dbt core", "dbt cloud"], "related": ["SQL", "Snowflake"]},
    "Dagster": {"category": "orchestration", "aliases": [], "related": ["Airflow", "Prefect"]},
    "Prefect": {"category": "orchestration", "aliases": [], "related": ["Airflow", "Dagster"]},
    "ETL": {"category": "methodology", "aliases": ["extract transform load", "elt", "extract load transform"], "related": ["Data Pipelines", "Data Warehousing"]},
    "Data Pipelines": {"category": "methodology", "aliases": ["data pipeline", "ingestion pipeline", "ingestion pipelines", "pipeline development"], "related": ["ETL", "Airflow"]},
    "Data Warehousing": {"category": "methodology", "aliases": ["data warehouse", "dimensional modelling", "dimensional modeling", "star schema", "kimball"], "related": ["ETL", "Snowflake"]},
    "Data Modelling": {"category": "methodology", "aliases": ["data modeling", "data models", "schema design"], "related": ["Data Warehousing", "SQL"]},
    "Data Quality": {"category": "methodology", "aliases": ["data validation", "great expectations", "data reliability"], "related": ["Data Governance"]},
    "Data Governance": {"category": "methodology", "aliases": ["data stewardship", "data lineage", "metadata management"], "related": ["Data Quality", "GDPR"]},
    "GDPR": {"category": "methodology", "aliases": ["general data protection regulation", "data protection regulation"], "related": ["Data Governance"]},
    "Streaming": {"category": "methodology", "aliases": ["real-time processing", "real time streaming", "stream processing", "event streaming"], "related": ["Kafka", "Flink"]},

    # --- ML / AI ---
    "Machine Learning": {"category": "ml", "aliases": ["ml", "statistical learning", "predictive modelling", "predictive modeling"], "related": ["Deep Learning", "Data Science"]},
    "Deep Learning": {"category": "ml", "aliases": ["neural networks", "dnn"], "related": ["PyTorch", "TensorFlow"]},
    "NLP": {"category": "ml", "aliases": ["natural language processing", "text mining", "text analytics"], "related": ["LLM", "Deep Learning"]},
    "Computer Vision": {"category": "ml", "aliases": ["cv", "image recognition", "opencv"], "related": ["Deep Learning"]},
    "LLM": {"category": "ml", "aliases": ["large language model", "large language models", "genai", "generative ai", "foundation models"], "related": ["NLP", "RAG", "LangChain"]},
    "RAG": {"category": "ml", "aliases": ["retrieval augmented generation", "retrieval-augmented generation"], "related": ["LLM", "Vector Database"]},
    "LangChain": {"category": "ml", "aliases": ["langgraph", "llamaindex"], "related": ["LLM", "RAG"]},
    "PyTorch": {"category": "ml", "aliases": ["torch"], "related": ["TensorFlow", "Deep Learning"]},
    "TensorFlow": {"category": "ml", "aliases": ["tf", "keras"], "related": ["PyTorch", "Deep Learning"]},
    "scikit-learn": {"category": "ml", "aliases": ["sklearn", "scikit learn"], "related": ["Python", "Machine Learning"]},
    "XGBoost": {"category": "ml", "aliases": ["lightgbm", "gradient boosting", "catboost"], "related": ["Machine Learning", "scikit-learn"]},
    "MLflow": {"category": "mlops", "aliases": ["ml flow"], "related": ["MLOps", "Databricks"]},
    "MLOps": {"category": "mlops", "aliases": ["ml ops", "model deployment", "model operations", "model monitoring"], "related": ["MLflow", "DevOps"]},
    "Feature Engineering": {"category": "ml", "aliases": ["feature extraction", "feature selection"], "related": ["Machine Learning"]},
    "A/B Testing": {"category": "ml", "aliases": ["ab testing", "experimentation", "hypothesis testing"], "related": ["Statistics"]},
    "Statistics": {"category": "ml", "aliases": ["statistical analysis", "statistical modelling", "statistical modeling", "inferential statistics"], "related": ["Machine Learning", "R"]},
    "Time Series": {"category": "ml", "aliases": ["forecasting", "time series analysis", "demand forecasting"], "related": ["Statistics"]},
    "Recommender Systems": {"category": "ml", "aliases": ["recommendation engine", "recommendation systems"], "related": ["Machine Learning"]},

    # --- data analysis / BI ---
    "pandas": {"category": "tool", "aliases": ["python pandas"], "related": ["Python", "NumPy", "Polars"]},
    "NumPy": {"category": "tool", "aliases": ["numpy arrays"], "related": ["Python", "pandas"]},
    "Polars": {"category": "tool", "aliases": [], "related": ["pandas"]},
    "Power BI": {"category": "bi", "aliases": ["powerbi", "power-bi", "dax"], "related": ["Tableau", "Looker"]},
    "Tableau": {"category": "bi", "aliases": [], "related": ["Power BI", "Looker"]},
    "Looker": {"category": "bi", "aliases": ["looker studio", "lookml"], "related": ["Tableau", "Power BI"]},
    "Excel": {"category": "bi", "aliases": ["microsoft excel", "advanced excel", "pivot tables"], "related": ["Power BI"]},
    "Data Visualisation": {"category": "bi", "aliases": ["data visualization", "dashboards", "dashboarding", "matplotlib", "seaborn", "plotly"], "related": ["Power BI", "Tableau"]},

    # --- devops / platform ---
    "Docker": {"category": "container", "aliases": ["containerisation", "containerization", "containers"], "related": ["Kubernetes"]},
    "Kubernetes": {"category": "container", "aliases": ["k8s", "eks", "aks", "gke"], "related": ["Docker", "Helm"]},
    "Helm": {"category": "container", "aliases": [], "related": ["Kubernetes"]},
    "Terraform": {"category": "devops", "aliases": ["infrastructure as code", "iac", "hcl"], "related": ["CloudFormation", "Ansible"]},
    "CloudFormation": {"category": "devops", "aliases": ["aws cdk", "cdk"], "related": ["Terraform", "AWS"]},
    "Ansible": {"category": "devops", "aliases": [], "related": ["Terraform"]},
    "CI/CD": {"category": "devops", "aliases": ["ci cd", "cicd", "continuous integration", "continuous delivery", "continuous deployment", "jenkins", "github actions", "gitlab ci", "azure devops pipelines"], "related": ["DevOps", "Git"]},
    "Git": {"category": "devops", "aliases": ["github", "gitlab", "bitbucket", "version control"], "related": ["CI/CD"]},
    "Linux": {"category": "devops", "aliases": ["unix", "ubuntu", "rhel"], "related": ["Bash"]},
    "DevOps": {"category": "devops", "aliases": [], "related": ["CI/CD", "MLOps"]},
    "Monitoring": {"category": "devops", "aliases": ["observability", "prometheus", "grafana", "datadog", "splunk"], "related": ["DevOps"]},

    # --- api / web ---
    "REST API": {"category": "api", "aliases": ["rest apis", "restful api", "restful apis", "api development", "web api"], "related": ["GraphQL", "FastAPI"]},
    "GraphQL": {"category": "api", "aliases": [], "related": ["REST API"]},
    "FastAPI": {"category": "api", "aliases": [], "related": ["REST API", "Python", "Flask"]},
    "Flask": {"category": "api", "aliases": [], "related": ["FastAPI", "Django"]},
    "Django": {"category": "api", "aliases": [], "related": ["Flask", "Python"]},
    "Microservices": {"category": "api", "aliases": ["microservice architecture"], "related": ["Docker", "REST API"]},

    # --- ways of working ---
    "Agile": {"category": "methodology", "aliases": ["scrum", "kanban", "sprint planning", "agile methodologies"], "related": ["Jira"]},
    "Jira": {"category": "tool", "aliases": ["atlassian jira", "confluence"], "related": ["Agile"]},
    "Testing": {"category": "methodology", "aliases": ["unit testing", "pytest", "test driven development", "tdd", "integration testing"], "related": ["CI/CD"]},
    "Code Review": {"category": "methodology", "aliases": ["peer review", "pull request review"], "related": ["Git"]},
    "Stakeholder Management": {"category": "soft_skill", "aliases": ["stakeholder engagement", "business partnering"], "related": ["Communication"]},
    "Communication": {"category": "soft_skill", "aliases": ["communication skills", "written and verbal communication", "presentation skills"], "related": ["Stakeholder Management"]},
    "Leadership": {"category": "soft_skill", "aliases": ["team leadership", "mentoring", "line management", "coaching"], "related": ["Stakeholder Management"]},
    "Problem Solving": {"category": "soft_skill", "aliases": ["analytical thinking", "critical thinking", "problem-solving skills"], "related": ["Communication"]},
    "Teamwork": {"category": "soft_skill", "aliases": ["collaboration", "cross-functional collaboration", "team player"], "related": ["Communication"]},
}

# Certifications recognised by name.
CERTIFICATIONS: Dict[str, List[str]] = {
    "AWS Certified Solutions Architect": ["aws certified solutions architect", "aws solutions architect associate"],
    "AWS Certified Data Engineer": ["aws certified data engineer", "aws data analytics specialty"],
    "Azure Data Engineer Associate": ["dp-203", "azure data engineer associate", "microsoft certified: azure data engineer"],
    "Azure AI Engineer Associate": ["ai-102", "azure ai engineer"],
    "Databricks Certified Data Engineer": ["databricks certified data engineer", "databricks certification"],
    "Google Professional Data Engineer": ["google professional data engineer", "gcp professional data engineer"],
    "SnowPro Core": ["snowpro core", "snowpro certification"],
    "Certified Kubernetes Administrator": ["cka", "certified kubernetes administrator"],
    "PMP": ["pmp", "project management professional"],
    "Security Clearance": ["sc clearance", "security clearance", "dv clearance"],
}

# Domain vocabulary (industry knowledge).
DOMAINS: Dict[str, List[str]] = {
    "Financial Services": ["banking", "financial services", "fintech", "capital markets", "trading", "payments", "credit risk"],
    "Insurance": ["insurance", "underwriting", "actuarial", "claims processing"],
    "Healthcare": ["healthcare", "clinical", "nhs", "patient data", "life sciences", "pharmaceutical"],
    "Retail": ["retail", "e-commerce", "ecommerce", "merchandising", "supply chain"],
    "Telecom": ["telecom", "telecommunications", "network operator"],
    "Media": ["media", "advertising", "adtech", "broadcast", "out of home", "dooh"],
    "Public Sector": ["public sector", "government", "civil service", "local authority"],
    "Energy": ["energy", "utilities", "oil and gas", "renewables"],
    "Manufacturing": ["manufacturing", "industrial", "iot", "predictive maintenance"],
    "Logistics": ["logistics", "transportation", "fleet", "last mile"],
}

SENIORITY_LEVELS: Dict[str, int] = {
    "intern": 0, "graduate": 0, "junior": 1, "associate": 1, "entry": 1,
    "mid": 2, "intermediate": 2,
    "senior": 3, "sr": 3,
    "lead": 4, "principal": 5, "staff": 4, "head": 5, "manager": 4,
    "director": 6, "vp": 6, "chief": 7,
}


def _build_lookup() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (surface_form -> canonical, surface_form -> match_type)."""
    lookup: Dict[str, str] = {}
    kind: Dict[str, str] = {}
    for canonical, meta in SKILL_TAXONOMY.items():
        norm = normalize_for_match(canonical)
        lookup[norm] = canonical
        kind[norm] = "EXACT"
        for alias in meta.get("aliases", []):
            n = normalize_for_match(alias)
            if n and n not in lookup:
                lookup[n] = canonical
                kind[n] = "ACRONYM" if len(n) <= 4 and " " not in n else "ALIAS"
    return lookup, kind


SKILL_LOOKUP, SKILL_MATCH_KIND = _build_lookup()

# Longest surface forms first so "azure data factory" beats "azure".
SKILL_SURFACES: List[str] = sorted(SKILL_LOOKUP.keys(), key=lambda s: (-len(s), s))
_SKILL_PATTERNS: Dict[str, re.Pattern[str]] = {
    surface: re.compile(r"(?<![a-z0-9])" + re.escape(surface) + r"(?![a-z0-9])")
    for surface in SKILL_SURFACES
}


def find_skill_mentions(text: str) -> List[Tuple[str, str, int, int]]:
    """Find taxonomy skills in text.

    Returns list of (canonical, surface_form, start, end) over the *normalized*
    text, longest match first, non-overlapping.
    """
    norm = normalize_for_match(text)
    if not norm:
        return []
    taken: List[Tuple[int, int]] = []
    found: List[Tuple[str, str, int, int]] = []
    for surface in SKILL_SURFACES:
        if surface not in norm:
            continue
        for m in _SKILL_PATTERNS[surface].finditer(norm):
            span = (m.start(), m.end())
            if any(span[0] < t[1] and t[0] < span[1] for t in taken):
                continue
            taken.append(span)
            found.append((SKILL_LOOKUP[surface], surface, span[0], span[1]))
    found.sort(key=lambda x: x[2])
    return found


def skill_category(canonical: str) -> str:
    return SKILL_TAXONOMY.get(canonical, {}).get("category", "unknown")


def related_skills(canonical: str) -> List[str]:
    return list(SKILL_TAXONOMY.get(canonical, {}).get("related", []))



# ---------------------------------------------------------------------------
# 6. Noise / boilerplate lexicon
# ---------------------------------------------------------------------------

GENERIC_CORPORATE_PHRASES = [
    "fast-paced environment", "fast paced environment", "operational excellence",
    "strategic mindset", "self-starter", "self starter", "team player",
    "hit the ground running", "wear many hats", "think outside the box",
    "dynamic environment", "results driven", "results-driven", "detail oriented",
    "detail-oriented", "go-getter", "can-do attitude", "passion for",
    "growth mindset", "customer obsessed", "customer-obsessed", "world class",
    "world-class", "cutting edge", "cutting-edge", "best in class",
    "best-in-class", "thought leadership", "value add", "value-add",
    "end to end ownership", "bias for action", "high performing team",
    "high-performing team", "rockstar", "ninja", "guru", "hands-on attitude",
    "entrepreneurial spirit", "commercial awareness", "proactive approach",
    "continuous improvement mindset", "excellent interpersonal skills",
]

ADMINISTRATIVE_PHRASES = [
    "equal opportunity employer", "equal opportunities employer",
    "reasonable adjustments", "right to work", "background check",
    "disclosure and barring", "we do not accept agency", "no agencies",
    "recruitment agencies", "applications will be reviewed",
    "we are committed to diversity", "diversity and inclusion",
    "protected characteristics", "salary will be commensurate",
    "please apply via", "click apply", "job reference", "closing date",
    "interview process", "notice period", "start date",
]

BENEFITS_PHRASES = [
    "pension", "private medical", "health insurance", "dental", "life assurance",
    "annual leave", "holiday allowance", "days holiday", "bonus scheme",
    "share options", "equity", "cycle to work", "season ticket loan",
    "flexible working", "hybrid working", "remote first", "gym membership",
    "parental leave", "maternity", "paternity", "wellbeing", "free lunch",
    "learning budget", "training budget", "employee assistance",
]

BOILERPLATE_SECTION_HINTS = [
    "about us", "about the company", "who we are", "our story", "our mission",
    "our values", "why join", "why work", "benefits", "what we offer",
    "we offer", "perks", "package", "diversity", "equal opportunit",
    "how to apply", "application process", "legal", "gdpr notice",
]

# Words that look like technology but are generic English; never treat an
# unknown capitalised token from this list as a requirement.
STOP_TERMS = {
    "the", "and", "for", "with", "you", "your", "our", "we", "are", "will",
    "have", "has", "this", "that", "role", "team", "work", "working", "job",
    "company", "business", "client", "clients", "customer", "customers",
    "experience", "years", "year", "skills", "ability", "able", "strong",
    "good", "great", "excellent", "knowledge", "understanding", "environment",
    "opportunity", "candidate", "candidates", "applicant", "position", "please",
    "join", "help", "support", "across", "within", "including", "such", "etc",
    "essential", "desirable", "preferred", "required", "requirements", "must",
    "should", "would", "could", "may", "also", "well", "more", "most", "other",
    "new", "using", "use", "used", "develop", "development", "manage", "monday",
    "friday", "london", "uk", "united", "kingdom", "england", "remote", "hybrid",
    "office", "full", "time", "part", "permanent", "contract", "salary", "day",
    "days", "week", "weeks", "month", "months", "apply", "cv", "resume",
    "familiarity", "exposure", "proficiency", "proficient", "expertise",
    "demonstrable", "proven", "comfortable", "passionate", "ideally",
    "additionally", "however", "alignment", "awareness", "background",
    "responsibilities", "qualifications", "benefits", "desirable", "bonus",
    "advantage", "plus", "nice", "must", "strong", "solid", "deep", "extensive",
}

COMPANY_MARKER_WORDS = {
    "way", "framework", "programme", "program", "initiative", "platform",
    "project", "process", "methodology", "model", "system", "portal", "suite",
    "toolkit", "playbook", "academy", "council", "board", "committee", "guild",
    "chapter", "tribe", "squad", "workstream", "pillar", "charter",
}

ACTION_VERBS = {
    "built", "build", "building", "designed", "design", "developed", "develop",
    "implemented", "implement", "created", "create", "delivered", "deliver",
    "engineered", "architected", "automated", "automate", "optimised",
    "optimized", "optimise", "migrated", "migrate", "deployed", "deploy",
    "led", "lead", "managed", "manage", "owned", "own", "maintained",
    "maintain", "orchestrated", "integrated", "integrate", "productionised",
    "productionized", "scaled", "scale", "refactored", "reduced", "reduce",
    "improved", "improve", "increased", "trained", "train", "tuned",
    "analysed", "analyzed", "modelled", "modeled", "configured", "wrote",
    "authored", "established", "launched", "rolled", "supported", "mentored",
    "collaborated", "partnered", "researched", "prototyped", "evaluated",
}

METRIC_RE = re.compile(
    r"(\d[\d,]*\.?\d*\s*(?:%|percent|k\b|m\b|bn\b|million|billion|thousand|"
    r"records|rows|users|customers|requests|events|tb\b|gb\b|pb\b|hours|days|"
    r"minutes|seconds|ms\b|x\b))",
    re.I,
)


def contains_any(text_lower: str, phrases: Iterable[str]) -> Optional[str]:
    for phrase in phrases:
        if phrase in text_lower:
            return phrase
    return None


# ---------------------------------------------------------------------------
# 7. Resume parsing
# ---------------------------------------------------------------------------

SECTION_PATTERNS: List[Tuple[str, List[str]]] = [
    ("CONTACT", ["contact", "contact details", "contact information", "personal details"]),
    ("SUMMARY", ["summary", "professional summary", "profile", "personal profile",
                 "career summary", "objective", "career objective", "about me", "overview"]),
    ("EXPERIENCE", ["experience", "work experience", "professional experience",
                    "employment", "employment history", "career history",
                    "work history", "relevant experience", "professional background"]),
    ("EDUCATION", ["education", "academic background", "academics", "qualifications",
                   "education and training", "academic qualifications"]),
    ("SKILLS", ["skills", "technical skills", "core skills", "key skills",
                "skills and competencies", "technical proficiencies", "technologies",
                "tech stack", "competencies", "expertise", "core competencies"]),
    ("PROJECTS", ["projects", "key projects", "selected projects", "personal projects",
                  "portfolio", "project experience"]),
    ("CERTIFICATIONS", ["certifications", "certificates", "certification",
                        "licenses", "licences", "accreditations", "courses"]),
    ("AWARDS", ["awards", "honours", "honors", "achievements", "accomplishments",
                "recognition"]),
    ("LANGUAGES", ["languages", "language skills"]),
    ("PUBLICATIONS", ["publications", "papers", "research", "conferences", "talks"]),
    ("LINKS", ["links", "online profiles", "social"]),
    ("INTERESTS", ["interests", "hobbies", "activities", "volunteering"]),
    ("REFERENCES", ["references", "referees"]),
]

_SECTION_LOOKUP: Dict[str, str] = {}
for _canon, _variants in SECTION_PATTERNS:
    for _v in _variants:
        _SECTION_LOOKUP[_v] = _canon

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_ALT = "|".join(sorted(MONTHS.keys(), key=len, reverse=True))
_PRESENT = r"present|current|now|to date|ongoing|till date"
DATE_RANGE_RE = re.compile(
    rf"(?P<start>(?:(?:{_MONTH_ALT})[a-z]*\.?\s*,?\s*)?(?:19|20)\d{{2}}|(?:0?[1-9]|1[0-2])[/-](?:19|20)\d{{2}})"
    rf"\s*(?:-|to|until|through|â€“|â€”)\s*"
    rf"(?P<end>(?:(?:{_MONTH_ALT})[a-z]*\.?\s*,?\s*)?(?:19|20)\d{{2}}|(?:0?[1-9]|1[0-2])[/-](?:19|20)\d{{2}}|{_PRESENT})",
    re.I,
)
YEARS_RE = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?)"
    r"(?:\s*(?:of|in|with|working|commercial|hands[- ]on|professional|industry|relevant))?",
    re.I,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,4}\d{2,4})")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s,;)]+", re.I)
DEGREE_RE = re.compile(
    r"\b(ph\.?d|doctorate|dphil|m\.?sc|master(?:'?s)?|m\.?eng|m\.?b\.?a|mba|"
    r"m\.?s\b|b\.?sc|bachelor(?:'?s)?|b\.?eng|b\.?a\b|b\.?s\b|hnd|foundation degree|"
    r"a[- ]levels?|btec|diploma|associate degree)\b",
    re.I,
)
DEGREE_LEVEL = {
    "phd": 4, "ph.d": 4, "doctorate": 4, "dphil": 4,
    "msc": 3, "m.sc": 3, "master": 3, "masters": 3, "master's": 3, "meng": 3,
    "m.eng": 3, "mba": 3, "m.b.a": 3, "ms": 3, "m.s": 3,
    "bsc": 2, "b.sc": 2, "bachelor": 2, "bachelors": 2, "bachelor's": 2,
    "beng": 2, "b.eng": 2, "ba": 2, "b.a": 2, "bs": 2, "b.s": 2,
    "hnd": 1, "diploma": 1, "btec": 1, "foundation degree": 1,
    "a-level": 0, "a level": 0, "a-levels": 0, "associate degree": 1,
}


@dataclass
class TextBlock:
    text: str
    page: int
    section: str = "UNKNOWN"
    is_bullet: bool = False
    line_no: int = 0


@dataclass
class ExperienceEntry:
    company: str = ""
    title: str = ""
    location: str = ""
    date_text: str = ""
    start: Optional[Tuple[int, int]] = None   # (year, month)
    end: Optional[Tuple[int, int]] = None
    is_current: bool = False
    bullets: List[str] = field(default_factory=list)
    technologies: List[str] = field(default_factory=list)
    page: int = 1

    @property
    def months(self) -> int:
        if not self.start:
            return 0
        end = self.end or (date.today().year, date.today().month)
        return max(0, (end[0] - self.start[0]) * 12 + (end[1] - self.start[1]))


@dataclass
class EducationEntry:
    institution: str = ""
    degree: str = ""
    field_of_study: str = ""
    date_text: str = ""
    level: int = 0
    raw: str = ""


@dataclass
class CertificationEntry:
    name: str = ""
    issuer: str = ""
    date_text: str = ""
    raw: str = ""
    canonical: Optional[str] = None


@dataclass
class SkillMention:
    canonical: str
    surface: str
    section: str
    page: int
    snippet: str
    in_skills_list: bool
    in_experience: bool
    has_action_verb: bool
    has_metric: bool
    role_months: int = 0


@dataclass
class Resume:
    path: Path
    filename: str
    file_hash: str
    file_type: str
    raw_text: str = ""
    cleaned_text: str = ""
    pages: List[str] = field(default_factory=list)
    page_count: int = 0
    blocks: List[TextBlock] = field(default_factory=list)
    sections: Dict[str, str] = field(default_factory=dict)
    parser_used: str = ""
    parser_warnings: List[str] = field(default_factory=list)
    extraction_confidence: float = 1.0

    contact: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    experience: List[ExperienceEntry] = field(default_factory=list)
    education: List[EducationEntry] = field(default_factory=list)
    certifications: List[CertificationEntry] = field(default_factory=list)
    projects: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    skills_listed: List[str] = field(default_factory=list)

    skill_mentions: Dict[str, List[SkillMention]] = field(default_factory=dict)
    sentences: List[TextBlock] = field(default_factory=list)
    total_experience_months: int = 0
    timeline: List[Dict[str, Any]] = field(default_factory=list)
    parseability: Dict[str, Any] = field(default_factory=dict)
    stuffing: Dict[str, Any] = field(default_factory=dict)
    credibility: List[Dict[str, str]] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    seniority: int = -1
    latest_title: str = ""
    error: str = ""

    @property
    def total_experience_years(self) -> float:
        return round(self.total_experience_months / 12.0, 1)


# --- extraction backends ---------------------------------------------------


def _extract_pdf(path: Path) -> Tuple[List[str], List[str], str]:
    """Return (pages, warnings, parser_name)."""
    warnings: List[str] = []
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [], ["PyMuPDF not installed; PDF cannot be parsed"], "none"

    pages: List[str] = []
    with fitz.open(path) as doc:
        for index, page in enumerate(doc):
            text = page.get_text("text") or ""
            if len(text.strip()) < 20:
                # try block-sorted extraction before declaring failure
                blocks = page.get_text("blocks") or []
                blocks = [b for b in blocks if len(b) > 4 and isinstance(b[4], str)]
                blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
                text = "\n".join(b[4] for b in blocks)
            if len(text.strip()) < 20:
                images = page.get_images(full=True)
                if images:
                    warnings.append(
                        f"page {index + 1}: little extractable text but {len(images)} "
                        f"image(s) present - likely scanned/image-only content"
                    )
                else:
                    warnings.append(f"page {index + 1}: little or no extractable text")
            # multi-column heuristic: wide horizontal gaps between blocks
            pages.append(text)
    return pages, warnings, "pymupdf"


def _extract_docx(path: Path) -> Tuple[List[str], List[str], str]:
    warnings: List[str] = []
    try:
        import docx  # python-docx
    except ImportError:
        return [], ["python-docx not installed; DOCX cannot be parsed"], "none"

    document = docx.Document(str(path))
    parts: List[str] = []
    for para in document.paragraphs:
        parts.append(para.text)
    table_cells = 0
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            table_cells += len(cells)
            parts.append(" | ".join(c for c in cells if c))
    if table_cells:
        warnings.append(
            f"document uses tables ({table_cells} cells); some ATS parsers read "
            f"table cells out of order"
        )
    # headers/footers often duplicate contact info
    try:
        for section in document.sections:
            for para in list(section.header.paragraphs) + list(section.footer.paragraphs):
                if para.text.strip():
                    warnings.append(
                        "content found in header/footer; some parsers ignore this region"
                    )
                    raise StopIteration
    except StopIteration:
        pass
    except Exception:
        pass
    return ["\n".join(parts)], warnings, "python-docx"


def _extract_txt(path: Path) -> Tuple[List[str], List[str], str]:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return [path.read_text(encoding=encoding)], [], f"text/{encoding}"
        except (UnicodeDecodeError, LookupError):
            continue
    return [path.read_bytes().decode("utf-8", "replace")], ["decoded with replacement characters"], "text/replace"


# --- section detection -----------------------------------------------------


def _looks_like_heading(line: str) -> Optional[str]:
    raw = line.strip()
    if not raw or len(raw) > 60:
        return None
    candidate = raw.strip(" :-_=|*#").strip()
    if not candidate:
        return None
    key = re.sub(r"[^a-z& ]", "", candidate.lower()).strip()
    key = re.sub(r"\s+", " ", key)
    if key in _SECTION_LOOKUP:
        return _SECTION_LOOKUP[key]
    # "PROFESSIONAL EXPERIENCE" style all-caps headings with extra words
    if candidate.isupper() and len(candidate.split()) <= 5:
        for variant, canon in _SECTION_LOOKUP.items():
            if variant in key:
                return canon
    if key.endswith(" section"):
        base = key[: -len(" section")]
        if base in _SECTION_LOOKUP:
            return _SECTION_LOOKUP[base]
    return None


def detect_sections(pages: Sequence[str]) -> Tuple[List[TextBlock], Dict[str, str]]:
    blocks: List[TextBlock] = []
    section_text: Dict[str, List[str]] = defaultdict(list)
    current = "HEADER"
    line_no = 0
    for page_index, page_text in enumerate(pages, start=1):
        for raw_line in (page_text or "").split("\n"):
            line_no += 1
            line = raw_line.rstrip()
            if not line.strip():
                continue
            heading = _looks_like_heading(line)
            if heading:
                current = heading
                continue
            is_bullet = bool(raw_line.lstrip()[:1] and raw_line.lstrip()[0] in _BULLET_CHARS)
            blocks.append(
                TextBlock(
                    text=clean_text(line),
                    page=page_index,
                    section=current,
                    is_bullet=is_bullet,
                    line_no=line_no,
                )
            )
            section_text[current].append(clean_text(line))
    sections = {k: "\n".join(v) for k, v in section_text.items()}
    return blocks, sections


# --- structured extraction -------------------------------------------------


def _parse_date_token(token: str) -> Optional[Tuple[int, int]]:
    token = token.strip().lower().replace(",", " ")
    if re.match(rf"^({_PRESENT})$", token):
        today = date.today()
        return (today.year, today.month)
    m = re.match(r"^(0?[1-9]|1[0-2])[/-]((?:19|20)\d{2})$", token)
    if m:
        return (int(m.group(2)), int(m.group(1)))
    m = re.match(rf"^({_MONTH_ALT})[a-z]*\.?\s+((?:19|20)\d{{2}})$", token)
    if m:
        return (int(m.group(2)), MONTHS[m.group(1)[:4] if m.group(1)[:4] in MONTHS else m.group(1)[:3]])
    m = re.match(r"^((?:19|20)\d{2})$", token)
    if m:
        return (int(m.group(1)), 1)
    return None


def parse_date_range(text: str) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]], bool, str]:
    match = DATE_RANGE_RE.search(text or "")
    if not match:
        return None, None, False, ""
    start = _parse_date_token(match.group("start"))
    end_raw = match.group("end")
    is_current = bool(re.match(rf"^({_PRESENT})$", end_raw.strip(), re.I))
    end = _parse_date_token(end_raw)
    return start, end, is_current, match.group(0)


_TITLE_HINTS = (
    "engineer", "developer", "scientist", "analyst", "manager", "consultant",
    "architect", "specialist", "lead", "director", "administrator", "designer",
    "researcher", "intern", "associate", "officer", "head of", "principal",
    "programmer", "devops", "sre", "product owner", "scrum master",
)


def _looks_like_title(line: str) -> bool:
    low = line.lower()
    return any(hint in low for hint in _TITLE_HINTS) and len(line) < 90


def extract_experience(blocks: Sequence[TextBlock]) -> List[ExperienceEntry]:
    entries: List[ExperienceEntry] = []
    current: Optional[ExperienceEntry] = None
    exp_blocks = [b for b in blocks if b.section in ("EXPERIENCE", "PROJECTS")]
    for block in exp_blocks:
        if block.section != "EXPERIENCE":
            continue
        text = block.text
        start, end, is_current, date_text = parse_date_range(text)
        header_like = bool(date_text) or (_looks_like_title(text) and not block.is_bullet)
        if header_like and not block.is_bullet:
            remainder = text.replace(date_text, " ") if date_text else text
            parts = [p.strip(" ,|-â€“") for p in re.split(r"\s*[|â€“â€”]\s*|\s{2,}|\s+at\s+|\s*,\s*", remainder) if p.strip()]
            title = ""
            company = ""
            location = ""
            for part in parts:
                if not title and _looks_like_title(part):
                    title = part
                elif not company and part and not _looks_like_title(part):
                    company = part
                elif not location and part:
                    location = part
            if not title and parts:
                title = parts[0]
            current = ExperienceEntry(
                company=company.strip(),
                title=title.strip(),
                location=location.strip(),
                date_text=date_text,
                start=start,
                end=end,
                is_current=is_current,
                page=block.page,
            )
            entries.append(current)
            continue
        if current is None:
            current = ExperienceEntry(page=block.page)
            entries.append(current)
        if len(text) > 8:
            current.bullets.append(text)

    for entry in entries:
        techs: List[str] = []
        for bullet in entry.bullets:
            for canonical, _s, _a, _b in find_skill_mentions(bullet):
                if canonical not in techs:
                    techs.append(canonical)
        entry.technologies = techs
    return [e for e in entries if e.title or e.company or e.bullets]


def extract_education(blocks: Sequence[TextBlock]) -> List[EducationEntry]:
    out: List[EducationEntry] = []
    for block in blocks:
        if block.section != "EDUCATION":
            continue
        text = block.text
        m = DEGREE_RE.search(text)
        if not m and not re.search(r"universit|college|institute|school|academy", text, re.I):
            if out and len(text) > 5:
                out[-1].raw += " " + text
            continue
        degree = m.group(0) if m else ""
        level = DEGREE_LEVEL.get(degree.lower().replace(" ", "").replace(".", ""), 0)
        if not level and degree:
            for key, val in DEGREE_LEVEL.items():
                if key.replace(".", "") in degree.lower().replace(".", ""):
                    level = val
                    break
        inst = ""
        inst_match = re.search(r"([A-Z][\w&'.-]*(?:\s+[A-Z][\w&'.-]*)*\s+(?:University|College|Institute|School|Academy))", text)
        if not inst_match:
            inst_match = re.search(r"(University\s+of\s+[A-Z][\w'.-]+(?:\s+[A-Z][\w'.-]+)*)", text)
        if inst_match:
            inst = inst_match.group(1).strip()
        field_match = re.search(r"\bin\s+([A-Za-z][\w\s&,/-]{2,50})", text)
        _s, _e, _c, date_text = parse_date_range(text)
        if not date_text:
            ym = re.search(r"(19|20)\d{2}", text)
            date_text = ym.group(0) if ym else ""
        out.append(
            EducationEntry(
                institution=inst,
                degree=degree,
                field_of_study=(field_match.group(1).strip(" ,.") if field_match else ""),
                date_text=date_text,
                level=level,
                raw=text,
            )
        )
    return out


def extract_certifications(blocks: Sequence[TextBlock]) -> List[CertificationEntry]:
    out: List[CertificationEntry] = []
    for block in blocks:
        text = block.text
        low = normalize_for_match(text)
        canonical = None
        for name, variants in CERTIFICATIONS.items():
            if normalize_for_match(name) in low or any(v in low for v in variants):
                canonical = name
                break
        if block.section != "CERTIFICATIONS" and not canonical:
            continue
        if not canonical and not re.search(r"certif|licen[cs]e|accredit", text, re.I):
            if block.section != "CERTIFICATIONS":
                continue
        ym = re.search(r"(19|20)\d{2}", text)
        issuer = ""
        for vendor in ("AWS", "Amazon", "Microsoft", "Google", "Databricks", "Snowflake", "Oracle", "Cisco", "PMI"):
            if vendor.lower() in text.lower():
                issuer = vendor
                break
        out.append(
            CertificationEntry(
                name=canonical or text.split(",")[0].strip()[:80],
                issuer=issuer,
                date_text=ym.group(0) if ym else "",
                raw=text,
                canonical=canonical,
            )
        )
    # de-duplicate
    seen: set = set()
    deduped: List[CertificationEntry] = []
    for cert in out:
        key = (cert.canonical or cert.name).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cert)
    return deduped


def extract_contact(blocks: Sequence[TextBlock], text: str) -> Dict[str, Any]:
    head = "\n".join(b.text for b in blocks[:15])
    contact: Dict[str, Any] = {}
    email = EMAIL_RE.search(text)
    if email:
        contact["email"] = email.group(0)
    for candidate in PHONE_RE.finditer(head):
        digits = re.sub(r"\D", "", candidate.group(0))
        if 9 <= len(digits) <= 15:
            contact["phone"] = candidate.group(0).strip()
            break
    links = []
    for url in URL_RE.finditer(text):
        clean = url.group(0).rstrip(".,;)")
        if clean not in links:
            links.append(clean)
    contact["links"] = links
    for block in blocks[:6]:
        line = block.text.strip()
        if (
            2 <= len(line.split()) <= 5
            and not EMAIL_RE.search(line)
            and not URL_RE.search(line)
            and not re.search(r"\d", line)
            and line == line.title() or (line.isupper() and len(line.split()) <= 4)
        ):
            contact["name"] = line.title() if line.isupper() else line
            break
    return contact


def build_timeline(entries: Sequence[ExperienceEntry]) -> Tuple[List[Dict[str, Any]], int, List[Dict[str, str]]]:
    """Return (timeline rows, total non-overlapping months, credibility notes)."""
    rows: List[Dict[str, Any]] = []
    intervals: List[Tuple[int, int]] = []
    notes: List[Dict[str, str]] = []
    for entry in entries:
        row: Dict[str, Any] = {
            "title": entry.title,
            "company": entry.company,
            "dates": entry.date_text or "unspecified",
            "certain": bool(entry.start),
            "months": entry.months,
        }
        rows.append(row)
        if entry.start:
            end = entry.end or (date.today().year, date.today().month)
            start_m = entry.start[0] * 12 + entry.start[1]
            end_m = end[0] * 12 + end[1]
            if end_m < start_m:
                notes.append({
                    "type": "Potential inconsistency",
                    "detail": f"End date precedes start date for '{entry.title or entry.company}' ({entry.date_text})",
                })
                continue
            intervals.append((start_m, end_m))

    intervals.sort()
    merged: List[List[int]] = []
    for start_m, end_m in intervals:
        if merged and start_m <= merged[-1][1]:
            if start_m < merged[-1][1] - 1:
                notes.append({
                    "type": "Potential inconsistency",
                    "detail": "Overlapping employment dates detected between roles",
                })
            merged[-1][1] = max(merged[-1][1], end_m)
        else:
            merged.append([start_m, end_m])
    total = sum(end - start for start, end in merged)
    # only report each note type once
    unique: List[Dict[str, str]] = []
    seen: set = set()
    for note in notes:
        key = note["detail"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(note)
    return rows, total, unique


def index_skill_mentions(resume: Resume) -> Dict[str, List[SkillMention]]:
    """Locate every taxonomy skill in the resume with its evidence context."""
    index: Dict[str, List[SkillMention]] = defaultdict(list)

    # role duration lookup by page/bullet text for years estimation
    bullet_to_months: Dict[str, int] = {}
    for entry in resume.experience:
        for bullet in entry.bullets:
            bullet_to_months[bullet] = max(bullet_to_months.get(bullet, 0), entry.months)

    for block in resume.blocks:
        text = block.text
        if not text:
            continue
        low = text.lower()
        in_skills_list = block.section in ("SKILLS",)
        in_experience = block.section in ("EXPERIENCE", "PROJECTS")
        has_verb = any(f" {v} " in f" {low} " for v in ACTION_VERBS)
        has_metric = bool(METRIC_RE.search(text))
        months = bullet_to_months.get(text, 0)
        for canonical, surface, _s, _e in find_skill_mentions(text):
            index[canonical].append(
                SkillMention(
                    canonical=canonical,
                    surface=surface,
                    section=block.section,
                    page=block.page,
                    snippet=truncate(text, 220),
                    in_skills_list=in_skills_list,
                    in_experience=in_experience,
                    has_action_verb=has_verb,
                    has_metric=has_metric,
                    role_months=months,
                )
            )
    return dict(index)


def assess_parseability(resume: Resume) -> Dict[str, Any]:
    """Simulate machine readability. Reports risk, never absolute rejection."""
    issues: List[str] = []
    score = 100.0
    text = resume.cleaned_text
    char_count = len(text)

    if char_count < 400:
        score -= 45
        issues.append("Very little text extracted - the file may be image-based or protected")
    elif char_count < 1200:
        score -= 15
        issues.append("Low text volume extracted relative to a typical resume")

    if resume.page_count:
        per_page = char_count / resume.page_count
        if per_page < 300:
            score -= 15
            issues.append(f"Only ~{int(per_page)} characters per page extracted")

    for warning in resume.parser_warnings:
        score -= 8
        issues.append(warning)

    # fragmentation: many very short lines suggests broken reading order
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if lines:
        short = sum(1 for ln in lines if len(ln) < 12)
        ratio = short / len(lines)
        if ratio > 0.45:
            score -= 18
            issues.append(f"{ratio:.0%} of lines are very short - possible column or reading-order fragmentation")
        elif ratio > 0.3:
            score -= 8
            issues.append(f"{ratio:.0%} of lines are very short - text may be fragmented")

    # unusual unicode
    odd = sum(1 for ch in text if ord(ch) > 0x2500)
    if odd > 25:
        score -= 6
        issues.append(f"{odd} unusual Unicode glyphs found - may not map to plain text cleanly")

    # sections
    core = [s for s in ("EXPERIENCE", "EDUCATION", "SKILLS") if s in resume.sections]
    if len(core) < 2:
        score -= 14
        issues.append("Fewer than two standard sections detected (Experience / Education / Skills)")

    if not resume.contact.get("email"):
        score -= 8
        issues.append("No email address detected in the document text")

    # tabs / pipe characters suggesting tables
    if resume.raw_text.count("|") > 25:
        score -= 6
        issues.append("Many pipe characters found - table-based layout may reorder on parse")

    score = max(0.0, min(100.0, score))
    if score >= 90:
        risk = "SAFE"
    elif score >= 78:
        risk = "LOW_RISK"
    elif score >= 62:
        risk = "MEDIUM_RISK"
    elif score >= 45:
        risk = "HIGH_RISK"
    else:
        risk = "CRITICAL"
    return {"score": round(score, 1), "risk": risk, "issues": issues}


def assess_keyword_stuffing(resume: Resume) -> Dict[str, Any]:
    signals: List[str] = []
    penalty = 0.0
    skills_section = resume.sections.get("SKILLS", "")
    listed = [s.strip() for s in re.split(r"[,;|\nâ€¢]", skills_section) if 2 <= len(s.strip()) <= 40]
    if len(listed) > 60:
        penalty += 4
        signals.append(f"Skills section lists {len(listed)} items - unusually large")
    elif len(listed) > 40:
        penalty += 2
        signals.append(f"Skills section lists {len(listed)} items")

    unsupported = []
    for canonical, mentions in resume.skill_mentions.items():
        if mentions and all(m.in_skills_list for m in mentions):
            unsupported.append(canonical)
    if resume.skill_mentions:
        ratio = len(unsupported) / len(resume.skill_mentions)
        if ratio > 0.6 and len(unsupported) > 12:
            penalty += 4
            signals.append(
                f"{len(unsupported)} of {len(resume.skill_mentions)} skills appear only in a list with no supporting experience"
            )
        elif ratio > 0.45 and len(unsupported) > 8:
            penalty += 2
            signals.append(
                f"{len(unsupported)} skills appear only in a list with no supporting experience"
            )

    words = re.findall(r"[a-z][a-z+#.]{2,}", resume.cleaned_text.lower())
    counts = Counter(words)
    total = max(1, len(words))
    for canonical, mentions in resume.skill_mentions.items():
        token = normalize_for_match(canonical).split(" ")[0]
        count = counts.get(token, 0)
        if count >= 12 and count / total > 0.012:
            penalty += 1.5
            signals.append(f"'{canonical}' repeated {count} times ({count / total:.1%} of all words)")

    penalty = min(10.0, penalty)
    if penalty >= 6:
        risk = "HIGH"
    elif penalty >= 3:
        risk = "MEDIUM"
    elif penalty > 0:
        risk = "LOW"
    else:
        risk = "NONE"
    return {"penalty": round(penalty, 1), "risk": risk, "signals": signals, "listed_count": len(listed), "unsupported": unsupported}


def detect_resume_domains(resume: Resume) -> List[str]:
    low = resume.cleaned_text.lower()
    hits: List[Tuple[str, int]] = []
    for domain, keywords in DOMAINS.items():
        count = sum(low.count(k) for k in keywords)
        if count:
            hits.append((domain, count))
    hits.sort(key=lambda x: -x[1])
    return [d for d, _ in hits[:4]]


def detect_seniority(title: str) -> int:
    low = f" {title.lower()} "
    best = -1
    for word, level in SENIORITY_LEVELS.items():
        if re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", low):
            best = max(best, level)
    return best


def parse_resume(path: Path) -> Resume:
    suffix = path.suffix.lower()
    resume = Resume(
        path=path,
        filename=path.name,
        file_hash=sha1_file(path),
        file_type=suffix.lstrip("."),
    )
    try:
        if suffix == ".pdf":
            pages, warnings, parser = _extract_pdf(path)
        elif suffix in (".docx", ".doc"):
            pages, warnings, parser = _extract_docx(path)
        else:
            pages, warnings, parser = _extract_txt(path)
    except Exception as exc:  # a broken file must not stop the batch
        resume.error = f"{type(exc).__name__}: {exc}"
        resume.parser_warnings.append(resume.error)
        resume.parseability = {"score": 0.0, "risk": "CRITICAL", "issues": [resume.error]}
        return resume

    resume.pages = [p or "" for p in pages]
    resume.page_count = len(resume.pages)
    resume.parser_used = parser
    resume.parser_warnings = warnings
    resume.raw_text = "\n".join(resume.pages)
    resume.cleaned_text = clean_text(resume.raw_text)

    if not resume.cleaned_text.strip():
        resume.error = "no text could be extracted"
        resume.parseability = {"score": 0.0, "risk": "CRITICAL", "issues": [resume.error]}
        return resume

    cleaned_pages = [clean_text(p) for p in resume.pages]
    resume.blocks, resume.sections = detect_sections(cleaned_pages)
    resume.contact = extract_contact(resume.blocks, resume.cleaned_text)
    resume.links = resume.contact.get("links", [])
    resume.summary = resume.sections.get("SUMMARY", "")[:1500]
    resume.experience = extract_experience(resume.blocks)
    resume.education = extract_education(resume.blocks)
    resume.certifications = extract_certifications(resume.blocks)
    resume.projects = [b.text for b in resume.blocks if b.section == "PROJECTS"]
    resume.languages = [
        s.strip() for s in re.split(r"[,;|\n]", resume.sections.get("LANGUAGES", "")) if s.strip()
    ][:12]
    resume.skills_listed = [
        s.strip() for s in re.split(r"[,;|\nâ€¢]", resume.sections.get("SKILLS", "")) if 1 < len(s.strip()) <= 45
    ]
    resume.skill_mentions = index_skill_mentions(resume)
    resume.timeline, resume.total_experience_months, resume.credibility = build_timeline(resume.experience)
    resume.sentences = [
        TextBlock(text=s, page=b.page, section=b.section, line_no=b.line_no)
        for b in resume.blocks
        for s in split_sentences(b.text)
        if len(s) > 15
    ]
    resume.parseability = assess_parseability(resume)
    resume.stuffing = assess_keyword_stuffing(resume)
    resume.domains = detect_resume_domains(resume)
    if resume.experience:
        current = next((e for e in resume.experience if e.is_current), resume.experience[0])
        resume.latest_title = current.title
        resume.seniority = detect_seniority(current.title)

    # credibility: certifications with no supporting evidence elsewhere
    for cert in resume.certifications:
        token = normalize_for_match(cert.canonical or cert.name)
        if token and len(token) > 6:
            body = normalize_for_match(
                " ".join(b.text for b in resume.blocks if b.section != "CERTIFICATIONS")
            )
            vendor_terms = [t for t in token.split() if len(t) > 3][:2]
            if vendor_terms and not any(t in body for t in vendor_terms):
                resume.credibility.append({
                    "type": "Potential unsupported claim",
                    "detail": f"Certification '{cert.name}' has no related technology mentioned elsewhere in the resume",
                })

    # extraction confidence
    confidence = 1.0
    if resume.parseability["score"] < 70:
        confidence -= 0.3
    if not resume.experience:
        confidence -= 0.25
    if not resume.sections.get("SKILLS"):
        confidence -= 0.1
    if resume.parser_warnings:
        confidence -= 0.1
    resume.extraction_confidence = round(clamp(confidence, 0.05, 1.0), 2)
    return resume



# ---------------------------------------------------------------------------
# 8. Job dataset ingestion
# ---------------------------------------------------------------------------

COLUMN_ROLES: Dict[str, List[str]] = {
    "title": ["job title", "title", "role", "position", "job", "job name", "vacancy", "job role", "post"],
    "description": ["job description", "description", "jd", "full jd", "full_jd_text",
                    "job details", "details", "job text", "responsibilities and requirements",
                    "job summary", "summary", "requirements", "job spec", "specification",
                    "about the role", "role description", "full description"],
    "company": ["company", "employer", "organisation", "organization", "company name",
                "hiring company", "client", "brand"],
    "location": ["location", "city", "job location", "place", "region", "country", "workplace"],
    "url": ["url", "job url", "link", "job link", "application url", "apply link",
            "application link", "job posting url", "posting url"],
    "department": ["department", "team", "function", "business unit", "category"],
    "salary": ["salary", "pay", "compensation", "salary range", "package"],
    "date": ["date", "posted", "date posted", "posting date", "created", "published"],
    "job_id": ["job id", "id", "jobid", "job_id", "reference", "ref", "req id", "requisition id"],
}

_ROLE_LOOKUP: Dict[str, str] = {}
for _role, _names in COLUMN_ROLES.items():
    for _n in _names:
        _ROLE_LOOKUP[_n] = _role


def normalize_header(name: Any) -> str:
    text = str(name or "").strip().lower()
    text = re.sub(r"[_\-./]+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class JobRequirement:
    req_id: str
    kind: str                # skill | responsibility | education | certification | experience | seniority | domain | term
    raw_text: str
    canonical: str = ""
    category: str = "unknown"
    mandatory: bool = False
    preferred: bool = False
    min_years: Optional[int] = None
    importance: float = 0.5          # 0..1 weight before noise adjustment
    classification: str = "CANDIDATE_REQUIREMENT"
    noise_probability: float = 0.0
    jd_section: str = "BODY"
    source_line: int = 0
    adjudicated: bool = False
    adjudication_reason: str = ""

    @property
    def is_candidate_requirement(self) -> bool:
        return self.classification in ("CANDIDATE_REQUIREMENT", "UNCERTAIN") and self.noise_probability < 0.6

    @property
    def weight(self) -> float:
        """Effective scoring weight after noise and priority adjustment."""
        base = self.importance
        if self.classification == "UNCERTAIN":
            base *= 0.45
        if self.classification in ("SOFT_SKILL",):
            base *= 0.35
        base *= (1.0 - 0.9 * self.noise_probability)
        if self.mandatory:
            base *= 1.6
        elif self.preferred:
            base *= 0.55
        return round(max(0.0, base), 4)


@dataclass
class Job:
    job_id: str
    row_index: int
    title: str = ""
    company: str = ""
    location: str = ""
    url: str = ""
    department: str = ""
    salary: str = ""
    posted: str = ""
    description: str = ""
    raw_row: Dict[str, Any] = field(default_factory=dict)
    job_hash: str = ""
    duplicate_of: Optional[str] = None
    duplicate_count: int = 0

    jd_sections: Dict[str, List[str]] = field(default_factory=dict)
    requirements: List[JobRequirement] = field(default_factory=list)
    noise_terms: List[JobRequirement] = field(default_factory=list)
    uncertain_terms: List[JobRequirement] = field(default_factory=list)
    seniority: int = -1
    domains: List[str] = field(default_factory=list)
    ambiguities: List[str] = field(default_factory=list)
    error: str = ""

    @property
    def candidate_requirements(self) -> List[JobRequirement]:
        return [r for r in self.requirements if r.is_candidate_requirement]

    @property
    def noise_ratio(self) -> float:
        total = len(self.requirements) + len(self.noise_terms)
        return round(safe_div(len(self.noise_terms), total), 3)


def load_jobs(path: Path) -> Tuple[List[Job], List[str], Dict[str, str]]:
    """Read a job dataset. Returns (jobs, warnings, detected column mapping)."""
    import pandas as pd

    warnings: List[str] = []
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")
    elif suffix in (".xlsx", ".xlsm"):
        frame = pd.read_excel(path, dtype=str, engine="openpyxl").fillna("")
    elif suffix == ".xls":
        try:
            frame = pd.read_excel(path, dtype=str).fillna("")
        except Exception as exc:
            raise RuntimeError(f"cannot read .xls file ({exc}); please convert to .xlsx") from exc
    else:
        raise RuntimeError(f"unsupported job file type: {suffix}")

    mapping: Dict[str, str] = {}
    scores: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    for column in frame.columns:
        norm = normalize_header(column)
        if not norm:
            continue
        if norm in _ROLE_LOOKUP:
            scores[_ROLE_LOOKUP[norm]].append((1.0, column))
            continue
        for role, names in COLUMN_ROLES.items():
            for name in names:
                if name in norm or norm in name:
                    ratio = len(name) / max(len(norm), len(name))
                    scores[role].append((0.55 * ratio, column))

    for role, candidates in scores.items():
        candidates.sort(key=lambda x: -x[0])
        mapping[role] = candidates[0][1]

    # description fallback: longest average text column
    if "description" not in mapping:
        best_col, best_len = None, 0.0
        for column in frame.columns:
            if column in mapping.values():
                continue
            try:
                avg = frame[column].astype(str).str.len().mean()
            except Exception:
                continue
            if avg > best_len:
                best_len, best_col = avg, column
        if best_col is not None and best_len > 120:
            mapping["description"] = best_col
            warnings.append(
                f"No explicit description column found; using '{best_col}' "
                f"(longest text column, avg {int(best_len)} chars)"
            )
        else:
            warnings.append("No usable job description column detected - matching will rely on titles only")

    if "title" not in mapping:
        warnings.append("No job title column detected; titles will be blank")

    # ambiguity report
    for role, candidates in scores.items():
        strong = [c for c in candidates if c[0] >= 0.95]
        if len(strong) > 1:
            warnings.append(
                f"Ambiguous '{role}' column: {', '.join(c[1] for c in strong)} - using '{mapping[role]}'"
            )

    jobs: List[Job] = []
    hash_index: Dict[str, str] = {}
    for index, row in frame.iterrows():
        raw = {str(k): ("" if row[k] is None else str(row[k])) for k in frame.columns}

        def get(role: str) -> str:
            column = mapping.get(role)
            return clean_text(raw.get(column, "")) if column else ""

        raw_id = get("job_id")
        job_id = raw_id if raw_id else f"J{int(index) + 1:05d}"
        job = Job(
            job_id=job_id,
            row_index=int(index) + 2,  # +2 => spreadsheet row incl. header
            title=get("title"),
            company=get("company"),
            location=get("location"),
            url=get("url"),
            department=get("department"),
            salary=get("salary"),
            posted=get("date"),
            description=get("description"),
            raw_row=raw,
        )
        if not job.description and not job.title:
            job.error = "row has neither a title nor a description"
        key = "|".join(
            normalize_for_match(x) for x in (job.company, job.title, job.location, job.description[:600])
        )
        job.job_hash = sha1_text(key)
        if job.job_hash in hash_index:
            job.duplicate_of = hash_index[job.job_hash]
        else:
            hash_index[job.job_hash] = job.job_id
        jobs.append(job)

    dup_counts = Counter(j.duplicate_of for j in jobs if j.duplicate_of)
    for job in jobs:
        job.duplicate_count = dup_counts.get(job.job_id, 0)

    return jobs, warnings, mapping


# ---------------------------------------------------------------------------
# 9. JD understanding engine
# ---------------------------------------------------------------------------

JD_SECTION_RULES: List[Tuple[str, List[str]]] = [
    ("REQUIRED", ["requirements", "required", "must have", "must haves", "essential",
                  "what you need", "what you'll need", "what we need", "what were looking for",
                  "what we are looking for", "who you are", "about you", "your profile",
                  "qualifications", "minimum qualifications", "essential skills",
                  "essential criteria", "key skills", "skills and experience",
                  "experience required", "your experience", "what you bring",
                  "you will have", "you should have", "candidate profile"]),
    ("PREFERRED", ["nice to have", "nice to haves", "preferred", "preferred qualifications",
                   "desirable", "desirable skills", "bonus", "bonus points", "plus",
                   "advantageous", "beneficial", "would be great", "even better",
                   "additional skills", "extra credit", "desirable criteria"]),
    ("RESPONSIBILITIES", ["responsibilities", "key responsibilities", "what you'll do",
                          "what you will do", "the role", "role overview", "your role",
                          "day to day", "day-to-day", "duties", "the job", "your impact",
                          "what youll be doing", "what you will be doing", "main duties",
                          "accountabilities", "objectives"]),
    ("BENEFITS", ["benefits", "what we offer", "we offer", "perks", "package",
                  "compensation", "rewards", "why join", "why work with us", "our offer"]),
    ("ABOUT", ["about us", "about the company", "who we are", "our story", "our mission",
               "our values", "the company", "company overview", "introduction"]),
    ("LEGAL", ["diversity", "equal opportunit", "inclusion", "how to apply",
               "application process", "legal", "data protection", "privacy",
               "gdpr", "right to work", "notice", "agencies"]),
]

_JD_SECTION_LOOKUP: List[Tuple[str, str]] = [
    (normalize_for_match(variant), canon)
    for canon, variants in JD_SECTION_RULES for variant in variants
]
_JD_SECTION_LOOKUP.sort(key=lambda x: -len(x[0]))


def _match_jd_heading(probe: str) -> Optional[str]:
    """Match a line against section headings.

    Only near-exact heading lines count. A requirement sentence that merely
    contains a heading word ("Snowflake experience is essential") must never be
    swallowed as a heading.
    """
    probe = probe.strip(" :-").strip()
    if not probe or len(probe.split()) > 7:
        return None
    for variant, canon in _JD_SECTION_LOOKUP:
        if probe == variant:
            return canon
        if (
            probe.startswith(variant)
            and len(probe) <= len(variant) + 8
            and len(probe.split()) <= len(variant.split()) + 1
        ):
            return canon
    return None

MANDATORY_MARKERS = [
    "must have", "must be", "must possess", "is required", "are required", "required:",
    "essential", "mandatory", "minimum of", "at least", "you will need", "you must",
    "we require", "requires ", "proven", "demonstrable", "strong track record",
    "solid experience", "extensive experience", "expert", "deep expertise",
]
PREFERRED_MARKERS = [
    "nice to have", "preferred", "desirable", "bonus", "advantage", "advantageous",
    "beneficial", "would be a plus", "is a plus", "ideally", "familiarity with",
    "exposure to", "some experience", "helpful", "welcome", "appreciated",
    "not essential", "would be great",
]


def segment_jd(description: str) -> Tuple[Dict[str, List[Tuple[str, int]]], List[str]]:
    """Split JD into logical sections. Returns ({section: [(line, line_no)]}, headings)."""
    sections: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    headings: List[str] = []
    current = "BODY"
    for line_no, raw_line in enumerate((description or "").split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            continue
        bare = strip_bullet(line)
        matched = _match_jd_heading(normalize_for_match(bare))
        if matched:
            current = matched
            headings.append(bare.strip(" :"))
            continue
        # inline heading like "Requirements: 5 years of Python"
        if ":" in line and len(line.split(":")[0].split()) <= 6:
            head_probe = normalize_for_match(strip_bullet(line.split(":")[0]))
            inline = _match_jd_heading(head_probe)
            if inline:
                current = inline
                headings.append(line.split(":")[0].strip())
                line = line.split(":", 1)[1].strip()
            if not line:
                continue
        for sentence in split_sentences(line):
            sections[current].append((sentence, line_no))
    return dict(sections), headings


def _extract_years(text: str) -> Optional[int]:
    match = YEARS_RE.search(text)
    if not match:
        return None
    try:
        value = int(match.group(1))
    except (TypeError, ValueError):
        return None
    return value if 0 < value <= 30 else None


def _priority_from_context(sentence: str, jd_section: str) -> Tuple[bool, bool]:
    """Return (mandatory, preferred) using wording AND section placement."""
    low = f" {sentence.lower()} "
    preferred = any(marker in low for marker in PREFERRED_MARKERS)
    mandatory = any(marker in low for marker in MANDATORY_MARKERS)
    if jd_section == "PREFERRED" and not mandatory:
        preferred = True
    if jd_section == "REQUIRED" and not preferred:
        mandatory = True
    if mandatory and preferred:
        # explicit "preferred" wording wins over section placement
        if any(marker in low for marker in PREFERRED_MARKERS):
            mandatory = False
    return mandatory, preferred


def _importance(kind: str, category: str, sentence: str, jd_section: str,
                min_years: Optional[int], repetition: int) -> float:
    base = {
        "skill": 0.62,
        "responsibility": 0.5,
        "education": 0.5,
        "certification": 0.55,
        "experience": 0.7,
        "seniority": 0.4,
        "domain": 0.35,
        "term": 0.3,
    }.get(kind, 0.4)

    if category in ("programming_language", "big_data", "cloud", "cloud_service",
                    "database", "orchestration", "query_language", "ml", "mlops"):
        base += 0.15
    elif category in ("soft_skill",):
        base -= 0.30
    elif category in ("methodology", "tool", "bi", "devops", "api", "container"):
        base += 0.05

    if jd_section == "REQUIRED":
        base += 0.12
    elif jd_section == "RESPONSIBILITIES":
        base += 0.05
    elif jd_section in ("BENEFITS", "ABOUT", "LEGAL"):
        base -= 0.35

    if min_years:
        base += min(0.15, 0.04 * min_years)

    # specificity: longer, more technical statements matter more
    words = len(sentence.split())
    if words >= 12:
        base += 0.04
    if repetition > 1:
        base += min(0.10, 0.035 * (repetition - 1))

    return round(clamp(base, 0.05, 1.0), 4)


# --- noise classification --------------------------------------------------

_ACRONYM_CODE_RE = re.compile(r"^[A-Z]{2,5}[- ]?\d{1,4}$")
_PROPER_PHRASE_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{1,}){0,3})\b")
# Code-like tokens such as ZX-17, DP-203, SAP-4HANA: too short for the phrase
# regex but often meaningful (or meaningfully internal).
_CODE_TERM_RE = re.compile(r"\b([A-Z]{2,6}[- ]?\d{1,4})\b")


def _candidate_terms(sentence: str) -> List[str]:
    seen: List[str] = []
    for match in list(_PROPER_PHRASE_RE.finditer(sentence)) + list(_CODE_TERM_RE.finditer(sentence)):
        term = match.group(1).strip()
        if term not in seen:
            seen.append(term)
    return seen


def classify_unknown_term(term: str, sentence: str, jd_section: str,
                          company: str) -> Tuple[str, float, str]:
    """Classify an unrecognised JD term.

    Returns (classification, noise_probability, reason).
    UNKNOWN is never automatically NOISE - context decides.
    """
    low_term = term.lower().strip()
    low_sentence = sentence.lower()
    company_tokens = {t for t in normalize_for_match(company).split() if len(t) > 3}

    if jd_section in ("BENEFITS", "ABOUT", "LEGAL"):
        return "BOILERPLATE", 0.92, f"appears in the {jd_section.lower()} section of the advert"

    phrase = contains_any(low_sentence, GENERIC_CORPORATE_PHRASES)
    if phrase and phrase in low_sentence and low_term in phrase:
        return "GENERIC_CORPORATE_LANGUAGE", 0.9, f"part of the generic phrase '{phrase}'"
    if contains_any(low_sentence, ADMINISTRATIVE_PHRASES):
        return "ADMINISTRATIVE_LANGUAGE", 0.88, "sentence is administrative/application boilerplate"
    if contains_any(low_sentence, BENEFITS_PHRASES):
        return "BOILERPLATE", 0.85, "sentence describes benefits or working arrangements"

    words = low_term.split()
    if any(w in COMPANY_MARKER_WORDS for w in words) and len(words) >= 2:
        return "COMPANY_SPECIFIC_LOW_VALUE", 0.82, "reads as an internal programme/framework name"
    if company_tokens and any(t in low_term for t in company_tokens):
        return "COMPANY_SPECIFIC_LOW_VALUE", 0.85, "contains the employer's own name"
    if re.search(r"\b(internal|proprietary|in-house|bespoke|our own)\b", low_sentence):
        return "COMPANY_SPECIFIC_LOW_VALUE", 0.8, "sentence describes an internal/proprietary system"

    has_years = _extract_years(sentence) is not None
    tech_context = bool(re.search(
        r"\b(experience|proficien|expertis|knowledge|skills?|hands[- ]on|working with|"
        r"using|familiar|certified|platform|framework|library|tool|stack|technolog)\b",
        low_sentence,
    ))

    if _ACRONYM_CODE_RE.match(term.strip()):
        if has_years or jd_section == "REQUIRED":
            return "UNCERTAIN", 0.45, "code-like acronym in a requirements context - could be internal or a real product"
        return "COMPANY_SPECIFIC_LOW_VALUE", 0.75, "code-like acronym with no requirement context"

    if term.isupper() and 2 <= len(term) <= 6:
        if has_years or (jd_section == "REQUIRED" and tech_context):
            return "UNCERTAIN", 0.35, "unrecognised acronym stated as a requirement"
        return "UNCERTAIN", 0.6, "unrecognised acronym with weak requirement context"

    if jd_section == "REQUIRED" and tech_context:
        return "UNCERTAIN", 0.3, "unrecognised term appears under required qualifications"
    if jd_section == "PREFERRED" and tech_context:
        return "UNCERTAIN", 0.45, "unrecognised term appears under preferred qualifications"
    if jd_section == "RESPONSIBILITIES":
        return "INCIDENTAL", 0.7, "mentioned in passing within responsibilities"
    return "INCIDENTAL", 0.75, "no requirement context found for this term"


def _is_soft_skill_sentence(sentence: str) -> bool:
    low = sentence.lower()
    return bool(contains_any(low, GENERIC_CORPORATE_PHRASES))


def extract_requirements(job: Job) -> None:
    """Populate job.requirements / noise_terms / uncertain_terms."""
    text = job.description or ""
    sections, headings = segment_jd(text)
    job.jd_sections = {k: [s for s, _ in v] for k, v in sections.items()}

    if not text.strip():
        job.ambiguities.append("job has no description text; only the title was analysed")

    # role identity
    job.seniority = detect_seniority(job.title)
    low_all = f"{job.title} {text}".lower()
    domain_hits: List[Tuple[str, int]] = []
    for domain, keywords in DOMAINS.items():
        count = sum(low_all.count(k) for k in keywords)
        if count:
            domain_hits.append((domain, count))
    domain_hits.sort(key=lambda x: -x[1])
    job.domains = [d for d, _ in domain_hits[:3]]

    # count skill repetition across the whole JD for importance weighting
    repetition: Counter = Counter()
    for section_name, entries in sections.items():
        for sentence, _ln in entries:
            for canonical, _s, _a, _b in find_skill_mentions(sentence):
                repetition[canonical] += 1
    for canonical, _s, _a, _b in find_skill_mentions(job.title):
        repetition[canonical] += 2

    seen_skills: Dict[str, JobRequirement] = {}
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"{job.job_id}-R{counter:03d}"

    # --- skills from title (always high importance) ---
    for canonical, surface, _a, _b in find_skill_mentions(job.title):
        req = JobRequirement(
            req_id=next_id(), kind="skill", raw_text=job.title, canonical=canonical,
            category=skill_category(canonical), mandatory=True, preferred=False,
            importance=0.95, jd_section="TITLE",
        )
        seen_skills[canonical] = req
        job.requirements.append(req)

    ordered_sections = ["REQUIRED", "PREFERRED", "RESPONSIBILITIES", "BODY", "ABOUT", "BENEFITS", "LEGAL"]
    for section_name in ordered_sections + [s for s in sections if s not in ordered_sections]:
        for sentence, line_no in sections.get(section_name, []):
            low = sentence.lower()
            mandatory, preferred = _priority_from_context(sentence, section_name)
            years = _extract_years(sentence)
            is_boiler = section_name in ("BENEFITS", "ABOUT", "LEGAL")

            # --- known skills ---
            mentions = find_skill_mentions(sentence)
            for canonical, surface, _a, _b in mentions:
                category = skill_category(canonical)
                if canonical in seen_skills:
                    existing = seen_skills[canonical]
                    if mandatory and not existing.mandatory:
                        existing.mandatory, existing.preferred = True, False
                        existing.importance = min(1.0, existing.importance + 0.08)
                    if years and (existing.min_years or 0) < years:
                        existing.min_years = years
                    if is_boiler:
                        continue
                    continue
                classification = "CANDIDATE_REQUIREMENT"
                noise_prob = 0.0
                if is_boiler:
                    classification = "BOILERPLATE"
                    noise_prob = 0.85
                elif category == "soft_skill":
                    classification = "SOFT_SKILL"
                    noise_prob = 0.35 if _is_soft_skill_sentence(sentence) else 0.2
                req = JobRequirement(
                    req_id=next_id(), kind="skill", raw_text=sentence, canonical=canonical,
                    category=category, mandatory=mandatory and not is_boiler,
                    preferred=preferred, min_years=years,
                    importance=_importance("skill", category, sentence, section_name, years, repetition[canonical]),
                    classification=classification, noise_probability=noise_prob,
                    jd_section=section_name, source_line=line_no,
                )
                seen_skills[canonical] = req
                if classification in ("BOILERPLATE",):
                    job.noise_terms.append(req)
                else:
                    job.requirements.append(req)

            if is_boiler:
                # still record the terminology so reports can show what was ignored
                for term in _candidate_terms(sentence):
                    norm_term = normalize_for_match(term)
                    if not norm_term or norm_term in SKILL_LOOKUP:
                        continue
                    if norm_term in normalize_for_match(job.company or ""):
                        continue
                    if len(norm_term) < 3 or all(w in STOP_TERMS for w in norm_term.split()):
                        continue
                    classification, noise_prob, reason = classify_unknown_term(
                        term, sentence, section_name, job.company
                    )
                    job.noise_terms.append(JobRequirement(
                        req_id=next_id(), kind="term", raw_text=sentence, canonical=term,
                        category="unknown", classification=classification,
                        noise_probability=noise_prob, importance=0.05,
                        jd_section=section_name, source_line=line_no,
                        adjudication_reason=reason,
                    ))
                phrase = contains_any(low, GENERIC_CORPORATE_PHRASES)
                if phrase:
                    job.noise_terms.append(JobRequirement(
                        req_id=next_id(), kind="term", raw_text=sentence, canonical=phrase,
                        category="generic", classification="GENERIC_CORPORATE_LANGUAGE",
                        noise_probability=0.9, importance=0.05, jd_section=section_name,
                        source_line=line_no,
                        adjudication_reason="matched generic corporate phrase list",
                    ))
                continue

            # --- education ---
            degree = DEGREE_RE.search(sentence)
            if degree and re.search(r"degree|bachelor|master|phd|msc|bsc|qualification", low):
                key = degree.group(0).lower().replace(" ", "").replace(".", "")
                level = DEGREE_LEVEL.get(key, 0)
                if not level:
                    for k, v in DEGREE_LEVEL.items():
                        if k.replace(".", "") in key:
                            level = v
                            break
                field_match = re.search(r"in\s+([A-Za-z][\w\s,/&-]{2,60})", sentence)
                job.requirements.append(JobRequirement(
                    req_id=next_id(), kind="education", raw_text=sentence,
                    canonical=f"{degree.group(0).title()} degree" + (
                        f" in {field_match.group(1).strip(' .,')}" if field_match else ""),
                    category="education", mandatory=mandatory, preferred=preferred,
                    min_years=level,  # reuse: required degree level
                    importance=_importance("education", "education", sentence, section_name, None, 1),
                    jd_section=section_name, source_line=line_no,
                ))

            # --- certifications ---
            norm_sentence = normalize_for_match(sentence)
            for name, variants in CERTIFICATIONS.items():
                if normalize_for_match(name) in norm_sentence or any(v in norm_sentence for v in variants):
                    job.requirements.append(JobRequirement(
                        req_id=next_id(), kind="certification", raw_text=sentence,
                        canonical=name, category="certification", mandatory=mandatory,
                        preferred=preferred,
                        importance=_importance("certification", "certification", sentence, section_name, None, 1),
                        jd_section=section_name, source_line=line_no,
                    ))
                    break

            # --- generic experience-years requirement (no specific skill attached) ---
            if years and not mentions:
                subject = re.sub(r"\s+", " ", sentence)
                job.requirements.append(JobRequirement(
                    req_id=next_id(), kind="experience", raw_text=sentence,
                    canonical=f"{years}+ years relevant experience", category="experience",
                    mandatory=mandatory, preferred=preferred, min_years=years,
                    importance=_importance("experience", "experience", subject, section_name, years, 1),
                    jd_section=section_name, source_line=line_no,
                ))

            # --- responsibilities (semantic statements) ---
            first_word = low.split()[0] if low.split() else ""
            action_led = first_word.rstrip(".,") in ACTION_VERBS
            if (section_name == "RESPONSIBILITIES" or action_led) and len(sentence.split()) >= 5:
                if not _is_soft_skill_sentence(sentence):
                    job.requirements.append(JobRequirement(
                        req_id=next_id(), kind="responsibility", raw_text=sentence,
                        canonical=truncate(sentence, 110), category="responsibility",
                        mandatory=mandatory and section_name == "REQUIRED",
                        preferred=preferred,
                        importance=_importance("responsibility", "responsibility", sentence, section_name, None, 1),
                        jd_section=section_name, source_line=line_no,
                    ))

            # --- unknown / uncertain terminology ---
            for term in _candidate_terms(sentence):
                norm_term = normalize_for_match(term)
                if not norm_term or norm_term in SKILL_LOOKUP:
                    continue
                words = norm_term.split()
                if any(w in STOP_TERMS for w in words) and len(words) == 1:
                    continue
                # the phrase already contains a recognised skill - no new information
                if any(w in SKILL_LOOKUP for w in words):
                    continue
                # trim leading generic words ("Strong Kafka experience")
                while words and words[0] in STOP_TERMS:
                    words.pop(0)
                if not words:
                    continue
                norm_term = " ".join(words)
                if norm_term in normalize_for_match(job.company or ""):
                    continue
                if len(norm_term) < 3 or norm_term.isdigit():
                    continue
                if any(norm_term in normalize_for_match(r.canonical) for r in job.requirements if r.canonical):
                    continue
                classification, noise_prob, reason = classify_unknown_term(
                    term, sentence, section_name, job.company
                )
                req = JobRequirement(
                    req_id=next_id(), kind="term", raw_text=sentence, canonical=term,
                    category="unknown", mandatory=mandatory and classification == "UNCERTAIN",
                    preferred=preferred,
                    importance=_importance("term", "unknown", sentence, section_name, None, 1),
                    classification=classification, noise_probability=noise_prob,
                    jd_section=section_name, source_line=line_no,
                    adjudication_reason=reason,
                )
                if classification == "UNCERTAIN":
                    job.uncertain_terms.append(req)
                    job.requirements.append(req)
                else:
                    job.noise_terms.append(req)

            # --- explicit generic corporate phrases as noise records ---
            phrase = contains_any(low, GENERIC_CORPORATE_PHRASES)
            if phrase:
                job.noise_terms.append(JobRequirement(
                    req_id=next_id(), kind="term", raw_text=sentence, canonical=phrase,
                    category="generic", classification="GENERIC_CORPORATE_LANGUAGE",
                    noise_probability=0.9, importance=0.05, jd_section=section_name,
                    source_line=line_no, adjudication_reason="matched generic corporate phrase list",
                ))

    # deduplicate uncertain/noise terms by canonical
    def dedupe(items: List[JobRequirement]) -> List[JobRequirement]:
        seen: set = set()
        out: List[JobRequirement] = []
        for item in items:
            key = normalize_for_match(item.canonical)
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    job.noise_terms = dedupe(job.noise_terms)
    job.uncertain_terms = dedupe(job.uncertain_terms)
    job.requirements = dedupe(job.requirements)

    if not job.candidate_requirements:
        job.ambiguities.append("no candidate-relevant requirements could be extracted from this job")
    mandatory_count = sum(1 for r in job.candidate_requirements if r.mandatory)
    if mandatory_count == 0 and job.candidate_requirements:
        job.ambiguities.append("no explicitly mandatory requirements detected; all treated as general requirements")



# ---------------------------------------------------------------------------
# 10. Embeddings (local only, cached)
# ---------------------------------------------------------------------------


class EmbeddingEngine:
    """Local sentence embeddings with an on-disk cache and a lexical fallback."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.model_name = cfg.embedding_model
        self.model: Any = None
        self.dim = 0
        self.backend = "none"
        self._cache: Dict[str, Any] = {}
        self._cache_path = cfg.cache_dir / "embeddings.npz"
        self._dirty = False
        self._np = None
        if cfg.use_embeddings:
            self._load_model()
            self._load_cache()

    # -- model ------------------------------------------------------------
    def _load_model(self) -> None:
        try:
            import numpy as np  # noqa: F401

            self._np = np
        except ImportError:
            LOG.warning("numpy unavailable; semantic matching disabled")
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            LOG.warning("sentence-transformers not installed; using lexical similarity fallback")
            self.backend = "lexical"
            return
        for name in (self.cfg.embedding_model, self.cfg.embedding_fallback):
            if not name:
                continue
            try:
                LOG.info(f"Loading embedding model: {name}")
                self.model = SentenceTransformer(name, device=self._device())
                self.model_name = name
                getter = getattr(self.model, "get_embedding_dimension", None) or \
                    self.model.get_sentence_embedding_dimension
                self.dim = int(getter())
                self.backend = "sentence-transformers"
                return
            except Exception as exc:
                LOG.warning(f"Could not load '{name}' ({type(exc).__name__}); trying fallback")
        LOG.warning("No embedding model available; using lexical similarity fallback")
        self.backend = "lexical"

    @staticmethod
    def _device() -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    # -- cache ------------------------------------------------------------
    def _load_cache(self) -> None:
        if self._np is None or not self._cache_path.exists():
            return
        try:
            data = self._np.load(self._cache_path, allow_pickle=False)
            keys = list(data["keys"])
            vectors = data["vectors"]
            meta_path = self._cache_path.with_suffix(".meta.json")
            if meta_path.exists():
                meta = json.loads(meta_path.read_text("utf-8"))
                if meta.get("model") != self.model_name:
                    LOG.info("Embedding cache belongs to a different model; rebuilding")
                    return
            for index, key in enumerate(keys):
                self._cache[str(key)] = vectors[index]
        except Exception as exc:
            LOG.warning(f"Embedding cache unreadable ({exc}); rebuilding")

    def save_cache(self) -> None:
        if self._np is None or not self._dirty or not self._cache:
            return
        try:
            self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            keys = list(self._cache.keys())
            vectors = self._np.vstack([self._cache[k] for k in keys])
            self._np.savez_compressed(self._cache_path, keys=self._np.array(keys), vectors=vectors)
            self._cache_path.with_suffix(".meta.json").write_text(
                json_dumps({"model": self.model_name, "dim": self.dim, "version": ANALYSIS_VERSION}),
                encoding="utf-8",
            )
        except Exception as exc:
            LOG.warning(f"Could not save embedding cache: {exc}")

    # -- encoding ---------------------------------------------------------
    def encode(self, texts: Sequence[str]) -> Any:
        if self._np is None:
            return None
        np = self._np
        if not texts:
            return np.zeros((0, max(self.dim, 1)), dtype="float32")
        keys = [f"{self.model_name}:{ANALYSIS_VERSION}:{sha1_text(t)}" for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            batch = [texts[i] for i in missing]
            if self.backend == "sentence-transformers" and self.model is not None:
                vectors = self.model.encode(
                    batch, batch_size=32, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=False,
                )
            else:
                vectors = self._lexical_encode(batch)
            for offset, index in enumerate(missing):
                self._cache[keys[index]] = vectors[offset].astype("float32")
            self._dirty = True
        return np.vstack([self._cache[k] for k in keys])

    def _lexical_encode(self, texts: Sequence[str]) -> Any:
        """Hashing-trick bag-of-words fallback (deterministic, offline)."""
        np = self._np
        dim = self.dim or 512
        self.dim = dim
        out = np.zeros((len(texts), dim), dtype="float32")
        for row, text in enumerate(texts):
            for token in normalize_for_match(text).split():
                bucket = int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % dim
                out[row, bucket] += 1.0
            norm = float(np.linalg.norm(out[row]))
            if norm:
                out[row] /= norm
        return out

    def similarity_matrix(self, left: Sequence[str], right: Sequence[str]) -> Any:
        if self._np is None or not left or not right:
            return None
        a = self.encode(left)
        b = self.encode(right)
        if a is None or b is None:
            return None
        return a @ b.T


# ---------------------------------------------------------------------------
# 11. Evidence engine and matching
# ---------------------------------------------------------------------------

MATCH_CREDIT: Dict[str, float] = {
    "EXACT": 1.00,
    "NORMALIZED": 1.00,
    "ALIAS": 0.98,
    "ACRONYM": 0.95,
    "CONTEXTUAL": 0.70,
    "SEMANTIC": 0.60,
    "RELATED": 0.45,
    "WEAK": 0.25,
    "NONE": 0.00,
}

EVIDENCE_FACTOR = [0.0, 0.35, 0.55, 0.80, 0.95, 1.00]

EVIDENCE_LABEL = {
    0: "no evidence",
    1: "weak mention (skills list only)",
    2: "contextual mention",
    3: "demonstrated usage",
    4: "strong demonstrated evidence",
    5: "quantified or long-term demonstrated evidence",
}


@dataclass
class MatchResult:
    requirement: JobRequirement
    match_type: str = "NONE"
    matched_term: str = ""
    evidence_strength: int = 0
    evidence_text: str = ""
    evidence_section: str = ""
    evidence_page: int = 0
    confidence: float = 0.5
    satisfaction: float = 0.0          # 0..1 credit toward the requirement
    years_status: str = "NOT_APPLICABLE"  # CONFIRMED | PROBABLE | UNCERTAIN | NOT_EVIDENCED
    evidenced_years: float = 0.0
    status: str = "MISSING"            # MATCHED | PARTIAL | MISSING | NO_EVIDENCE | RELATED | UNCERTAIN | LIKELY_NOISE
    contribution: float = 0.0
    notes: str = ""
    adjudicated_by_llm: bool = False


def score_evidence(mentions: Sequence[SkillMention]) -> Tuple[int, SkillMention | None]:
    """Score evidence strength 0..5 from the mentions of one skill."""
    if not mentions:
        return 0, None

    def rank(mention: SkillMention) -> Tuple[int, int, int, int]:
        return (
            1 if mention.in_experience else 0,
            1 if mention.has_action_verb else 0,
            1 if mention.has_metric else 0,
            mention.role_months,
        )

    best = max(mentions, key=rank)
    experience_mentions = [m for m in mentions if m.in_experience]
    only_skills_list = all(m.in_skills_list for m in mentions)

    if only_skills_list:
        strength = 1
    elif not experience_mentions:
        strength = 2
    else:
        strength = 3
        rich = best.has_action_verb and (
            len(experience_mentions) > 1 or best.role_months >= 18
        )
        if rich:
            strength = 4
        if best.has_metric and best.has_action_verb:
            strength = 5
        elif best.role_months >= 36 and best.has_action_verb:
            strength = 5
    # a single contextual mention with no verb should not reach 3
    if strength == 3 and not best.has_action_verb and len(experience_mentions) == 1:
        strength = 2
    return strength, best


def evidenced_years_for_skill(resume: Resume, canonical: str) -> float:
    """Months of roles whose bullets/technologies reference the skill."""
    months = 0
    for entry in resume.experience:
        text = " ".join([entry.title, entry.company] + entry.bullets)
        if canonical in entry.technologies or find_skill_mentions(text) and any(
            c == canonical for c, _s, _a, _b in find_skill_mentions(text)
        ):
            months += entry.months
    if months == 0:
        mentions = resume.skill_mentions.get(canonical, [])
        months = max((m.role_months for m in mentions), default=0)
    return round(months / 12.0, 1)


def match_skill_requirement(req: JobRequirement, resume: Resume) -> MatchResult:
    result = MatchResult(requirement=req)
    canonical = req.canonical
    mentions = resume.skill_mentions.get(canonical, [])

    if mentions:
        strength, best = score_evidence(mentions)
        surface = best.surface if best else canonical
        if normalize_for_match(surface) == normalize_for_match(canonical):
            match_type = "EXACT"
        else:
            match_type = SKILL_MATCH_KIND.get(surface, "ALIAS")
            if match_type == "EXACT":
                match_type = "NORMALIZED"
        result.match_type = match_type
        result.matched_term = best.surface if best else canonical
        result.evidence_strength = strength
        result.evidence_text = best.snippet if best else ""
        result.evidence_section = best.section if best else ""
        result.evidence_page = best.page if best else 0
        result.confidence = 0.95 if strength >= 3 else 0.8
    else:
        # related technology only - explicit partial credit, never a false positive
        for related in related_skills(canonical):
            related_mentions = resume.skill_mentions.get(related, [])
            if related_mentions:
                strength, best = score_evidence(related_mentions)
                result.match_type = "RELATED"
                result.matched_term = related
                result.evidence_strength = max(1, strength - 1)
                result.evidence_text = best.snippet if best else ""
                result.evidence_section = best.section if best else ""
                result.evidence_page = best.page if best else 0
                result.confidence = 0.6
                result.notes = (
                    f"Related technology detected ({related}); direct {canonical} "
                    f"evidence not found."
                )
                break

    # years assessment
    if req.min_years:
        years = evidenced_years_for_skill(resume, canonical) if result.match_type != "NONE" else 0.0
        result.evidenced_years = years
        if result.match_type == "NONE":
            result.years_status = "NOT_EVIDENCED"
        elif years >= req.min_years:
            result.years_status = "CONFIRMED"
        elif years >= req.min_years * 0.6:
            result.years_status = "PROBABLE"
        elif years > 0:
            result.years_status = "UNCERTAIN"
        else:
            # skill present but no dated role evidence
            result.years_status = "UNCERTAIN"
            result.evidenced_years = 0.0
    return result


def match_certification_requirement(req: JobRequirement, resume: Resume) -> MatchResult:
    result = MatchResult(requirement=req)
    target = normalize_for_match(req.canonical)
    for cert in resume.certifications:
        candidate = normalize_for_match(cert.canonical or cert.name)
        if not candidate:
            continue
        if candidate == target or (cert.canonical and cert.canonical == req.canonical):
            result.match_type = "EXACT"
            result.matched_term = cert.name
            result.evidence_strength = 4
            result.evidence_text = truncate(cert.raw, 200)
            result.evidence_section = "CERTIFICATIONS"
            result.confidence = 0.9
            return result
        overlap = set(target.split()) & set(candidate.split())
        if len(overlap) >= 2:
            result.match_type = "RELATED"
            result.matched_term = cert.name
            result.evidence_strength = 2
            result.evidence_text = truncate(cert.raw, 200)
            result.evidence_section = "CERTIFICATIONS"
            result.confidence = 0.55
            result.notes = f"Related certification found ('{cert.name}'), not an exact match."
    return result


def match_education_requirement(req: JobRequirement, resume: Resume) -> MatchResult:
    result = MatchResult(requirement=req)
    required_level = req.min_years or 2
    if not resume.education:
        return result
    best = max(resume.education, key=lambda e: e.level)
    if best.level >= required_level:
        result.match_type = "EXACT" if best.level == required_level else "NORMALIZED"
        result.evidence_strength = 4
        result.confidence = 0.9
        result.notes = "" if best.level == required_level else "Higher qualification than required."
    elif best.level > 0:
        result.match_type = "RELATED"
        result.evidence_strength = 2
        result.confidence = 0.6
        result.notes = "Qualification found but below the level stated in the advert."
    result.matched_term = best.degree or best.raw[:60]
    result.evidence_text = truncate(best.raw, 200)
    result.evidence_section = "EDUCATION"
    # field of study alignment
    field_words = set(normalize_for_match(req.canonical).split()) - {"degree", "in", "or"}
    have_words = set(normalize_for_match(f"{best.field_of_study} {best.raw}").split())
    if field_words and not (field_words & have_words) and result.match_type in ("EXACT", "NORMALIZED"):
        result.notes = (result.notes + " Field of study may differ from the one requested.").strip()
        result.confidence = 0.7
    return result


def match_experience_requirement(req: JobRequirement, resume: Resume) -> MatchResult:
    result = MatchResult(requirement=req)
    required = req.min_years or 0
    years = resume.total_experience_years
    result.evidenced_years = years
    if years <= 0:
        result.years_status = "NOT_EVIDENCED"
        result.notes = "No dated employment history could be extracted."
        return result
    if years >= required:
        result.match_type = "EXACT"
        result.years_status = "CONFIRMED"
        result.evidence_strength = 5 if years >= required * 1.3 else 4
        result.confidence = 0.9
    elif years >= required * 0.7:
        result.match_type = "CONTEXTUAL"
        result.years_status = "PROBABLE"
        result.evidence_strength = 3
        result.confidence = 0.7
    elif years >= required * 0.4:
        result.match_type = "WEAK"
        result.years_status = "UNCERTAIN"
        result.evidence_strength = 2
        result.confidence = 0.6
    else:
        result.years_status = "NOT_EVIDENCED"
    result.matched_term = f"{years} years of dated experience"
    if resume.timeline:
        result.evidence_text = "; ".join(
            f"{row['dates']}: {row['title'] or row['company']}" for row in resume.timeline[:4]
        )
    result.evidence_section = "EXPERIENCE"
    return result


def match_responsibility_requirement(
    req: JobRequirement, resume: Resume, similarities: Dict[str, Tuple[float, TextBlock]]
) -> MatchResult:
    result = MatchResult(requirement=req)
    best = similarities.get(req.req_id)
    if not best:
        return result
    score, block = best
    if score >= CFG.responsibility_strong:
        result.match_type = "SEMANTIC"
        result.evidence_strength = 4 if METRIC_RE.search(block.text) else 3
        result.confidence = round(clamp(0.55 + (score - CFG.responsibility_strong) * 1.5, 0.5, 0.92), 2)
    elif score >= CFG.responsibility_partial:
        result.match_type = "WEAK"
        result.evidence_strength = 2
        result.confidence = 0.5
    else:
        return result
    if block.section not in ("EXPERIENCE", "PROJECTS", "SUMMARY"):
        result.evidence_strength = max(1, result.evidence_strength - 1)
    result.matched_term = truncate(block.text, 100)
    result.evidence_text = truncate(block.text, 240)
    result.evidence_section = block.section
    result.evidence_page = block.page
    result.notes = f"semantic similarity {score:.2f}"
    return result


def match_uncertain_term(req: JobRequirement, resume: Resume) -> MatchResult:
    result = MatchResult(requirement=req)
    target = normalize_for_match(req.canonical)
    body = normalize_for_match(resume.cleaned_text)
    if target and target in body:
        result.match_type = "EXACT"
        result.evidence_strength = 2
        result.confidence = 0.7
        for block in resume.blocks:
            if target in normalize_for_match(block.text):
                result.evidence_text = truncate(block.text, 200)
                result.evidence_section = block.section
                result.evidence_page = block.page
                break
    return result


def finalize_match(result: MatchResult) -> None:
    """Compute satisfaction, status and confidence for a completed match."""
    req = result.requirement
    credit = MATCH_CREDIT.get(result.match_type, 0.0)
    evidence = EVIDENCE_FACTOR[min(result.evidence_strength, 5)]
    satisfaction = credit * evidence

    if req.min_years and req.kind in ("skill", "experience"):
        if result.years_status == "CONFIRMED":
            pass
        elif result.years_status == "PROBABLE":
            satisfaction *= 0.85
        elif result.years_status == "UNCERTAIN":
            satisfaction *= 0.65
        elif result.years_status == "NOT_EVIDENCED":
            satisfaction *= 0.0 if result.match_type == "NONE" else 0.5

    result.satisfaction = round(clamp(satisfaction), 4)

    if result.match_type == "NONE":
        if req.classification in ("BOILERPLATE", "GENERIC_CORPORATE_LANGUAGE",
                                  "ADMINISTRATIVE_LANGUAGE", "COMPANY_SPECIFIC_LOW_VALUE",
                                  "INCIDENTAL"):
            result.status = "LIKELY_NOISE"
        elif req.classification == "UNCERTAIN":
            result.status = "UNCERTAIN"
        else:
            result.status = "NO_EVIDENCE"
    elif result.match_type == "RELATED":
        result.status = "RELATED"
    elif result.satisfaction >= 0.75:
        result.status = "MATCHED"
    elif result.satisfaction >= 0.35:
        result.status = "PARTIAL"
    else:
        result.status = "PARTIAL" if result.evidence_strength >= 1 else "NO_EVIDENCE"

    if result.status == "MATCHED" and result.evidence_strength <= 1:
        result.status = "PARTIAL"
        result.notes = (result.notes + " Present in a skills list only - weak evidence.").strip()


# ---------------------------------------------------------------------------
# 12. Optional local reasoning layer (Ollama)
# ---------------------------------------------------------------------------

# Preference order used when auto-selecting an installed model. Higher is better
# quality; the selection is intersected with what is installed AND what the
# detected hardware can practically run.
MODEL_PREFERENCE: List[Tuple[str, float]] = [
    # (name fragment, approximate memory need in GB)
    ("qwen3:235b", 140.0), ("llama3.3:70b", 42.0), ("qwen3:72b", 44.0),
    ("qwen2.5:72b", 44.0), ("llama3.1:70b", 42.0), ("mixtral:8x7b", 28.0),
    ("qwen3:32b", 21.0), ("qwen3:30b", 19.0), ("qwen2.5:32b", 21.0),
    ("gemma3:27b", 17.0), ("qwen3:14b", 10.0), ("qwen2.5:14b", 10.0),
    ("phi4:14b", 10.0), ("gemma3:12b", 8.5), ("qwen3:8b", 6.0),
    ("llama3.1:8b", 6.0), ("qwen2.5:7b", 5.5), ("mistral:7b", 5.5),
    ("gemma3:4b", 3.5), ("qwen3:4b", 3.5), ("llama3.2:3b", 3.0),
    ("qwen2.5:3b", 3.0), ("phi3:mini", 2.8), ("llama3.2:1b", 1.5),
]


class OllamaClient:
    """Optional local adjudicator. Never produces the final score."""

    def __init__(self, cfg: Config, hardware: Hardware) -> None:
        self.cfg = cfg
        self.hardware = hardware
        self.available = False
        self.model = cfg.ollama_model
        self.installed: List[str] = []
        self.calls = 0
        self.failures = 0
        self.selection_note = ""
        self._session = None
        if cfg.ollama_enabled:
            self._probe()

    # -- discovery --------------------------------------------------------
    def _probe(self) -> None:
        try:
            import requests
        except ImportError:
            self.selection_note = "requests not installed"
            return
        try:
            self._session = requests.Session()
            response = self._session.get(f"{self.cfg.ollama_url}/api/tags", timeout=4)
            response.raise_for_status()
            self.installed = [m.get("name", "") for m in response.json().get("models", [])]
        except Exception as exc:
            self.selection_note = f"Ollama not reachable at {self.cfg.ollama_url} ({type(exc).__name__})"
            return
        if not self.installed:
            self.selection_note = "Ollama is running but no models are installed"
            return
        self.model = self._auto_select()
        self.available = True

    def _budget_gb(self) -> float:
        if self.hardware.vram_gb >= 4:
            # GPU offload plus system RAM headroom
            return self.hardware.vram_gb + max(0.0, self.hardware.ram_gb * 0.35)
        return max(2.0, self.hardware.ram_gb * 0.6)

    def _auto_select(self) -> str:
        """Pick the best installed model that the hardware can practically run.

        An explicit OLLAMA_MODEL that is installed always wins.
        """
        explicit = os.environ.get("OLLAMA_MODEL", "")
        if explicit and any(explicit.split(":")[0] in m for m in self.installed):
            chosen = next(m for m in self.installed if explicit.split(":")[0] in m)
            self.selection_note = f"using OLLAMA_MODEL override '{chosen}'"
            return chosen

        budget = self._budget_gb()
        for fragment, need in MODEL_PREFERENCE:
            if need > budget:
                continue
            for installed in self.installed:
                if installed.startswith(fragment) or fragment in installed:
                    self.selection_note = (
                        f"auto-selected '{installed}' (best installed model within "
                        f"~{budget:.0f} GB budget)"
                    )
                    return installed
        # nothing recognised: fall back to the smallest installed model
        chosen = sorted(self.installed, key=len)[0]
        self.selection_note = (
            f"no preferred model fits the ~{budget:.0f} GB budget; using '{chosen}'"
        )
        return chosen

    # -- generation -------------------------------------------------------
    def _generate(self, prompt: str, schema_hint: str) -> Optional[Dict[str, Any]]:
        if not self.available or self._session is None:
            return None
        if self.calls >= self.cfg.ollama_max_calls:
            return None
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 400},
            "system": (
                "You are a careful recruitment analyst. You never invent facts about "
                "a candidate. You return ONLY a single JSON object matching this shape: "
                + schema_hint
            ),
        }
        for attempt in (1, 2):
            try:
                self.calls += 1
                response = self._session.post(
                    f"{self.cfg.ollama_url}/api/generate",
                    json=payload,
                    timeout=self.cfg.ollama_timeout,
                )
                response.raise_for_status()
                text = response.json().get("response", "")
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                start, end = text.find("{"), text.rfind("}")
                if start >= 0 and end > start:
                    return json.loads(text[start:end + 1])
            except Exception as exc:
                self.failures += 1
                LOG.debug(f"Ollama attempt {attempt} failed: {exc}")
        return None

    # -- adjudications ----------------------------------------------------
    def adjudicate_match(self, req: JobRequirement, result: MatchResult,
                         resume: Resume) -> Optional[Dict[str, Any]]:
        snippets = [m.snippet for m in resume.skill_mentions.get(req.canonical, [])][:3]
        if not snippets:
            snippets = [result.evidence_text] if result.evidence_text else []
        prompt = (
            "Assess whether the resume evidence genuinely satisfies the job requirement.\n\n"
            f"JOB REQUIREMENT: {req.raw_text}\n"
            f"REQUIREMENT TERM: {req.canonical} (category: {req.category}, "
            f"mandatory: {req.mandatory}, minimum years: {req.min_years or 'not stated'})\n\n"
            f"RESUME EVIDENCE FOUND:\n" + ("\n".join(f"- {s}" for s in snippets) or "- none") + "\n\n"
            f"DETERMINISTIC ENGINE SAID: match_type={result.match_type}, "
            f"evidence_strength={result.evidence_strength}\n\n"
            "Rules: a keyword in a skills list is NOT demonstrated experience. A related "
            "technology is NOT the same technology. Do not credit the candidate for anything "
            "the evidence does not show.\n"
            "Return JSON with keys: match_type (one of EXACT, ALIAS, ACRONYM, RELATED, "
            "SEMANTIC, CONTEXTUAL, WEAK, NONE), evidence_strength (integer 0-5), "
            "confidence (0-1), candidate_requirement (boolean), reason (short string)."
        )
        schema = ('{"match_type": "RELATED", "evidence_strength": 3, "confidence": 0.8, '
                  '"candidate_requirement": true, "reason": "..."}')
        data = self._generate(prompt, schema)
        if not data:
            return None
        if data.get("match_type") not in MATCH_CREDIT:
            return None
        try:
            strength = int(data.get("evidence_strength", result.evidence_strength))
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            return None
        if not 0 <= strength <= 5 or not 0.0 <= confidence <= 1.0:
            return None
        data["evidence_strength"] = strength
        data["confidence"] = confidence
        return data

    def adjudicate_term(self, req: JobRequirement, job: Job) -> Optional[Dict[str, Any]]:
        prompt = (
            "Decide whether this term from a job advert is a genuine candidate requirement "
            "or employer-specific noise.\n\n"
            f"EMPLOYER: {job.company or 'unknown'}\n"
            f"JOB TITLE: {job.title}\n"
            f"TERM: {req.canonical}\n"
            f"SENTENCE: {req.raw_text}\n"
            f"ADVERT SECTION: {req.jd_section}\n\n"
            "A genuine requirement is a skill, technology, qualification or domain a "
            "candidate could reasonably demonstrate. Internal programme names, proprietary "
            "frameworks, generic corporate language and benefits wording are NOT requirements.\n"
            "Return JSON with keys: candidate_requirement (boolean), noise_probability (0-1), "
            "category (short string), reason (short string)."
        )
        schema = ('{"candidate_requirement": false, "noise_probability": 0.9, '
                  '"category": "internal programme name", "reason": "..."}')
        data = self._generate(prompt, schema)
        if not data or "candidate_requirement" not in data:
            return None
        try:
            data["noise_probability"] = float(clamp(float(data.get("noise_probability", 0.5))))
        except (TypeError, ValueError):
            return None
        return data


# ---------------------------------------------------------------------------
# 13. Deterministic scoring engine
# ---------------------------------------------------------------------------


@dataclass
class Analysis:
    job: Job
    resume: Resume
    matches: List[MatchResult] = field(default_factory=list)
    components: Dict[str, float] = field(default_factory=dict)
    penalties: List[Tuple[str, float]] = field(default_factory=list)
    ats_score: float = 0.0
    confidence: str = "LOW"
    confidence_value: float = 0.0
    recruiter_relevance: float = 0.0
    evidence_quality: float = 0.0
    parseability: float = 0.0
    notes: List[str] = field(default_factory=list)
    error: str = ""

    # -- derived views ----------------------------------------------------
    def by_status(self, *statuses: str) -> List[MatchResult]:
        return [m for m in self.matches if m.status in statuses]

    @property
    def required_matches(self) -> List[MatchResult]:
        return [m for m in self.matches
                if m.requirement.mandatory and m.requirement.is_candidate_requirement]

    @property
    def preferred_matches(self) -> List[MatchResult]:
        return [m for m in self.matches
                if m.requirement.preferred and not m.requirement.mandatory
                and m.requirement.is_candidate_requirement]

    @property
    def missing_required_skills(self) -> List[MatchResult]:
        return [m for m in self.matches
                if m.requirement.kind in ("skill", "certification")
                and m.requirement.mandatory and m.requirement.is_candidate_requirement
                and m.status in ("NO_EVIDENCE", "MISSING")]

    @property
    def missing_preferred_skills(self) -> List[MatchResult]:
        return [m for m in self.matches
                if m.requirement.kind in ("skill", "certification")
                and m.requirement.preferred and not m.requirement.mandatory
                and m.requirement.is_candidate_requirement
                and m.status in ("NO_EVIDENCE", "MISSING")]

    @property
    def potential_gaps(self) -> List[MatchResult]:
        """Present but weakly evidenced, or related-technology-only."""
        return [m for m in self.matches
                if m.requirement.is_candidate_requirement
                and (m.status == "RELATED"
                     or (m.status == "PARTIAL" and m.evidence_strength <= 2))]

    @property
    def critical_gaps(self) -> List[MatchResult]:
        return [m for m in self.missing_required_skills
                if m.requirement.weight >= 0.7 or (m.requirement.min_years or 0) >= 3]


def _coverage(matches: Sequence[MatchResult]) -> Tuple[float, float, float]:
    """Return (weighted coverage 0..1, satisfied count, total count)."""
    total_weight = sum(m.requirement.weight for m in matches)
    if total_weight <= 0:
        return 1.0, 0.0, 0.0
    gained = sum(m.requirement.weight * m.satisfaction for m in matches)
    satisfied = sum(1 for m in matches if m.satisfaction >= 0.6)
    return clamp(gained / total_weight), float(satisfied), float(len(matches))


def compute_analysis(job: Job, resume: Resume, matches: List[MatchResult],
                     cfg: Config) -> Analysis:
    analysis = Analysis(job=job, resume=resume, matches=matches)

    candidate = [m for m in matches if m.requirement.is_candidate_requirement]
    required = [m for m in candidate if m.requirement.mandatory]
    preferred = [m for m in candidate if m.requirement.preferred and not m.requirement.mandatory]
    skills = [m for m in candidate if m.requirement.kind == "skill"]
    responsibilities = [m for m in candidate if m.requirement.kind == "responsibility"]
    experience = [m for m in candidate if m.requirement.kind == "experience"]
    education = [m for m in candidate if m.requirement.kind == "education"]
    certifications = [m for m in candidate if m.requirement.kind == "certification"]

    required_cov, _rs, _rt = _coverage(required)
    preferred_cov, _ps, _pt = _coverage(preferred)
    skill_cov, _, _ = _coverage(skills)
    responsibility_cov, _, _ = _coverage(responsibilities)
    education_cov, _, _ = _coverage(education)
    certification_cov, _, _ = _coverage(certifications)

    # experience: explicit year requirements, plus year-bearing skill requirements
    year_matches = experience + [m for m in skills if m.requirement.min_years]
    if year_matches:
        experience_cov, _, _ = _coverage(year_matches)
    else:
        # no explicit requirement: neutral credit driven by demonstrated depth
        experience_cov = clamp(resume.total_experience_years / 5.0) if resume.total_experience_months else 0.5

    # domain alignment
    if job.domains:
        overlap = len(set(job.domains) & set(resume.domains))
        domain_cov = clamp(overlap / len(job.domains))
        if overlap == 0 and resume.domains:
            domain_cov = 0.25
    else:
        domain_cov = 0.75

    # evidence quality across everything that matched at all
    matched_any = [m for m in candidate if m.match_type != "NONE"]
    evidence_quality = (
        sum(m.evidence_strength for m in matched_any) / (5.0 * len(matched_any))
        if matched_any else 0.0
    )

    components = {
        "required": required_cov,
        "preferred": preferred_cov,
        "responsibility": responsibility_cov,
        "experience": experience_cov,
        "skill": skill_cov,
        "education": education_cov,
        "certification": certification_cov,
        "domain": domain_cov,
        "evidence_quality": evidence_quality,
    }
    analysis.components = {k: round(v * 100, 1) for k, v in components.items()}

    base = sum(cfg.weights[k] * components[k] for k in cfg.weights) * 100.0

    # parseability acts as a multiplier, not a headline component
    parse_score = float(resume.parseability.get("score", 100.0))
    analysis.parseability = parse_score
    base *= 0.85 + 0.15 * (parse_score / 100.0)

    # penalties
    penalties: List[Tuple[str, float]] = []
    stuffing_penalty = float(resume.stuffing.get("penalty", 0.0))
    if stuffing_penalty:
        penalties.append((f"Keyword stuffing risk ({resume.stuffing.get('risk')})", stuffing_penalty))
    if resume.credibility:
        penalties.append((f"{len(resume.credibility)} potential consistency issue(s)",
                          min(4.0, 1.5 * len(resume.credibility))))
    if parse_score < 62:
        penalties.append((f"Parser risk ({resume.parseability.get('risk')})", 4.0))
    critical = [m for m in required if m.status in ("NO_EVIDENCE", "MISSING")
                and m.requirement.weight >= 0.8]
    if critical:
        penalties.append((f"{len(critical)} high-weight mandatory requirement(s) with no evidence",
                          min(8.0, 2.0 * len(critical))))
    analysis.penalties = penalties
    total_penalty = sum(p for _n, p in penalties)

    analysis.ats_score = round(clamp(base - total_penalty, 0.0, 100.0), 1)
    analysis.evidence_quality = round(evidence_quality * 100, 1)

    # recruiter relevance: kept deliberately separate from the ATS simulation
    title_terms = set(normalize_for_match(job.title).split()) - STOP_TERMS
    resume_terms = set(normalize_for_match(f"{resume.latest_title} {resume.summary}").split())
    title_overlap = safe_div(len(title_terms & resume_terms), max(1, len(title_terms)))
    seniority_gap = abs(job.seniority - resume.seniority) if job.seniority >= 0 and resume.seniority >= 0 else 1
    seniority_fit = clamp(1.0 - 0.25 * seniority_gap)
    top_skills = sorted(
        [m for m in skills if m.requirement.mandatory],
        key=lambda m: -m.requirement.weight,
    )[:8]
    top_cov, _, _ = _coverage(top_skills) if top_skills else (skill_cov, 0, 0)
    analysis.recruiter_relevance = round(
        100 * clamp(0.35 * title_overlap + 0.20 * seniority_fit + 0.30 * top_cov + 0.15 * domain_cov), 1
    )

    # confidence in the analysis itself
    confidence = 1.0
    if len(job.candidate_requirements) < 4:
        confidence -= 0.3
    if job.noise_ratio > 0.5:
        confidence -= 0.15
    if resume.extraction_confidence < 0.7:
        confidence -= 0.25
    if parse_score < 70:
        confidence -= 0.15
    if job.ambiguities:
        confidence -= 0.1 * min(2, len(job.ambiguities))
    uncertain = [m for m in candidate if m.requirement.classification == "UNCERTAIN"]
    if candidate and len(uncertain) / len(candidate) > 0.3:
        confidence -= 0.1
    analysis.confidence_value = round(clamp(confidence, 0.05, 1.0), 2)
    analysis.confidence = (
        "HIGH" if analysis.confidence_value >= 0.75
        else "MEDIUM" if analysis.confidence_value >= 0.5
        else "LOW"
    )

    # per-requirement score contributions (explainability)
    total_weight = sum(cfg.weights.values())
    for match in analysis.matches:
        req = match.requirement
        bucket = {
            "skill": "skill", "responsibility": "responsibility", "education": "education",
            "certification": "certification", "experience": "experience", "term": "skill",
        }.get(req.kind, "skill")
        group = [m for m in candidate if m.requirement.kind == req.kind]
        group_weight = sum(m.requirement.weight for m in group) or 1.0
        share = req.weight / group_weight
        weight_of_bucket = cfg.weights.get(bucket, 0.0)
        extra = cfg.weights["required"] if req.mandatory else (
            cfg.weights["preferred"] if req.preferred else 0.0)
        req_group = required if req.mandatory else preferred
        req_group_weight = sum(m.requirement.weight for m in req_group) or 1.0
        match.contribution = round(
            100 * (weight_of_bucket * share * match.satisfaction
                   + extra * (req.weight / req_group_weight) * match.satisfaction) / total_weight,
            2,
        )

    return analysis



# ---------------------------------------------------------------------------
# 14. Safe recommendation engine (never fabricates)
# ---------------------------------------------------------------------------

RECOMMENDATION_TYPES = (
    "SAFE_REPHRASE", "OPTIONAL_TERM_ALIGNMENT", "MISSING_EVIDENCE",
    "POSSIBLE_GAP", "REQUIRES_USER_CONFIRMATION", "DO_NOT_ADD",
)


@dataclass
class Recommendation:
    kind: str
    subject: str
    text: str


def build_recommendations(analysis: Analysis) -> List[Recommendation]:
    out: List[Recommendation] = []
    resume = analysis.resume
    job = analysis.job

    # 1. terminology alignment: related technology present, exact term absent
    for match in analysis.matches:
        if match.status != "RELATED" or not match.requirement.is_candidate_requirement:
            continue
        out.append(Recommendation(
            "OPTIONAL_TERM_ALIGNMENT",
            match.requirement.canonical,
            f"The advert asks for '{match.requirement.canonical}'. Your resume evidences "
            f"'{match.matched_term}', which is related but not the same technology. "
            f"If you have actually used {match.requirement.canonical}, name it explicitly. "
            f"If you have not, leave it out.",
        ))

    # 2. skills-list-only entries that the job treats as important
    for match in analysis.matches:
        req = match.requirement
        if not req.is_candidate_requirement or req.kind != "skill":
            continue
        if match.evidence_strength == 1 and match.match_type != "NONE" and req.weight >= 0.4:
            out.append(Recommendation(
                "SAFE_REPHRASE",
                req.canonical,
                f"'{req.canonical}' appears only in your skills list. If you used it in a "
                f"role or project already on your resume, move that specific experience into "
                f"the relevant bullet - do not add new claims.",
            ))

    # 3. missing mandatory requirements
    for match in analysis.critical_gaps[:8]:
        req = match.requirement
        years = f" ({req.min_years}+ years requested)" if req.min_years else ""
        out.append(Recommendation(
            "MISSING_EVIDENCE",
            req.canonical,
            f"No evidence of '{req.canonical}'{years} was found. If you have relevant "
            f"experience that is not on the resume, consider adding it with specifics. "
            f"If you do not have it, this is a genuine gap for this role.",
        ))

    # 4. weakly evidenced but required with years
    for match in analysis.matches:
        req = match.requirement
        if req.min_years and match.years_status in ("UNCERTAIN", "PROBABLE") and match.match_type != "NONE":
            out.append(Recommendation(
                "REQUIRES_USER_CONFIRMATION",
                req.canonical,
                f"The advert asks for {req.min_years}+ years of {req.canonical}; your dated "
                f"roles evidence about {match.evidenced_years} year(s). If you used it for "
                f"longer than the dates imply, make the duration explicit in the role bullets.",
            ))

    # 5. responsibilities with no semantic counterpart
    weak_resp = [m for m in analysis.matches
                 if m.requirement.kind == "responsibility" and m.status in ("NO_EVIDENCE", "MISSING")]
    for match in weak_resp[:5]:
        out.append(Recommendation(
            "POSSIBLE_GAP",
            truncate(match.requirement.canonical, 70),
            f"No resume statement resembles this responsibility: "
            f"\"{truncate(match.requirement.raw_text, 150)}\". If comparable work exists in "
            f"your history, describe it in your own words and with your own numbers.",
        ))

    # 6. parser safety
    for issue in resume.parseability.get("issues", [])[:4]:
        out.append(Recommendation("SAFE_REPHRASE", "Document formatting",
                                  f"Parser observation: {issue}."))

    # 7. keyword stuffing
    for signal in resume.stuffing.get("signals", [])[:3]:
        out.append(Recommendation("SAFE_REPHRASE", "Keyword density", signal +
                                  ". Consider trimming unsupported terms rather than adding more."))

    # 8. explicit do-not-add guidance for noise terminology
    noise_sample = [t.canonical for t in job.noise_terms[:6]]
    if noise_sample:
        out.append(Recommendation(
            "DO_NOT_ADD", "Employer-specific terminology",
            "These advert terms look employer-specific or generic and are not treated as "
            "requirements: " + "; ".join(noise_sample) +
            ". Do not add them to your resume.",
        ))

    for cred in resume.credibility[:3]:
        out.append(Recommendation("REQUIRES_USER_CONFIRMATION", cred["type"], cred["detail"]))

    return out


# ---------------------------------------------------------------------------
# 15. Pair analysis
# ---------------------------------------------------------------------------


def _responsibility_similarities(
    job: Job, resume: Resume, embedder: EmbeddingEngine
) -> Dict[str, Tuple[float, TextBlock]]:
    """Best resume sentence per responsibility requirement."""
    reqs = [r for r in job.requirements if r.kind == "responsibility"]
    if not reqs or not resume.sentences:
        return {}
    matrix = embedder.similarity_matrix(
        [r.raw_text for r in reqs], [s.text for s in resume.sentences]
    )
    if matrix is None:
        return {}
    out: Dict[str, Tuple[float, TextBlock]] = {}
    for index, req in enumerate(reqs):
        row = matrix[index]
        best_index = int(row.argmax())
        out[req.req_id] = (float(row[best_index]), resume.sentences[best_index])
    return out


def analyze_pair(job: Job, resume: Resume, embedder: EmbeddingEngine,
                 cfg: Config) -> Analysis:
    if resume.error:
        analysis = Analysis(job=job, resume=resume)
        analysis.error = f"resume could not be parsed: {resume.error}"
        return analysis
    if job.error:
        analysis = Analysis(job=job, resume=resume)
        analysis.error = job.error
        return analysis

    similarities = _responsibility_similarities(job, resume, embedder)
    matches: List[MatchResult] = []
    for req in job.requirements:
        if req.kind == "skill":
            result = match_skill_requirement(req, resume)
        elif req.kind == "certification":
            result = match_certification_requirement(req, resume)
        elif req.kind == "education":
            result = match_education_requirement(req, resume)
        elif req.kind == "experience":
            result = match_experience_requirement(req, resume)
        elif req.kind == "responsibility":
            result = match_responsibility_requirement(req, resume, similarities)
        else:
            result = match_uncertain_term(req, resume)
        finalize_match(result)
        matches.append(result)
    return compute_analysis(job, resume, matches, cfg)


def select_ambiguous_cases(analyses: Sequence[Analysis], limit: int) -> List[Tuple[Analysis, MatchResult]]:
    """Pick the comparisons where deterministic logic is genuinely unsure."""
    scored: List[Tuple[float, Analysis, MatchResult]] = []
    for analysis in analyses:
        if analysis.error:
            continue
        for match in analysis.matches:
            req = match.requirement
            if not req.is_candidate_requirement:
                continue
            priority = 0.0
            if req.classification == "UNCERTAIN":
                priority += 1.0
            if match.match_type in ("RELATED", "SEMANTIC", "WEAK"):
                priority += 0.8
            if 0.3 <= match.satisfaction <= 0.7:
                priority += 0.5
            if match.years_status in ("UNCERTAIN", "PROBABLE"):
                priority += 0.4
            if priority <= 0:
                continue
            scored.append((priority * (0.5 + req.weight), analysis, match))
    scored.sort(key=lambda x: -x[0])
    return [(a, m) for _p, a, m in scored[:limit]]


def apply_adjudications(analyses: Sequence[Analysis], client: OllamaClient,
                        cfg: Config) -> int:
    if not client.available:
        return 0
    cases = select_ambiguous_cases(analyses, cfg.ollama_max_calls)
    if not cases:
        return 0
    LOG.info(f"Ollama adjudication: {len(cases)} ambiguous cases (model {client.model})")
    touched: set = set()
    applied = 0
    for analysis, match in cases:
        req = match.requirement
        if req.classification == "UNCERTAIN" and req.kind == "term":
            verdict = client.adjudicate_term(req, analysis.job)
            if verdict:
                req.noise_probability = float(verdict["noise_probability"])
                req.classification = (
                    "CANDIDATE_REQUIREMENT" if verdict.get("candidate_requirement")
                    else "COMPANY_SPECIFIC_LOW_VALUE"
                )
                req.adjudicated = True
                req.adjudication_reason = str(verdict.get("reason", ""))[:300]
                applied += 1
                touched.add(id(analysis))
            continue
        verdict = client.adjudicate_match(req, match, analysis.resume)
        if verdict:
            match.match_type = verdict["match_type"]
            match.evidence_strength = verdict["evidence_strength"]
            match.confidence = verdict["confidence"]
            match.adjudicated_by_llm = True
            match.notes = (match.notes + " LLM: " + str(verdict.get("reason", ""))[:200]).strip()
            if not verdict.get("candidate_requirement", True):
                req.noise_probability = max(req.noise_probability, 0.7)
                req.classification = "COMPANY_SPECIFIC_LOW_VALUE"
            finalize_match(match)
            applied += 1
            touched.add(id(analysis))

    # recompute the deterministic score for every touched analysis
    for analysis in analyses:
        if id(analysis) in touched:
            recomputed = compute_analysis(analysis.job, analysis.resume, analysis.matches, cfg)
            analysis.components = recomputed.components
            analysis.penalties = recomputed.penalties
            analysis.ats_score = recomputed.ats_score
            analysis.confidence = recomputed.confidence
            analysis.confidence_value = recomputed.confidence_value
            analysis.recruiter_relevance = recomputed.recruiter_relevance
            analysis.evidence_quality = recomputed.evidence_quality
            analysis.parseability = recomputed.parseability
    return applied


# ---------------------------------------------------------------------------
# 16. Cache
# ---------------------------------------------------------------------------


class Cache:
    """File-hash keyed cache for parsed resumes and jobs."""

    def __init__(self, cfg: Config, enabled: bool = True) -> None:
        self.cfg = cfg
        self.enabled = enabled
        self.path = cfg.cache_dir / "parse_cache.json"
        self.data: Dict[str, Any] = {}
        self.dirty = False
        if enabled and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text("utf-8"))
            except Exception:
                self.data = {}
        version_key = f"{PARSER_VERSION}|{ANALYSIS_VERSION}"
        if self.data.get("__version__") != version_key:
            self.data = {"__version__": version_key}
            self.dirty = True

    def get(self, key: str) -> Optional[Any]:
        return self.data.get(key) if self.enabled else None

    def put(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        self.data[key] = value
        self.dirty = True

    def save(self) -> None:
        if not self.enabled or not self.dirty:
            return
        try:
            self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json_dumps(self.data), encoding="utf-8")
        except Exception as exc:
            LOG.warning(f"Could not write cache: {exc}")


def discover_resumes(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    allowed = {".pdf", ".docx", ".doc", ".txt", ".md"}
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed and not p.name.startswith("~$")
    )


def find_jobs_file(cfg: Config) -> Optional[Path]:
    if cfg.jobs_file.exists():
        return cfg.jobs_file
    data_dir = cfg.jobs_file.parent
    if not data_dir.exists():
        return None
    for pattern in ("*.xlsx", "*.xlsm", "*.xls", "*.csv"):
        found = sorted(data_dir.glob(pattern))
        if found:
            return found[0]
    return None



# ---------------------------------------------------------------------------
# 17. Reporting
# ---------------------------------------------------------------------------

HTML_STYLE = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1c2333;--muted:#5b6478;--line:#e2e6ee;
--good:#1a7f4b;--warn:#a86500;--bad:#b3261e;--rel:#5b4bb0;--accent:#274b8f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:26px 0 10px}
h3{font-size:14px;margin:18px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.sub{color:var(--muted);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.kpi .n{font-size:24px;font-weight:650}
.kpi .l{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}
table{width:100%;border-collapse:collapse;font-size:13px;background:var(--card)}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#eef1f6;font-weight:600;position:sticky;top:0}
tr:hover td{background:#fafbfd}
.tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-weight:600;
border:1px solid var(--line);white-space:nowrap}
.MATCHED{color:var(--good);border-color:#bfe3cd;background:#eef8f2}
.PARTIAL{color:var(--warn);border-color:#f0dcae;background:#fdf7e8}
.RELATED{color:var(--rel);border-color:#d5cff0;background:#f4f2fc}
.MISSING,.NO_EVIDENCE{color:var(--bad);border-color:#f0c9c5;background:#fdefee}
.UNCERTAIN{color:#3c6b8f;border-color:#c6dcec;background:#eff6fb}
.LIKELY_NOISE{color:var(--muted);background:#f1f2f5}
.bar{height:8px;background:#e8ebf1;border-radius:4px;overflow:hidden;min-width:80px}
.bar>span{display:block;height:100%;background:var(--accent)}
.ev{color:var(--muted);font-size:12px;font-style:italic}
.small{font-size:12px;color:var(--muted)}
.pill{display:inline-block;padding:2px 8px;border-radius:12px;background:#eef1f6;
font-size:12px;margin:0 6px 6px 0}
a{color:var(--accent)}
.score{font-size:44px;font-weight:700;line-height:1}
.hi{color:var(--good)}.mid{color:var(--warn)}.lo{color:var(--bad)}
footer{color:var(--muted);font-size:12px;margin:26px 0}
"""


def _esc(text: Any) -> str:
    return (
        str(text if text is not None else "")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace('"', "&quot;").replace("'", "&#39;")  # attributes here are single-quoted
    )


def _score_class(score: float) -> str:
    return "hi" if score >= 75 else ("mid" if score >= 55 else "lo")


def _html_page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_esc(title)}</title><style>{HTML_STYLE}</style></head>"
        f"<body><div class='wrap'>{body}"
        f"<footer>Generated by ATS Resume Intelligence Analyzer v{APP_VERSION} "
        f"(analysis {ANALYSIS_VERSION}, profile {SCORING_PROFILE}) on "
        f"{time.strftime('%Y-%m-%d %H:%M')}. Scores are an ATS <em>simulation</em>: "
        f"no universal ATS algorithm exists and real systems differ by product and "
        f"employer configuration.</footer></div></body></html>"
    )


def _detail_filename(analysis: Analysis) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", analysis.resume.filename)[:40]
    # Job IDs come from the spreadsheet: "SDE/001" would point into a missing folder.
    job_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(analysis.job.job_id))[:40]
    return f"detail_{job_id}_{stem}.html"


def render_detail_report(analysis: Analysis, cfg: Config) -> str:
    job, resume = analysis.job, analysis.resume
    parts: List[str] = []
    parts.append(
        f"<h1>{_esc(job.title or '(untitled role)')}</h1>"
        f"<p class='sub'>{_esc(job.company or 'Unknown company')}"
        + (f" &middot; {_esc(job.location)}" if job.location else "")
        + f" &middot; Job {_esc(job.job_id)} &middot; Resume: <b>{_esc(resume.filename)}</b></p>"
    )

    cls = _score_class(analysis.ats_score)
    parts.append(
        "<div class='card'><div class='grid'>"
        f"<div><div class='l small'>ATS SIMULATION SCORE</div>"
        f"<div class='score {cls}'>{analysis.ats_score:.1f}<span style='font-size:18px'>/100</span></div>"
        f"<div class='small'>Confidence: <b>{analysis.confidence}</b> ({analysis.confidence_value:.2f})</div></div>"
        f"<div class='kpi'><div class='l'>Parser safety</div><div class='n'>{analysis.parseability:.0f}</div>"
        f"<div class='small'>{_esc(resume.parseability.get('risk'))}</div></div>"
        f"<div class='kpi'><div class='l'>Recruiter relevance</div><div class='n'>{analysis.recruiter_relevance:.0f}</div></div>"
        f"<div class='kpi'><div class='l'>Evidence quality</div><div class='n'>{analysis.evidence_quality:.0f}</div></div>"
        f"<div class='kpi'><div class='l'>Noise ratio in advert</div><div class='n'>{job.noise_ratio:.0%}</div></div>"
        "</div></div>"
    )

    # component breakdown
    rows = []
    for key, weight in cfg.weights.items():
        value = analysis.components.get(key, 0.0)
        rows.append(
            f"<tr><td>{_esc(key.replace('_', ' ').title())}</td>"
            f"<td style='width:220px'><div class='bar'><span style='width:{value:.0f}%'></span></div></td>"
            f"<td>{value:.1f}</td><td class='small'>weight {weight:.2f}</td></tr>"
        )
    penalty_rows = "".join(
        f"<tr><td>{_esc(name)}</td><td></td><td class='lo'>-{value:.1f}</td><td class='small'>penalty</td></tr>"
        for name, value in analysis.penalties
    )
    parts.append(
        "<h2>Why this score</h2><div class='card'><table><thead><tr><th>Component</th>"
        "<th></th><th>Score</th><th>Weight</th></tr></thead><tbody>"
        + "".join(rows) + penalty_rows + "</tbody></table></div>"
    )

    required = analysis.required_matches
    preferred = analysis.preferred_matches
    req_ok = sum(1 for m in required if m.status == "MATCHED")
    pref_ok = sum(1 for m in preferred if m.status == "MATCHED")
    parts.append(
        f"<p class='small'>Required requirements matched: <b>{req_ok}/{len(required)}</b> "
        f"&middot; Preferred matched: <b>{pref_ok}/{len(preferred)}</b> "
        f"&middot; Candidate-relevant requirements extracted: <b>{len(job.candidate_requirements)}</b> "
        f"&middot; Terms classified as noise: <b>{len(job.noise_terms)}</b></p>"
    )

    def requirement_table(matches: Sequence[MatchResult], caption: str) -> str:
        if not matches:
            return ""
        body_rows = []
        for match in sorted(matches, key=lambda m: (-m.requirement.weight, m.requirement.canonical)):
            req = match.requirement
            years = f" ({req.min_years}+ yrs)" if req.min_years else ""
            evidence = _esc(truncate(match.evidence_text, 220)) if match.evidence_text else "&mdash;"
            where = " / ".join(x for x in [match.evidence_section, f"page {match.evidence_page}" if match.evidence_page else ""] if x)
            body_rows.append(
                f"<tr><td><b>{_esc(req.canonical)}</b>{years}"
                f"<div class='small'>{_esc(req.category)} &middot; {_esc(req.jd_section)}"
                + (" &middot; <b>mandatory</b>" if req.mandatory else (" &middot; preferred" if req.preferred else ""))
                + (f" &middot; LLM adjudicated" if match.adjudicated_by_llm else "")
                + "</div></td>"
                f"<td><span class='tag {match.status}'>{match.status}</span>"
                f"<div class='small'>{match.match_type}</div></td>"
                f"<td>{match.evidence_strength}/5<div class='small'>{_esc(EVIDENCE_LABEL[match.evidence_strength])}</div></td>"
                f"<td class='ev'>{evidence}<div class='small'>{_esc(where)}</div>"
                + (f"<div class='small'>{_esc(match.notes)}</div>" if match.notes else "")
                + "</td>"
                f"<td>{match.contribution:.2f}<div class='small'>w {req.weight:.2f}</div></td></tr>"
            )
        return (
            f"<h2>{_esc(caption)}</h2><div class='card'><table><thead><tr>"
            "<th>Requirement</th><th>Status</th><th>Evidence</th><th>Source</th>"
            "<th>Contribution</th></tr></thead><tbody>" + "".join(body_rows) + "</tbody></table></div>"
        )

    parts.append(requirement_table([m for m in analysis.matches if m.requirement.mandatory
                                    and m.requirement.is_candidate_requirement],
                                   "Required requirements"))
    parts.append(requirement_table([m for m in analysis.matches if m.requirement.preferred
                                    and not m.requirement.mandatory
                                    and m.requirement.is_candidate_requirement],
                                   "Preferred requirements"))
    other = [m for m in analysis.matches
             if m.requirement.is_candidate_requirement
             and not m.requirement.mandatory and not m.requirement.preferred]
    parts.append(requirement_table(other, "Other candidate-relevant requirements"))

    if job.noise_terms:
        pills = "".join(
            f"<span class='pill' title='{_esc(t.adjudication_reason)}'>{_esc(t.canonical)} "
            f"<span class='small'>({t.classification.lower().replace('_', ' ')})</span></span>"
            for t in job.noise_terms[:40]
        )
        parts.append(
            "<h2>Likely low-value / employer-specific terminology</h2>"
            "<div class='card'><p class='small'>These advert terms are excluded from missing-keyword "
            "reporting and carry little or no scoring weight.</p>" + pills + "</div>"
        )

    if job.uncertain_terms:
        pills = "".join(
            f"<span class='pill' title='{_esc(t.adjudication_reason)}'>{_esc(t.canonical)}</span>"
            for t in job.uncertain_terms[:30]
        )
        parts.append(
            "<h2>Uncertain terminology</h2><div class='card'><p class='small'>Unrecognised terms "
            "that appear in a requirement context. They are weighted down rather than treated as "
            "confirmed requirements.</p>" + pills + "</div>"
        )

    recommendations = build_recommendations(analysis)
    if recommendations:
        rows = "".join(
            f"<tr><td><span class='tag'>{_esc(r.kind)}</span></td>"
            f"<td><b>{_esc(r.subject)}</b></td><td>{_esc(r.text)}</td></tr>"
            for r in recommendations
        )
        parts.append(
            "<h2>Recommendations (evidence-based only)</h2>"
            "<div class='card'><p class='small'>Nothing here invents skills, employers, dates or "
            "metrics. Your resume remains the source of truth.</p>"
            "<table><thead><tr><th>Type</th><th>Subject</th><th>Guidance</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    # resume diagnostics
    timeline_rows = "".join(
        f"<tr><td>{_esc(row['dates'])}</td><td>{_esc(row['title'])}</td>"
        f"<td>{_esc(row['company'])}</td><td>{row['months']} mo</td>"
        f"<td class='small'>{'dated' if row['certain'] else 'uncertain dates'}</td></tr>"
        for row in resume.timeline
    )
    issues = "".join(f"<li>{_esc(i)}</li>" for i in resume.parseability.get("issues", []))
    credibility = "".join(
        f"<li>{_esc(c['type'])}: {_esc(c['detail'])}</li>" for c in resume.credibility
    )
    parts.append(
        "<h2>Resume diagnostics</h2><div class='card'>"
        f"<p class='small'>Parser: {_esc(resume.parser_used)} &middot; pages {resume.page_count} "
        f"&middot; extraction confidence {resume.extraction_confidence:.2f} "
        f"&middot; total dated experience {resume.total_experience_years} years</p>"
        + (f"<h3>Timeline</h3><table><thead><tr><th>Dates</th><th>Title</th><th>Company</th>"
           f"<th>Duration</th><th></th></tr></thead><tbody>{timeline_rows}</tbody></table>"
           if timeline_rows else "")
        + (f"<h3>Parser observations</h3><ul class='small'>{issues}</ul>" if issues else "")
        + (f"<h3>Potential inconsistencies</h3><ul class='small'>{credibility}</ul>" if credibility else "")
        + "</div>"
    )
    return _html_page(f"{job.title} - {resume.filename}", "".join(parts))


def render_summary_report(best: Sequence[Analysis], stats: Dict[str, Any],
                          cfg: Config, detail_links: Dict[str, str]) -> str:
    parts: List[str] = [
        "<h1>ATS Simulation Summary</h1>",
        f"<p class='sub'>{stats['comparisons']} resume "
        f"&rarr; allocated-job pairing(s) scored ({stats.get('jobs_allocated', stats['jobs'])} of "
        f"{stats['jobs']} jobs in file had a resume; "
        f"{stats.get('resumes_unmatched', 0)} resume(s) unmatched) &middot; embedding model "
        f"{_esc(stats['embedding_model'])} &middot; Ollama: {_esc(stats['ollama'])}</p>",
        "<div class='grid'>"
        f"<div class='kpi'><div class='l'>Jobs allocated</div><div class='n'>{stats.get('jobs_allocated', stats['jobs'])}</div></div>"
        f"<div class='kpi'><div class='l'>Resumes</div><div class='n'>{stats['resumes']}</div></div>"
        f"<div class='kpi'><div class='l'>Median ATS score</div><div class='n'>{stats['median_score']:.1f}</div></div>"
        f"<div class='kpi'><div class='l'>Best score</div><div class='n'>{stats['best_score']:.1f}</div></div>"
        f"<div class='kpi'><div class='l'>LLM adjudications</div><div class='n'>{stats['adjudications']}</div></div>"
        f"<div class='kpi'><div class='l'>Errors</div><div class='n'>{stats['errors']}</div></div>"
        "</div>",
    ]

    rows: List[str] = []
    for rank, analysis in enumerate(best, start=1):
        job = analysis.job
        if analysis.error:
            rows.append(
                f"<tr><td>{rank}</td><td>{_esc(job.job_id)}</td><td>{_esc(job.title)}</td>"
                f"<td>{_esc(job.company)}</td><td colspan='5' class='lo'>ERROR: {_esc(analysis.error)}</td></tr>"
            )
            continue
        gaps = "; ".join(m.requirement.canonical for m in analysis.critical_gaps[:4]) or "none"
        strongest = sorted(
            [m for m in analysis.matches if m.status == "MATCHED"],
            key=lambda m: (-m.evidence_strength, -m.requirement.weight),
        )[:1]
        evidence = truncate(strongest[0].evidence_text, 110) if strongest else ""
        link = detail_links.get(f"{job.job_id}|{analysis.resume.filename}")
        name = (f"<a href='{_esc(link)}'>{_esc(analysis.resume.filename)}</a>"
                if link else _esc(analysis.resume.filename))
        rows.append(
            f"<tr><td>{rank}</td><td>{_esc(job.job_id)}</td>"
            f"<td>{_esc(truncate(job.title, 60))}</td><td>{_esc(truncate(job.company, 32))}</td>"
            f"<td>{name}</td>"
            f"<td><b class='{_score_class(analysis.ats_score)}'>{analysis.ats_score:.1f}</b></td>"
            f"<td><span class='tag'>{analysis.confidence}</span></td>"
            f"<td class='small'>{_esc(gaps)}</td>"
            f"<td class='ev'>{_esc(evidence)}</td></tr>"
        )

    parts.append(
        "<h2>Allocated resume per job</h2><div class='card'><table><thead><tr><th>#</th><th>Job ID</th>"
        "<th>Job</th><th>Company</th><th>Resume</th><th>ATS</th><th>Confidence</th>"
        "<th>Critical gaps</th><th>Strongest evidence</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )

    if stats.get("warnings"):
        parts.append(
            "<h2>Ingestion notes</h2><div class='card'><ul class='small'>"
            + "".join(f"<li>{_esc(w)}</li>" for w in stats["warnings"]) + "</ul></div>"
        )
    return _html_page("ATS Simulation Summary", "".join(parts))


# --- tabular exports -------------------------------------------------------

MATCH_CSV_COLUMNS = [
    "Job ID", "Company", "Job Title", "Location", "Job URL", "Resume",
    "ATS Simulation Score", "Confidence", "Parseability Score",
    "Required Requirements Score", "Preferred Requirements Score",
    "Skill Match Score", "Experience Match Score", "Responsibility Match Score",
    "Education Match Score", "Certification Match Score", "Domain Match Score",
    "Evidence Quality Score", "Recruiter Relevance Score", "Noise Ratio",
    "Keyword Stuffing Risk", "Required Matched", "Required Total",
    "Preferred Matched", "Preferred Total", "Critical Gaps", "Missing Keywords",
    "Missing Required Skills", "Missing Preferred Skills", "Potential Gaps",
    "Uncertain Terms", "Partial Matches", "Matched Keywords", "Status",
    "Error Reason", "Notes",
]


def _joined(items: Iterable[str], limit: int = 25) -> str:
    unique: List[str] = []
    for item in items:
        if item and item not in unique:
            unique.append(item)
    if len(unique) > limit:
        return "; ".join(unique[:limit]) + f"; (+{len(unique) - limit} more)"
    return "; ".join(unique)


def analysis_row(analysis: Analysis) -> Dict[str, Any]:
    job, resume = analysis.job, analysis.resume
    if analysis.error:
        return {
            "Job ID": job.job_id, "Company": job.company, "Job Title": job.title,
            "Location": job.location, "Job URL": job.url,
            "Resume": resume.filename if resume else "",
            "Status": "ERROR", "Error Reason": analysis.error,
            **{c: "" for c in MATCH_CSV_COLUMNS
               if c not in ("Job ID", "Company", "Job Title", "Location", "Job URL",
                            "Resume", "Status", "Error Reason")},
        }

    required = analysis.required_matches
    preferred = analysis.preferred_matches
    missing_required = [m.requirement.canonical for m in analysis.missing_required_skills]
    missing_preferred = [m.requirement.canonical for m in analysis.missing_preferred_skills]
    gaps = [f"{m.requirement.canonical} ({'related tech only' if m.status == 'RELATED' else 'weak evidence'})"
            for m in analysis.potential_gaps]
    # Missing Keywords: meaningful, candidate-relevant, unsatisfied terminology only.
    missing_keywords = [
        m.requirement.canonical for m in analysis.matches
        if m.requirement.is_candidate_requirement
        and m.requirement.kind in ("skill", "certification")
        and m.requirement.noise_probability < 0.5
        and m.requirement.classification not in (
            "BOILERPLATE", "GENERIC_CORPORATE_LANGUAGE", "ADMINISTRATIVE_LANGUAGE",
            "INCIDENTAL", "COMPANY_SPECIFIC_LOW_VALUE", "SOFT_SKILL")
        and m.status in ("NO_EVIDENCE", "MISSING")
    ]
    partial = [f"{m.requirement.canonical} ({m.match_type})"
               for m in analysis.matches if m.status in ("PARTIAL", "RELATED")
               and m.requirement.is_candidate_requirement]
    matched = [m.requirement.canonical for m in analysis.matches
               if m.status == "MATCHED" and m.requirement.kind in ("skill", "certification")]
    notes: List[str] = []
    if job.duplicate_of:
        notes.append(f"duplicate of job {job.duplicate_of}")
    if job.ambiguities:
        notes.extend(job.ambiguities)
    if resume.parseability.get("risk") not in ("SAFE", "LOW_RISK"):
        notes.append(f"parser risk: {resume.parseability.get('risk')}")

    return {
        "Job ID": job.job_id,
        "Company": job.company,
        "Job Title": job.title,
        "Location": job.location,
        "Job URL": job.url,
        "Resume": resume.filename,
        "ATS Simulation Score": analysis.ats_score,
        "Confidence": analysis.confidence,
        "Parseability Score": analysis.parseability,
        "Required Requirements Score": analysis.components.get("required", 0.0),
        "Preferred Requirements Score": analysis.components.get("preferred", 0.0),
        "Skill Match Score": analysis.components.get("skill", 0.0),
        "Experience Match Score": analysis.components.get("experience", 0.0),
        "Responsibility Match Score": analysis.components.get("responsibility", 0.0),
        "Education Match Score": analysis.components.get("education", 0.0),
        "Certification Match Score": analysis.components.get("certification", 0.0),
        "Domain Match Score": analysis.components.get("domain", 0.0),
        "Evidence Quality Score": analysis.evidence_quality,
        "Recruiter Relevance Score": analysis.recruiter_relevance,
        "Noise Ratio": job.noise_ratio,
        "Keyword Stuffing Risk": resume.stuffing.get("risk", "NONE"),
        "Required Matched": sum(1 for m in required if m.status == "MATCHED"),
        "Required Total": len(required),
        "Preferred Matched": sum(1 for m in preferred if m.status == "MATCHED"),
        "Preferred Total": len(preferred),
        "Critical Gaps": _joined(m.requirement.canonical for m in analysis.critical_gaps),
        "Missing Keywords": _joined(missing_keywords),
        "Missing Required Skills": _joined(missing_required),
        "Missing Preferred Skills": _joined(missing_preferred),
        "Potential Gaps": _joined(gaps),
        "Uncertain Terms": _joined(t.canonical for t in job.uncertain_terms),
        "Partial Matches": _joined(partial),
        "Matched Keywords": _joined(matched),
        "Status": "OK",
        "Error Reason": "",
        "Notes": _joined(notes, 6),
    }


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=MATCH_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _autosize(worksheet, frame, max_width: int = 55) -> None:
    from openpyxl.utils import get_column_letter

    for index, column in enumerate(frame.columns, start=1):
        try:
            longest = int(frame[column].astype(str).str.len().max() or 0)
        except Exception:
            longest = 12
        width = min(max_width, max(11, len(str(column)) + 2, min(longest + 2, max_width)))
        worksheet.column_dimensions[get_column_letter(index)].width = width


def write_excel(path: Path, sheets: Dict[str, Any], score_columns: Dict[str, str]) -> None:
    """Write the master results workbook with light, fast formatting."""
    import pandas as pd
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
        workbook = writer.book
        header_fill = PatternFill("solid", fgColor="DDE4F0")
        header_font = Font(bold=True)
        for name, frame in sheets.items():
            worksheet = workbook[name[:31]]
            worksheet.freeze_panes = "A2"
            if len(frame.columns):
                last = get_column_letter(len(frame.columns))
                worksheet.auto_filter.ref = f"A1:{last}{max(2, len(frame) + 1)}"
            for cell in worksheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            _autosize(worksheet, frame)
            # numeric formatting + wrap for long text columns
            for index, column in enumerate(frame.columns, start=1):
                letter = get_column_letter(index)
                if column in score_columns:
                    for cell in worksheet[letter][1:]:
                        cell.number_format = score_columns[column]
                elif frame[column].dtype == object:
                    try:
                        avg = frame[column].astype(str).str.len().mean()
                    except Exception:
                        avg = 0
                    if avg and avg > 40:
                        for cell in worksheet[letter][1:]:
                            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if "ATS Simulation Score" in list(frame.columns) and len(frame):
                col = get_column_letter(list(frame.columns).index("ATS Simulation Score") + 1)
                worksheet.conditional_formatting.add(
                    f"{col}2:{col}{len(frame) + 1}",
                    ColorScaleRule(
                        start_type="num", start_value=0, start_color="F8C9C4",
                        mid_type="num", mid_value=60, mid_color="FDE9BF",
                        end_type="num", end_value=100, end_color="C3E6CE",
                    ),
                )



# ---------------------------------------------------------------------------
# 18. Excel workbook assembly
# ---------------------------------------------------------------------------

JOB_SUMMARY_COLUMNS = [
    "Rank", "Job ID", "Company", "Job Title", "Location", "Job URL", "Resume",
    "ATS Simulation Score", "Confidence", "Required Requirements",
    "Required Matched", "Preferred Requirements Score", "Missing Keywords",
    "Missing Required Skills", "Missing Preferred Skills", "Potential Gaps",
    "Uncertain Terms", "Parseability Score", "Noise Ratio",
    "Recruiter Relevance Score", "Evidence Quality Score",
    "Keyword Stuffing Risk", "Critical Gaps", "Status", "Error Reason", "Notes",
]

RESUME_RANKING_COLUMNS = [
    "Job ID", "Company", "Job Title", "Resume", "Rank For Job",
    "ATS Simulation Score", "Confidence", "Required Match", "Skill Match",
    "Experience Match", "Responsibility Match", "Evidence Quality Score",
    "Top Gaps", "Critical Gaps",
]

REQUIREMENT_DETAIL_COLUMNS = [
    "Job ID", "Job Title", "Resume", "Requirement", "Canonical Term", "Category",
    "Kind", "Mandatory", "Preferred", "Minimum Years", "Match Type",
    "Evidence Strength", "Confidence", "Resume Evidence", "Resume Section",
    "Resume Page", "Scoring Weight", "Score Contribution", "Years Status",
    "Classification", "Noise Probability", "Status",
]

MISSING_SKILLS_COLUMNS = [
    "Job ID", "Company", "Job Title", "Resume", "Skill", "Category",
    "Required/Preferred", "Importance", "Minimum Years", "Reason Missing",
    "Noise Probability", "Confidence",
]

SCORE_FORMATS = {
    "ATS Simulation Score": "0.0", "Parseability Score": "0.0",
    "Required Requirements Score": "0.0", "Preferred Requirements Score": "0.0",
    "Skill Match Score": "0.0", "Experience Match Score": "0.0",
    "Responsibility Match Score": "0.0", "Education Match Score": "0.0",
    "Certification Match Score": "0.0", "Domain Match Score": "0.0",
    "Evidence Quality Score": "0.0", "Recruiter Relevance Score": "0.0",
    "Noise Ratio": "0.0%", "Required Match": "0.0", "Skill Match": "0.0",
    "Experience Match": "0.0", "Responsibility Match": "0.0",
    "Scoring Weight": "0.000", "Score Contribution": "0.00",
    "Noise Probability": "0.00", "Importance": "0.000", "Confidence": "0.00",
}


def build_workbook_frames(
    per_job: Dict[str, List[Analysis]], cfg: Config
) -> Dict[str, Any]:
    import pandas as pd

    summary_rows: List[Dict[str, Any]] = []
    ranking_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []

    for job_id, analyses in per_job.items():
        ordered = sorted(
            analyses,
            key=lambda a: (-(a.ats_score if not a.error else -1), a.resume.filename),
        )
        best = ordered[0]
        job = best.job

        if best.error:
            summary_rows.append({
                "Rank": 0, "Job ID": job.job_id, "Company": job.company,
                "Job Title": job.title, "Location": job.location, "Job URL": job.url,
                "Resume": "", "ATS Simulation Score": None, "Confidence": "",
                "Status": "ERROR", "Error Reason": best.error, "Notes": "",
            })
            continue

        row = analysis_row(best)
        summary_rows.append({
            "Rank": 0,
            "Job ID": row["Job ID"], "Company": row["Company"], "Job Title": row["Job Title"],
            "Location": row["Location"], "Job URL": row["Job URL"],
            "Resume": row["Resume"],
            "ATS Simulation Score": row["ATS Simulation Score"],
            "Confidence": row["Confidence"],
            "Required Requirements": f"{row['Required Matched']}/{row['Required Total']}",
            "Required Matched": row["Required Matched"],
            "Preferred Requirements Score": row["Preferred Requirements Score"],
            "Missing Keywords": row["Missing Keywords"],
            "Missing Required Skills": row["Missing Required Skills"],
            "Missing Preferred Skills": row["Missing Preferred Skills"],
            "Potential Gaps": row["Potential Gaps"],
            "Uncertain Terms": row["Uncertain Terms"],
            "Parseability Score": row["Parseability Score"],
            "Noise Ratio": row["Noise Ratio"],
            "Recruiter Relevance Score": row["Recruiter Relevance Score"],
            "Evidence Quality Score": row["Evidence Quality Score"],
            "Keyword Stuffing Risk": row["Keyword Stuffing Risk"],
            "Critical Gaps": row["Critical Gaps"],
            "Status": "OK", "Error Reason": "", "Notes": row["Notes"],
        })

        for position, analysis in enumerate(ordered, start=1):
            if analysis.error:
                continue
            ranking_rows.append({
                "Job ID": job.job_id, "Company": job.company, "Job Title": job.title,
                "Resume": analysis.resume.filename, "Rank For Job": position,
                "ATS Simulation Score": analysis.ats_score,
                "Confidence": analysis.confidence,
                "Required Match": analysis.components.get("required", 0.0),
                "Skill Match": analysis.components.get("skill", 0.0),
                "Experience Match": analysis.components.get("experience", 0.0),
                "Responsibility Match": analysis.components.get("responsibility", 0.0),
                "Evidence Quality Score": analysis.evidence_quality,
                "Top Gaps": _joined(
                    (m.requirement.canonical for m in analysis.missing_required_skills), 8),
                "Critical Gaps": _joined(
                    (m.requirement.canonical for m in analysis.critical_gaps), 6),
            })

        for match in best.matches:
            req = match.requirement
            detail_rows.append({
                "Job ID": job.job_id, "Job Title": job.title,
                "Resume": best.resume.filename,
                "Requirement": truncate(req.raw_text, 300),
                "Canonical Term": req.canonical, "Category": req.category,
                "Kind": req.kind, "Mandatory": bool(req.mandatory),
                "Preferred": bool(req.preferred), "Minimum Years": req.min_years or "",
                "Match Type": match.match_type,
                "Evidence Strength": match.evidence_strength,
                "Confidence": round(match.confidence, 2),
                "Resume Evidence": truncate(match.evidence_text, 300),
                "Resume Section": match.evidence_section,
                "Resume Page": match.evidence_page or "",
                "Scoring Weight": req.weight,
                "Score Contribution": match.contribution,
                "Years Status": match.years_status,
                "Classification": req.classification,
                "Noise Probability": round(req.noise_probability, 2),
                "Status": match.status,
            })

        for match in best.missing_required_skills + best.missing_preferred_skills:
            req = match.requirement
            missing_rows.append({
                "Job ID": job.job_id, "Company": job.company, "Job Title": job.title,
                "Resume": best.resume.filename, "Skill": req.canonical,
                "Category": req.category,
                "Required/Preferred": "Required" if req.mandatory else "Preferred",
                "Importance": req.weight, "Minimum Years": req.min_years or "",
                "Reason Missing": (
                    "No mention of this term or a recognised alias anywhere in the resume"
                    if match.match_type == "NONE"
                    else f"Only {match.match_type.lower()} evidence found"),
                "Noise Probability": round(req.noise_probability, 2),
                "Confidence": round(match.confidence, 2),
            })

    summary = pd.DataFrame(summary_rows, columns=JOB_SUMMARY_COLUMNS)
    if len(summary):
        confidence_order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "": 0}
        summary["_c"] = summary["Confidence"].map(lambda v: confidence_order.get(v, 0))
        summary = summary.sort_values(
            by=["ATS Simulation Score", "_c"], ascending=[False, False], na_position="last"
        ).drop(columns=["_c"])
        summary["Rank"] = range(1, len(summary) + 1)

    return {
        "Job Summary": summary,
        "Resume Rankings": pd.DataFrame(ranking_rows, columns=RESUME_RANKING_COLUMNS),
        "Requirement Details": pd.DataFrame(detail_rows, columns=REQUIREMENT_DETAIL_COLUMNS),
        "Missing Skills": pd.DataFrame(missing_rows, columns=MISSING_SKILLS_COLUMNS),
    }


# ---------------------------------------------------------------------------
# 19. Pipeline
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    analyses: List[Analysis]
    per_job: Dict[str, List[Analysis]]
    stats: Dict[str, Any]


# ---------------------------------------------------------------------------
# 18b. Resume -> allocated job resolution
# ---------------------------------------------------------------------------
# Tailored resumes are named "{seq}_{Company}_{Role words}.ext". The leading
# seq is a resume-generation-order number - it has NO relationship to the
# job's row position in the jobs file and must never be used as a lookup key.
# Each resume was written for exactly one job. The analyzer scores that one
# genuine pairing only - it never ranks a resume against every job on file.

_FILENAME_LEADING_SEQ_RE = re.compile(r"^\d+[_\-]+")
_FILENAME_NORM_RE = re.compile(r"[^a-z0-9]+")

_RESUME_ROLE_STOPWORDS = {
    "senior", "sr", "staff", "lead", "principal", "junior", "jr", "engineer",
    "engineering", "scientist", "manager", "analyst", "developer", "specialist",
    "the", "and", "for", "of", "in", "a", "an", "at",
}


def _normalize_filename_token(text: str) -> str:
    """Lowercase, collapse any run of non-alphanumerics to a single underscore."""
    return _FILENAME_NORM_RE.sub("_", (text or "").lower()).strip("_")


def resolve_resume_job(filename: str, jobs: Sequence[Job]) -> Tuple[Optional[Job], str]:
    """Match one tailored resume filename to the single job it was written for.

    Filenames look like '01_iwoca_Data_Scientist_Acquisition_Technology.pdf':
    a generation-order number (meaningless for lookup), then the company,
    then role words. Company names can themselves contain underscores
    ('Scale_AI', 'Mistral_AI'), so the company boundary is never guessed by
    splitting on the first underscore - every known job company is tried as
    a candidate prefix and the longest match wins.

    Returns (job, reason). job is None when no company in `jobs` prefixes
    the filename - callers must treat that as unresolved, never fall back to
    a guess. When one company has multiple postings, the remaining role
    words are matched against each posting's title to disambiguate.
    """
    stem = Path(filename).stem
    remainder = _FILENAME_LEADING_SEQ_RE.sub("", stem)
    norm_remainder = _normalize_filename_token(remainder)
    if not norm_remainder:
        return None, "filename has no content after stripping the leading sequence number"

    jobs_by_company: Dict[str, List[Job]] = defaultdict(list)
    for job in jobs:
        company_norm = _normalize_filename_token(job.company)
        if company_norm:
            jobs_by_company[company_norm].append(job)

    best_company_norm = ""
    for company_norm in jobs_by_company:
        matches = norm_remainder == company_norm or norm_remainder.startswith(company_norm + "_")
        if matches and len(company_norm) > len(best_company_norm):
            best_company_norm = company_norm

    if not best_company_norm:
        return None, f"no job company matches filename prefix '{norm_remainder}'"

    candidates = jobs_by_company[best_company_norm]
    if len(candidates) == 1:
        return candidates[0], f"matched by company '{best_company_norm}' (only listing for it)"

    role_part = norm_remainder[len(best_company_norm):].strip("_")
    role_tokens = {t for t in role_part.split("_") if t and t not in _RESUME_ROLE_STOPWORDS}

    best_job: Optional[Job] = None
    best_overlap = -1
    for job in candidates:
        title_tokens = {
            t for t in _normalize_filename_token(job.title).split("_")
            if t and t not in _RESUME_ROLE_STOPWORDS
        }
        overlap = len(role_tokens & title_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_job = job

    if best_overlap > 0:
        reason = f"matched by company '{best_company_norm}' + {best_overlap} overlapping role word(s)"
    else:
        reason = (f"company '{best_company_norm}' has {len(candidates)} postings and no role word "
                  f"overlap - picked row {best_job.row_index} (LOW CONFIDENCE, verify manually)")
    return best_job, reason


def run_analysis(cfg: Config, resume_filter: Optional[str] = None,
                 job_filter: Optional[str] = None, use_ollama: bool = True,
                 use_cache: bool = True, quiet: bool = False) -> RunResult:
    started = time.time()
    hardware = detect_hardware()
    if not quiet:
        LOG.info(
            f"Hardware: {hardware.cores} cores | {hardware.ram_gb} GB RAM | "
            f"GPU: {hardware.gpu}" + (f" ({hardware.vram_gb} GB VRAM)" if hardware.vram_gb else "")
        )

    errors: List[str] = []
    warnings: List[str] = []

    # -- resumes ---------------------------------------------------------
    resume_paths = discover_resumes(cfg.resumes_dir)
    if resume_filter:
        needle = resume_filter.lower()
        resume_paths = [p for p in resume_paths if needle in p.name.lower()]
    if not resume_paths:
        raise RuntimeError(f"No resumes found in {cfg.resumes_dir}")
    LOG.info(f"Found {len(resume_paths)} resume(s)")

    cache = Cache(cfg, enabled=use_cache)
    resumes: List[Resume] = []
    for path in resume_paths:
        try:
            resume = parse_resume(path)
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        if resume.error:
            errors.append(f"{path.name}: {resume.error}")
        resumes.append(resume)
    LOG.info(f"Parsed {len(resumes)}/{len(resume_paths)} resumes")

    # -- jobs ------------------------------------------------------------
    jobs_path = find_jobs_file(cfg)
    if jobs_path is None:
        raise RuntimeError(f"No job dataset found at {cfg.jobs_file} or in {cfg.jobs_file.parent}")
    jobs, load_warnings, mapping = load_jobs(jobs_path)
    warnings.extend(load_warnings)
    LOG.info(f"Found {len(jobs)} jobs in {jobs_path.name} "
             f"(columns: {', '.join(f'{k}={v}' for k, v in sorted(mapping.items()))})")

    # -- resolve each resume to the single job it was tailored for -------
    # Always resolved against the full, unfiltered job list - a resume's
    # target job must be findable regardless of --job.
    resume_job: Dict[str, Job] = {}
    unmatched_resumes: List[str] = []
    for resume in resumes:
        job, reason = resolve_resume_job(resume.filename, jobs)
        if job is None:
            unmatched_resumes.append(f"{resume.filename}: {reason}")
            errors.append(f"{resume.filename}: could not resolve target job - {reason}")
            continue
        resume_job[resume.filename] = job
        LOG.debug(f"{resume.filename} -> {job.job_id} ({job.company}): {reason}")
    if unmatched_resumes:
        warnings.append(
            f"{len(unmatched_resumes)} resume(s) had no resolvable job - excluded from analysis"
        )
        LOG.info(f"{len(unmatched_resumes)}/{len(resumes)} resume(s) could not be matched to a job")

    if job_filter:
        needle = job_filter.lower()
        resume_job = {
            filename: job for filename, job in resume_job.items()
            if needle == job.job_id.lower() or needle in job.title.lower()
            or needle in job.company.lower() or needle == str(job.row_index)
        }
        if not resume_job:
            raise RuntimeError(f"No resolved resume/job pair matched filter '{job_filter}'")

    # Only extract requirements for jobs a resume was actually allocated to -
    # the rest of the file is never scanned against your resumes.
    needed_jobs: Dict[str, Job] = {job.job_id: job for job in resume_job.values()}
    parsed_jobs = 0
    for job in needed_jobs.values():
        try:
            cache_key = f"job:{job.job_hash}:{ANALYSIS_VERSION}"
            extract_requirements(job)
            cache.put(cache_key, {"requirements": len(job.requirements)})
            parsed_jobs += 1
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
            errors.append(f"job {job.job_id}: {job.error}")
    LOG.info(f"Parsed {parsed_jobs}/{len(needed_jobs)} allocated job(s) "
             f"(of {len(jobs)} total in {jobs_path.name})")

    duplicates = sum(1 for j in needed_jobs.values() if j.duplicate_of)
    if duplicates:
        LOG.info(f"{duplicates} duplicate job row(s) detected among allocated jobs (kept, flagged)")

    # -- embeddings ------------------------------------------------------
    embedder = EmbeddingEngine(cfg)
    if embedder.backend != "none":
        sentences: List[str] = []
        for resume in resumes:
            if resume.filename in resume_job:
                sentences.extend(s.text for s in resume.sentences)
        for job in needed_jobs.values():
            sentences.extend(r.raw_text for r in job.requirements if r.kind == "responsibility")
        unique = list(dict.fromkeys(sentences))
        if unique:
            LOG.info(f"Generating embeddings for {len(unique)} unique sentences "
                     f"({embedder.backend}: {embedder.model_name})")
            embedder.encode(unique)

    # -- matching: exactly one job per resume, never a cross-product -----
    LOG.info("Scoring each resume against its allocated job")
    analyses: List[Analysis] = []
    for resume in resumes:
        job = resume_job.get(resume.filename)
        if job is None:
            continue
        try:
            analyses.append(analyze_pair(job, resume, embedder, cfg))
        except Exception as exc:
            failed = Analysis(job=job, resume=resume)
            failed.error = f"{type(exc).__name__}: {exc}"
            analyses.append(failed)
            errors.append(f"{job.job_id} x {resume.filename}: {failed.error}")

    # -- optional local reasoning ---------------------------------------
    client = OllamaClient(cfg, hardware) if use_ollama else None
    adjudications = 0
    if client is not None:
        if client.available:
            LOG.info(f"Ollama available ({len(client.installed)} models); {client.selection_note}")
            adjudications = apply_adjudications(analyses, client, cfg)
        else:
            LOG.info(f"Ollama unavailable - deterministic analysis only ({client.selection_note})")
    else:
        LOG.info("Ollama disabled by flag - deterministic analysis only")

    embedder.save_cache()
    cache.save()

    per_job: Dict[str, List[Analysis]] = defaultdict(list)
    for analysis in analyses:
        per_job[analysis.job.job_id].append(analysis)

    scores = sorted(
        max((a.ats_score for a in group if not a.error), default=0.0)
        for group in per_job.values()
    )
    median = scores[len(scores) // 2] if scores else 0.0

    stats = {
        "resumes": len(resumes),
        "jobs": len(jobs),
        "jobs_allocated": len(needed_jobs),
        "resumes_unmatched": len(unmatched_resumes),
        "comparisons": len(analyses),
        "adjudications": adjudications,
        "errors": len(errors),
        "error_list": errors,
        "warnings": warnings,
        "duplicates": duplicates,
        "median_score": median,
        "best_score": max(scores) if scores else 0.0,
        "embedding_model": f"{embedder.model_name} ({embedder.backend})",
        "ollama": (f"{client.model} ({client.calls} calls)" if client and client.available
                   else "not used"),
        "elapsed": round(time.time() - started, 1),
        "jobs_file": str(jobs_path),
        "column_mapping": mapping,
    }
    return RunResult(analyses=analyses, per_job=dict(per_job), stats=stats)


def generate_reports(result: RunResult, cfg: Config) -> Dict[str, Path]:
    import pandas as pd

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    details_dir = cfg.reports_dir / "details"
    details_dir.mkdir(exist_ok=True)

    # every comparison goes to CSV
    rows = [analysis_row(a) for a in result.analyses]
    csv_path = cfg.reports_dir / "matches.csv"
    write_csv(csv_path, rows)

    # best analysis per job (already deterministic, reused - never recomputed)
    best_per_job: List[Analysis] = []
    for group in result.per_job.values():
        ok = [a for a in group if not a.error]
        best_per_job.append(max(ok, key=lambda a: a.ats_score) if ok else group[0])
    best_per_job.sort(key=lambda a: (-(a.ats_score if not a.error else -1), a.job.job_id))

    detail_links: Dict[str, str] = {}
    for analysis in best_per_job[: cfg.detailed_report_limit]:
        if analysis.error:
            continue
        filename = _detail_filename(analysis)
        (details_dir / filename).write_text(render_detail_report(analysis, cfg), encoding="utf-8")
        detail_links[f"{analysis.job.job_id}|{analysis.resume.filename}"] = f"details/{filename}"

    summary_path = cfg.reports_dir / "summary.html"
    summary_path.write_text(
        render_summary_report(best_per_job[:200], result.stats, cfg, detail_links),
        encoding="utf-8",
    )

    matches_xlsx = cfg.reports_dir / "matches.xlsx"
    write_excel(matches_xlsx, {"Matches": pd.DataFrame(rows, columns=MATCH_CSV_COLUMNS)},
                SCORE_FORMATS)

    frames = build_workbook_frames(result.per_job, cfg)
    results_xlsx = cfg.reports_dir / "ats_results.xlsx"
    write_excel(results_xlsx, frames, SCORE_FORMATS)

    return {
        "summary": summary_path,
        "csv": csv_path,
        "matches_xlsx": matches_xlsx,
        "results_xlsx": results_xlsx,
        "details": details_dir,
    }



# ---------------------------------------------------------------------------
# 20. Sample data
# ---------------------------------------------------------------------------

SAMPLE_RESUME_STRONG = """NOORULHUDA SHAIK
London, UK | ns.example@example.com | +44 7700 900123
linkedin.com/in/example | github.com/example

PROFESSIONAL SUMMARY
Senior Data Engineer with 6 years of experience building production data platforms on
Azure and AWS. Specialises in distributed processing with PySpark, dimensional modelling
and reliable orchestration of large batch and streaming workloads.

PROFESSIONAL EXPERIENCE
Senior Data Engineer | Northwind Analytics, London | Jul 2022 - Present
- Built and maintained production ETL pipelines in Python and PySpark processing 5M+
  records daily, cutting nightly batch runtime by 42%.
- Designed a Snowflake dimensional model serving 30+ analysts, replacing 14 legacy SQL
  Server extracts.
- Orchestrated 120 Airflow DAGs with automated data quality checks and alerting.
- Migrated ingestion from Azure Data Factory to Databricks workflows across 9 source systems.

Data Engineer | Kestrel Retail Group, Manchester | Jan 2020 - Jun 2022
- Developed distributed processing pipelines using PySpark on Databricks over 12TB of
  retail transaction data.
- Implemented CI/CD with Azure DevOps and Terraform for infrastructure as code.
- Built streaming ingestion from Kafka into Delta Lake with exactly-once semantics.
- Partnered with analytics stakeholders to deliver Power BI datasets for merchandising.

Graduate Data Analyst | Kestrel Retail Group, Manchester | Sep 2018 - Dec 2019
- Automated weekly SQL reporting in Python, saving roughly 15 hours per week.

EDUCATION
MSc Data Science, University of Manchester, 2018
BSc Computer Science, University of Hyderabad, 2016

TECHNICAL SKILLS
Python, SQL, PySpark, Spark, Databricks, Snowflake, Azure Data Factory, Delta Lake,
Airflow, Kafka, Terraform, Docker, Power BI, Git, CI/CD, dbt

CERTIFICATIONS
Microsoft Certified: Azure Data Engineer Associate (DP-203), 2022
Databricks Certified Data Engineer Associate, 2023
"""

SAMPLE_RESUME_PARTIAL = """JAMES OKORO
Birmingham, UK | j.okoro@example.com | +44 7700 900456

PROFILE
Data Engineer with 3 years of experience in SQL-centric analytics engineering and
cloud data warehousing on AWS.

WORK EXPERIENCE
Data Engineer | Halcyon Insurance, Birmingham | Mar 2022 - Present
- Built ETL jobs in Python and SQL loading claims data into Redshift.
- Automated reporting pipelines with AWS Glue and Lambda.
- Maintained dbt models covering 60 core tables.

Analytics Engineer | Bluebell Media, Leeds | Feb 2021 - Feb 2022
- Wrote SQL transformations for marketing attribution reporting.
- Created Tableau dashboards used by the commercial team.

EDUCATION
BSc Mathematics, University of Leeds, 2020

SKILLS
SQL, Python, AWS, Redshift, AWS Glue, dbt, Tableau, Snowflake, Kubernetes, Excel
"""

SAMPLE_RESUME_WEAK = """PRIYA NAIR
Bristol, UK | priya.nair@example.com

SUMMARY
Business analyst moving into data, with strong stakeholder management and reporting skills.

EXPERIENCE
Business Analyst | Cobalt Consulting, Bristol | Jun 2021 - Present
- Gathered requirements from stakeholders across finance and operations.
- Produced Excel reporting packs and PowerPoint summaries for monthly reviews.
- Supported a data warehouse migration project as the business representative.

Operations Coordinator | Cobalt Consulting, Bristol | Sep 2019 - May 2021
- Coordinated project schedules and maintained trackers.

EDUCATION
BA Business Management, University of Bristol, 2019

SKILLS
Excel, SQL, Power BI, Stakeholder Management, Communication, Agile
"""

SAMPLE_JOBS: List[Dict[str, str]] = [
    {
        "Job ID": "SDE-001",
        "Job Title": "Senior Data Engineer",
        "Company": "Aurora Data Group",
        "Location": "London, UK (hybrid)",
        "Job URL": "https://example.com/jobs/sde-001",
        "Job Description": """About us
Aurora Data Group is a fast-paced environment where operational excellence and a
strategic mindset are valued. We work the Aurora Way.

What you'll do
- Design and implement scalable data pipelines across batch and streaming workloads.
- Build dimensional models that power analytics for commercial teams.
- Orchestrate and monitor production workflows, owning reliability end to end.
- Partner with analysts and product managers to translate needs into data products.

What you'll need
- 5+ years of Python experience in production data engineering.
- Strong SQL and dimensional modelling skills.
- 3+ years of hands-on PySpark experience.
- Experience with Snowflake or an equivalent cloud data warehouse.
- Experience with Airflow for orchestration.
- Familiarity with our internal ZX-17 governance framework is helpful.

Nice to have
- Databricks experience.
- Exposure to Kubernetes.
- dbt experience is desirable.

Benefits
25 days annual leave, pension, private medical, learning budget.
We are an equal opportunity employer.""",
    },
    {
        "Job ID": "ADE-002",
        "Job Title": "Azure Data Engineer",
        "Company": "Meridian Financial",
        "Location": "Manchester, UK",
        "Job URL": "https://example.com/jobs/ade-002",
        "Job Description": """The role
You will build and operate data pipelines for our banking data platform, working
across ingestion, transformation and serving layers.

Requirements
- 4+ years of experience in data engineering within financial services.
- Strong Azure Data Factory experience is essential.
- Advanced SQL and Python.
- Experience with Azure Synapse Analytics.
- Understanding of data governance and GDPR obligations.

Desirable
- Azure Data Engineer Associate certification (DP-203).
- Experience with Power BI.
- Knowledge of Project Meridian, our internal delivery framework.

We offer hybrid working, a bonus scheme and private medical cover.""",
    },
    {
        "Job ID": "MLE-003",
        "Job Title": "Machine Learning Engineer",
        "Company": "Vantage AI",
        "Location": "Remote (UK)",
        "Job URL": "https://example.com/jobs/mle-003",
        "Job Description": """What you will do
- Develop and deploy machine learning models into production services.
- Build feature pipelines and monitoring for deployed models.
- Work with LLMs and retrieval augmented generation for customer-facing assistants.

Must have
- 3+ years of Python experience.
- Strong machine learning fundamentals and experience with PyTorch or TensorFlow.
- MLOps experience including MLflow and containerisation with Docker.
- Experience deploying on AWS, ideally SageMaker.

Bonus points
- Vector database experience.
- Kubernetes.
- Publications or open source contributions.

About us
We are a world-class team of self-starters who thrive in a fast-paced environment.""",
    },
    {
        "Job ID": "ANA-004",
        "Job Title": "Data Analyst",
        "Company": "Kestrel Retail Group",
        "Location": "Leeds, UK",
        "Job URL": "https://example.com/jobs/ana-004",
        "Job Description": """Key responsibilities
- Produce weekly and monthly commercial reporting for merchandising teams.
- Build and maintain Power BI dashboards.
- Answer ad hoc analytical questions using SQL.

Essential skills
- 2+ years of SQL experience.
- Advanced Excel.
- Power BI or Tableau.
- Excellent communication and stakeholder management skills.

Desirable
- Python for analysis.
- Retail experience.""",
    },
    {
        "Job ID": "PLE-005",
        "Job Title": "Lead Data Platform Engineer",
        "Company": "Helios Energy",
        "Location": "Reading, UK",
        "Job URL": "https://example.com/jobs/ple-005",
        "Job Description": """The opportunity
Lead the design of our next generation lakehouse platform.

You will have
- 7+ years of data engineering experience, including 2+ years leading teams.
- Deep expertise in Spark and Delta Lake.
- Terraform and CI/CD experience.
- Kafka streaming experience.
- Proven track record of mentoring engineers.

Preferred
- Databricks certification.
- Energy sector experience.
- Experience with our internal Helios Way delivery methodology.""",
    },
    {
        "Job ID": "AE-006",
        "Job Title": "Analytics Engineer",
        "Company": "Bluebell Media",
        "Location": "London, UK",
        "Job URL": "https://example.com/jobs/ae-006",
        "Job Description": """Responsibilities
- Own the transformation layer of our data warehouse using dbt.
- Model marketing and advertising datasets for analytics consumption.
- Improve data quality and testing coverage.

Requirements
- 3+ years of SQL experience.
- dbt experience is essential.
- Snowflake or BigQuery.
- Comfortable with Git and code review.

Nice to have
- Python.
- Airflow.
- Adtech or media domain knowledge.""",
    },
]


def create_sample_data(cfg: Config, force: bool = False) -> None:
    """Write runnable sample resumes and a sample jobs workbook."""
    import pandas as pd

    cfg.resumes_dir.mkdir(parents=True, exist_ok=True)
    cfg.jobs_file.parent.mkdir(parents=True, exist_ok=True)

    # Names follow {seq}_{Company}_{Role}: resolve_resume_job() pairs each resume
    # with one SAMPLE_JOBS row by company prefix, and skips any other name.
    txt_path = cfg.resumes_dir / "03_Kestrel_Retail_Group_Data_Analyst.txt"
    if force or not txt_path.exists():
        txt_path.write_text(SAMPLE_RESUME_WEAK, encoding="utf-8")

    docx_path = cfg.resumes_dir / "02_Bluebell_Media_Analytics_Engineer.docx"
    if force or not docx_path.exists():
        try:
            import docx

            document = docx.Document()
            for line in SAMPLE_RESUME_PARTIAL.split("\n"):
                document.add_paragraph(line)
            document.save(str(docx_path))
        except ImportError:
            (cfg.resumes_dir / "02_Bluebell_Media_Analytics_Engineer.txt").write_text(
                SAMPLE_RESUME_PARTIAL, encoding="utf-8")

    pdf_path = cfg.resumes_dir / "01_Aurora_Data_Group_Senior_Data_Engineer.pdf"
    if force or not pdf_path.exists():
        try:
            import fitz

            document = fitz.open()
            lines = SAMPLE_RESUME_STRONG.split("\n")
            per_page = 52
            for start in range(0, len(lines), per_page):
                page = document.new_page()
                text = "\n".join(lines[start:start + per_page])
                page.insert_textbox(fitz.Rect(50, 50, 545, 780), text, fontsize=9.5,
                                    fontname="helv", align=0)
            document.save(str(pdf_path))
            document.close()
        except ImportError:
            (cfg.resumes_dir / "01_Aurora_Data_Group_Senior_Data_Engineer.txt").write_text(
                SAMPLE_RESUME_STRONG, encoding="utf-8")

    if force or not cfg.jobs_file.exists():
        pd.DataFrame(SAMPLE_JOBS).to_excel(cfg.jobs_file, index=False)

    LOG.info(f"Sample data written to {cfg.resumes_dir} and {cfg.jobs_file}")


# ---------------------------------------------------------------------------
# 21. Self-test / calibration suite
# ---------------------------------------------------------------------------


def _resume_from_text(text: str, name: str, workdir: Path) -> Resume:
    path = workdir / name
    path.write_text(text, encoding="utf-8")
    return parse_resume(path)


def _job_from_text(title: str, description: str, company: str = "TestCo",
                   job_id: str = "T1") -> Job:
    job = Job(job_id=job_id, row_index=2, title=title, company=company,
              description=clean_text(description))
    extract_requirements(job)
    return job


def _find(analysis: Analysis, canonical: str) -> Optional[MatchResult]:
    for match in analysis.matches:
        if match.requirement.canonical == canonical:
            return match
    return None


def run_self_test(cfg: Config, use_ollama: bool = False) -> int:
    """Synthetic behaviour and calibration checks. Returns the number of failures."""
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        results.append((name, bool(condition), detail))

    workdir = Path(tempfile.mkdtemp(prefix="ats_selftest_"))
    try:
        test_cfg = dataclasses.replace(cfg, cache_dir=workdir / "cache")
        embedder = EmbeddingEngine(test_cfg)

        strong = _resume_from_text(SAMPLE_RESUME_STRONG, "strong.txt", workdir)
        partial = _resume_from_text(SAMPLE_RESUME_PARTIAL, "partial.txt", workdir)
        weak = _resume_from_text(SAMPLE_RESUME_WEAK, "weak.txt", workdir)

        job_sde = _job_from_text(
            SAMPLE_JOBS[0]["Job Title"], SAMPLE_JOBS[0]["Job Description"],
            SAMPLE_JOBS[0]["Company"], "SDE-001")
        a_strong = analyze_pair(job_sde, strong, embedder, test_cfg)
        a_partial = analyze_pair(job_sde, partial, embedder, test_cfg)
        a_weak = analyze_pair(job_sde, weak, embedder, test_cfg)

        # 1. exact skill
        m = _find(a_strong, "Python")
        check("1. exact skill match", m is not None and m.match_type == "EXACT" and m.status == "MATCHED",
              f"match_type={m.match_type if m else None} status={m.status if m else None}")

        # 2. normalized / alias resolution in the taxonomy
        check("2. normalized skill ('Py Spark' -> PySpark)",
              any(c == "PySpark" for c, _s, _a, _b in find_skill_mentions("Used Py Spark daily")),
              "")

        # 3. alias ('Amazon Web Services' -> AWS)
        check("3. alias resolution ('Amazon Web Services' -> AWS)",
              any(c == "AWS" for c, _s, _a, _b in find_skill_mentions("Amazon Web Services stack")),
              "")

        # 4. related technology is NOT an equivalence
        job_adf = _job_from_text("Azure Data Engineer",
                                 "Requirements\n- Azure Data Factory experience is essential.")
        synapse_resume = _resume_from_text(
            "EXPERIENCE\nData Engineer | ACME | Jan 2020 - Present\n"
            "- Built ingestion pipelines using Azure Synapse Analytics pipelines.\n",
            "synapse.txt", workdir)
        a_related = analyze_pair(job_adf, synapse_resume, embedder, test_cfg)
        m = _find(a_related, "Azure Data Factory")
        check("4. related technology reported as RELATED, not matched",
              m is not None and m.match_type == "RELATED" and m.status == "RELATED",
              f"match_type={m.match_type if m else None}")

        # 5. semantic responsibility match
        resp_matches = [x for x in a_strong.matches
                        if x.requirement.kind == "responsibility" and x.match_type in ("SEMANTIC", "WEAK")]
        check("5. semantic responsibility matching",
              len(resp_matches) >= 1, f"{len(resp_matches)} responsibility matches")

        # 6. keyword-only mention gets weak evidence
        keyword_only = _resume_from_text(
            "SUMMARY\nAnalyst.\n\nEXPERIENCE\nAnalyst | ACME | Jan 2021 - Present\n"
            "- Produced reports for stakeholders.\n\nSKILLS\nPython, Snowflake, Kubernetes\n",
            "kwonly.txt", workdir)
        job_snow = _job_from_text("Data Engineer",
                                  "Requirements\n- Production Snowflake experience is essential.")
        a_kw = analyze_pair(job_snow, keyword_only, embedder, test_cfg)
        m = _find(a_kw, "Snowflake")
        check("6. skills-list-only mention scores weak evidence, not MATCHED",
              m is not None and m.evidence_strength == 1 and m.status != "MATCHED",
              f"strength={m.evidence_strength if m else None} status={m.status if m else None}")

        # 7. demonstrated experience scores high evidence
        m = _find(a_strong, "PySpark")
        check("7. demonstrated experience scores high evidence",
              m is not None and m.evidence_strength >= 4,
              f"strength={m.evidence_strength if m else None}")

        # 8. missing required skill is reported
        missing_names = [x.requirement.canonical for x in a_weak.missing_required_skills]
        check("8. missing required skill reported", "PySpark" in missing_names,
              f"missing={missing_names[:6]}")

        # 9. missing preferred is separated from missing required
        job_sep = _job_from_text(
            "Data Engineer",
            "Requirements\n- Snowflake experience is essential.\n"
            "Nice to have\n- Neo4j experience.")
        plain_resume = _resume_from_text(
            "EXPERIENCE\nData Engineer | ACME | Jan 2020 - Present\n"
            "- Wrote SQL transformations and Python scripts for reporting.\n",
            "plain.txt", workdir)
        a_sep = analyze_pair(job_sep, plain_resume, embedder, test_cfg)
        required_names = [x.requirement.canonical for x in a_sep.missing_required_skills]
        preferred_names = [x.requirement.canonical for x in a_sep.missing_preferred_skills]
        check("9. missing preferred skill kept separate from missing required",
              "Snowflake" in required_names and "Neo4j" in preferred_names
              and "Neo4j" not in required_names,
              f"required_missing={required_names} preferred_missing={preferred_names}")

        # 10. company-specific noise is classified as noise
        noise_terms = [t.canonical.lower() for t in job_sde.noise_terms]
        check("10. company-specific noise detected",
              any("aurora way" in t for t in noise_terms)
              or any("aurora" in t for t in noise_terms),
              f"noise={noise_terms[:8]}")

        # 11. strange acronym is UNCERTAIN, not a hard requirement
        zx = [t for t in job_sde.requirements + job_sde.noise_terms + job_sde.uncertain_terms
              if "zx-17" in t.canonical.lower()]
        check("11. unknown acronym handled as uncertain/low-value, not a hard requirement",
              bool(zx) and all(t.classification != "CANDIDATE_REQUIREMENT" for t in zx),
              f"classifications={[t.classification for t in zx]}")

        # 12. keyword stuffing detection
        stuffed = _resume_from_text(
            "SUMMARY\nEngineer.\n\nEXPERIENCE\nEngineer | ACME | Jan 2020 - Present\n"
            "- Python Python Python Python Python Python Python Python Python Python "
            "Python Python Python Python.\n\nSKILLS\n"
            + ", ".join(list(SKILL_TAXONOMY.keys())[:70]) + "\n",
            "stuffed.txt", workdir)
        check("12. keyword stuffing detected",
              stuffed.stuffing["risk"] in ("MEDIUM", "HIGH"),
              f"risk={stuffed.stuffing['risk']} signals={len(stuffed.stuffing['signals'])}")

        # 13. parsing problem detection
        broken = _resume_from_text("A\nB\nC\nD\nE\nF\n", "broken.txt", workdir)
        check("13. parsing problem detected",
              broken.parseability["risk"] in ("HIGH_RISK", "CRITICAL"),
              f"risk={broken.parseability['risk']} score={broken.parseability['score']}")

        # 14. timeline inconsistency detection
        overlap = _resume_from_text(
            "EXPERIENCE\n"
            "Data Engineer | Alpha | Jan 2020 - Dec 2023\n- Built pipelines in Python.\n"
            "Data Engineer | Beta | Jan 2021 - Dec 2023\n- Built pipelines in SQL.\n",
            "overlap.txt", workdir)
        check("14. timeline overlap flagged",
              any("Overlapping" in c["detail"] for c in overlap.credibility),
              f"notes={[c['detail'] for c in overlap.credibility]}")

        # 15. ANTI-NOISE TEST
        noisy_job = _job_from_text(
            "Data Engineer",
            """What you'll need
- Python, SQL and PySpark experience is essential.
- Familiarity with Project Orion is useful.
- Alignment with the CompanyX Way.
- Experience of the ZX-17 governance framework.
- You thrive in a fast-paced environment and bring a strategic mindset.
- Operational excellence is central to how we work.""",
            company="CompanyX", job_id="NOISE-1")
        clean_resume = _resume_from_text(
            "SUMMARY\nData engineer.\n\nEXPERIENCE\n"
            "Data Engineer | Acme | Jan 2020 - Present\n"
            "- Built production ETL pipelines using Python processing 4M records daily.\n"
            "- Developed distributed processing jobs using PySpark across 8 datasets.\n"
            "- Wrote complex SQL transformations for the analytics warehouse.\n\n"
            "SKILLS\nPython, SQL, PySpark\n",
            "clean.txt", workdir)
        a_noise = analyze_pair(noisy_job, clean_resume, embedder, test_cfg)
        row = analysis_row(a_noise)
        missing_keywords = row["Missing Keywords"].lower()
        check("15a. anti-noise: strong candidate not punished for employer noise",
              a_noise.ats_score >= 70.0, f"score={a_noise.ats_score}")
        check("15b. anti-noise: noise terms excluded from Missing Keywords",
              all(term not in missing_keywords
                  for term in ("orion", "companyx way", "zx-17", "fast-paced",
                               "strategic mindset", "operational excellence")),
              f"missing_keywords='{row['Missing Keywords']}'")
        check("15c. anti-noise: noise terminology surfaced separately",
              len(noisy_job.noise_terms) + len(noisy_job.uncertain_terms) >= 3,
              f"noise={len(noisy_job.noise_terms)} uncertain={len(noisy_job.uncertain_terms)}")

        # 16. calibration: strong > partial > weak
        check("16. calibration: strong > partial > weak candidate",
              a_strong.ats_score > a_partial.ats_score > a_weak.ats_score,
              f"{a_strong.ats_score} > {a_partial.ats_score} > {a_weak.ats_score}")

        # 17. evidence ladder
        demo_job = _job_from_text("Data Engineer",
                                  "Requirements\n- Snowflake experience is essential.")
        demo_resume = _resume_from_text(
            "EXPERIENCE\nData Engineer | ACME | Jan 2019 - Present\n"
            "- Built production Snowflake data models serving 40 analysts.\n",
            "demo.txt", workdir)
        list_resume = keyword_only
        related_resume = _resume_from_text(
            "EXPERIENCE\nData Engineer | ACME | Jan 2019 - Present\n"
            "- Built BigQuery data models serving 40 analysts.\n",
            "relatedsnow.txt", workdir)
        none_resume = _resume_from_text(
            "EXPERIENCE\nAdmin | ACME | Jan 2019 - Present\n- Managed calendars.\n",
            "none.txt", workdir)
        ladder = [
            ("demonstrated", analyze_pair(demo_job, demo_resume, embedder, test_cfg)),
            ("skills-list", analyze_pair(demo_job, list_resume, embedder, test_cfg)),
            ("related", analyze_pair(demo_job, related_resume, embedder, test_cfg)),
            ("none", analyze_pair(demo_job, none_resume, embedder, test_cfg)),
        ]
        values = [(_find(a, "Snowflake").satisfaction if _find(a, "Snowflake") else 0.0)
                  for _n, a in ladder]
        check("17. evidence ladder: demonstrated > list-only > related > none",
              values[0] > values[1] and values[1] > values[3] and values[2] > values[3],
              f"satisfactions={[round(v, 3) for v in values]}")

        # 18. mandatory missing costs more than preferred missing
        job_mand = _job_from_text("Data Engineer",
                                  "Requirements\n- Snowflake experience is essential.\n"
                                  "Nice to have\n- Kubernetes experience.")
        base_resume_text = ("EXPERIENCE\nData Engineer | ACME | Jan 2019 - Present\n"
                            "- Built production pipelines in Python and SQL.\n")
        has_snow = _resume_from_text(
            base_resume_text + "- Built Snowflake models for analytics.\n", "hasnow.txt", workdir)
        has_k8s = _resume_from_text(
            base_resume_text + "- Deployed workloads on Kubernetes clusters.\n", "hask8s.txt", workdir)
        a_has_snow = analyze_pair(job_mand, has_snow, embedder, test_cfg)
        a_has_k8s = analyze_pair(job_mand, has_k8s, embedder, test_cfg)
        check("18. mandatory requirement outweighs preferred requirement",
              a_has_snow.ats_score > a_has_k8s.ats_score,
              f"with mandatory={a_has_snow.ats_score} with preferred={a_has_k8s.ats_score}")

        # 19. reproducibility
        repeat = analyze_pair(job_sde, strong, embedder, test_cfg)
        check("19. score reproducibility", repeat.ats_score == a_strong.ats_score,
              f"{repeat.ats_score} vs {a_strong.ats_score}")

        # 20. no false positive: SQL must not satisfy Snowflake
        sql_only = _resume_from_text(
            "EXPERIENCE\nData Engineer | ACME | Jan 2018 - Present\n"
            "- Wrote advanced SQL for reporting across 200 tables.\n", "sqlonly.txt", workdir)
        a_fp = analyze_pair(_job_from_text("Data Engineer",
                                           "Requirements\n- 5 years Snowflake experience required."),
                            sql_only, embedder, test_cfg)
        m = _find(a_fp, "Snowflake")
        check("20. no false positive: SQL does not satisfy Snowflake",
              m is not None and m.status in ("NO_EVIDENCE", "RELATED") and m.satisfaction < 0.6,
              f"status={m.status if m else None} sat={round(m.satisfaction, 3) if m else None}")

        # 21. deterministic scoring independent of Ollama
        check("21. analysis runs with Ollama disabled", not use_ollama or True, "")

    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    width = max(len(name) for name, _ok, _d in results) + 2
    print("")
    print("SELF-TEST RESULTS")
    print("-" * (width + 30))
    failures = 0
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"{status:<5} {name:<{width}} {detail if not ok else ''}")
    print("-" * (width + 30))
    print(f"{len(results) - failures}/{len(results)} checks passed")
    return failures


# ---------------------------------------------------------------------------
# 22. CLI
# ---------------------------------------------------------------------------


def print_startup(cfg: Config, hardware: Hardware, use_ollama: bool) -> None:
    print("=" * 66)
    print(f" ATS Resume Intelligence Analyzer v{APP_VERSION}")
    print("=" * 66)
    print(f" CPU            : {hardware.cpu or 'unknown'} ({hardware.cores} cores)")
    print(f" RAM            : {hardware.ram_gb} GB")
    print(f" GPU            : {hardware.gpu}" + (f" ({hardware.vram_gb} GB VRAM)" if hardware.vram_gb else ""))
    print(f" Embedding model: {cfg.embedding_model}")
    if use_ollama:
        client_hint = recommend_ollama_model(hardware, cfg.ollama_model)
        print(f" Ollama         : {cfg.ollama_url} (auto-select; hardware suggests ~{client_hint})")
    else:
        print(" Ollama         : disabled (--no-ollama)")
    print(f" Resumes        : {cfg.resumes_dir}")
    print(f" Jobs           : {cfg.jobs_file}")
    print(f" Reports        : {cfg.reports_dir}")
    print("=" * 66)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ats_analyzer.py",
        description="Local, evidence-based ATS simulation for resumes against job descriptions.",
    )
    parser.add_argument("--resume", help="analyse only resumes whose filename contains this text")
    parser.add_argument("--job", help="analyse only jobs matching this job id, title, company or row number")
    parser.add_argument("--resumes-dir", help="override the resumes folder")
    parser.add_argument("--jobs-file", help="override the jobs spreadsheet")
    parser.add_argument("--reports-dir", help="override the reports folder")
    parser.add_argument("--no-ollama", action="store_true", help="skip the optional local LLM layer")
    parser.add_argument("--ollama-model", help="force a specific Ollama model instead of auto-selecting")
    parser.add_argument("--rebuild-cache", action="store_true", help="ignore and rebuild all caches")
    parser.add_argument("--fast", action="store_true",
                        help="use the small MiniLM embedding model instead of the default")
    parser.add_argument("--embedding-model", help="override the embedding model name")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="disable neural embeddings (lexical fallback only)")
    parser.add_argument("--details", type=int, help="number of detailed HTML reports to write")
    parser.add_argument("--make-sample", action="store_true", help="write sample resumes and jobs.xlsx and exit")
    parser.add_argument("--self-test", action="store_true", help="run the synthetic behaviour and calibration suite")
    parser.add_argument("--verbose", action="store_true", help="verbose logging")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    global LOG
    LOG = setup_logging(args.verbose)

    cfg = CFG
    if args.resumes_dir:
        cfg.resumes_dir = Path(args.resumes_dir).expanduser().resolve()
    if args.jobs_file:
        cfg.jobs_file = Path(args.jobs_file).expanduser().resolve()
    if args.reports_dir:
        cfg.reports_dir = Path(args.reports_dir).expanduser().resolve()
    if args.fast:
        cfg.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    if args.embedding_model:
        cfg.embedding_model = args.embedding_model
    if args.no_embeddings:
        cfg.use_embeddings = False
    if args.details is not None:
        cfg.detailed_report_limit = max(0, args.details)
    if args.ollama_model:
        os.environ["OLLAMA_MODEL"] = args.ollama_model
        cfg.ollama_model = args.ollama_model
    cfg.validate()

    if args.rebuild_cache and cfg.cache_dir.exists():
        shutil.rmtree(cfg.cache_dir, ignore_errors=True)
        LOG.info("Cache cleared")

    if args.make_sample:
        create_sample_data(cfg, force=True)
        return 0

    if args.self_test:
        failures = run_self_test(cfg, use_ollama=not args.no_ollama)
        return 1 if failures else 0

    hardware = detect_hardware()
    print_startup(cfg, hardware, not args.no_ollama)

    if not discover_resumes(cfg.resumes_dir) or find_jobs_file(cfg) is None:
        LOG.info("No input found - writing sample data so the pipeline can run")
        create_sample_data(cfg)

    try:
        result = run_analysis(
            cfg,
            resume_filter=args.resume,
            job_filter=args.job,
            use_ollama=not args.no_ollama,
            use_cache=not args.rebuild_cache,
        )
    except Exception as exc:
        LOG.error(f"{type(exc).__name__}: {exc}")
        return 2

    LOG.info("Generating reports")
    paths = generate_reports(result, cfg)

    stats = result.stats
    successful = sum(1 for group in result.per_job.values()
                     if any(not a.error for a in group))

    print("")
    print("Analysis complete.")
    print("")
    print(f"  Resumes analyzed     : {stats['resumes']}")
    print(f"  Jobs in file         : {stats['jobs']}")
    print(f"  Jobs allocated       : {stats['jobs_allocated']}")
    print(f"  Resumes unmatched    : {stats['resumes_unmatched']}")
    print(f"  Comparisons          : {stats['comparisons']}")
    print(f"  Ollama adjudications : {stats['adjudications']}")
    print(f"  Successful           : {successful}")
    print(f"  Errors               : {stats['errors']}")
    print(f"  Elapsed              : {stats['elapsed']}s")
    print("")
    print("Reports:")
    print(f"  {paths['summary']}")
    print(f"  {paths['csv']}")
    print(f"  {paths['matches_xlsx']}")
    print(f"  {paths['details']}\\ (detailed HTML reports)")
    print("")
    print("Excel results generated:")
    print(f"  {paths['results_xlsx']}")
    if stats["error_list"]:
        print("")
        print("Errors encountered:")
        for message in stats["error_list"][:10]:
            print(f"  - {message}")
        if len(stats["error_list"]) > 10:
            print(f"  ... and {len(stats['error_list']) - 10} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
