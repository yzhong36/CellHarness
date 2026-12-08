import os
import shutil

# ----------------------------------------------------------------------------
# API access, from environment variables. The two endpoints may be the same.
# ----------------------------------------------------------------------------
# LLM endpoint, OpenAI-compatible: the orchestration, base and knowledge models. URL and key are required.
LLM_API_URL = os.environ.get('CELLHARNESS_LLM_API_URL', '')
LLM_API_KEY = os.environ.get('CELLHARNESS_LLM_API_KEY', '')

# Decision model endpoint: the full URL that takes decision requests. URL and key are required.
DECISION_API_URL = os.environ.get('CELLHARNESS_DECISION_API_URL', '')
DECISION_API_KEY = os.environ.get('CELLHARNESS_DECISION_API_KEY', '')

# OpenAI key for exporting traces to the OpenAI dashboard: used only with `cellharness --trace`
API_TRACE_KEY = os.environ.get('OPENAI_API_KEY', '')

# Parallel requests the API key allows, across all models
MAX_CONCURRENT_REQUESTS = 4

# ----------------------------------------------------------------------------
# Models, from environment variables. The defaults are models served by Indiana University's endpoints.
# ----------------------------------------------------------------------------
# Orchestration model: runs the intake conversation with the user
ORCHESTRATION_MODEL_NAME = os.environ.get('CELLHARNESS_ORCHESTRATION_MODEL', 'qwen3.8-27b')
ORCHESTRATION_MODEL_REASONING_LEVEL = os.environ.get('CELLHARNESS_ORCHESTRATION_REASONING', 'max')

# Base model: writes the rationale and caveats for each selected reference
BASE_MODEL_NAME = os.environ.get('CELLHARNESS_BASE_MODEL', 'qwen3.8-27b')
BASE_MODEL_REASONING_LEVEL = os.environ.get('CELLHARNESS_BASE_REASONING', 'high')

# Knowledge model: names each cluster from its marker genes, tests each name against the data, and groups the names
KNOWLEDGE_MODEL_NAME = os.environ.get('CELLHARNESS_KNOWLEDGE_MODEL', 'glm-5.3-flash')
KNOWLEDGE_MODEL_REASONING_LEVEL = os.environ.get('CELLHARNESS_KNOWLEDGE_REASONING', 'high')
# 0 is the lowest setting: names repeat more often between runs, though not always
KNOWLEDGE_MODEL_TEMPERATURE = 0

# Decision model: returns probabilities for yes/no, choice and score questions
DECISION_MODEL_NAME = os.environ.get('CELLHARNESS_DECISION_MODEL', 'clef')

# ----------------------------------------------------------------------------
# Intake
# ----------------------------------------------------------------------------
# Minimum probability that a context value is supported by what the user wrote
CONTEXT_SUPPORT_THRESHOLD = 0.8

# Limits on one agent turn and on one file search
MAX_INTAKE_TURNS = 12
MAX_LISTED_FILES = 200

# ----------------------------------------------------------------------------
# Reference selection
# ----------------------------------------------------------------------------
# CellTypist model catalog, and the most models judged per dataset
CELLTYPIST_CATALOG_URL = 'https://celltypist.cog.sanger.ac.uk/models/models.json'
CELLTYPIST_SHORTLIST_SIZE = 3

# ----------------------------------------------------------------------------
# Clustering-based annotation
# ----------------------------------------------------------------------------
# Leiden resolution: the standard default. Too few clusters cannot be repaired, while clusters of the same
# cell type are joined again by their names, so a low value is the riskier choice
MARKER_RESOLUTION = 1.0

# Marker genes per cluster: the test, the filters, and how many top genes are kept
MARKER_TEST_METHOD = 'wilcoxon'
MARKER_USE_RAW = False
MARKER_MAX_PVAL = 0.001
MARKER_MIN_LOGFC = 0.25
MARKER_MIN_PCT = 0.25
MARKER_TOP_N = 30

# Times the knowledge model is asked before a cluster is left unassigned
MARKER_ANNOTATION_ATTEMPTS = 3

# Two names are merged only if "the same cell type" is more likely than not
MARKER_MERGE_MIN_PROBABILITY = 0.5

# ----------------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------------
# 'apptainer' or 'docker': CELLHARNESS_CONTAINER_RUNTIME, else whichever is installed (Apptainer first)
CONTAINER_RUNTIME = (os.environ.get('CELLHARNESS_CONTAINER_RUNTIME', '').strip().lower()
                     or next((runtime for runtime in ('apptainer', 'docker') if shutil.which(runtime)), ''))

# Docker Hub images, pulled by `cellharness pull` or else on first use. Either variable may instead name
# another image or, for Apptainer, a .sif file already on disk.
CELLTYPIST_IMAGE_NAME = os.environ.get('CELLHARNESS_CELLTYPIST_IMAGE',
                                       'tinywind1997/reference_mapping_tools_single_cells:celltypist-1.7.1')
PANHUMANPY_IMAGE_NAME = os.environ.get('CELLHARNESS_PANHUMANPY_IMAGE',
                                       'tinywind1997/reference_mapping_tools_single_cells:panhumanpy-1.0.0')

# Folder for the .sif files Apptainer pulls: CELLHARNESS_IMAGE_DIR, else $XDG_CACHE_HOME/cellharness, else ~/.cache/cellharness
IMAGE_DIR = os.environ.get('CELLHARNESS_IMAGE_DIR') or os.path.join(
    os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'cellharness')

# Containers running at once: one per CPU this process may use, at most 16 (more than the
# CPUs only splits them, and far more makes API calls time out). Then the time limit for each run.
MAX_CONCURRENT_CONTAINERS = min(getattr(os, 'process_cpu_count', os.cpu_count)() or 1, 16)
CONTAINER_TIMEOUT_SECONDS = 7200
