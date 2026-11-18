import os

# ----------------------------------------------------------------------------
# API access
# ----------------------------------------------------------------------------
API_URL = 'https://reallms.rescloud.iu.edu/direct/v1'
DECISION_API_URL = 'https://reallms.rescloud.iu.edu/direct/v1/systemone'

API_KEY = '***REMOVED***'
API_TRACE_KEY = '***REMOVED***'

# Parallel requests the API key allows, across all models
MAX_CONCURRENT_REQUESTS = 4

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
# Orchestration model: runs the intake conversation with the user
ORCHESTRATION_MODEL_NAME = 'qwen3.8-27b'
ORCHESTRATION_MODEL_REASONING_LEVEL = 'max'

# Base model: writes the rationale and caveats for each selected reference
BASE_MODEL_NAME = 'qwen3.8-27b'
BASE_MODEL_REASONING_LEVEL = 'high'

# Knowledge model: names each cluster from its marker genes, and sets up and reads the test of each name
KNOWLEDGE_MODEL_NAME = 'glm-5.3-flash'
KNOWLEDGE_MODEL_REASONING_LEVEL = 'high'
# 0 is the lowest setting: names repeat more often between runs, though not always
KNOWLEDGE_MODEL_TEMPERATURE = 0

# Decision model: returns probabilities for yes/no, choice and score questions
DECISION_MODEL_NAME = 'clef'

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

# Test of cluster names against the expression data: the cluster takes the name of the alternative cell
# type when the probability that the expression supports its own name is below this
MARKER_MIN_SUPPORT = 0.5

# Two names are merged only if "the same cell type" is more likely than not
MARKER_MERGE_MIN_PROBABILITY = 0.5

# ----------------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------------
CONTAINER_RUNTIME = 'apptainer'
CELLTYPIST_IMAGE_NAME = '/N/project/SpatialML/LLM/agentic_workflow/CellHarness/docker_repo/CellTypist/reference_mapping_tools_single_cells_celltypist-latest.sif'
PANHUMANPY_IMAGE_NAME = '/N/project/SpatialML/LLM/agentic_workflow/CellHarness/docker_repo/panhumanpy/reference_mapping_tools_single_cells_panhumanpy-latest.sif'

# Containers running at once: one per CPU this process may use, at most 16 (more than the
# CPUs only splits them, and far more makes API calls time out). Then the time limit for each run.
MAX_CONCURRENT_CONTAINERS = min(getattr(os, 'process_cpu_count', os.cpu_count)() or 1, 16)
CONTAINER_TIMEOUT_SECONDS = 7200
