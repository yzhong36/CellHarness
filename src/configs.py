# ----------------------------------------------------------------------------
# API access
# ----------------------------------------------------------------------------
API_URL = 'https://reallms.rescloud.iu.edu/direct/v1'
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

# Knowledge model: not used yet
KNOWLEDGE_MODEL_NAME = 'glm-5.3-flash'
KNOWLEDGE_MODEL_REASONING_LEVEL = 'high'

# Decision model (Clef): returns probabilities for yes/no, choice and score questions
DECISION_MODEL_NAME = 'clef'
DECISION_API_URL = 'https://reallms.rescloud.iu.edu/direct/v1/systemone'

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
# Containers
# ----------------------------------------------------------------------------
CONTAINER_RUNTIME = 'apptainer'
CELLTYPIST_IMAGE_NAME = '/N/project/SpatialML/LLM/agentic_workflow/CellHarness/docker_repo/CellTypist/reference_mapping_tools_single_cells_celltypist-latest.sif'
PANHUMANPY_IMAGE_NAME = '/N/project/SpatialML/LLM/agentic_workflow/CellHarness/docker_repo/panhumanpy/reference_mapping_tools_single_cells_panhumanpy-latest.sif'

# Containers running at once, and the time limit for each run
MAX_CONCURRENT_CONTAINERS = 4
CONTAINER_TIMEOUT_SECONDS = 7200
