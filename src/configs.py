API_URL='https://reallms.rescloud.iu.edu/direct/v1'
API_KEY='***REMOVED***'
API_TRACE_KEY='***REMOVED***'

MAX_CONCURRENT_REQUESTS=4

BASE_MODEL_NAME='qwen3.8-27b'
BASE_MODEL_REASONING_LEVEL='high'

KNOWLEDGE_MODEL_NAME='glm-5.3-flash'
KNOWLEDGE_MODEL_REASONING_LEVEL='high'

ORCHESTRATION_MODEL_NAME='qwen3.8-27b'
ORCHESTRATION_MODEL_REASONING_LEVEL='high'

CONTAINER_RUNTIME='apptainer'
CELLTYPIST_IMAGE_NAME='/N/project/SpatialML/LLM/agentic_workflow/CellHarness/docker_repo/CellTypist/reference_mapping_tools_single_cells_celltypist-latest.sif'
PANHUMANPY_IMAGE_NAME='/N/project/SpatialML/LLM/agentic_workflow/CellHarness/docker_repo/panhumanpy/reference_mapping_tools_single_cells_panhumanpy-latest.sif'
