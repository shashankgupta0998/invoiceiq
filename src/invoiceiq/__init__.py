"""InvoiceIQ - AP automation with a human in the loop."""
import os

# torch and xgboost wheels each ship their own libomp on macOS; two OpenMP runtimes with
# thread pools in one process segfault. One OpenMP thread per runtime avoids it (models are
# small; measured latency in evals/results already reflects this setting).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
