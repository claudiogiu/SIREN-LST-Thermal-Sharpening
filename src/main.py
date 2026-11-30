import logging

from src.config.constants import LOG_LEVEL
from src.pipeline.orchestrator import StudyOrchestrator

logging.basicConfig(
    level=LOG_LEVEL or logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

if __name__ == "__main__":
    StudyOrchestrator().run()
