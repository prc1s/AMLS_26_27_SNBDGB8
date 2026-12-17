import logging, os
from datetime import datetime
from pathlib import Path


def setup_logging(name, level=logging.INFO):
    # logger configuration setup
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    handlers = [logging.StreamHandler(), logging.FileHandler(Path(f"logs/{name}_{timestamp}.log"))]

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True
    )