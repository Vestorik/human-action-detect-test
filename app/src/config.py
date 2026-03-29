from pathlib import Path
import logging
from logging.handlers import RotatingFileHandler

BASE_DIR = Path(__file__).resolve().parents[1]

# Logging

LOG_DIR = BASE_DIR / "log"
LOG_DIR.mkdir(exist_ok=True)
log_path = LOG_DIR /"app.log"

loghandler: RotatingFileHandler = RotatingFileHandler(
    filename=str(log_path),
    maxBytes=10 * 1024 * 1024,  # 10 МБ
    backupCount=5,
    encoding="utf-8",
)

loghandler.setFormatter(
    logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s - %(filename)s - %(funcName)s - %(lineno)d"
    )
)

# Настраиваем корневой логгер
logging.getLogger().setLevel(logging.DEBUG)
logging.getLogger().addHandler(loghandler)

logger = logging.getLogger(__name__)