from pathlib import Path
import logging
from logging.handlers import RotatingFileHandler
from enum import Enum
from collections import deque

from dataclasses import dataclass, field
    
class ProjectStatus(Enum):
    """
    Перечисление возможных статусов проекта.
    Изменяются в зависимости от этапа. 
    """
    InDevelopment = 'dev'
    InTesting = 'test'
    InProduction = 'prod'
    
# Объявление текущего статуса. 
CURRENT_STATUS = ProjectStatus.InDevelopment


# Объявление путей программы. 
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR: Path = BASE_DIR  / "data"
VIDEO_DIR: Path = DATA_DIR / "videos"
OUTPUT_DIR: Path = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR: Path = BASE_DIR / "cache"
OUTPUT_DIR.mkdir(exist_ok=True)



@dataclass
class PersonTrack:
    track_id: int
    frames_in_roi: int = 0
    total_frames: int = 0
    speed_history: deque = field(default_factory=lambda: deque(maxlen=30))
    last_center: tuple =  field(default_factory=tuple)
    entered_roi_time: float| None  = None
    last_time: float | None = None

    def __post_init__(self):
        if self.speed_history is None:
            self.speed_history = []




# Настройка логирования. 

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