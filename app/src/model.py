import logging
from ultralytics import YOLO
import cv2
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)




def get_model() -> YOLO:
    """
    Загружает предобученную модель YOLOv8n для детекции людей.

    Модель загружается из локального файла 'yolov8n.pt'. В случае успеха,
    возвращается объект модели YOLO. При ошибке инициализации — выбрасывается исключение,
    а ошибка регистрируется в логах.

    :return: Объект модели YOLO, готовый к использованию для детекции.
    :rtype: YOLO
    :raises RuntimeError: Если не удалось загрузить модель.
    """
    # Инициализация модели YOLOv8n для детекции людей
    try:
        model = YOLO("yolov8n.pt")  # Загружаем предобученную модель
        logger.info("YOLOv8n модель загружена успешно.")
        return model
    except Exception as e:
        logger.error(f"Ошибка загрузки модели YOLO: {e}")
        raise


#  ROI
def select_table_roi(video_path: Path) -> Tuple[int, int, int, int]:
    """
    Открывает видео и позволяет пользователю вручную выбрать область интереса (ROI) для столика.

    Функция читает первый кадр видео и открывает окно OpenCV для выбора прямоугольной области.
    Пользователь с помощью мыши выделяет ROI. После выбора окно автоматически закрывается.

    :param video_path: Путь к видеофайлу, из которого будет взят кадр для выбора ROI.
    :type video_path: Path
    :return: Кортеж из четырёх целых чисел (x, y, ширина, высота), задающий выбранную область.
    :rtype: Tuple[int, int, int, int]
    :raises ValueError: Если не удалось открыть видео или прочитать кадр.
    :raises Exception: Если произошла ошибка при выборе ROI через интерфейс OpenCV.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Не удалось открыть видео: {video_path}")
        raise ValueError(f"Не удалось открыть видео: {video_path}")

    ret, frame = cap.read()
    cap.release()

    if not ret:
        logger.error(f"Не удалось прочитать кадр из видео: {video_path}")
        raise ValueError(f"Не удалось прочитать кадр из видео: {video_path}")

    # Отображаем кадр и предлагаем выбрать ROI
    try:
        roi: tuple[int, int, int, int] = cv2.selectROI(
        "Select ROI for table", frame, fromCenter=False, showCrosshair=True
    )  # ty:ignore[invalid-assignment] // Sequence[int] ~= tuple[int]
    except Exception as e:
        logger.error(f"Ошибка выбора ROI: {e}")
        raise
    
    finally:
        cv2.destroyWindow("Select ROI for table")

    logger.info(f"Выбран ROI для столика: {roi}")
    return roi  # (x, y, w, h)

def is_person_in_roi(
    person_bbox: Tuple[int, int, int, int], table_roi: Tuple[int, int, int, int]
) -> bool:
    """
    Проверяет, пересекается ли bounding box человека с заданной областью столика (ROI).

    Используется алгоритм проверки пересечения двух прямоугольников.
    Координаты передаются в формате (x, y, ширина, высота).

    :param person_bbox: Границы человека в виде (x, y, ширина, высота).
    :type person_bbox: Tuple[int, int, int, int]
    :param table_roi: Область интереса (столик) в виде (x, y, ширина, высота).
    :type table_roi: Tuple[int, int, int, int]
    :return: True, если человек частично или полностью находится в ROI, иначе False.
    :rtype: bool
    """
    px1, py1, pw, ph = person_bbox
    tx, ty, tw, th = table_roi

    px2, py2 = px1 + pw, py1 + ph
    tx2, ty2 = tx + tw, ty + th

    # Проверяем пересечение прямоугольников
    return not (px2 < tx or px1 > tx2 or py2 < ty or py1 > ty2)

def check_valid_roi(roi: tuple[int, ...]) -> bool:
    """
    Проверяет корректность заданной области интереса (ROI).

    ROI считается корректным, если:
    - Состоит ровно из 4 элементов.
    - Все элементы — целые положительные числа.

    :param roi: Область интереса в виде кортежа целых чисел.
    :type roi: tuple[int, ...]
    :return: True, если ROI корректен, иначе False.
    :rtype: bool
    """
    if len(roi) != 4:
        return False
    if any(not isinstance(x, int) or x < 0 for x in roi):
        return False
    return True

def input_roi() -> tuple[int, ...]:
    """
    Предоставляет пользователю возможность ввести ROI вручную через консоль.

    Пользователь может ввести 4 целых числа (x, y, ширина, высота) через пробел.
    Даётся до 5 попыток. При неверном формате выводится сообщение об ошибке.
    Если все попытки исчерпаны — возвращается значение по умолчанию.

    :return: Кортеж из 4 целых чисел, представляющих ROI.
    :rtype: tuple[int, ...]
    """
    for i in range(5):
        
        try:
            roi: tuple[int, ...] = tuple(abs(int(x)) for x in input("Введите ROI вручную через пробел: ").strip().split())
        except ValueError:
            logger.info("Неправильный формат ROI. Попробуйте снова в виде: x, y, ширина, высота")
            continue
        
        if check_valid_roi(roi):
            return roi
        else:
            logger.info("Неправильный формат ROI. Попробуйте снова в виде: x, y, ширина, высота")
            
    logger.warning("Превышено максимальное количество попыток ввода ROI. Используется 100,100,100,100")
    return 100,100,100,100
    
def get_video_roi(video_path: Path) -> tuple[int, ...]:
    """
    Получает ROI для видео, сначала пытаясь выбрать его графически, затем — вручную.

    Если графический выбор ROI завершился ошибкой, функция предлагает ввести ROI вручную.
    При превышении попыток ввода используется значение по умолчанию.

    :param video_path: Путь к видеофайлу, на основе которого выбирается ROI.
    :type video_path: Path
    :return: Кортеж из 4 целых чисел (x, y, ширина, высота), представляющий ROI.
    :rtype: tuple[int, ...]
    """
    try:
        roi: tuple[int, ...] = select_table_roi(video_path)
    except Exception as e:
        logger.error("Ошибка выбора ROI: %s, попытка ручного ввода.", e)
        
        roi = input_roi()
            
    return roi   
    
    
    
# Paths
def get_vidio_path(video_path: str | Path, video_name: str) -> Path:
    """
    Формирует полный путь к видеофайлу и проверяет его существование.

    :param video_path: Директория, в которой находится видео.
    :type video_path: str or Path
    :param video_name: Имя видеофайла.
    :type video_name: str
    :return: Полный путь к видеофайлу.
    :rtype: Path
    :raises FileNotFoundError: Если файл не найден по указанному пути.
    """
    video_path: Path = Path(video_path) /  video_name
    logger.info(f"Обработка видео: {video_path}")
    
    if not video_path.exists():
        logger.error(f"Видео не найдено: {video_path}")
        raise FileNotFoundError("Видео не найдено")
    return video_path

