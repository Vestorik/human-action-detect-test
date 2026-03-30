from math import sqrt
from argparse import ArgumentParser, Namespace
import logging
from pathlib import Path
from typing import Tuple, List, Optional

import cv2
from ultralytics import YOLO
import numpy as np
import pandas as pd

from config import (
    ProjectStatus,
    OUTPUT_DIR,
    CURRENT_STATUS,
    VIDEO_DIR,
    CACHE_DIR,
    PersonTrack,
)
from ultralytics.trackers import BYTETracker


logger = logging.getLogger(__name__)


def get_model(model_name: str = "yolov8n.pt") -> YOLO:
    """
    Загружает модель YOLO из кэша (память или диск), при необходимости сохраняет локально.

    Сначала проверяет, есть ли модель в памяти. Если нет — ищет в `app/cache/`.
    Если и там нет — загружает из интернета и сохраняет в `app/cache/` для будущих запусков.

    :param model_name: Название модели, например 'yolov8n.pt'
    :return: Готовый объект YOLO
    """

    model_path = CACHE_DIR / model_name

    # 2. Проверка на диске (в cache/)
    if model_path.exists():
        logger.info(f"Загрузка модели из кэша: {model_path}")
        try:
            model = YOLO(str(model_path))
            logger.info(f"Модель '{model_name}' успешно загружена из {CACHE_DIR}.")
            return model
        except Exception as e:
            logger.warning(f"Не удалось загрузить модель из кэша {model_path}: {e}")

    # 3. Модель не найдена — загружаем из интернета и сохраняем
    logger.info(f"Модель '{model_name}' не найдена в кэше. Загрузка из интернета...")
    try:
        model = YOLO(model_name)  # Загрузка из Ultralytics Hub
        source_path = Path.home() / ".cache" / "torch" / "ultralytics" / model_name
        if not source_path.exists():
            logger.warning(
                f"Источник модели не найден в {source_path}, возможно, она уже встроена."
            )
        else:
            logger.info(f"Сохранение модели в {model_path} для будущих запусков.")
            model.save(str(model_path))  # Сохраняем .pt файл
    except Exception as e:
        logger.error(f"Ошибка загрузки модели '{model_name}' из интернета: {e}")
        raise

    return model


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
    # Проверяем, удалось ли открыть видео
    if not cap.isOpened():
        logger.error(f"Не удалось открыть видео: {video_path}")
        raise ValueError(f"Не удалось открыть видео: {video_path}")

    # Захватываем первый кадр видео для выбора ROI
    ret, frame = cap.read()
    cap.release()

    if not ret:
        logger.error(f"Не удалось прочитать кадр из видео: {video_path}")
        raise ValueError(f"Не удалось прочитать кадр из видео: {video_path}")

    # Отображаем кадр и предлагаем выбрать ROI
    try:
        roi: tuple[int, int, int, int] = cv2.selectROI(
            "Select ROI for table",  # Название окна
            frame,                   # Кадр для отображения
            fromCenter=False,        # Начало выделения с угла, а не с центра
            showCrosshair=True)       # Показывать перекрестие для точного выбора # ty:ignore[invalid-assignment] // Sequence[int] ~= tuple[int]
        
        
    except Exception as e:
        logger.error(f"Ошибка выбора ROI: {e}")
        raise

    finally:
        cv2.destroyWindow("Select ROI for table")

    if not check_valid_roi(roi):
        logger.error(f"Выбран некорректный ROI: {roi}.")
        raise ValueError("Выбранный ROI некорректен (размер/положение).")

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
    if any(not isinstance(x, int) or x < 0 for x in roi[:2]) or any(
        not isinstance(x, int) or x <= 0 for x in roi[2:]
    ):
        return False
    return True


def input_roi() -> tuple[int, int, int, int]:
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
            roi: tuple[int, int, int, int] = tuple(
                abs(int(x))
                for x in input("Введите ROI вручную через пробел: x y w h")
                .strip()
                .split()
            )  # ty:ignore[invalid-assignment] // tuple[int, ...] ~= tuple[int, int, int, int ]
            if not roi:
                logger.info("Ввод ROI отменён пользователем.")
                return 100, 100, 100, 100
        except ValueError:
            logger.info(
                "Неправильный формат ROI. Попробуйте снова в виде: x, y, ширина, высота"
            )
            continue

        if check_valid_roi(roi):
            return roi
        else:
            logger.info(
                "Неправильный формат ROI. Попробуйте снова в виде: x, y, ширина, высота"
            )

    logger.warning(
        "Превышено максимальное количество попыток ввода ROI. Используется 100,100,100,100"
    )
    return 100, 100, 100, 100


def get_video_roi(video_path: Path) -> tuple[int, int, int, int]:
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
        roi: tuple[int, int, int, int] = select_table_roi(video_path)
    except Exception as e:
        logger.error("Ошибка выбора ROI: %s, попытка ручного ввода.", e)
        if CURRENT_STATUS is not ProjectStatus.InTesting:
            roi: tuple[int, int, int, int] = input_roi()
        else:
            roi = 100, 100, 100, 100

    return roi


# Paths
def get_video_path(video_path: str | Path) -> Path:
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
    if isinstance(video_path, str):
        video_path = Path(video_path)
    logger.info(f"Обработка видео: {video_path}")

    if not video_path.exists():
        logger.error(f"Видео не найдено: {video_path}")
        raise FileNotFoundError("Видео не найдено")
    return video_path


def initialize_video_io(
    video_path: Path,
) -> Tuple[Optional[cv2.VideoCapture], Optional[cv2.VideoWriter], Tuple[int, int]]:
    """
    Инициализирует захват видео и видеозапись.

    :param video_path: Путь к входному видеофайлу.
    :return: Кортеж (capture, out, frame_size) или (None, None, (0, 0)) при ошибке.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        logger.error(f"Не удалось открыть видео для чтения: {video_path}")
        return None, None, (0, 0)

    # Получение параметров видео
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_size = (width, height)

    output_video_path = OUTPUT_DIR / "output.mp4"
    
    # Выбираем кодек: mp4v, и создаём VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, frame_size)

    # Освобождаем ресурсы VideoCapture
    if not out.isOpened():
        logger.error("Не удалось инициализировать VideoWriter.")
        capture.release()
        return None, None, (0, 0)

    logger.info(
        f"Видеоинициализация успешна: {width}x{height}@{fps:.1f}fps → {output_video_path}"
    )
    return capture, out, frame_size


# Analyzing
def detect_people(
    frame: np.ndarray,
    model: YOLO,
    track_history: dict[int, PersonTrack],
) -> List[Tuple[int, int, int, int]]:
    """
    Детектирует людей на кадре и обновляет историю их перемещений.

    Использует встроенный механизм трекинга YOLO (например, ByteTrack), чтобы отслеживать
    одних и тех же людей между кадрами. Возвращает bounding box'ы обнаруженных людей
    и обновляет информацию о скорости, положении и времени наблюдения.

    :param frame: Входной кадр видео в формате numpy-массива (H, W, C).
    :param model: Загруженная модель YOLO с поддержкой трекинга.
    :param track_history: Словарь для хранения истории треков по ID.
    :return: Список кортежей (x, y, w, h) — координат bbox'ов людей.
    """
    # Запуск модели с включённым трекингом
    results = model.track(
        frame,
        persist=True,           # Сохраняет состояние трекера между кадрами
        verbose=False,          # Отключает вывод в консоль от модели
        tracker="bytetrack.yaml",  # Используем алгоритм ByteTrack для трекинга
        classes=[0],            # Фильтруем только класс "person" (ID=0)
        conf=0.5,               # Порог уверенности: отбрасываем слабые детекции
        imgsz=640,              # Размер входного изображения для модели (оптимизация)              
    )

    # model.track() возвращает список [Results] 
    result = results[0] if isinstance(results, list) else results

    if result.boxes is None or result.boxes.id is None:
        return []

    # Извлекаем данные и переносим с GPU на CPU и в numpy, data содержит: [x1, y1, x2, y2, conf, cls, id]
    data = result.boxes.data.cpu().numpy()

    current_detections = []

    # Обработка каждого обнаруженного человека
    for row in data:
        x1, y1, x2, y2, conf, cls, track_id = map(int, row)
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if track_id not in track_history:
            track_history[track_id] = PersonTrack(
                track_id=track_id,
                last_center=(cx, cy),
                last_time=0.0
            )
            continue # Пропускаем расчёт скорости для первого кадра

        track_obj: PersonTrack = track_history[track_id]

        # Расчёт скорости движения
        if track_obj.last_center:
            dx = cx - track_obj.last_center[0]
            dy = cy - track_obj.last_center[1]
            dist = sqrt(dx**2 + dy**2) # Евклидово расстояние
            speed = dist * 30  # пикс/сек
            track_obj.speed_history.append(speed)

        track_obj.last_center = (cx, cy)
        track_obj.total_frames += 1

        current_detections.append((x1, y1, w, h))

    return current_detections


# def is_table_occupied(
#     people_boxes: List[Tuple[int, int, int, int]],
#     table_roi: Tuple[int, int, int, int],
#     track_history: dict | None = None,
# ) -> bool:
#     """
#     Проверяет, находится ли стол в состоянии "занято" на основе положения людей относительно области интереса (ROI).

#     Функция определяет, пересекается ли хотя бы один человек с заданной областью стола (ROI).
#     Пока хотя бы один человек частично или полностью находится внутри ROI, стол считается занятым.
#     Проверка выполняется через функцию `is_person_in_roi`, которая анализирует пересечение прямоугольников.

#     Аргументы:
#         people_boxes (List[Tuple[int, int, int, int]]): Список bounding box'ов людей в формате (x, y, ширина, высота).
#         table_roi (Tuple[int, int, int, int]): Область интереса (ROI), соответствующая столу, в формате (x, y, ширина, высота).
#         track_history (dict | None, optional): История треков людей. Не используется в текущей реализации,
#             но сохранён для совместимости с расширяемыми версиями логики (например, с учётом скорости или времени пребывания).
#             По умолчанию — None.

#     Возвращает:
#         bool: True, если хотя бы один человек находится в ROI стола (стол занят), иначе False.

#     Примеры:
#         >>> is_table_occupied([(100, 200, 50, 80)], (90, 190, 60, 90))
#         True
#         >>> is_table_occupied([], (0, 0, 100, 100))
#         False
#         >>> is_table_occupied([(300, 400, 30, 60)], (0, 0, 100, 100))
#         False

#     Замечания:
#         Текущая реализация базируется только на геометрическом пересечении.
#         В будущем может быть расширена с учётом длительности пребывания, скорости движения или направления взгляда.
#     """
#     if not track_history or not people_boxes:
#         return False

#     for bbox in people_boxes:
#         x, y, w, h = bbox
#         cx, cy = x + w // 2, y + h // 2
#         in_roi = is_person_in_roi(bbox, table_roi)

#         if in_roi:
#             return True  # пока хотя бы один человек в ROI — считаем занятым

#     return False


def get_intersection_area(bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
    """Возвращает площадь пересечения двух прямоугольников."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    return (x_right - x_left) * (y_bottom - y_top)


def get_track_id_by_bbox(bbox: Tuple[int, int, int, int], track_history: dict[int, PersonTrack]) -> Optional[int]:
    """
    Эвристически находит ID трека, наиболее соответствующего bbox'у.
    Можно улучшить через IoU или ближайший центр.
    """
    x, y, w, h = bbox
    cx, cy = x + w // 2, y + h // 2
    best_id = None
    best_dist = float('inf')

    for track_id, track in track_history.items():
        if track.last_center:
            dist = np.linalg.norm(np.array([cx, cy]) - np.array(track.last_center))
            if dist < best_dist and dist < 100:  # порог по расстоянию
                best_dist = dist
                best_id = track_id

    return best_id

def is_table_occupied(
    people_boxes: List[Tuple[int, int, int, int]],
    table_roi: Tuple[int, int, int, int],
    track_history: dict[int, PersonTrack],
    proximity_threshold: float = 0.5,
    min_duration_frames: int = 15,  # ~0.5 сек при 30 FPS
    min_speed_for_interaction: float = 10.0,  # пикс/сек
) -> bool:
    """
    Определяет, занят ли стол, на основе поведения людей (не просто пересечение).

    Критерии для "занятости":
    1. Человек находится близко к ROI (внутри или рядом).
    2. Он провёл там достаточно времени (устойчивое присутствие).
    3. Его движение замедлилось (признак взаимодействия).

    :param people_boxes: Список bbox'ов людей (x, y, w, h).
    :param table_roi: ROI стола (x, y, w, h).
    :param track_history: История треков (для анализа скорости и времени).
    :param proximity_threshold: Доля bbox'а, которая должна быть в ROI (или рядом).
    :param min_duration_frames: Минимальное количество кадров присутствия.
    :param min_speed_for_interaction: Макс. скорость, при которой человек считается "взаимодействующим".
    :return: True, если стол занят, иначе False.
    """
    tx, ty, tw, th = table_roi
    table_center = np.array([tx + tw // 2, ty + th // 2])
    table_area = tw * th

    for bbox in people_boxes:
        x, y, w, h = bbox
        person_center = np.array([x + w // 2, y + h // 2])
        person_area = w * h

        # 1. Проверка близости: центр человека близко к ROI
        dist_to_center = np.linalg.norm(person_center - table_center)
        max_distance = np.sqrt(table_area) * 0.8  # например, 80% диагонали стола
        if dist_to_center > max_distance:
            continue

        # 2. Пересечение bbox'ов (хотя бы частичное)
        intersection = get_intersection_area(bbox, table_roi)
        overlap_ratio = intersection / min(person_area, table_area)
        if overlap_ratio < 0.1:  # хотя бы 10% пересечения
            continue

        # 3. Получаем ID трека (если есть)
        track_id = get_track_id_by_bbox(bbox, track_history)  # см. реализацию ниже
        if track_id is None:
            continue

        track_obj = track_history[track_id]

        # 4. Проверяем, сколько кадров человек уже в зоне
        if track_obj.total_frames < min_duration_frames:
            continue

        # 5. Проверяем скорость: если быстро движется — не взаимодействует
        avg_speed = np.mean(track_obj.speed_history) if track_obj.speed_history else 0
        if avg_speed > min_speed_for_interaction:
            continue

        # Все условия выполнены → стол занят
        return True

    return False


def log_event_if_changed(
    current_status: str,
    last_status: str,
    current_time: float,
    frame_count: int,
    last_empty_time: float,
) -> Tuple[str, float, Optional[dict], float]:
    """
    Фиксирует событие при изменении статуса занятости стола и возвращает обновлённое состояние.

    Функция проверяет, произошла ли смена статуса:
    - С "пусто" на "занято" — регистрируется подход к столу.
    - С "занято" на "пусто" — регистрируется освобождение стола.

    При переходе "пусто → занято" вычисляется задержка (время с момента последнего освобождения).
    Все события логируются через `logger.info`. Возвращается новое состояние для отслеживания.

    Аргументы:
        current_status (str): Текущий статус стола ("occupied" или "empty").
        last_status (str): Предыдущий статус стола.
        current_time (float): Текущее время в секундах (например, временная метка кадра).
        frame_count (int): Номер текущего кадра — используется для привязки события.
        last_empty_time (float): Время (в секундах), когда стол был последний раз освобождён.

    Возвращает:
        Tuple[str, float, Optional[dict], float]: Кортеж из четырёх элементов:
            - Обновлённый статус (current_status),
            - Обновлённое время последнего освобождения (last_empty_time),
            - Словарь с данными события (если было изменение), иначе None,
            - Интервал времени между освобождением и следующим подходом (в секундах);
              равен 0, если подход произошёл сразу или событие не зафиксировано.

    Пример возвращаемого значения:
        ("occupied", 120.5, {"frame": 2400, "time_sec": 120.5, "event": "approach", "status": "occupied"}, 30.2)

    Логирование:
        - При подходе к столу: выводится задержка после освобождения.
        - При освобождении: фиксируется момент времени.

    Замечания:
        Функция не изменяет внешние переменные — все изменения должны быть обработаны вызывающим кодом.
        Предполагается, что статусы строго "occupied" / "empty", иные значения могут привести к некорректной логике.
    """
    event_data = None
    time_between_empty = 0

    if last_status == "empty" and current_status == "occupied":
        delay = current_time - last_empty_time if last_empty_time > 0 else None
        if delay is not None:
            time_between_empty = delay
            logger.info(f"Подход к столу после задержки {delay:.2f} сек.")

        event_data = {
            "frame": frame_count,
            "time_sec": current_time,
            "event": "approach",
            "status": "occupied",
        }

    elif last_status == "occupied" and current_status == "empty":
        last_empty_time = current_time
        logger.info(f"Стол освобождён в {current_time:.2f} сек.")
        event_data = {
            "frame": frame_count,
            "time_sec": current_time,
            "event": "cleared",
            "status": "empty",
        }

    return current_status, last_empty_time, event_data, time_between_empty


def draw_annotations(
    frame,
    people_boxes: List[Tuple[int, int, int, int]],
    table_roi: Tuple[int, int, int, int],
    current_status: str,
):
    """
    Рисует графические аннотации на кадре: bounding box'ы людей и область интереса (ROI) стола.

    Функция добавляет на изображение:
    - Прямоугольники вокруг обнаруженных людей с подписью "Person".
    - Цветной прямоугольник вокруг ROI стола, цвет зависит от его статуса:
      зелёный — свободен ("empty"), красный — занят ("occupied").
    - Текстовую метку с текущим статусом стола.

    Аргументы:
        frame (numpy.ndarray): Кадр видео, на котором выполняется отрисовка (изменяется по ссылке).
        people_boxes (List[Tuple[int, int, int, int]]): Список bounding box'ов людей в формате (x, y, ширина, высота).
        table_roi (Tuple[int, int, int, int]): Область интереса (ROI) стола в формате (x, y, ширина, высота).
        current_status (str): Текущий статус стола — "empty" или "occupied".

    Возвращает:
        None: Функция изменяет переданный кадр `frame` по ссылке, ничего не возвращая.

    Пример:
        После вызова функции на кадре будут видны прямоугольники и подписи.
        Функция подходит для визуализации результата в реальном времени или записи в выходное видео.

    Замечания:
        Предполагается, что `frame` имеет формат BGR (стандарт OpenCV).
        Координаты считаются целочисленными; при необходимости выполнена их конвертация.
    """
    # Отрисовка bounding box'ов для каждого обнаруженного человека
    for x, y, w, h in people_boxes:
        x2, y2 = x + w, y + h
        cv2.rectangle(frame, (x, y), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame, "Person", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

    # Отрисовка области интереса (ROI) стола
    tx, ty, tw, th = table_roi
    color = (0, 255, 0) if current_status == "empty" else (0, 0, 255)
    cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), color, 3)
    cv2.putText(
        frame,
        f"Table: {current_status}",
        (tx, ty - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )


def save_report(approach_times: List[float], events_df: pd.DataFrame) -> None:
    """
    Сохраняет финальный отчёт и журнал событий на диск.

    Генерирует текстовый отчёт с аналитикой:
    - Среднее время ожидания между уходом и следующим подходом.
    - Общее количество подходов к столу.
    - Список всех задержек.

    Также сохраняет полный журнал событий (подходы и освобождения) в формате CSV.

    Аргументы:
        approach_times (List[float]): Список временных интервалов (в секундах) между освобождением стола и следующим подходом.
        events_df (pd.DataFrame): DataFrame с детализацией всех событий (время, тип события, номер кадра и т.д.).

    Возвращает:
        None: Результат сохраняется в файлы на диске.

    Файлы:
        - Отчёт: `OUTPUT_DIR / "report.txt"`
        - События: `OUTPUT_DIR / "events.csv"`

    Исключения:
        При ошибках записи логируются сообщения уровня ERROR, но исключения не пробрасываются дальше.

    Замечания:
        Кодировка файла отчёта — UTF-8, чтобы корректно отображать кириллицу.
        Индекс не сохраняется в CSV (index=False).
    """
    # Генерация текстового отчёта
    average_delay = sum(approach_times) / len(approach_times) if approach_times else 0.0
    report_path = OUTPUT_DIR / "report.txt"
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Среднее время между уходом и подходом: {average_delay:.2f} сек\n")
            f.write(f"Общее количество подходов: {len(approach_times)}\n")
            f.write(f"Задержки (сек): {approach_times}\n")
        logger.info(f"Отчёт сохранён: {report_path}")
    except Exception as e:
        logger.error(f"Ошибка при сохранении отчёта: {e}")

    # Сохранение журнала событий в CSV
    csv_path = OUTPUT_DIR / "events.csv"
    try:
        events_df.to_csv(csv_path, index=False)
        logger.info(f"События сохранены: {csv_path}")
    except Exception as e:
        logger.error(f"Ошибка при сохранении CSV: {e}")


def parse_args() -> Namespace:
    """
    Парсит аргументы командной строки для настройки запуска анализа видео.

    Поддерживаемые опции:
        --video-path: путь к входному видеофайлу.
        --interactive: включает интерактивный режим выбора ROI (через окно OpenCV и ручной ввод).
        --roi: задаёт ROI вручную в формате "x y w h".

    При отсутствии --video-path используется значение по умолчанию: VIDEO_DIR / "vid.mp4".
    При отсутствии или некорректном --roi используется значение по умолчанию: (100, 100, 100, 100).

    Возвращает:
        argparse.Namespace: Объект с полями:
            video_path (Path): Путь к видеофайлу.
            interactive (bool): Флаг интерактивного режима.
            roi (tuple[int, int, int, int]): Область интереса в формате (x, y, w, h).

    Пример:
        python main.py --video-path data/videos/test.mp4 --interactive --roi 100 200 150 100

    Замечания:
        Функция автоматически проверяет корректность ROI через check_valid_roi.
        Назначение значений по умолчанию происходит после парсинга аргументов.
    """
    parser = ArgumentParser(
        description="Анализ видео для определения времени ожидания у столика."
    )

    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Путь к видеофайлу. По умолчанию: data/videos/vid.mp4",
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Включить интерактивный режим: выбор ROI через OpenCV и ручной ввод. "
        "По умолчанию — автоматический режим (для headless/scheduled запусков).",
    )

    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        help="ROI в формате: x y w h",
    )

    args = parser.parse_args()

    # Установка значения по умолчанию для video_path, если не задано
    if args.video_path is None:
        args.video_path = VIDEO_DIR / "vid.mp4"
        
    # Установка значения по умолчанию для roi, если не задано или некорректно
    if args.roi is None or check_valid_roi(args.roi) is False:
        args.roi = (100, 100, 100, 100)

    return args
