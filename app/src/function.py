from argparse import ArgumentParser, Namespace
import logging
from pathlib import Path
from typing import Tuple, List, Optional

import cv2
from ultralytics import YOLO
import pandas as pd

from config import ProjectStatus, OUTPUT_DIR, CURRENT_STATUS, VIDEO_DIR, CACHE_DIR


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
    if any(not isinstance(x, int) or x < 0 for x in roi[:2]) or any(not isinstance(x, int) or x <= 0 for x in roi[2:]):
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

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_size = (width, height)

    output_video_path = OUTPUT_DIR / "output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, frame_size)

    if not out.isOpened():
        logger.error("Не удалось инициализировать VideoWriter.")
        capture.release()
        return None, None, (0, 0)

    logger.info(
        f"Видеоинициализация успешна: {width}x{height}@{fps:.1f}fps → {output_video_path}"
    )
    return capture, out, frame_size

# Analyzing
def detect_people(frame, model) -> List[Tuple[int, int, int, int]]:
    """
    Детектирует людей на кадре.

    :param frame: Кадр видео.
    :param model: YOLO модель.
    :return: Список bounding box'ов (x, y, w, h).
    """
    try:
        results = model(frame, verbose=False)
        people_boxes = []
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls == 0:  # 'person'
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w, h = x2 - x1, y2 - y1
                    people_boxes.append((x1, y1, w, h))
        return people_boxes
    except Exception as e:
        logger.warning(f"Ошибка детекции: {e}")
        return []

def is_interacting(
    person_bbox: Tuple[int, int, int, int],
    track_data: dict,
    roi: Tuple[int, int, int, int],
    min_duration: float = 1.0,
    max_speed: float = 0.6,
    min_still_frames: int = 15
) -> bool:
    """
    Определяет, действительно ли человек взаимодействует со столом.

    :param person_bbox: Bounding box человека (x, y, w, h)
    :param track_data: Данные трекера: speed, frame_count_in_roi, angle_to_center
    :param roi: Область интереса (x, y, w, h)
    :param min_duration: Минимальное время в ROI (сек)
    :param max_speed: Макс. скорость для "взаимодействия" (усл. ед/кадр)
    :param min_still_frames: Мин. кол-во кадров внутри ROI
    :return: True, если идёт взаимодействие
    """
    # 1. Человек должен быть в ROI
    if not is_person_in_roi(person_bbox, roi):
        return False

    # 2. Должен находиться в ROI достаточно долго
    if track_data.get("frame_count_in_roi", 0) < min_still_frames:
        return False

    # 3. Низкая скорость — не проход мимо
    if track_data.get("speed", 999) > max_speed:
        return False

    # 4. Направление движения — к центру ROI
    angle = track_data.get("angle_to_center", 90)
    if abs(angle) > 45:  # больше 45° — не "обращён" к столу
        return False

    return True


def is_table_occupied(
    people_boxes: List[Tuple[int, int, int, int]],
    table_roi: Tuple[int, int, int, int],
    tracks: List[dict]
) -> bool:
    """
    Проверяет, занят ли стол.

    :param people_boxes: Список bounding box'ов людей
    :param table_roi: ROI стола
    :param tracks: Список треков (по индексу соответствуют boxes)
    :return: True, если идёт взаимодействие
    """
    for bbox, track in zip(people_boxes, tracks):
        if is_interacting(bbox, track, table_roi):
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
    Логирует событие при изменении статуса.

    :return: (новый last_status, новое last_empty_time, событие для записи или None)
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
    Рисует аннотации на кадре.
    """
    # Люди
    for x, y, w, h in people_boxes:
        x2, y2 = x + w, y + h
        cv2.rectangle(frame, (x, y), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame, "Person", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

    # ROI стола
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
    Сохраняет отчёт и события.
    """
    # Отчёт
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

    # События
    csv_path = OUTPUT_DIR / "events.csv"
    try:
        events_df.to_csv(csv_path, index=False)
        logger.info(f"События сохранены: {csv_path}")
    except Exception as e:
        logger.error(f"Ошибка при сохранении CSV: {e}")


def parse_args() -> Namespace:
    """
    Парсит аргументы командной строки для запуска анализа видео.

    Поддерживаемые опции:
    - --video-path: путь к видеофайлу (опционально, по умолчанию 'data/videos/vid.mp4')
    - --interactive: включает интерактивный режим (ручной выбор ROI через окно и ввод с клавиатуры)
                      по умолчанию отключено (подходит для headless-режима)

    :return: Объект с атрибутами video_path (Path) и interactive (bool).
    :rtype: Namespace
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

    if args.roi is None or check_valid_roi(args.roi) is False:
        args.roi = (100, 100, 100, 100)

    return args
