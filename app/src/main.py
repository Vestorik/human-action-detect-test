from typing import Tuple, List, Optional
from pathlib import Path
import cv2
import pandas as pd
from model import is_person_in_roi, get_vidio_path, get_video_roi, get_model
from config import BASE_DIR, logger


# Пути
DATA_DIR: Path = BASE_DIR  / "data"
VIDEO_DIR: Path = DATA_DIR / "videos"
OUTPUT_DIR: Path = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def initialize_video_io(
    video_path: Path
) -> Tuple[Optional[cv2.VideoCapture], Optional[cv2.VideoWriter], float, Tuple[int, int]]:
    """
    Инициализирует захват видео и видеозапись.

    :param video_path: Путь к входному видеофайлу.
    :type video_path: Path
    :return: Кортеж (capture, out, fps, frame_size) или (None, None, 0.0, (0, 0)) при ошибке.
    :rtype: Tuple[Optional[cv2.VideoCapture], Optional[cv2.VideoWriter], float, Tuple[int, int]]
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        logger.error(f"Не удалось открыть видео для чтения: {video_path}")
        return None, None, 0.0, (0, 0)

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_size = (width, height)

    output_video_path = OUTPUT_DIR / "output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, frame_size)

    if not out.isOpened():
        logger.error("Не удалось инициализировать VideoWriter.")
        capture.release()
        return None, None, 0.0, (0, 0)

    logger.info(f"Видеоинициализация успешна: {width}x{height}@{fps}fps → {output_video_path}")
    return capture, out, fps, frame_size


def detect_people(frame, model) -> List[Tuple[int, int, int, int]]:
    """
    Детектирует людей на кадре с помощью YOLO модели.

    :param frame: Кадр видео (numpy array).
    :param model: Загруженная модель YOLO.
    :return: Список bounding box'ов людей в формате (x, y, w, h).
    :rtype: List[Tuple[int, int, int, int]]
    """
    try:
        results = model(frame, verbose=False)
        people_boxes = []
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls == 0:  # 'person' в COCO
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w, h = x2 - x1, y2 - y1
                    people_boxes.append((x1, y1, w, h))
        return people_boxes
    except Exception as e:
        logger.warning(f"Ошибка при детекции людей: {e}")
        return []


def update_table_status(
    people_boxes: List[Tuple[int, int, int, int]],
    table_roi: Tuple[int, int, int, int]
) -> str:
    """
    Определяет статус столика на основе положения людей.

    :param people_boxes: Список bounding box'ов людей.
    :param table_roi: Область интереса столика (x, y, w, h).
    :return: "occupied" если человек в ROI, иначе "empty".
    :rtype: str
    """
    person_in_roi = any(is_person_in_roi(pb, table_roi) for pb in people_boxes)
    return "occupied" if person_in_roi else "empty"


def handle_event_logging(
    current_status: str,
    last_status: str,
    current_time: float,
    events_df: pd.DataFrame,
    approach_times: List[float],
    last_empty_time: float
) -> Tuple[pd.DataFrame, List[float], float, str]:
    """
    Обрабатывает переходы статусов и логирует события.

    :param current_status: Текущий статус ("occupied" / "empty").
    :param last_status: Предыдущий статус.
    :param current_time: Время текущего кадра в секундах.
    :param events_df: DataFrame для хранения событий.
    :param approach_times: Список времён задержки между уходом и подходом.
    :param last_empty_time: Время последнего освобождения стола.
    :return: Обновлённые (events_df, approach_times, last_empty_time, event).
    """
    event = ""
    new_empty_time = last_empty_time

    if last_status == "empty" and current_status == "occupied":
        event = "approach"
        if last_empty_time > 0:
            delay = current_time - last_empty_time
            approach_times.append(delay)
            logger.info(f"Подход к столу после задержки {delay:.2f} сек.")
    elif last_status == "occupied" and current_status == "empty":
        event = "cleared"
        new_empty_time = current_time
        logger.info(f"Стол освобожден в {current_time:.2f} сек.")

    if event:
        new_event = pd.DataFrame(
            [{"frame": len(events_df) + 1, "time_sec": current_time, "event": event, "status": current_status}]
        )
        events_df = pd.concat([events_df, new_event], ignore_index=True)

    return events_df, approach_times, new_empty_time, event


def draw_annotations(
    frame,
    people_boxes: List[Tuple[int, int, int, int]],
    table_roi: Tuple[int, int, int, int],
    current_status: str
):
    """
    Рисует аннотации на кадре: bounding box'ы людей и ROI столика.

    :param frame: Кадр для отрисовки.
    :param people_boxes: Список bounding box'ов людей.
    :param table_roi: ROI столика (x, y, w, h).
    :param current_status: Текущий статус столика.
    """
    # Рисуем людей
    for (x, y, w, h) in people_boxes:
        x2, y2 = x + w, y + h
        cv2.rectangle(frame, (x, y), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, "Person", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Рисуем ROI столика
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
        2
    )


def write_final_report(approach_times: List[float]) -> None:
    """
    Сохраняет текстовый отчёт о результатах анализа.

    :param approach_times: Список времён задержки между посещениями.
    """
    average_delay = sum(approach_times) / len(approach_times) if approach_times else 0.0
    report_path = OUTPUT_DIR / "report.txt"
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Среднее время между уходом гостя и подходом следующего человека: {average_delay:.2f} секунд\n")
            f.write(f"Общее количество подходов: {len(approach_times)}\n")
            f.write(f"Подробные задержки (сек): {approach_times}\n")
        logger.info(f"Отчёт сохранён: {report_path}")
    except Exception as e:
        logger.error(f"Не удалось сохранить отчёт: {e}")


def save_events(events_df: pd.DataFrame) -> None:
    """
    Сохраняет DataFrame событий в CSV.

    :param events_df: DataFrame с событиями.
    """
    csv_path = OUTPUT_DIR / "events.csv"
    try:
        events_df.to_csv(csv_path, index=False)
        logger.info(f"События сохранены: {csv_path}")
    except Exception as e:
        logger.error(f"Ошибка при сохранении CSV: {e}")

    
def main():

    try:
        video_path = get_vidio_path(VIDEO_DIR, 'vid.mp4')
        model = get_model()
    except FileNotFoundError as e:
        logger.error(e)
        return
    
    # Выбор ROI для столика
    table_roi = tx, ty, tw, th = get_video_roi(video_path)
    
    # Инициализация видео
    capture, out, fps, frame_size = initialize_video_io(video_path)
    if not capture or not out:
        return
    
     # Инициализация данных
    events_df = pd.DataFrame(columns=["frame", "time_sec", "event", "status"])
    approach_times = []
    last_status = "empty"
    last_empty_time = 0.0
    frame_count = 0

    logger.info("Начало обработки видео...")

    try:
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break

            frame_count += 1
            current_time = frame_count / fps

            # Детекция людей
            people_boxes = detect_people(frame, model)

            # Определение статуса столика
            current_status = update_table_status(people_boxes, table_roi)

            # Логирование событий
            events_df, approach_times, last_empty_time, _ = handle_event_logging(
                current_status, last_status, current_time, events_df, approach_times, last_empty_time
            )

            # Обновление статуса
            last_status = current_status

            # Отрисовка аннотаций
            draw_annotations(frame, people_boxes, table_roi, current_status)

            # Запись кадра
            out.write(frame)

    except Exception as e:
        logger.error(f"Ошибка в процессе обработки видео: {e}")
    finally:
        # Освобождение ресурсов
        capture.release()
        out.release()
        cv2.destroyAllWindows()

    # Финализация
    average_delay = sum(approach_times) / len(approach_times) if approach_times else 0.0
    logger.info(f"Обработка завершена. Среднее время задержки: {average_delay:.2f} сек.")

    write_final_report(approach_times)
    save_events(events_df)
    
if __name__ == "__main__":
    main()
    

