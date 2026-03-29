
from pathlib import Path
from typing import List
from dataclasses import dataclass

import cv2
import pandas as pd
from config import OUTPUT_DIR, VIDEO_DIR, logger
from function import (
    detect_people,
    draw_annotations,
    get_model,
    get_video_path,
    get_video_roi,
    initialize_video_io,
    is_table_occupied,
    log_event_if_changed,
    save_report,
    parse_args
)
from ultralytics.models.yolo.model import YOLO
from ultralytics.trackers import BOTSORT, BYTETracker
from ultralytics.trackers.basetrack import BaseTrack

@dataclass
class TrackHistory:
    """Класс для отслеживания истории движения"""

    frames_in_roi: float = 0
    speed: float  = 0
    angle: float = 0
    
    def __iter__(self):
        return iter((self.frames_in_roi, self.speed, self.angle))

        


def process_video(
    capture: cv2.VideoCapture,
    out: cv2.VideoWriter,
    model: YOLO,
    roi: tuple[int, int, int, int],
) -> tuple[List[dict], List[float]]:
    """Основной цикл"""
    # === Переменные состояния ===
    events_list: List[dict] = []  # Накопление событий
    approach_times: List[float] = []
    last_status = "empty"
    last_empty_time = 0.0
    frame_count = 0

    logger.info("Начало обработки кадров...")
    try:
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break

            frame_count += 1
            current_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0  # Точное время

            # Детекция
            people_boxes = detect_people(frame, model)

            # Статус

            current_status = (
                "occupied" if is_table_occupied(people_boxes, roi, ) else "empty"
            )

            # Логирование
            last_status, last_empty_time, event_data, time_between_empty = (
                log_event_if_changed(
                    current_status,
                    last_status,
                    current_time,
                    frame_count,
                    last_empty_time,
                )
            )
            if time_between_empty:
                approach_times.append(time_between_empty)
            if event_data:
                events_list.append(event_data)

            # Визуализация
            draw_annotations(frame, people_boxes, roi, current_status)

            # Запись
            out.write(frame)

    except Exception as e:
        logger.error(f"Ошибка в цикле обработки: {e}")
    finally:
        capture.release()
        out.release()
        cv2.destroyAllWindows()

    return events_list, approach_times


def main() -> None:
    logger.info("Запуск анализа видео...")

    args = parse_args()
    if not args.video_path:
        video_path = VIDEO_DIR / "vid.mp4"
    else: 
        video_path = Path(args.video_path)

    try:
        video_path = get_video_path(video_path)
        model: YOLO = get_model()
    except FileNotFoundError as e:
        logger.error(e)
        return
    except Exception as e:
        logger.error(f"Ошибка инициализации: {e}")
        return
    
    if args.interactive:
        table_roi: tuple[int, int, int, int] = get_video_roi(video_path)
    else:
        table_roi: tuple[int, int, int, int] = args.roi
    if not table_roi:
        logger.error("Не удалось получить ROI. Завершение.")
        return

    capture_video, out_video, frame_size = initialize_video_io(video_path)
    if not capture_video or not out_video:
        return

    events_list, approach_times = process_video(
        capture_video, out_video, model, table_roi
    )


    events_df = pd.DataFrame(events_list)  # Создаём DataFrame один раз
    save_report(approach_times, events_df)

    average_delay = sum(approach_times) / len(approach_times) if approach_times else 0.0
    print(f"Анализ завершён. Результаты в: {OUTPUT_DIR}")
    print(f"Среднее время задержки: {average_delay:.2f} сек")


if __name__ == "__main__":
    main()
