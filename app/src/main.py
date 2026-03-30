from pathlib import Path
from typing import List


import cv2
import pandas as pd
from config import OUTPUT_DIR, VIDEO_DIR, logger, PersonTrack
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
    parse_args,
)
from ultralytics.models.yolo.model import YOLO



        
def process_video(
    capture: cv2.VideoCapture,
    out: cv2.VideoWriter,
    model: YOLO,
    roi: tuple[int, int, int, int],
) -> tuple[List[dict], List[float]]:
    """
    Основной цикл обработки видео: детекция, трекинг, анализ статуса стола и визуализация.

    Функция по кадрам читает видео, выполняет:
    - Детекцию и трекинг людей с помощью модели YOLO.
    - Определение занятости стола на основе пересечения bounding box'ов с ROI.
    - Регистрацию событий (подход/освобождение) и расчёт времени ожидания.
    - Отрисовку аннотаций на кадре и запись результата в выходной видеофайл.

    Аргументы:
        capture (cv2.VideoCapture): Объект для чтения входного видео.
        out (cv2.VideoWriter): Объект для записи обработанного видео.
        model (YOLO): Загруженная модель YOLO с поддержкой трекинга.
        roi (tuple[int, int, int, int]): Область интереса (x, y, ширина, высота), соответствующая столу.

    Возвращает:
        tuple[List[dict], List[float]]: Кортеж из двух элементов:
            - Список словарей с событиями (подходы и освобождения), каждый содержит:
              номер кадра, время, тип события и статус.
            - Список временных интервалов (в секундах) между освобождением стола и следующим подходом.

    Исключения:
        При возникновении ошибки в цикле обработки (например, сбой модели или видеозаписи)
        ошибка логируется, но не пробрасывается дальше. Видео и захват корректно закрываются.

    Гарантии:
        - Ресурсы `capture` и `out` освобождаются в блоке `finally`.
        - Все окна OpenCV закрываются при завершении.
        - Обработка прерывается корректно при конце видео или ошибке.

    Пример содержания возвращаемого значения:
        (
            [
                {"frame": 100, "time_sec": 5.0, "event": "approach", "status": "occupied"},
                {"frame": 240, "time_sec": 12.0, "event": "cleared", "status": "empty"},
                ...
            ],
            [7.2, 15.5, 3.8, ...]  # задержки перед подходом
        )
    """
    
    # Переменные состояния 
    events_list: List[dict] = []           # Накопленные события (подходы и освобождения)
    approach_times: List[float] = []       # Временные интервалы между уходом и подходом
    last_status = "empty"                  # Предыдущий статус стола
    last_empty_time = 0.0                  # Время последнего освобождения стола (в секундах)
    frame_count = 0                        # Счётчик обработанных кадров
    

    track_history: dict[int, PersonTrack] = {}


    logger.info("Начало обработки кадров...")
    try:
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break # Конец видео


            frame_count += 1
            # Точное время текущего кадра в секундах
            current_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            # Этап 1: Детекция и трекинг людей на кадре
            people_boxes = detect_people(frame, model, track_history)

            # Этап 2: Определение текущего статуса стола
            current_status = (
                "occupied" if is_table_occupied(people_boxes, roi, track_history) else "empty"
            )

            # Проверка изменения статуса и логирование событий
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

            # Отрисовка аннотаций (bbox, ROI, статус)
            draw_annotations(frame, people_boxes, roi, current_status)

            # Запись аннотированного кадра в выходной файл
            out.write(frame)

    except Exception as e:
        logger.error(f"Ошибка в цикле обработки: {e}")
    finally:
        # Гарантированное освобождение ресурсов
        capture.release()
        out.release()
        cv2.destroyAllWindows()

    return events_list, approach_times


def main() -> None:
    """
    Основная точка входа в приложение для анализа видео и оценки времени ожидания у стола.

    Выполняет следующие шаги:
    1. Парсинг аргументов командной строки.
    2. Загрузку видеофайла и проверку его доступности.
    3. Загрузку модели YOLO для детекции людей.
    4. Получение области интереса (ROI) для стола — либо в интерактивном режиме, либо из аргументов.
    5. Инициализацию видеозахвата и видеозаписи.
    6. Обработку видео по кадрам с детекцией, трекингом и анализом статуса стола.
    7. Сохранение отчёта и журнала событий на диск.
    8. Вывод итоговой статистики в консоль.

    Побочные эффекты:
        - Чтение видеофайла.
        - Загрузка модели (локально или из интернета).
        - Создание выходного видео с аннотациями.
        - Генерация текстового отчёта и CSV-файла событий.
        - Вывод информации в консоль.

    Логирование:
        Все ключевые этапы логируются через `logger`, включая ошибки инициализации, обработки и сохранения.

    Обработка ошибок:
        - При отсутствии видео или невозможности его открыть — выводится ошибка, выполнение завершается.
        - При ошибках загрузки модели или инициализации видео — приложение корректно завершается без падения.
        - Все исключения перехватываются, логируются, не приводят к аварийному завершению.

    Пример использования:
        python main.py --video-path data/videos/test.mp4 --interactive
        python main.py --roi 100 200 150 100

    Требования:
        - Видеофайл должен существовать.
        - Модель должна быть доступна в кэше или в сети.
        - Директория `OUTPUT_DIR` должна быть доступна для записи.

    Возвращает:
        None: Функция ничего не возвращает, но создаёт выходные файлы и выводит результаты в консоль.
    """
    logger.info("Запуск анализа видео...")
    
    # Парсинг аргументов командной строки
    args = parse_args()
    
    # Определение пути к видео: из аргументов или значение по умолчанию
    if not args.video_path:
        video_path = VIDEO_DIR / "vid.mp4"
    else: 
        video_path = Path(args.video_path)

    try:
        # Проверка существования видеофайла
        video_path = get_video_path(video_path)
        # Загрузка модели YOLO
        model: YOLO = get_model()
    except FileNotFoundError as e:
        logger.error(e)
        return
    except Exception as e:
        logger.error(f"Ошибка инициализации: {e}")
        return
    
    
    # Получение ROI: интерактивно или из аргументов
    if args.interactive:
        table_roi: tuple[int, int, int, int] = get_video_roi(video_path)
    else:
        table_roi: tuple[int, int, int, int] = args.roi
        
        
    # Проверка корректности ROI
    if not table_roi:
        logger.error("Не удалось получить ROI. Завершение.")
        return

    # Инициализация видеовхода и выхода
    capture_video, out_video, frame_size = initialize_video_io(video_path)
    if not capture_video or not out_video:
        return
    
    
    # Основной цикл обработки видео
    events_list, approach_times = process_video(
        capture_video, out_video, model, table_roi
    )

    # Формирование и сохранение отчёта
    events_df = pd.DataFrame(events_list)  
    save_report(approach_times, events_df)

    # Расчёт и вывод итоговой статистики
    average_delay = sum(approach_times) / len(approach_times) if approach_times else 0.0
    print(f"Анализ завершён. Результаты в: {OUTPUT_DIR}")
    print(f"Среднее время задержки: {average_delay:.2f} сек")


if __name__ == "__main__":
    main()
