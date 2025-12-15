import cv2
from ultralytics import YOLO
import streamlit as st
import time
import datetime
import numpy as np
import tempfile


st.title('Yolo8 + Streamlit + Opencv')

st.sidebar.header('Menu')
model_name = st.sidebar.selectbox('Выберите модель Yolo', ['yolov8n.pt', 'tolov11n.pt'])
conf_value = st.sidebar.slider('Точность: ', 0.10, 0.95, 0.05)
type_button = st.sidebar.radio('Режим работы: ', ['Фото', 'Видео', 'Камера'])
start_button = st.sidebar.button('Запустить')

model = YOLO(model_name)
all_classes = list(model.names.values())

select_classes = st.sidebar.multiselect('Выберите классы для детекции',
                                        all_classes, default=['person', 'airplane'])

st.sidebar.info(f'Выбрано классов: {len(select_classes)}')

def check_frame(frame):
    result = model(frame, stream=True, conf=conf_value, verbose=False)
    counts = {}

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf[0]), 2)

            counts[label] = counts.get(label, 0) + 1

            if label not in select_classes:
                continue
            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}, {conf*100}%', (x, y -10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    return frame, counts


if type_button == 'Фото':
    image_file = st.file_uploader('Загрузите изображение', type=['jpg', 'jpeg', 'png'])
    if image_file and start_button:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_class, counts = check_frame(frame)
        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption='Результат Yolo model', use_container_width=True)
        st.write(f'Обнаружено обьектов: {sum(counts.values())}')
        st.json(counts)

elif type_button == 'Видео':
    video_file = st.file_uploader('Загрузите видео', type=['mp4'])
    if video_file and start_button:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(video_file.read())
        cap = cv2.VideoCapture(temp_file.name)

        check_video = st.empty()
        total_counts = {}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_class, counts = check_frame(frame)
            frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
            check_video.image(frame_rgb)

            for k, v in counts.items():
                total_counts[k] = total_counts.get(k, 0) + v

        cap.release()
        st.write(f'Всего обьектов найдено: {sum(total_counts.values())}')
        st.json(total_counts)
elif type_button == 'Камера':
    cap = cv2.VideoCapture(0)
    start_fps = 0
    check_video = st.empty()
    info_video = st.empty()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning('Камера недоступно')
            break
        frame_class, counts = check_frame(frame)
        enf_fps = time.time()
        fps = 1 / (enf_fps - start_fps) if start_fps != 0 else 0
        start_fps = enf_fps

        cv2.putText(frame, f'FPS: {fps}', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f'Count: {sum(counts.values())}', (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (127, 50, 25), 2)

        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)

        check_video.image(frame_rgb)

        info_video = st.empty()
        info_video.markdown(
            f"""FPS: {fps:.2f}, 
            Обьекты: {sum(counts.values())},
            Классы: {','.join([f'{k}, {v}' for k, v in counts.items()])}"""
        )

    cap.release()

else:
    st.info('Выберите режим, классы и нажмите запустить ')