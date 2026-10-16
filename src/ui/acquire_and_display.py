from queue import Queue
import queue
import os
import sys
import threading
from datetime import datetime

from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtWidgets import QApplication, QLabel, QHBoxLayout, QVBoxLayout, QPushButton, QWidget
from PyQt6.QtGui import QPainter
import numpy as np
import cv2
import pyqtgraph as pg

from core.config import AppConfigManager
from utils.image_processing import normalize, OptimizedConvolution, phase_shift, build_bicubic_kernel


class VideoThread(QThread):
    error_signal = pyqtSignal(str)

    def __init__(self, camera_impl):
        super().__init__()
        self._run_flag = True
        self.camera = camera_impl
        self.camera.open()

        self._exit_ready_flag = threading.Event()
        self.img_queue = Queue()

    def run(self):
        while self._run_flag:
            img, frame_id = self.camera.get_image_data()
            if img is not None:
                self.img_queue.put(img)
        self._exit_ready_flag.set()

    def get_image_queue(self):
        return self.img_queue

    def stop(self):
        """Sets run flag to False and waits for thread to finish"""
        self._run_flag = False
        self._exit_ready_flag.wait()
        self.camera.close()
        self.wait()


class ImageHandlerThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray, np.ndarray)

    def __init__(self, image_queue: Queue[np.ndarray]):
        super().__init__()
        self._run_flag = True
        self._input_image_queue = image_queue
        self.output_image_queue = queue.Queue(1)
        self.process_fun = lambda img: img
        self.processors = {}
        self.processors['convolution_processor'] = OptimizedConvolution(
            (AppConfigManager.config.image_acquisition.camera.height, AppConfigManager.config.image_acquisition.camera.width), build_bicubic_kernel(6))

    def run(self):
        while self._run_flag:
            try:
                img = self._input_image_queue.get(timeout=1)
            except queue.Empty:
                continue

            img = self.process_fun(img)

            if self.output_image_queue.empty():
                self.output_image_queue.put(img)

            if img.dtype == np.uint8:
                hist = cv2.calcHist([img], [0], None, [256], [0, 256])
            elif img.dtype == np.uint16:
                hist = cv2.calcHist([img], [0], None, [256], [0, 65536])
            else:
                hist = np.array([0])

            self.change_pixmap_signal.emit(img, hist)

    def trigger_display_processing(self, mode: int):
        match mode:
            case 1:
                self.process_fun = lambda img: img[4:-4, 4:-4]
            case 2:
                self.process_fun = lambda img: self.processors['convolution_processor'](
                    phase_shift(img)).real[4:-4, 4:-4]
            case 3:
                self.process_fun = lambda img: self.processors['convolution_processor'](
                    phase_shift(img)).imag[4:-4, 4:-4]
            case 4:
                self.process_fun = lambda img: np.angle(
                    self.processors['convolution_processor'](phase_shift(img)))[4:-4, 4:-4]
            case 5:
                self.process_fun = lambda img: np.abs(
                    self.processors['convolution_processor'](phase_shift(img)))[4:-4, 4:-4]


class CaptureThread(QThread):
    def __init__(self, image_handler_thread: ImageHandlerThread):
        super().__init__()
        self.image_handler_thread = image_handler_thread

    def run(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        working_dir = AppConfigManager.config.image_acquisition.image_save_dir
        os.makedirs(working_dir, exist_ok=True)

        try:
            # clear stale image
            img = self.image_handler_thread.output_image_queue.get(timeout=1)
            img = self.image_handler_thread.output_image_queue.get(timeout=1)
            print(img.shape)
            if img.dtype not in [np.uint8, np.uint16]:
                img = normalize(img, np.uint16)
            cv2.imwrite(working_dir/f"{timestamp}.tiff",
                        img, [cv2.IMWRITE_TIFF_COMPRESSION, 1])
            print(f'Image saved: {working_dir/f"{timestamp}.tiff"}')
        except queue.Empty:
            pass


class RecordThread(QThread):
    def __init__(self, image_handler_thread: ImageHandlerThread):
        super().__init__()
        self.image_handler_thread = image_handler_thread
        self.is_recording = False
        self._remaining_frame_number = 3600 * 100

    def run(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        working_dir = AppConfigManager.config.image_acquisition.image_save_dir
        os.makedirs(working_dir, exist_ok=True)
        frame_width = AppConfigManager.config.image_acquisition.camera.width-8
        frame_height = AppConfigManager.config.image_acquisition.camera.height-8
        fps = AppConfigManager.config.image_acquisition.camera.acquisition_frame_rate/2

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(
            working_dir/f"{timestamp}.avi", fourcc, fps, (frame_width, frame_height), isColor=False)
        # clear stale image
        img = self.image_handler_thread.output_image_queue.get(timeout=1)
        self.is_recording = True
        print(f'Video recording...')

        try:
            while self._remaining_frame_number >= 0 and self.is_recording:
                self._remaining_frame_number -= 1

                img = self.image_handler_thread.output_image_queue.get(
                    timeout=1)
                if img.dtype not in [np.uint8]:
                    img = normalize(img, np.uint8)
                out.write(img)
        except queue.Empty:
            out.release()
        print(f'Video saved: {working_dir/f"{timestamp}.avi"}')


class HistogramCanvas(pg.PlotWidget):
    """A matplotlib canvas integrated into the PyQt ecosystem."""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.graph = self.plot(
            stepMode="center",
            fillLevel=0,
            fillOutline=True,
            brush=(0, 100, 255, 150),
            pen=pg.mkPen('w', width=1.5)
        )

    def plot_histogram(self, hist):
        self.graph.setData(np.arange(len(hist)+1), hist)


class ImageCanvas(pg.PlotWidget):
    hover_signal = pyqtSignal(int, int, float)

    def __init__(self, pixel_bits=8):
        super().__init__()
        self.image_item = pg.ImageItem()
        self.addItem(self.image_item)

        self.getViewBox().setDefaultPadding(0)
        self.showAxis('bottom', False)
        self.showAxis('left', False)
        self.setAspectLocked(True)

        colormap = pg.ColorMap([0.0, 1.0], np.array(
            [[0, 0, 0], [255, 255, 255]], dtype=np.ubyte))
        self.image_item.setColorMap(colormap)
        self.scene().sigMouseMoved.connect(self.on_mouse_moved)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def set_image(self, image: np.ndarray):
        if image.dtype in [np.uint8, np.uint16]:
            self.image_item.setImage(np.flip(image.T, axis=(1)), levels=[
                                     0, 255 if image.dtype == np.uint8 else 65535])
        else:
            self.image_item.setImage(
                np.flip(image.T, axis=(1)), autoLevels=True)

    def on_mouse_moved(self, pos):
        if self.sceneBoundingRect().contains(pos):
            mouse_point = self.plotItem.vb.mapSceneToView(pos)
            x, y = int(mouse_point.x()), int(mouse_point.y())

            # Check array bounds
            image = self.image_item.image
            if image is None:
                self.hover_signal.emit(-1, -1, 0)
                return
            nrows, ncols = image.shape
            if 0 <= x < ncols and 0 <= y < nrows:
                self.hover_signal.emit(x, y, image[x, y])
            else:
                self.hover_signal.emit(-1, -1, 0)


class App(QWidget):
    def __init__(self, camera_impl):
        super().__init__()
        self.setWindowTitle("Stream")
        self.image_canvas = ImageCanvas(
            8 if AppConfigManager.config.image_acquisition.camera.pixel_format == 'Mono8' else 16)
        self.hist_canvas = HistogramCanvas(self)
        self.capture_btn = QPushButton("Capture")
        self.config_btn = QPushButton("Reload configuration")
        self.info_label = QLabel("Hover over the image")

        self.image_canvas.hover_signal.connect(self.update_info_label)

        # Create thread
        self.video_thread = VideoThread(camera_impl)
        self.image_handler_thread = ImageHandlerThread(
            self.video_thread.get_image_queue())
        self.image_handler_thread.change_pixmap_signal.connect(
            self.update_image)
        self.video_thread.error_signal.connect(self.close)
        self.video_thread.start()
        self.image_handler_thread.start()

        self.thread = None

        layout = QHBoxLayout()

        container = QWidget()
        container.setMinimumSize(200, 300)
        menu_layout = QVBoxLayout(container)
        layout.addWidget(self.image_canvas)
        menu_layout.setSpacing(10)
        menu_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(container)

        menu_layout.addStretch(1)
        menu_layout.addWidget(self.hist_canvas, stretch=4)
        menu_layout.addWidget(self.capture_btn)
        menu_layout.addWidget(self.config_btn)
        menu_layout.addStretch(1)
        menu_layout.addWidget(self.info_label)

        pattern_layout = QHBoxLayout()
        menu_layout.addLayout(pattern_layout)

        self.setLayout(layout)

        # self.capture_btn.clicked.connect(self.video_thread.trigger_save)
        # self.config_btn.clicked.connect(self.video_thread.trigger_reload)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_P:
            self.thread = CaptureThread(self.image_handler_thread)
            self.thread.start()
        if event.key() == Qt.Key.Key_V:
            if isinstance(self.thread, RecordThread) and self.thread.is_recording:
                self.thread.is_recording = False
            else:
                self.thread = RecordThread(self.image_handler_thread)
                self.thread.start()
        elif event.key() == Qt.Key.Key_1:
            self.image_handler_thread.trigger_display_processing(1)
        elif event.key() == Qt.Key.Key_2:
            self.image_handler_thread.trigger_display_processing(2)
        elif event.key() == Qt.Key.Key_3:
            self.image_handler_thread.trigger_display_processing(3)
        elif event.key() == Qt.Key.Key_4:
            self.image_handler_thread.trigger_display_processing(4)
        elif event.key() == Qt.Key.Key_5:
            self.image_handler_thread.trigger_display_processing(5)
        else:
            pass

    def update_image(self, img, hist):
        """Updates the image_label with a new image"""
        self.image_canvas.set_image(img)
        self.hist_canvas.plot_histogram(hist)

    def update_info_label(self, x, y, value):
        self.info_label.setText(f'({x}, {y})| {value:2f}')

    def closeEvent(self, event):
        self.video_thread.stop()
        # we tell the OS it's okay to hide the window.
        event.accept()


if __name__ == "__main__":
    from adapters.camera import LucidCamera

    app = QApplication(sys.argv)
    a = App(LucidCamera())
    a.show()
    sys.exit(app.exec())
