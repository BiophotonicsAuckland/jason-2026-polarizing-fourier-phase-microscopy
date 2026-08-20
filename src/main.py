from PyQt6.QtWidgets import QApplication

import sys

from adapters.camera import LucidCamera
from ui.acquire_and_display import App

if __name__=="__main__":
    app = QApplication(sys.argv)
    a = App(LucidCamera())
    a.show()
    sys.exit(app.exec())