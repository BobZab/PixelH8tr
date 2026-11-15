"""Entry point.  GUI:  python -m pixelh8tr [file]     CLI:  python -m pixelh8tr --cli ..."""
import sys


def apply_theme(app):
    from PySide6.QtGui import QPalette, QColor
    app.setStyle("Fusion")
    pal = QPalette()
    for role, c in [(QPalette.Window, "#2b2d33"), (QPalette.WindowText, "#e0e0e0"), (QPalette.Base, "#1f2126"),
                    (QPalette.AlternateBase, "#2b2d33"), (QPalette.ToolTipBase, "#1f2126"),
                    (QPalette.ToolTipText, "#e0e0e0"), (QPalette.Text, "#e0e0e0"), (QPalette.Button, "#353840"),
                    (QPalette.ButtonText, "#e0e0e0"), (QPalette.Highlight, "#d9774a"),
                    (QPalette.HighlightedText, "#ffffff"), (QPalette.Link, "#e89a6c")]:
        pal.setColor(role, QColor(c))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#777"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#777"))
    app.setPalette(pal)
    app.setStyleSheet("""
        QToolButton#sectionHeader { background:#3a3d46; border:none; padding:5px; font-weight:bold;
                                    text-align:left; margin-top:4px; }
        QToolButton#sectionHeader:hover { background:#454955; }
        QToolTip { border:1px solid #555; }
    """)


def _install_error_handler():
    """The packaged app has no console, so show errors in a dialog and write them to a log file."""
    import os
    import traceback
    log = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "PixelH8tr", "error.log")

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
        sys.__stderr__ and sys.__stderr__.write(text)
        try:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(None, "PixelH8tr error", f"{value}\n\nDetails were saved to:\n{log}\n\n{text[-1500:]}")
        except Exception:
            pass
    sys.excepthook = hook


def app_icon():
    """The app icon, scaled with nearest-neighbour so the pixel art stays crisp at every size."""
    import os
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon, QPixmap
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")
    icon = QIcon()
    base = QPixmap(path)
    if not base.isNull():
        for n in (16, 24, 32, 48, 64, 128, 256):
            icon.addPixmap(base.scaled(n, n, Qt.IgnoreAspectRatio, Qt.FastTransformation))
    return icon


def main():
    if "--cli" in sys.argv or "-h" in sys.argv or "--help" in sys.argv:
        from .cli import main as cli_main
        args = [a for a in sys.argv[1:] if a != "--cli"]
        return cli_main(args)

    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    app.setApplicationName("PixelH8tr")
    app.setOrganizationName("PixelH8tr")
    apply_theme(app)
    _install_error_handler()
    if sys.platform == "win32":  # use our icon on the taskbar instead of Python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PixelH8tr.App")
        except Exception:
            pass
    app.setWindowIcon(app_icon())

    from .ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    files = [a for a in sys.argv[1:] if not a.startswith("-")]
    if files:
        w.open_path(files[0])
    return app.exec()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
