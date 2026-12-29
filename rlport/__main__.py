import sys


def start() -> int:
    if len(sys.argv) > 1:
        from .cli import main
        return main()
    try:
        from .app.window import main
        return main()
    except Exception:
        # Without a console this is the only place where a failure to start can be seen.
        import os
        import time
        import traceback
        from . import paths
        folder = os.path.join(paths.DATA_DIR, "logs")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "start_error.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n") + traceback.format_exc() + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(start())
