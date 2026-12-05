"""试用包启动器：启动本地服务并打开研究工作台。"""

from __future__ import annotations

import threading
import time
import webbrowser

from cs.server import serve

PORT = 8765


def _open_browser() -> None:
    time.sleep(1.5)
    webbrowser.open(f"http://127.0.0.1:{PORT}/chat")


if __name__ == "__main__":
    threading.Thread(target=_open_browser, daemon=True).start()
    try:
        serve(PORT, "127.0.0.1")
    except OSError as exc:
        print(f"无法启动服务，端口 {PORT} 可能已被占用：{exc}")
        input("按回车退出……")
