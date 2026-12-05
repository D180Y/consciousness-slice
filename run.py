"""启动意识切片认知引擎 Web 界面。

用法：
    python run.py            # 默认 http://127.0.0.1:8000/
    python run.py --port 8765
"""

from cs.server import main

if __name__ == "__main__":
    main()
