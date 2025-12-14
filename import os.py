import os

# 获取当前工作目录
current_dir = os.getcwd()
print("程序当前工作目录：", current_dir)

import sys
script_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
print("脚本文件本身所在目录：", script_dir)