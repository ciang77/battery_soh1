# 使用官方 Python 轻量镜像
FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 1. 安装 Python 依赖（使用国内镜像加速）
# ------------------------------------
# 复制 requirements.txt（优先复制以利用 Docker 缓存）
COPY requirements.txt .

# 使用清华 pip 源安装依赖
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 2. 复制 Python 脚本
# ------------------------------------
COPY model_train.py .

# 3. 设置容器启动时默认执行的 Python 命令
# ------------------------------------
# 这里设为空，因为将由 Node.js 调用脚本
# 但需要保持容器运行（例如用 tail -f 防止退出）
CMD ["tail", "-f", "/dev/null"]