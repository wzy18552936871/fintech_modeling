# 基础镜像：精简版 Python 运行时
# Base image: slim Python runtime
FROM python:3.12-slim
# 容器内工作目录
# Working directory inside the container
WORKDIR /app
# 先复制依赖清单并安装依赖，利用镜像层缓存
# Copy the dependency list first and install dependencies to reuse the image-layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# 复制项目代码
# Copy the project code
COPY . .
# 生成合成示例数据
# Generate the synthetic example data
RUN python data/make_synthetic.py
# 默认入口为 Agent 命令行，默认参数指向合成数据
# The default entry point is the agent CLI, with default arguments pointing at the synthetic data
ENTRYPOINT ["python", "-m", "agent.cli"]
CMD ["--data", "data/synthetic_credit.csv", "--label", "target", "--month", "app_date"]
