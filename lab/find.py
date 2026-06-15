import os

project_path = r"D:\PyCharm\code\py_project"  # 改成你的项目路径
keyword = "DA-GGN"
for root, dirs, files in os.walk(project_path):
    for file in files:
        if file.endswith(".py"):
            file_path = os.path.join(root, file)
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    if keyword in f.read():
                        print(file_path)
                except:
                    pass
