import os
import json
import shutil
import time
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_from_directory
import pymysql
import threading
import uuid

from config import db_config, get_db_conn
from models import run_actual_extraction

app = Flask(__name__)
app.secret_key = 'xuyuhan2002'  # 开启 session 必须有这个

# GLOBAL
BASE_DIR = r"D:\LLMPlatform_DATA"
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
EXTRACT_FOLDER = os.path.join(BASE_DIR, "extracted")
EXTRACTION_TASKS = {}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EXTRACT_FOLDER, exist_ok=True)


@app.route('/')
def register():
    return render_template('index.html')


@app.route('/user', methods=['POST'])
def login():
    data = request.json
    u_name = data.get('message')
    u_pwd = data.get('password')

    # 连接数据库查找
    conn = pymysql.connect(**db_config)
    try:
        with conn.cursor() as cursor:
            sql = "SELECT * FROM users WHERE username = %s AND password = %s"
            cursor.execute(sql, (u_name, u_pwd))
            result = cursor.fetchone()

            if result:
                # 关键：存入 session，这就是你要求的“Global 用户名”
                session['username'] = u_name
                return jsonify({"status": "success", "msg": "登录成功"})
            else:
                return jsonify({"status": "fail", "msg": "账号或密码错误"}), 401
    finally:
        conn.close()


@app.route('/exit', methods=['POST'])
def exit():
    try:
        session.pop('username')
        return jsonify({"status": "success"})
    except:
        return jsonify({"status": "error"})


@app.route('/catalog')
def catalog():
    if 'username' not in session:
        return redirect(url_for('register'))  # 重定义函数返回的是 视图函数的函数名
    current_user = session.get('username', '访客')
    return render_template('catalog.html', username=current_user)


@app.route('/database')
def database():
    if 'username' not in session:
        return redirect(url_for('register'))

    current_user = session.get('username', '访客')
    return render_template('database.html', username=current_user)


@app.route('/chat')
def chat():
    return render_template('chat.html')


@app.route('/finetune')
def finetune():
    return render_template('finetune.html')


# ================= API 路由 =================

# 1. 上传文件
@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"status": "error", "msg": "No file part"}), 400
    files = request.files.getlist('file') # 获取多个文件
    user = session['username']

    for file in files:
        if file.filename == '': continue
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

    conn = get_db_conn()
    try:
        with conn.cursor() as cursor:
            for file in files:
                # 记录入库
                sql = "INSERT INTO user_files (username, file_name) VALUES (%s, %s) ON DUPLICATE KEY UPDATE upload_time=NOW()"
                cursor.execute(sql, (user, file.filename))
            conn.commit()
        return jsonify({"status": "success", "count": len(files)})
    finally:
        conn.close()


# 2. 获取已入库文档列表
@app.route('/api/uploaded_docs', methods=['GET'])
def get_uploaded_docs():
    user = session.get('username')
    conn = get_db_conn()
    try:
        with conn.cursor() as cursor:
            sql = "SELECT file_name FROM user_files WHERE username = %s"
            cursor.execute(sql, (user,))
            return jsonify({"docs": [row['file_name'] for row in cursor.fetchall()]})
    finally:
        conn.close()


# 3. 删除已入库文档
@app.route('/api/batch_delete_uploaded', methods=['POST'])
def batch_delete_uploaded():
    filenames = request.json.get('filenames', [])
    user = session.get('username')
    conn = get_db_conn()
    try:
        with conn.cursor() as cursor:
            for fname in filenames:
                # 物理删除
                path = os.path.join(UPLOAD_FOLDER, fname)
                if os.path.exists(path): os.remove(path)
                # 数据库删除
                cursor.execute("DELETE FROM user_files WHERE username=%s AND file_name=%s", (user, fname))
            conn.commit()
        return jsonify({"status": "success"})
    finally:
        conn.close()


# 4. 查看文档内容 (简单文本读取展示)
@app.route('/api/read_doc/<filename>', methods=['GET'])
def read_doc(filename):
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({"content": "文件不存在"}), 404
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        return jsonify({"content": content[:10000] + "\n\n...(为保护内存，浏览文档仅加载前一万字)" if len(content) > 10000 else content})
    except Exception as e:
        return jsonify({"content": f"无法预览此类型文件: {str(e)}"}), 500


# 5. 触发抽取 (模拟过程)
@app.route('/api/batch_extract', methods=['POST'])
def batch_extract():
    data = request.json
    filenames = data.get('filenames', [])
    config = data.get('config', {})
    user = session.get('username')

    if not filenames:
        return jsonify({"status": "error", "msg": "未选择文件"}), 400

    # 生成唯一任务ID并初始化进度条
    task_id = str(uuid.uuid4())
    EXTRACTION_TASKS[task_id] = {
        "status": "running",
        "progress": 0,
        "message": "任务初始化中...",
        "total": len(filenames),
        "current": 0
    }

    # 定义后台工作线程
    def extraction_worker(filenames, config, user, task_id):
        conn = get_db_conn()
        try:
            total_files = len(filenames)
            for idx, fname in enumerate(filenames):
                # 更新当前正在处理的文件信息
                EXTRACTION_TASKS[task_id]["current"] = idx + 1
                EXTRACTION_TASKS[task_id]["message"] = f"准备抽取: {fname}"

                # 定义传递给 model 的进度回调函数 (你的进度计算公式体现在这里)
                def prog_cb(step, total_steps, msg):
                    # 当前文件的进度 (例如 3/6 = 50%)
                    file_progress = (step / total_steps) * 100
                    # 总进度 = (已完成的文件数 * 100 + 当前文件进度) / 总文件数
                    overall_progress = ((idx * 100) + file_progress) / total_files

                    EXTRACTION_TASKS[task_id]["progress"] = round(overall_progress, 1)
                    EXTRACTION_TASKS[task_id]["message"] = f"[{fname}] {msg}"

                doc_name = os.path.splitext(fname)[0]
                output_dir = os.path.join(EXTRACT_FOLDER, doc_name)
                os.makedirs(output_dir, exist_ok=True)

                # 运行抽取并传入回调
                success = run_actual_extraction(
                    file_path=os.path.join(UPLOAD_FOLDER, fname),
                    output_dir=output_dir,
                    config=config,
                    progress_cb=prog_cb
                )

                if success:
                    with conn.cursor() as cursor:
                        cursor.execute("UPDATE user_files SET base_path = %s WHERE username = %s AND file_name = %s",
                                       (output_dir, user, fname))
                        conn.commit()
                else:
                    # if os.path.exists(output_dir): shutil.rmtree(output_dir)
                    EXTRACTION_TASKS[task_id] = {"status": "error", "message": f"{fname} 抽取失败，流程中断"}
                    return

            # 全部成功结束
            EXTRACTION_TASKS[task_id]["status"] = "completed"
            EXTRACTION_TASKS[task_id]["progress"] = 100.0
            EXTRACTION_TASKS[task_id]["message"] = "全部抽取任务已完成"

        except Exception as e:
            EXTRACTION_TASKS[task_id] = {"status": "error", "message": f"严重异常: {str(e)}"}
        finally:
            conn.close()

    # 启动后台线程
    thread = threading.Thread(target=extraction_worker, args=(filenames, config, user, task_id))
    thread.start()

    # 立刻向前端返回任务ID，不阻塞！
    return jsonify({"status": "started", "task_id": task_id})

@app.route('/api/extract_progress/<task_id>', methods=['GET'])
def get_extract_progress(task_id):
    if task_id in EXTRACTION_TASKS:
        return jsonify(EXTRACTION_TASKS[task_id])
    return jsonify({"status": "error", "message": "任务不存在"}), 404


# 6. 获取已抽取文档列表
@app.route('/api/extracted_docs', methods=['GET'])
def get_extracted_docs():
    user = session.get('username')
    conn = get_db_conn()
    try:
        with conn.cursor() as cursor:
            sql = "SELECT file_name FROM user_files WHERE username = %s AND base_path IS NOT NULL"
            cursor.execute(sql, (user,))
            return jsonify({"docs": [row['file_name'] for row in cursor.fetchall()]})
    finally:
        conn.close()


# 7. 删除已抽取文档
@app.route('/api/batch_delete_extracted', methods=['POST'])
def batch_delete_extracted():
    filenames = request.json.get('filenames', [])
    user = session.get('username')
    conn = get_db_conn()
    try:
        with conn.cursor() as cursor:
            for fname in filenames:
                cursor.execute("SELECT base_path FROM user_files WHERE username=%s AND file_name=%s", (user, fname))
                res = cursor.fetchone()
                if res and res['base_path']:
                    if os.path.exists(res['base_path']): shutil.rmtree(res['base_path'])
                cursor.execute("UPDATE user_files SET base_path = NULL WHERE username=%s AND file_name=%s", (user, fname))
            conn.commit()
        return jsonify({"status": "success"})
    finally:
        conn.close()


# 8. 查看已抽取的文件内容 (JSON/Parquet)
@app.route('/api/extracted_content/<filename>/<filetype>', methods=['GET'])
def get_extracted_content(filename, filetype):
    user = session.get('username')
    conn = get_db_conn()
    try:
        with conn.cursor() as cursor:
            sql = "SELECT base_path FROM user_files WHERE username = %s AND file_name = %s"
            cursor.execute(sql, (user, filename))
            res = cursor.fetchone()
            if not res or not res['base_path']: return jsonify({"content": "未找到路径"}), 404

            folder = res['base_path']
            target = 'chunks.json' if filetype == 'json' else 'nodes.parquet'
            with open(os.path.join(folder, target), 'r', encoding='utf-8') as f:
                return jsonify({"content": f.read()})
    finally:
        conn.close()


# 9. 服务图谱 HTML
@app.route('/api/graph/<filename>', methods=['GET'])
def serve_graph(filename):
    return send_from_directory(os.path.join(EXTRACT_FOLDER, filename), 'knowledge_graph.html')


if __name__ == '__main__':
    app.run()
