import pymysql

db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'xuyuhan2002',
    'database': 'llmuser',   # 对应你刚建的库
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def get_db_conn():
    return pymysql.connect(**db_config)