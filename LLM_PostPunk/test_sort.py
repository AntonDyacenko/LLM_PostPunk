import os

api_token = os.getenv('API_YaDisk')

if api_token:
    print("API Token найден!")
else:
    print("API Token не установлен в переменных окружения.")