#!/bin/bash
# 參數：是否重新 build
BUILD_FLAG=$1  # 可傳入 "build" 或空值
sudo rm -rf ./database/postgres/pg_data
mkdir ./database/postgres/pg_data
sudo chmod 777 ./database/postgres/init_csv
sudo chmod 777 ./database/postgres/init_script
sudo chmod +x ./database/postgres/init_script/*.sh
sudo chmod 666 ./database/postgres/init_csv/*.csv
sudo rm ./database/postgres/init_csv/*_clean.csv 
if [ "$BUILD_FLAG" == "--build" ]; then
    docker-compose up --build
else
    docker-compose up
fi
# echo "=== Step 1: 啟動 milvus-init ==="
# if [ "$BUILD_FLAG" == "build" ]; then
#     docker-compose run --rm --build milvus-init
# else
#     docker-compose run --rm milvus-init
# fi

# echo "✅ milvus-init 完成，開始啟動 backend"

# # Step 2: 啟動 backend（可選 build）
# if [ "$BUILD_FLAG" == "build" ]; then
#     docker-compose up -d --build backend
# else
#     docker-compose up -d backend
# fi