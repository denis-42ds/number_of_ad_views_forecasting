# src/tg_parser.py

import os
import time
import logging
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from telethon.sync import TelegramClient
from telethon.tl.functions.channels import GetFullChannelRequest
from telethon.errors import FloodWaitError

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s', 
    level=logging.INFO
)
load_dotenv()

def run_parser(input_files, output_path='data/channel_subscribers.csv', limit=None):
    api_id = os.getenv("API_TG_APP_ID")
    api_hash = os.getenv("API_TG_APP_HASH")
    
    if not api_id or not api_hash:
        print("❌ Ошибка: API_TG_APP_ID или API_TG_APP_HASH не заданы в .env файле!")
        return

    # Собираем каналы и сортируем по частоте (сначала важные)
    print("📊 Анализ входных данных...")
    all_names = []
    for f in input_files:
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        all_names.append(df['CHANNEL_NAME'])
    
    combined = pd.concat(all_names)
    counts = combined.value_counts()
    all_unique_channels = counts.index.tolist()
    
    # 1. Загружаем существующий прогресс
    channel_stats = {}
    if Path(output_path).exists():
        existing = pd.read_csv(output_path)
        # ОЧЕНЬ ВАЖНО: берем только те, где парсинг прошел успешно
        success_df = existing.dropna(subset=['subscribers'])
        channel_stats = dict(zip(success_df['CHANNEL_NAME'], success_df['subscribers']))
        print(f"✅ В кеше уже есть данные по {len(channel_stats)} каналам.")

    # 2. Формируем список на парсинг: 
    # Берем уникальные из файлов, исключаем те, что уже в channel_stats
    to_parse = [c for c in all_unique_channels if c not in channel_stats]
    
    # 3. Применяем лимит на НОВЫЙ запуск (например, еще 500 штук)
    to_parse = to_parse[:limit]
    
    if not to_parse:
        print("🎉 Все каналы из выбранного лимита уже спарсены!")
        return

    print(f"🚀 Начинаем новый раунд: нужно получить данные для {len(to_parse)} каналов...")

    with TelegramClient('hackathon_session', api_id, api_hash) as client:
        for i, channel in enumerate(to_parse):
            try:
                clean_name = channel.replace('https://t.me/', '').replace('@', '').strip()
                
                # Добавим обработку на случай, если канал — это числовой ID (бывает в данных)
                if clean_name.isdigit():
                    logging.warning(f"Пропуск {channel}: числовые ID не поддерживаются парсером.")
                    continue

                full = client(GetFullChannelRequest(clean_name))
                subs = full.full_chat.participants_count
                channel_stats[channel] = subs
                
                logging.info(f"[{i+1}/{len(to_parse)}] {channel}: {subs} subs")
                
                # Сохраняем сразу, чтобы при сбое данные не потерялись
                pd.DataFrame(list(channel_stats.items()), 
                            columns=['CHANNEL_NAME', 'subscribers']).to_csv(output_path, index=False)
                
                # Увеличим паузу до 3.5 секунд, чтобы "отдохнуть" от прошлого бана
                time.sleep(3.5) 

            except FloodWaitError as e:
                print(f"⚠️ Поймали FloodWait: Телеграм просит подождать {e.seconds} секунд.")
                # Если ждать больше 10 минут — лучше выйти и запустить позже
                if e.seconds > 600:
                    print("Слишком долгий бан, завершаем текущий сеанс...")
                    break
                time.sleep(e.seconds)
            except Exception as e:
                logging.error(f"Ошибка {channel}: {e}")

    # Финальный сейв
    pd.DataFrame(list(channel_stats.items()), 
                columns=['CHANNEL_NAME', 'subscribers']).to_csv(output_path, index=False)
    print(f"🏁 Готово! Данные сохранены в {output_path}")

if __name__ == "__main__":
    # Укажи пути к своим файлам
    train_path = 'data/doc-1766653704.csv'
    test_path = 'data/doc-1767096780.csv'
    
    # Запускаем для первых 1000 самых важных каналов
    run_parser([train_path, test_path], limit=1000)




