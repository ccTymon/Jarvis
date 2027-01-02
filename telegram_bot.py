import os
import requests
from dotenv import load_dotenv

from Agent import ask, SYSTEM

# 1. Read the token from .env
load_dotenv()
TOKEN = os.getenv("TEL_TOKEN")
API = f"https://api.telegram.org/bot{TOKEN}"

offset = None  # Initialize offset to keep track of processed updates
histories = {}

print("Bot is running...")
while True:
# 2. Ask Telegram for new messages
    response = requests.get(f"{API}/getUpdates", params={"timeout": 30, "offset": offset}, timeout=40)
    # print(response.json())

    for update in response.json()["result"]:

        offset = update["update_id"] + 1  # Update the offset to the next update ID
        # 3. Get the chat ID and message text
        message = update.get("message", {})
        message_text = message.get("text")
        if message_text is None:
            continue  # Skip if there's no text message
        chat_id = message["chat"]["id"]
        print(f"Received message from chat ID {chat_id}: {message_text}")

        # 4. Send a reply back to the user
        if chat_id not in histories:
            histories[chat_id] = [{"role": "system", "content": SYSTEM}]
        reply_text = f"{ask(histories[chat_id], message_text)}"
        requests.post(f"{API}/sendMessage", data={"chat_id": chat_id, "text": reply_text})
           