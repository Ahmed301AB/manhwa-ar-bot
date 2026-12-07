#!/data/data/com.termux/files/usr/bin/bash
# One command to start the bot again after Android closed it.
cd "$(dirname "$0")" || exit 1
termux-wake-lock 2>/dev/null
exec python -m mab.bot
