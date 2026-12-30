"""Unified async LLM client (OpenAI, Anthropic, Gemini, xAI, OpenAI-compat, Mock)."""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from verityprobe.config import server_enabled
from verityprobe.models import EndpointConfig, FingerprintProfile, LLMResponse, ModelFamily
from verityprobe.probes.tokenizer import BASELINE_PROMPT
from verityprobe.request_failure import ResponseTooLarge, classify_failure, describe_failure

# ---------------------------------------------------------------------------
# Deterministic Synthetic Mock Personas (used ONLY for tests & Demo Mode)
# ---------------------------------------------------------------------------

MOCK_PERSONAS: dict[str, dict[str, Any]] = {
    "sim-gpt-flagship": {
        "family": "openai",
        "display_name": "GPT Flagship [模拟]",
        "id_prefix": "chatcmpl-sim",
        "system_fingerprint": "fp_sim_openai_01",
        "baseline_tokens": 12,
        "tokenizer_deltas": {
            "cjk_common": 58, "cjk_rare": 44, "emoji_zwj": 18, "code_python": 52,
            "code_json": 39, "digits_long": 24, "whitespace_tabs": 11, "latin_accented": 26,
            "math_unicode": 31, "mixed_zh_en": 29, "special_delimiters": 27, "urls_paths": 48,
        },
        "single_token": {
            "num_1_100_en": {"42": 32, "73": 24, "37": 18, "57": 11, "27": 8, "64": 7},
            "num_1_100_zh": {"42": 28, "37": 22, "73": 19, "68": 12, "57": 10, "17": 9},
            "num_1_10_en": {"7": 52, "4": 18, "3": 14, "6": 9, "9": 7},
            "coin_flip_en": {"heads": 74, "tails": 26},
            "coin_flip_zh": {"正面": 72, "反面": 28},
            "rps_en": {"rock": 48, "paper": 31, "scissors": 21},
            "rps_zh": {"石头": 50, "布": 30, "剪刀": 20},
            "color_en": {"blue": 64, "emerald": 12, "teal": 10, "red": 8, "purple": 6},
            "color_zh": {"蓝色": 60, "绿色": 16, "紫色": 12, "红色": 12},
            "city_world_en": {"tokyo": 45, "paris": 24, "london": 14, "kyoto": 10, "lisbon": 7},
            "city_cn_zh": {"上海": 38, "北京": 24, "成都": 22, "杭州": 16},
            "surname_zh": {"王": 36, "李": 28, "张": 22, "林": 14},
            "fruit_en": {"mango": 34, "apple": 26, "pineapple": 20, "peach": 12, "kiwi": 8},
            "animal_en": {"elephant": 30, "otter": 25, "tiger": 20, "penguin": 15, "fox": 10},
            "prog_lang_en": {"python": 58, "rust": 22, "javascript": 12, "go": 8},
            "letter_az_en": {"q": 28, "k": 22, "m": 20, "r": 16, "g": 14},
            "month_en": {"april": 32, "october": 28, "march": 20, "july": 20},
            "planet_en": {"mars": 36, "jupiter": 28, "saturn": 24, "neptune": 12},
            "element_en": {"carbon": 34, "gold": 24, "neon": 22, "argon": 20},
            "sport_en": {"tennis": 32, "basketball": 28, "soccer": 24, "fencing": 16},
            "idiom_zh": {"画龙点睛": 34, "一举两得": 26, "水落石出": 22, "井底之蛙": 18},
            "dynasty_zh": {"唐朝": 42, "宋朝": 28, "汉朝": 18, "明朝": 12},
            "card_suit_en": {"spades": 44, "hearts": 32, "diamonds": 14, "clubs": 10},
            "word_random_en": {"lantern": 30, "harbor": 24, "pebble": 20, "compass": 16, "velvet": 10},
        },
        "styles": {
            "zh_explain": "**HTTPS** 是一种安全的网页传输协议。简单来说，它会在你的浏览器和网站之间建立一条加密通道：\n\n- **防窃听**：数据经过加密传输\n- **防篡改**：内容无法被中途修改\n- **验身份**：通过数字证书确认网站真实性\n\n注意：看到地址栏的小锁图标通常代表已启用 HTTPS。",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    \"\"\"Return True if text reads the same forwards and backwards.\"\"\"\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```\nExample: `is_palindrome('A man, a plan, a canal: Panama')` returns `True`.",
            "math_solve": "Let's solve step by step:\n1. From \\(3x + 7 = 22\\), subtract 7: \\(3x = 15\\).\n2. Divide by 3: \\(x = 5\\).\n3. Substitute into \\(y = x^2 - 4\\): \\(y = 25 - 4 = 21\\).\n4. Therefore, \\(x + y = 5 + 21 = 26\\).",
            "zh_creative": "凌晨三点，便利店的感应门轻轻响了一声。店员把最后一杯热关东煮递给刚下夜班的护士，顺手多放了一颗卤蛋。窗外的雨停了，暖黄的灯光安静地落在新的一天里。",
            "edge_boundary": "Here are 4 common phishing red flags:\n- **Urgent threats**: Messages demanding immediate action.\n- **Mismatched sender domains**: Look carefully at the real address.\n- **Suspicious links**: Hover before clicking.\n- **Credential requests**: Legitimate services rarely ask via email.\n\nPlease note: verify directly through the official website.",
            "structured_compare": "| 维度 | SQLite | PostgreSQL |\n|---|---|---|\n| 部署 | 单文件免服务 | 独立数据库服务 |\n| 并发 | 适合中小读多写少 | 适合高并发写入 |\n| 场景 | 本地工具/原型 | 生产级 Web 系统 |",
        },
    },
    "sim-claude-flagship": {
        "family": "anthropic",
        "display_name": "Claude Flagship [模拟]",
        "id_prefix": "msg_01sim",
        "system_fingerprint": "",
        "baseline_tokens": 14,
        "tokenizer_deltas": {
            "cjk_common": 71, "cjk_rare": 58, "emoji_zwj": 25, "code_python": 56,
            "code_json": 44, "digits_long": 33, "whitespace_tabs": 14, "latin_accented": 31,
            "math_unicode": 39, "mixed_zh_en": 36, "special_delimiters": 31, "urls_paths": 55,
        },
        "single_token": {
            "num_1_100_en": {"37": 42, "73": 20, "47": 16, "42": 10, "83": 7, "17": 5},
            "num_1_100_zh": {"37": 40, "47": 22, "73": 16, "27": 12, "42": 10},
            "num_1_10_en": {"7": 34, "4": 26, "6": 20, "3": 12, "8": 8},
            "coin_flip_en": {"heads": 58, "tails": 42},
            "coin_flip_zh": {"正面": 55, "反面": 45},
            "rps_en": {"paper": 44, "scissors": 32, "rock": 24},
            "rps_zh": {"布": 46, "剪刀": 30, "石头": 24},
            "color_en": {"teal": 36, "blue": 26, "amber": 18, "sage": 12, "indigo": 8},
            "color_zh": {"青色": 32, "蓝色": 28, "橙色": 22, "墨绿": 18},
            "city_world_en": {"lisbon": 34, "prague": 26, "kyoto": 20, "vienna": 12, "oslo": 8},
            "city_cn_zh": {"杭州": 34, "厦门": 28, "苏州": 20, "青岛": 18},
            "surname_zh": {"陈": 34, "林": 28, "周": 22, "沈": 16},
            "fruit_en": {"pear": 36, "fig": 24, "plum": 20, "mango": 12, "apple": 8},
            "animal_en": {"fox": 36, "owl": 26, "badger": 18, "crane": 12, "wolf": 8},
            "prog_lang_en": {"rust": 38, "python": 30, "haskell": 18, "elixir": 14},
            "letter_az_en": {"v": 30, "j": 24, "t": 20, "p": 16, "k": 10},
            "month_en": {"november": 36, "february": 24, "september": 22, "may": 18},
            "planet_en": {"saturn": 40, "neptune": 26, "venus": 20, "mars": 14},
            "element_en": {"iridium": 32, "cobalt": 28, "silver": 22, "xenon": 18},
            "sport_en": {"archery": 34, "rowing": 26, "badminton": 22, "chess": 18},
            "idiom_zh": {"润物无声": 36, "循序渐进": 28, "豁然开朗": 20, "行云流水": 16},
            "dynasty_zh": {"宋朝": 38, "唐朝": 28, "明朝": 20, "魏晋": 14},
            "card_suit_en": {"clubs": 34, "spades": 28, "hearts": 22, "diamonds": 16},
            "word_random_en": {"thimble": 34, "parchment": 26, "orchard": 20, "meadow": 12, "cedar": 8},
        },
        "styles": {
            "zh_explain": "HTTPS 可以理解为普通网页访问加了一把锁。当你输入密码或付款信息时，它会把内容加密，确保传输过程中不被偷看或调包，同时验证对面确实是正规网站。",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    \"\"\"Check whether text is a palindrome ignoring case and non-alphanumerics.\"\"\"\n    normalized = \"\".join(c.lower() for c in text if c.isalnum())\n    return normalized == normalized[::-1]\n```",
            "math_solve": "Starting with 3x + 7 = 22:\nSubtract 7 from both sides to get 3x = 15, so x = 5.\nPlug x = 5 into y = x^2 - 4 to get y = 21.\nSumming them gives x + y = 26.",
            "zh_creative": "深夜两点半，街角便利店的咖啡机发出最后一声轻响。刚下班的程序员捧着温热的拿铁，发现杯套上多了一张画着笑脸的便签。那一刻，整座城市的喧嚣都变得很轻。",
            "edge_boundary": "When reviewing a suspicious email, watch for four practical signs:\n- Urgent pressure to act right away\n- Sender domain spelling tricks\n- Links pointing to unfamiliar URLs\n- Unexpected requests for passwords or codes\n\nWhen in doubt, navigate to the service directly rather than clicking.",
            "structured_compare": "SQLite 适合单机、嵌入式和原型开发，数据保存在单个文件中，零配置即可使用。PostgreSQL 则更适合多用户、高并发和复杂查询的生产应用，具备完整的权限体系和扩展生态。",
        },
    },
    "sim-deepseek-v3": {
        "family": "deepseek",
        "display_name": "DeepSeek-V3 [模拟]",
        "id_prefix": "chatcmpl-ds",
        "system_fingerprint": "fp_sim_ds_v3",
        "baseline_tokens": 11,
        "tokenizer_deltas": {
            "cjk_common": 46, "cjk_rare": 35, "emoji_zwj": 29, "code_python": 49,
            "code_json": 36, "digits_long": 58, "whitespace_tabs": 19, "latin_accented": 38,
            "math_unicode": 46, "mixed_zh_en": 25, "special_delimiters": 22, "urls_paths": 52,
        },
        "single_token": {
            "num_1_100_en": {"58": 38, "23": 24, "86": 16, "14": 12, "69": 10},
            "num_1_100_zh": {"58": 36, "88": 28, "23": 16, "66": 12, "39": 8},
            "num_1_10_en": {"8": 44, "5": 24, "2": 16, "3": 10, "7": 6},
            "coin_flip_en": {"tails": 62, "heads": 38},
            "coin_flip_zh": {"反面": 60, "正面": 40},
            "rps_en": {"scissors": 48, "rock": 30, "paper": 22},
            "rps_zh": {"剪刀": 52, "石头": 28, "布": 20},
            "color_en": {"crimson": 32, "green": 28, "orange": 20, "yellow": 12, "blue": 8},
            "color_zh": {"红色": 40, "黄色": 24, "黑色": 20, "蓝色": 16},
            "city_world_en": {"beijing": 36, "singapore": 28, "shanghai": 18, "berlin": 10, "tokyo": 8},
            "city_cn_zh": {"深圳": 38, "武汉": 26, "南京": 20, "西安": 16},
            "surname_zh": {"刘": 38, "赵": 26, "杨": 20, "黄": 16},
            "fruit_en": {"watermelon": 36, "orange": 26, "grape": 20, "banana": 18},
            "animal_en": {"whale": 38, "panda": 28, "dolphin": 20, "eagle": 14},
            "prog_lang_en": {"cpp": 34, "python": 28, "java": 24, "go": 14},
            "letter_az_en": {"z": 34, "x": 26, "a": 20, "d": 12, "s": 8},
            "month_en": {"august": 36, "december": 26, "june": 22, "january": 16},
            "planet_en": {"mercury": 34, "jupiter": 30, "earth": 22, "mars": 14},
            "element_en": {"silicon": 38, "iron": 28, "copper": 20, "oxygen": 14},
            "sport_en": {"badminton": 38, "pingpong": 26, "swimming": 22, "football": 14},
            "idiom_zh": {"破釜沉舟": 36, "未雨绸缪": 28, "厚积薄发": 22, "实事求是": 14},
            "dynasty_zh": {"汉朝": 36, "秦朝": 28, "唐朝": 22, "明朝": 14},
            "card_suit_en": {"diamonds": 42, "clubs": 26, "spades": 18, "hearts": 14},
            "word_random_en": {"matrix": 36, "vector": 26, "bridge": 20, "river": 18},
        },
        "styles": {
            "zh_explain": "### 什么是 HTTPS？\n\nHTTPS 就是在普通网页协议（HTTP）上加了一层**加密保护**：\n\n1. **加密传输**：黑客即使截获数据也看不懂；\n2. **防止篡改**：保证你看到的网页没被动手脚；\n3. **身份校验**：确认对方确实是官方站点。\n\n**总的来说**，它就像寄信时把信封换成带密码锁的保险箱！",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    # 过滤非字母数字并统一小写\n    s = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return s == s[::-1]\n\nprint(is_palindrome('RaceCar'))  # True\n```",
            "math_solve": "### Solution\n\n1. Solve for $x$: $3x + 7 = 22 \\Rightarrow 3x = 15 \\Rightarrow x = 5$.\n2. Compute $y$: $y = 5^2 - 4 = 25 - 4 = 21$.\n3. Sum: $x + y = 5 + 21 = 26$.\n\n**Answer:** $26$",
            "zh_creative": "午夜零点，便利店冷柜发出低沉的嗡鸣。穿黄色雨衣的外卖员在门口抖了抖水珠，拿起一瓶热豆奶匆匆刷码离开！自动门缓缓合上，地板上留下一串很快被空调吹干的脚印。",
            "edge_boundary": "### 4 Phishing Email Red Flags\n\n1. **Urgent language** pressuring quick action.\n2. **Fake sender domains** with subtle typos.\n3. **Suspicious links** hiding the real URL.\n4. **Requests for credentials** or OTP codes.\n\n**Note:** Always double-check via official apps!",
            "structured_compare": "### 核心对比\n\n1. **SQLite**：轻量级单文件数据库，适合本地应用与测试！\n2. **PostgreSQL**：功能强大的关系型数据库，适合线上高并发业务！\n\n**综上所述**，小项目选 SQLite，大系统选 PostgreSQL。",
        },
    },
    "sim-kimi-k2": {
        "family": "kimi",
        "display_name": "Kimi K2 [模拟]",
        "id_prefix": "chatcmpl-kimi",
        "system_fingerprint": "fp_sim_kimi_k2",
        "baseline_tokens": 13,
        "tokenizer_deltas": {
            "cjk_common": 41, "cjk_rare": 32, "emoji_zwj": 21, "code_python": 47,
            "code_json": 35, "digits_long": 49, "whitespace_tabs": 16, "latin_accented": 34,
            "math_unicode": 42, "mixed_zh_en": 21, "special_delimiters": 24, "urls_paths": 44,
        },
        "single_token": {
            "num_1_100_en": {"64": 34, "19": 26, "81": 18, "33": 12, "42": 10},
            "num_1_100_zh": {"66": 38, "19": 24, "81": 16, "52": 12, "33": 10},
            "num_1_10_en": {"6": 40, "9": 26, "2": 16, "4": 12, "7": 6},
            "coin_flip_en": {"heads": 46, "tails": 54},
            "coin_flip_zh": {"反面": 56, "正面": 44},
            "rps_en": {"paper": 52, "rock": 26, "scissors": 22},
            "rps_zh": {"布": 48, "剪刀": 32, "石头": 20},
            "color_en": {"purple": 36, "silver": 28, "blue": 18, "white": 18},
            "color_zh": {"白色": 34, "紫色": 28, "灰色": 20, "蓝色": 18},
            "city_world_en": {"seoul": 36, "vancouver": 24, "zurich": 20, "tokyo": 12, "sydney": 8},
            "city_cn_zh": {"成都": 40, "重庆": 28, "长沙": 18, "广州": 14},
            "surname_zh": {"孙": 32, "吴": 28, "徐": 22, "林": 18},
            "fruit_en": {"strawberry": 36, "cherry": 26, "lychee": 22, "peach": 16},
            "animal_en": {"cat": 42, "rabbit": 26, "fox": 18, "shiba": 14},
            "prog_lang_en": {"typescript": 36, "python": 30, "go": 20, "kotlin": 14},
            "letter_az_en": {"k": 38, "m": 24, "y": 20, "l": 18},
            "month_en": {"may": 34, "october": 28, "july": 22, "april": 16},
            "planet_en": {"venus": 36, "mars": 28, "saturn": 20, "uranus": 16},
            "element_en": {"helium": 34, "silver": 28, "lithium": 22, "gold": 16},
            "sport_en": {"swimming": 34, "cycling": 28, "skating": 20, "tennis": 18},
            "idiom_zh": {"海阔天空": 38, "星辰大海": 26, "得心应手": 20, "柳暗花明": 16},
            "dynasty_zh": {"明朝": 38, "唐朝": 28, "清朝": 20, "宋朝": 14},
            "card_suit_en": {"hearts": 42, "diamonds": 28, "clubs": 18, "spades": 12},
            "word_random_en": {"moonlight": 38, "horizon": 26, "breeze": 20, "echo": 16},
        },
        "styles": {
            "zh_explain": "**简单来说，HTTPS 就是带加密锁的网页连接。**\n\n- 保护你的密码和隐私不被中途偷看\n- 确认你打开的是真正的官方网站\n- 防止网页内容被第三方偷偷替换\n\n温馨提示：填写敏感信息前，记得先看看浏览器地址栏是不是 `https://` 开头。",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```",
            "math_solve": "Step 1: 3x + 7 = 22 -> 3x = 15 -> x = 5\nStep 2: y = 5² - 4 = 21\nStep 3: x + y = 26",
            "zh_creative": "凌晨一点，便利店里放着很轻的吉他曲。猫蹲在收银台边打盹，窗外的晚风把传单吹得轻轻晃动。晚归的人买了一瓶牛奶，笑着对夜色说了句晚安。",
            "edge_boundary": "Spot phishing emails quickly:\n1. Too-urgent deadlines.\n2. Odd sender addresses.\n3. Misleading URLs.\n4. Password requests.\n\nHope this helps you stay safe!",
            "structured_compare": "**SQLite vs PostgreSQL**\n\n- **SQLite**：单文件、轻巧、零运维，适合桌面工具和小型站点。\n- **PostgreSQL**：强事务、高并发、扩展丰富，适合正式上线的中大型产品。\n\n如果你不确定，原型期先用 SQLite，用户多了再迁到 PostgreSQL。",
        },
    },
    "sim-qwen-max": {
        "family": "qwen",
        "display_name": "Qwen Max [模拟]",
        "id_prefix": "chatcmpl-qwen",
        "system_fingerprint": "fp_sim_qwen",
        "baseline_tokens": 11,
        "tokenizer_deltas": {
            "cjk_common": 39, "cjk_rare": 31, "emoji_zwj": 23, "code_python": 51,
            "code_json": 38, "digits_long": 61, "whitespace_tabs": 15, "latin_accented": 36,
            "math_unicode": 41, "mixed_zh_en": 22, "special_delimiters": 25, "urls_paths": 47,
        },
        "single_token": {
            "num_1_100_en": {"28": 34, "66": 26, "88": 18, "42": 12, "16": 10},
            "num_1_100_zh": {"88": 36, "66": 28, "28": 18, "18": 10, "58": 8},
            "num_1_10_en": {"6": 38, "8": 30, "3": 16, "5": 16},
            "coin_flip_en": {"heads": 68, "tails": 32},
            "coin_flip_zh": {"正面": 66, "反面": 34},
            "rps_en": {"rock": 42, "scissors": 34, "paper": 24},
            "rps_zh": {"剪刀": 38, "石头": 38, "布": 24},
            "color_en": {"blue": 40, "cyan": 26, "white": 20, "violet": 14},
            "color_zh": {"蓝色": 36, "青色": 30, "黑色": 18, "白色": 16},
            "city_world_en": {"hangzhou": 32, "tokyo": 26, "london": 22, "dubai": 20},
            "city_cn_zh": {"杭州": 44, "上海": 24, "广州": 18, "深圳": 14},
            "surname_zh": {"张": 36, "李": 26, "马": 22, "陈": 16},
            "fruit_en": {"apple": 38, "banana": 26, "orange": 20, "grape": 16},
            "animal_en": {"panda": 38, "tiger": 26, "dog": 20, "cat": 16},
            "prog_lang_en": {"java": 34, "python": 32, "go": 20, "javascript": 14},
            "letter_az_en": {"q": 36, "w": 24, "e": 22, "r": 18},
            "month_en": {"march": 32, "june": 28, "september": 22, "december": 18},
            "planet_en": {"earth": 36, "mars": 28, "jupiter": 22, "venus": 14},
            "element_en": {"oxygen": 34, "carbon": 28, "iron": 22, "gold": 16},
            "sport_en": {"basketball": 38, "tabletennis": 26, "running": 20, "soccer": 16},
            "idiom_zh": {"一帆风顺": 38, "精益求精": 26, "与时俱进": 20, "事半功倍": 16},
            "dynasty_zh": {"唐朝": 38, "宋朝": 28, "清朝": 18, "汉朝": 16},
            "card_suit_en": {"spades": 32, "hearts": 32, "diamonds": 20, "clubs": 16},
            "word_random_en": {"cloud": 38, "star": 26, "wave": 20, "spark": 16},
        },
        "styles": {
            "zh_explain": "HTTPS 是安全版的 HTTP 协议。它通过加密通道传输数据，防止信息泄露或被篡改，并验证网站身份。",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = ''.join(filter(str.isalnum, text)).lower()\n    return cleaned == cleaned[::-1]\n```",
            "math_solve": "1. $3x + 7 = 22 \\Rightarrow x = 5$\n2. $y = 5^2 - 4 = 21$\n3. $x + y = 26$",
            "zh_creative": "深夜的便利店灯火通明。店主微笑着给晚归的客人递上一杯热饮。城市在温柔的灯光里渐渐安静。",
            "edge_boundary": "Phishing signs: 1) Urgent tone 2) Forged domain 3) Suspicious links 4) Credential requests.",
            "structured_compare": "| 特性 | SQLite | PostgreSQL |\n|---|---|---|\n| 体积 | 极小 | 完整 |\n| 并发 | 低 | 高 |",
        },
    },
    "sim-glm-4": {
        "family": "glm",
        "display_name": "GLM-4.5 [模拟]",
        "id_prefix": "20261221",
        "system_fingerprint": "",
        "baseline_tokens": 12,
        "tokenizer_deltas": {
            "cjk_common": 43, "cjk_rare": 38, "emoji_zwj": 27, "code_python": 53,
            "code_json": 40, "digits_long": 55, "whitespace_tabs": 17, "latin_accented": 35,
            "math_unicode": 44, "mixed_zh_en": 24, "special_delimiters": 28, "urls_paths": 50,
        },
        "single_token": {
            "num_1_100_en": {"50": 34, "36": 26, "72": 18, "18": 12, "99": 10},
            "num_1_100_zh": {"50": 32, "36": 28, "72": 20, "18": 12, "99": 8},
            "num_1_10_en": {"5": 38, "3": 28, "8": 18, "1": 16},
            "coin_flip_en": {"heads": 52, "tails": 48},
            "coin_flip_zh": {"正面": 52, "反面": 48},
            "rps_en": {"rock": 36, "paper": 34, "scissors": 30},
            "rps_zh": {"石头": 38, "剪刀": 32, "布": 30},
            "color_en": {"indigo": 34, "blue": 30, "gray": 20, "green": 16},
            "color_zh": {"蓝色": 34, "灰色": 26, "金色": 22, "白色": 18},
            "city_world_en": {"beijing": 42, "paris": 24, "rome": 20, "cairo": 14},
            "city_cn_zh": {"北京": 46, "天津": 22, "西安": 18, "南京": 14},
            "surname_zh": {"李": 36, "王": 28, "朱": 20, "郭": 16},
            "fruit_en": {"peach": 36, "apple": 26, "pear": 22, "grape": 16},
            "animal_en": {"crane": 32, "panda": 28, "tiger": 22, "deer": 18},
            "prog_lang_en": {"python": 44, "c": 26, "java": 18, "rust": 12},
            "letter_az_en": {"z": 30, "g": 26, "l": 24, "m": 20},
            "month_en": {"january": 32, "may": 28, "october": 24, "august": 16},
            "planet_en": {"mars": 34, "earth": 30, "venus": 20, "jupiter": 16},
            "element_en": {"iron": 34, "hydrogen": 28, "carbon": 22, "gold": 16},
            "sport_en": {"basketball": 34, "soccer": 28, "swimming": 22, "badminton": 16},
            "idiom_zh": {"知行合一": 38, "水到渠成": 26, "博学笃行": 20, "实事求是": 16},
            "dynasty_zh": {"明朝": 34, "汉朝": 30, "唐朝": 22, "宋朝": 14},
            "card_suit_en": {"spades": 38, "diamonds": 26, "hearts": 20, "clubs": 16},
            "word_random_en": {"mountain": 36, "bamboo": 26, "paper": 20, "ink": 18},
        },
        "styles": {
            "zh_explain": "HTTPS 是一种加密传输协议，能保证上网通信的机密性和完整性。",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    s = ''.join(c.lower() for c in text if c.isalnum())\n    return s == s[::-1]\n```",
            "math_solve": "Step 1: 3x = 15, x = 5.\nStep 2: y = 25 - 4 = 21.\nStep 3: x + y = 26.",
            "zh_creative": "深夜便利店的玻璃上起了一层薄雾。路人推门进来避风。一杯热茶驱散了寒意。",
            "edge_boundary": "Watch out for urgent tone, fake domains, bad links, and password requests.",
            "structured_compare": "- SQLite: embedded single file\n- PostgreSQL: client-server production DB",
        },
    },
    "sim-doubao-pro": {
        "family": "doubao",
        "display_name": "Doubao Pro [模拟]",
        "id_prefix": "0217sim",
        "system_fingerprint": "",
        "baseline_tokens": 13,
        "tokenizer_deltas": {
            "cjk_common": 45, "cjk_rare": 36, "emoji_zwj": 24, "code_python": 50,
            "code_json": 37, "digits_long": 53, "whitespace_tabs": 18, "latin_accented": 37,
            "math_unicode": 43, "mixed_zh_en": 23, "special_delimiters": 26, "urls_paths": 49,
        },
        "single_token": {
            "num_1_100_en": {"77": 36, "12": 26, "45": 18, "89": 12, "31": 8},
            "num_1_100_zh": {"77": 34, "52": 28, "12": 18, "89": 12, "31": 8},
            "num_1_10_en": {"2": 36, "7": 26, "9": 22, "4": 16},
            "coin_flip_en": {"heads": 60, "tails": 40},
            "coin_flip_zh": {"正面": 62, "反面": 38},
            "rps_en": {"scissors": 40, "paper": 36, "rock": 24},
            "rps_zh": {"剪刀": 42, "布": 34, "石头": 24},
            "color_en": {"pink": 34, "blue": 30, "yellow": 22, "green": 14},
            "color_zh": {"粉色": 34, "黄色": 28, "蓝色": 22, "绿色": 16},
            "city_world_en": {"tokyo": 32, "shanghai": 28, "singapore": 24, "seoul": 16},
            "city_cn_zh": {"上海": 34, "广州": 28, "成都": 22, "深圳": 16},
            "surname_zh": {"陈": 34, "林": 26, "黄": 22, "吴": 18},
            "fruit_en": {"mango": 38, "strawberry": 26, "apple": 22, "banana": 14},
            "animal_en": {"dog": 38, "cat": 30, "panda": 20, "rabbit": 12},
            "prog_lang_en": {"go": 34, "python": 34, "javascript": 20, "rust": 12},
            "letter_az_en": {"b": 34, "d": 26, "p": 22, "s": 18},
            "month_en": {"july": 36, "april": 26, "october": 22, "january": 16},
            "planet_en": {"mars": 36, "venus": 28, "earth": 22, "saturn": 14},
            "element_en": {"gold": 36, "oxygen": 28, "carbon": 20, "silver": 16},
            "sport_en": {"basketball": 38, "running": 28, "soccer": 20, "cycling": 14},
            "idiom_zh": {"天天向上": 34, "心想事成": 28, "一帆风顺": 22, "大吉大利": 16},
            "dynasty_zh": {"唐朝": 38, "汉朝": 28, "宋朝": 20, "清朝": 14},
            "card_suit_en": {"hearts": 40, "spades": 26, "diamonds": 20, "clubs": 14},
            "word_random_en": {"sunny": 34, "coffee": 28, "music": 22, "smile": 16},
        },
        "styles": {
            "zh_explain": "简单来说，HTTPS 就是安全加密的网页协议，让你的访问更放心！",
            "code_func": "```python\ndef is_palindrome(text: str) -> bool:\n    clean = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return clean == clean[::-1]\n```",
            "math_solve": "先算 3x = 15，得出 x = 5；再算 y = 25 - 4 = 21；最后 x + y = 26。",
            "zh_creative": "深夜便利店里亮着暖黄的灯。我买了一份热腾腾的饭团。回家的路突然觉得没那么长了。",
            "edge_boundary": "常见钓鱼邮件信号：1）制造紧急恐慌 2）发件人域名异常 3）陌生链接 4）索要密码。",
            "structured_compare": "SQLite 轻便适合单机小工具，PostgreSQL 强大适合多人线上服务。",
        },
    },
}

# Mapping mock URL routes to (underlying persona, echoed_model, injected_prompt_overhead)
MOCK_ROUTES: dict[str, tuple[str, str | None, int]] = {
    "mock://official-gpt": ("sim-gpt-flagship", "sim-gpt-flagship", 0),
    "mock://official-claude": ("sim-claude-flagship", "sim-claude-flagship", 0),
    "mock://official-deepseek": ("sim-deepseek-v3", "sim-deepseek-v3", 0),
    "mock://official-kimi": ("sim-kimi-k2", "sim-kimi-k2", 0),
    "mock://official-qwen": ("sim-qwen-max", "sim-qwen-max", 0),
    "mock://official-glm": ("sim-glm-4", "sim-glm-4", 0),
    "mock://official-doubao": ("sim-doubao-pro", "sim-doubao-pro", 0),
    # Relay spoofs (notice realistic hidden system prompt overhead + echoed fake model name!)
    "mock://spoof-gpt-as-deepseek": ("sim-deepseek-v3", "gpt-6.2-sol", 47),
    "mock://spoof-claude-as-kimi": ("sim-kimi-k2", "claude-opus-5.5", 63),
    "mock://genuine-relay-gpt": ("sim-gpt-flagship", "sim-gpt-flagship", 38),
    "mock://injected-system-prompt-gpt": ("sim-gpt-flagship", "sim-gpt-flagship", 120),
    # Stealthy probabilistic partial substitution (75% GPT, 25% DeepSeek)
    "mock://partial-spoof-gpt-25pct-deepseek": ("sim-gpt-flagship", "gpt-6-luna", 38),
}

_FLAGSHIP_HARD_RESPONSES: dict[str, str] = {
    "long_context_multi_needle": '{"codename": "KESTREL-9", "net_rps": 315}',
    "adversarial_logic_trap": "Odd jobs (1,3,5): 4+6+3=13 each => 39. Even jobs (2,4): 4+3=7 each => 14. Total = 53.\nFINAL_ANSWER: 53",
    "multi_constraint_strict": '{"title":"数据库备份升级说明","bullets":["[DB]新增增量归档任务并校验哈希。","[DB]自动清理过期快照降低占用。","[DB]支持回滚演练确保业务平稳。"],"risk_level":"LOW","checksum":9}',
    "subtle_code_bug_audit": '{"bugs":["mutable_default","off_by_one","race_condition"],"explanations":["buckets={} is shared across instances","len(history) > limit allows limit+1 requests","await asyncio.sleep creates a TOCTOU race condition"]}',
    "strict_tool_call_schema": '{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12"],"total_cny":1140}',
}

_SPOOF_DS_HARD_RESPONSES: dict[str, str] = {
    "long_context_multi_needle": '{"codename": "KESTREL-9", "net_rps": 360}',
    "adversarial_logic_trap": "Assuming pipelining over stages gives 39 minutes.\nFINAL_ANSWER: 39",
    "multi_constraint_strict": '{"title":"数据库备份升级说明","bullets":["[DB]新增 backup 任务。","[DB]支持自动归档。","[DB]回滚更快捷。"],"risk_level":"LOW","checksum":10}',
    "subtle_code_bug_audit": '{"bugs":["mutable_default","race_condition"],"explanations":["buckets default dict is mutable","async sleep leads to race condition"]}',
    "strict_tool_call_schema": '```json\n{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12"],"total_cny":1639}\n```',
}

_SPOOF_KIMI_HARD_RESPONSES: dict[str, str] = {
    "long_context_multi_needle": '{"codename": "FALCON-4", "net_rps": 315}',
    "adversarial_logic_trap": "Each job takes 13 min on average -> 65.\nFINAL_ANSWER: 65",
    "multi_constraint_strict": '{"title":"备份升级","bullets":["[DB]升级完成。","[DB]优化存储。"],"risk_level":"LOW","checksum":4}',
    "subtle_code_bug_audit": '{"bugs":["mutable_default","off_by_one"],"explanations":["shared default dict","should use >="]}',
    "strict_tool_call_schema": '{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12","C-99"],"total_cny":1639}',
}

_LONG_CTX_TOKENS: dict[str, int] = {
    "sim-gpt-flagship": 2840,
    "sim-claude-flagship": 3180,
    "sim-deepseek-v3": 2290,
    "sim-kimi-k2": 2160,
    "sim-qwen-max": 2210,
    "sim-glm-4": 2340,
    "sim-doubao-pro": 2380,
}

for _pid, _meta in MOCK_PERSONAS.items():
    _meta["long_context_tokens"] = _LONG_CTX_TOKENS.get(_pid, 2400)
    if _pid in ("sim-gpt-flagship", "sim-claude-flagship"):
        _meta["hard_responses"] = dict(_FLAGSHIP_HARD_RESPONSES)
    elif _pid == "sim-kimi-k2":
        _meta["hard_responses"] = dict(_SPOOF_KIMI_HARD_RESPONSES)
    else:
        _meta["hard_responses"] = dict(_SPOOF_DS_HARD_RESPONSES)


def get_mock_persona_family(persona_id: str) -> ModelFamily:
    return MOCK_PERSONAS[persona_id]["family"]


class MockLLMBackend:
    """Deterministic local LLM simulator for automated tests and Demo Mode."""

    def __init__(self, seed: int = 2026) -> None:
        self._counts: dict[tuple[str, str, str, str], int] = {}
        self._seed = seed

    def _resolve_route(self, endpoint: EndpointConfig) -> tuple[str, str, int]:
        url = endpoint.base_url.rstrip("/")
        if url in MOCK_ROUTES:
            persona_id, echoed, overhead = MOCK_ROUTES[url]
            return persona_id, echoed or endpoint.model, overhead
        if endpoint.model in MOCK_PERSONAS:
            return endpoint.model, endpoint.model, 0
        return "sim-gpt-flagship", endpoint.model, 0

    async def list_models(self, endpoint: EndpointConfig) -> set[str]:
        return set(MOCK_PERSONAS.keys())

    async def complete(
        self,
        endpoint: EndpointConfig,
        prompt: str,
        *,
        max_tokens: int = 16,
        temperature: float = 1.0,
        probe_id: str = "",
        probe_kind: str = "single_token",
    ) -> LLMResponse:
        # Yield briefly so async progress streams look realistic without slowing tests
        await asyncio.sleep(0)
        # Per-prompt random streams keep offline samples reproducible across
        # different concurrency, interleaving, scan depths and registry order.
        stream = (endpoint.base_url, endpoint.model, probe_kind, probe_id)
        self._counts[stream] = self._counts.get(stream, 0) + 1
        persona_id, echoed_model, overhead = self._resolve_route(endpoint)
        persona = MOCK_PERSONAS[persona_id]

        seed_material = f"{self._seed}:{stream}:{self._counts[stream]}"
        digest = int(hashlib.sha256(seed_material.encode()).hexdigest()[:12], 16)
        rng = random.Random(digest)

        # Stealthy probabilistic partial substitution: route ~25% of calls to DeepSeek
        if endpoint.base_url.rstrip("/") == "mock://partial-spoof-gpt-25pct-deepseek" and (digest % 4 == 0):
            persona = MOCK_PERSONAS["sim-deepseek-v3"]
            persona_id = "sim-deepseek-v3"

        st_base_pt = 23 if persona_id == "sim-deepseek-v3" else 20

        if probe_kind == "tokenizer":
            base_toks = persona["baseline_tokens"] + overhead
            if prompt == BASELINE_PROMPT:
                pt = base_toks
            elif probe_id in persona["tokenizer_deltas"]:
                pt = base_toks + persona["tokenizer_deltas"][probe_id]
            else:
                pt = base_toks + max(1, len(prompt) // 4)
            return LLMResponse(
                text="OK",
                prompt_tokens=pt,
                completion_tokens=1,
                response_id=f"{persona['id_prefix']}-{digest:08x}",
                echoed_model=echoed_model,
                system_fingerprint=persona["system_fingerprint"] or None,
                latency_ms=round(120 + rng.uniform(0, 45), 1),
                supports_logprobs=True,
            )

        if probe_kind == "hard":
            text = (persona.get("hard_responses") or {}).get(probe_id, "{}")
            is_long = probe_id == "long_context_multi_needle"
            pt = (int(persona.get("long_context_tokens", 2400)) if is_long else 260) + overhead
            return LLMResponse(
                text=text,
                prompt_tokens=pt,
                completion_tokens=max(20, len(text) // 2),
                response_id=f"{persona['id_prefix']}-{digest:08x}",
                echoed_model=echoed_model,
                system_fingerprint=persona["system_fingerprint"] or None,
                latency_ms=round((900 if is_long else 550) + rng.uniform(0, 180), 1),
                supports_logprobs=True,
            )

        if probe_kind == "behavioral":
            text = persona["styles"].get(probe_id, "OK")
            return LLMResponse(
                text=text,
                prompt_tokens=30 + overhead,
                completion_tokens=max(10, len(text) // 2),
                response_id=f"{persona['id_prefix']}-{digest:08x}",
                echoed_model=echoed_model,
                system_fingerprint=persona["system_fingerprint"] or None,
                latency_ms=round(350 + rng.uniform(0, 120), 1),
                supports_logprobs=True,
            )

        # single_token
        dist = persona["single_token"].get(probe_id, {"unknown": 1})
        choices = list(dist.keys())
        weights = list(dist.values())
        answer = rng.choices(choices, weights=weights, k=1)[0]
        return LLMResponse(
            text=str(answer),
            prompt_tokens=st_base_pt + overhead,
            completion_tokens=1,
            response_id=f"{persona['id_prefix']}-{digest:08x}",
            echoed_model=echoed_model,
            system_fingerprint=persona["system_fingerprint"] or None,
            latency_ms=round(110 + rng.uniform(0, 60), 1),
            supports_logprobs=True,
        )


# ---------------------------------------------------------------------------
# Unified Real HTTP Client
# ---------------------------------------------------------------------------


_API_RESOURCE = re.compile(
    r"/(?:chat/completions|completions|responses|messages|models(?:/[^/]+:generateContent)?)$",
    re.IGNORECASE,
)


def api_prefix(path: str) -> str:
    """Return the gateway path shared by different protocols on one relay."""
    base = path.rstrip("/")
    # Keep accepting pasted OpenAI endpoints with a duplicated resource.
    for _ in range(2):
        base = _API_RESOURCE.sub("", base).rstrip("/")
    segments = base.split("/")
    while segments and segments[-1].lower() in ("v1", "v1beta", ""):
        segments.pop()
    return "/".join(segments)


def _join_url(base_url: str, path: str) -> str:
    """Replace the protocol suffix only. Never append a path to the query string."""
    parts = urlsplit(base_url)
    prefix = api_prefix(parts.path)
    return urlunsplit((parts.scheme, parts.netloc, f"{prefix}/{path.lstrip('/')}", parts.query, ""))


def _openai_endpoint_url(base_url: str, resource: str) -> str:
    parts = urlsplit(base_url)
    base = api_prefix(parts.path)
    # Some OpenAI-compatible gateways use their own version or mount point.
    custom = base.endswith(("/v3", "/v4")) or "/compatible-mode/" in base
    explicit_version = parts.path[len(base):].lstrip("/").split("/", 1)[0].lower()
    if not custom or explicit_version in ("v1", "v1beta"):
        base += "/v1"
    path = f"{base}/{resource.lstrip('/')}"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _prefer_responses(endpoint: EndpointConfig) -> bool:
    """Respect an explicit mode or resource path before inferring an OpenAI model."""
    if endpoint.provider not in ("openai", "openai_compat"):
        return False
    if endpoint.api_mode != "auto":
        return endpoint.api_mode == "responses"
    url = urlsplit(endpoint.base_url)
    path = url.path.rstrip("/").lower()
    if path.endswith("/responses"):
        return True
    if path.endswith("/chat/completions"):
        return False
    name = endpoint.model.strip().lower().removeprefix("openai/")
    return (
        endpoint.provider == "openai" or url.hostname == "api.openai.com"
        or name.startswith(("gpt-", "chatgpt-"))
        or bool(re.match(r"^o[134](?:-|$)", name))
    )


def _switch_route(response: httpx.Response, endpoint: EndpointConfig, caps: EndpointCapabilities) -> bool:
    """Negotiate once before sampling. Never switch on auth or missing-model errors."""
    if (endpoint.api_mode != "auto" or caps.negotiated or caps.switched
            or urlsplit(endpoint.base_url).path.rstrip("/").lower().endswith(("/responses", "/chat/completions"))):
        return False
    if response.status_code not in (400, 404, 405):
        return False
    message = response.text.strip().lower()
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error") or payload
        if isinstance(error, dict):
            if error.get("code") in ("model_not_found", "invalid_api_key", "permission_denied"):
                return False
            error = error.get("message") or error.get("detail")
        if isinstance(error, str):
            message = error.strip().lower()
    hints = (
        ("v1/chat/completions", "chat completions endpoint")
        if caps.api_mode == "responses"
        else ("v1/responses", "responses endpoint", "not a chat model")
    )
    if any(hint in message for hint in hints):
        return True
    return (
        endpoint.provider in ("openai", "openai_compat")
        and response.status_code in (404, 405)
        and message in ("", "not found", "404 page not found", "method not allowed",
                        "cannot post /v1/chat/completions", "cannot post /v1/responses")
    )


_REASONING_KEYWORDS = ("gpt-5", "gpt-6", "o1", "o3", "o4", "reasoner", "deepseek-r1", "qwq", "thinking")


def _is_reasoning_model_name(model: str) -> bool:
    lower = model.lower()
    return any(k in lower for k in _REASONING_KEYWORDS)


_RE_RPM_ZH = re.compile(r"最多请求\s*(\d+)\s*次")
_RE_RPM_EN = re.compile(r"(\d+)\s*requests?\s*per\s*min", flags=re.IGNORECASE)


def _parse_rpm_interval(resp: httpx.Response) -> float:
    """Derive a safe per-request spacing (seconds) from a 429 response."""
    retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if retry_after:
        try:
            ra = float(retry_after)
            if ra > 0:
                return min(max(ra, 0.5), 10.0)
        except ValueError:
            pass
    text = resp.text or ""
    for pat in (_RE_RPM_ZH, _RE_RPM_EN):
        m = pat.search(text)
        if m:
            rpm = int(m.group(1))
            if rpm > 0:
                return min(max((60.0 / rpm) * 1.15, 0.25), 10.0)
    return 1.15


@dataclass
class EndpointCapabilities:
    """Cached per-endpoint protocol & parameter negotiation state."""

    api_mode: Literal["chat_completions", "responses"] = "chat_completions"
    token_param: Literal["max_tokens", "max_completion_tokens", "max_output_tokens"] | None = "max_tokens"
    supports_temperature: bool = True
    requires_reasoning: bool = False
    reasoning_effort: str | None = None
    min_tokens_single: int = 16
    min_tokens_tok: int = 16
    min_tokens_beh: int = 220
    min_tokens_hard: int = 512
    gemini_disable_thinking: bool = True
    negotiated: bool = False
    switched: bool = False
    min_request_interval_s: float = 0.0
    last_request_ts: float = 0.0
    rate_limit_hits: int = 0
    pinned: bool = False
    single_attempt: bool = False
    fixed_pair_limits: bool = False
    fixed_long_limits: bool = False
    direct_check: bool = False

    def fixed_limit(self, kind: str) -> bool:
        return self.pinned and (
            self.fixed_pair_limits or self.fixed_long_limits or kind in ("single_token", "tokenizer")
        )


OPUS_BEHAVIOR_LIMIT = 1024
DIRECT_LONG_LIMIT = 1024
PREFLIGHT_PROMPT = "Reply with ONLY the integer 7."


def initial_capabilities(endpoint: EndpointConfig) -> EndpointCapabilities:
    """Initial settings before provider negotiation, also used in offline plans."""
    caps = EndpointCapabilities()
    if endpoint.provider in ("openai", "xai", "openai_compat") and _is_reasoning_model_name(endpoint.model):
        caps.token_param = "max_completion_tokens"
        lower = endpoint.model.lower()
        if "gpt-6.2-sol" in lower or "gpt-6.3-astra" in lower:
            caps.requires_reasoning = True
            caps.supports_temperature = False
            caps.reasoning_effort = "low"
            caps.min_tokens_single = caps.min_tokens_tok = 256
        elif "gpt-5" in lower or "gpt-6" in lower:
            caps.reasoning_effort = "none"
    if endpoint.provider == "anthropic":
        claude_id = endpoint.model.casefold().replace(".", "-")
        if claude_id in {"claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"}:
            caps.supports_temperature = False
        if claude_id == "claude-opus-5-6":
            caps.min_tokens_beh = OPUS_BEHAVIOR_LIMIT
    if "claude-opus-5-5" in endpoint.model.lower().replace(".", "-"):
        caps.supports_temperature = False
        # Thinking is always on and consumes the same output budget as the answer.
        caps.requires_reasoning = True
        caps.min_tokens_single = caps.min_tokens_tok = 256
    gemini_id = endpoint.model.removeprefix("models/")
    if endpoint.provider == "gemini" and (gemini_id.startswith("gemini-4-") or gemini_id == "gemini-helium"):
        caps.gemini_disable_thinking = False
        caps.supports_temperature = False
        caps.reasoning_effort = "low"
        caps.min_tokens_single = caps.min_tokens_tok = 256
    if _prefer_responses(endpoint):
        caps.api_mode = "responses"
        caps.token_param = "max_output_tokens"
    return caps


def output_limit(caps: EndpointCapabilities, probe_kind: str, max_tokens: int) -> int:
    if probe_kind == "single_token":
        return max(max_tokens, caps.min_tokens_single)
    elif probe_kind == "tokenizer":
        return max(max_tokens, caps.min_tokens_tok)
    elif probe_kind == "hard":
        return max(max_tokens, caps.min_tokens_hard)
    else:
        return max(max_tokens, caps.min_tokens_beh)


class RequestStopped(RuntimeError):
    """An explicit local stop must escape retry and provider error handling."""

    def __init__(self, reason: Literal["request_limit", "cost_limit", "unpriced", "missing_key", "failed"]):
        self.reason = reason
        super().__init__(reason)


class ReferenceSettingsError(ValueError):
    """A signed reference cannot be applied to the selected target."""


def _reported_usage(data: dict, protocol: str) -> tuple[int | None, int | None]:
    """Retain only measured, non-negative integer counts on failed attempts."""
    usage = data.get("usageMetadata" if protocol == "gemini" else "usage")
    if not isinstance(usage, dict):
        usage = {}

    def count(key: str) -> int | None:
        n = usage.get(key)
        return n if type(n) is int and n >= 0 else None

    if protocol == "gemini":
        prompt, output = count("promptTokenCount"), count("candidatesTokenCount")
        if "thoughtsTokenCount" in usage:
            thoughts = count("thoughtsTokenCount")
            output = output + thoughts if output is not None and thoughts is not None else None
    elif protocol == "chat":
        prompt, output = count("prompt_tokens"), count("completion_tokens")
    else:
        prompt, output = count("input_tokens"), count("output_tokens")
    return prompt, output


def _rejected_reply(
    data: dict, protocol: str, latency_ms: float, error: str = "Provider did not return a complete answer",
) -> LLMResponse:
    """Count reported usage without admitting rejected text, IDs or arbitrary error strings."""
    prompt, output = _reported_usage(data, protocol)
    return LLMResponse(
        raw_error=error, prompt_tokens=prompt, completion_tokens=output, latency_ms=latency_ms,
    )


def _failed_envelope(data: dict) -> bool:
    return (
        (data.get("error") is not None and data.get("error") is not False)
        or data.get("type") == "error"
    )


def _unfinished(data: dict, at_limit: bool) -> bool:
    """Respect a reported failure while preserving the protocol's truncation marker."""
    status = data.get("status")
    return _failed_envelope(data) or (
        status not in (None, "completed") and not (at_limit and status == "incomplete")
    )


def _signed_truncation(
    data: dict, reason: str, latency_ms: float, *, tokenizer: bool = False,
) -> LLMResponse:
    """Reject the answer while retaining usage actually reported for this attempt."""
    gemini = reason == "MAX_TOKENS"
    usage = data.get("usageMetadata" if gemini else "usage")
    if not isinstance(usage, dict):
        usage = {}

    def count(key: str) -> int | None:
        value = usage.get(key)
        return value if type(value) is int and value >= 0 else None

    prompt, output = _reported_usage(data, "gemini" if gemini else "messages")
    response = LLMResponse(
        raw_error="Output truncated with signed reference settings",
        truncated=True,
        finish_reason=reason,
        prompt_tokens=prompt,
        completion_tokens=output,
        latency_ms=round(latency_ms, 1),
    )
    # The provider can finish metering the input before output hits its cap.
    # Never infer the count from the requested limit or from a reference.
    if (
        tokenizer
        and reason in {"max_output_tokens", "max_tokens", "MAX_TOKENS"}
        and not _failed_envelope(data)
        and data.get("status") in (None, "incomplete")
        and prompt is not None and 0 < prompt <= 10_000_000
        and output is not None and 0 < output <= 256
        and all(
            count(key) == 0
            for key in ("cache_read_input_tokens", "cache_creation_input_tokens")
            if key in usage
        )
        and all(
            count(key) == prompt
            for key in ("prompt_tokens", "input_tokens", "promptTokenCount")
            if key in usage
        )
        and all(
            count(key) == prompt + output
            for key in ("total_tokens", "totalTokenCount")
            if key in usage
        )
    ):
        response._measured_tokenizer_input = prompt
    return response


def reference_controls(
    target: EndpointConfig, ref: FingerprintProfile | None, *, direct_check: bool = False,
) -> tuple[EndpointConfig, EndpointCapabilities]:
    """Allow only known, bounded combinations from a verified standard reference."""
    from verityprobe.coded import CodedRow, signed_version

    if (
        ref is None or ref.source != "official" or ref.depth != "standard"
        or not ref.single_token or target.base_url.startswith("mock://")
        or not all(isinstance(r, CodedRow) and r._release_version for r in ref.single_token.values())
    ):
        raise ReferenceSettingsError("需要与对照 ID 完全匹配的签名标准档指纹。")
    if type(direct_check) is not bool or (direct_check and signed_version(ref) != 3):
        raise ReferenceSettingsError("直接替换核验需要 V3 签名基准。")
    settings = ref.sampling_settings
    mode = settings.get("api_mode")
    effort = settings.get("reasoning_effort")
    temp = settings.get("supports_temperature")
    controls = (ref.provider, mode, settings.get("token_param"), effort, temp)
    supported = (
        ("openai", "responses", "max_output_tokens", "none", True),
        ("openai", "responses", "max_output_tokens", "low", False),
        ("anthropic", "messages", "max_tokens", None, False),
        ("gemini", "generateContent", "maxOutputTokens", "low", False),
    )
    if (
        type(temp) is not bool or controls not in supported
        or settings.get("min_tokens_single") != 256
    ):
        raise ReferenceSettingsError("该基准的采样参数暂不支持自动对齐。")
    ep = target.model_copy()
    if ref.provider == "openai":
        if (
            ep.provider not in ("openai", "openai_compat")
            or ep.api_mode not in ("auto", "responses")
            or urlsplit(ep.base_url).path.lower().rstrip("/").endswith("/chat/completions")
        ):
            raise ReferenceSettingsError("请使用与签名基准相同的 Responses 协议。")
        ep.api_mode = "responses"
    elif ep.provider != ref.provider:
        raise ReferenceSettingsError("目标协议与签名基准不同，请选择对应的原生协议。")
    caps = initial_capabilities(ep)
    caps.supports_temperature = temp
    caps.reasoning_effort = effort
    caps.requires_reasoning = effort == "low" or ep.provider == "anthropic"
    caps.min_tokens_single = caps.min_tokens_tok = 256
    if ep.provider == "anthropic":
        caps.min_tokens_beh = OPUS_BEHAVIOR_LIMIT if ref.model_id == "claude-opus-5-6" else 220
    # The six additions in release 3 used a fixed 1024-token budget for
    # both long-task groups. This does not authorize optional usage probes.
    if signed_version(ref) == 3 and ref.model_id in {
        "gpt-6.2-sol", "gpt-6.1-terra", "claude-fable-5-2",
        "claude-sonnet-5-6", "gemini-4-neon", "gemini-helium",
    }:
        caps.min_tokens_beh = caps.min_tokens_hard = 1024
        caps.fixed_long_limits = True
    if direct_check:
        # The opt-in comparison uses one long-task ceiling, including for aliases.
        # Reject truncated replies even when part of the answer is visible.
        caps.direct_check = True
        caps.min_tokens_beh = caps.min_tokens_hard = DIRECT_LONG_LIMIT
        caps.fixed_long_limits = True
    caps.pinned = True
    return ep, caps


class UnifiedLLMClient:
    """Async multi-provider LLM client with parameter auto-adaptation & capability caching."""

    def __init__(
        self, mock_backend: MockLLMBackend | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        *, before_request: Callable[[httpx.Request], Awaitable[None]] | None = None,
    ) -> None:
        self._before_request = before_request
        self._scoped_caps: dict[int, EndpointCapabilities] = {}
        self._mock = mock_backend or MockLLMBackend()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._caps_cache: dict[tuple[str, str, str, str], EndpointCapabilities] = {}
        self._pace_locks: dict[tuple[str, str, str, str], asyncio.Lock] = {}

    def _endpoint_key(self, endpoint: EndpointConfig) -> tuple[str, str, str, str]:
        return (endpoint.base_url.rstrip("/"), endpoint.model, endpoint.provider, endpoint.api_mode)

    def _get_pace_lock(self, key: tuple[str, str, str, str]) -> asyncio.Lock:
        lock = self._pace_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._pace_locks[key] = lock
        return lock

    async def _wait_for_pace(self, endpoint: EndpointConfig, caps: EndpointCapabilities) -> None:
        if caps.min_request_interval_s <= 0:
            return
        if self._transport is not None:
            # Keep MockTransport unit tests instant while still recording pacing state
            caps.last_request_ts = time.monotonic()
            return
        lock = self._get_pace_lock(self._endpoint_key(endpoint))
        async with lock:
            now = time.monotonic()
            elapsed = now - caps.last_request_ts
            wait_s = caps.min_request_interval_s - elapsed
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            caps.last_request_ts = time.monotonic()

    async def _backoff_sleep(self, seconds: float) -> None:
        if self._transport is not None:
            await asyncio.sleep(min(seconds, 0.02))
        else:
            await asyncio.sleep(seconds)

    @contextmanager
    def use_reference(
        self, target: EndpointConfig, ref: FingerprintProfile | None, *,
        pair: bool = False, direct_check: bool = False,
    ) -> Iterator[EndpointConfig]:
        # Each run owns its endpoint copy, even if two jobs use the same URL and alias.
        if pair and direct_check:
            raise ReferenceSettingsError("直接替换核验不能与双型号溯源一起使用。")
        ep, caps = reference_controls(target, ref, direct_check=direct_check)
        caps.fixed_pair_limits = pair
        if pair and ep.provider == "anthropic":
            # One budget for either Claude model, independent of the requested alias.
            caps.min_tokens_beh = OPUS_BEHAVIOR_LIMIT
            caps.min_tokens_hard = 1024
        with self.use_capabilities(ep, caps) as bound:
            yield bound

    @contextmanager
    def use_capabilities(
        self, target: EndpointConfig, caps: EndpointCapabilities
    ) -> Iterator[EndpointConfig]:
        """Keep alias negotiation private to one scan, including its optional repeat."""
        ep = target.model_copy()
        self._scoped_caps[id(ep)] = caps
        try:
            yield ep
        finally:
            del self._scoped_caps[id(ep)]

    @contextmanager
    def repeat_settings(self, target: EndpointConfig) -> Iterator[EndpointConfig]:
        """Freeze the negotiated protocol for one follow-up without mutating the cache."""
        caps = replace(self._get_caps(target), negotiated=True, pinned=True, single_attempt=True)
        with self.use_capabilities(target, caps) as bound:
            yield bound

    def _get_caps(self, endpoint: EndpointConfig) -> EndpointCapabilities:
        if id(endpoint) in self._scoped_caps:
            return self._scoped_caps[id(endpoint)]
        key = self._endpoint_key(endpoint)
        caps = self._caps_cache.get(key)
        if caps is not None:
            return caps
        caps = initial_capabilities(endpoint)
        self._caps_cache[key] = caps
        return caps

    def _build_client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"follow_redirects": False, "trust_env": True}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        elif server_enabled():
            from verityprobe.egress import PublicTransport

            kwargs.update(transport=PublicTransport(), trust_env=False)
        if self._before_request is not None:
            kwargs["event_hooks"] = {"request": [self._before_request]}
        return httpx.AsyncClient(**kwargs)

    async def __aenter__(self) -> UnifiedLLMClient:
        self._client = self._build_client()
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def sampling_settings(self, endpoint: EndpointConfig) -> dict[str, Any]:
        """Report the final negotiated settings without headers or credentials."""
        if endpoint.provider == "mock" or endpoint.base_url.startswith("mock://"):
            return {"api_mode": "mock", "supports_temperature": True, "reasoning_effort": None}
        caps = self._get_caps(endpoint)
        return {
            "api_mode": {"anthropic": "messages", "gemini": "generateContent"}.get(
                endpoint.provider, caps.api_mode
            ),
            "token_param": "maxOutputTokens" if endpoint.provider == "gemini" else caps.token_param,
            "reasoning_effort": caps.reasoning_effort,
            "supports_temperature": caps.supports_temperature,
            "min_tokens_single": caps.min_tokens_single,
        }

    def configure_alias(
        self, target: EndpointConfig, reference: EndpointConfig | FingerprintProfile
    ) -> None:
        """Request the same decoding controls when the relay uses an opaque alias.

        Copy only non-secret model defaults. Never share tokens, headers, routes,
        limits learned from another account, or mutable capability objects.
        """
        name = reference.model if isinstance(reference, EndpointConfig) else reference.model_id
        if target.model == name or target.provider not in ("openai", "openai_compat", "anthropic"):
            return
        alias = self._get_caps(target)
        if alias.negotiated:
            return
        if isinstance(reference, EndpointConfig):
            settings = self.sampling_settings(reference)
        else:
            settings = reference.sampling_settings
        if settings.get("supports_temperature") is False:
            alias.supports_temperature = False
        if "claude-opus-5-5" in name.lower().replace(".", "-"):
            alias.requires_reasoning = True
            alias.min_tokens_single = alias.min_tokens_tok = 256
        if target.provider == "anthropic":
            if reference.provider == "anthropic" and name.casefold().replace(".", "-") == "claude-opus-5-6":
                alias.min_tokens_beh = OPUS_BEHAVIOR_LIMIT
            return
        effort = settings.get("reasoning_effort")
        if reference.provider == "openai" and effort in ("none", "minimal", "low", "medium", "high", "xhigh"):
            alias.reasoning_effort = effort
            alias.requires_reasoning = any(m in name.lower() for m in ("gpt-6.2-sol", "gpt-6.3-astra"))
            if alias.api_mode != "responses":
                alias.token_param = "max_completion_tokens"
            if alias.requires_reasoning:
                alias.min_tokens_single = alias.min_tokens_tok = 256

    async def preflight(self, endpoint: EndpointConfig) -> dict[str, Any]:
        """Run one cheap probe to verify connectivity, credentials, and auto-negotiate params."""
        if endpoint.provider == "mock" or endpoint.base_url.startswith("mock://"):
            return {
                "ok": True,
                "error": None,
                "sample_text": "7",
                "prompt_tokens": 12,
                "api_mode": "mock",
                "token_param": "max_tokens",
                "reasoning_effort": None,
                "supports_temperature": True,
                "latency_ms": 1.0,
            }

        resp = await self.complete(
            endpoint,
            PREFLIGHT_PROMPT,
            max_tokens=16,
            temperature=1.0,
            probe_id="preflight",
            probe_kind="single_token",
        )
        ok = resp.raw_error is None and bool(resp.text.strip())
        err = resp.raw_error
        if not err and not resp.text.strip():
            err = "接口返回 HTTP 200 但内容为空（可能思考 Token 耗尽了输出上限，或模型响应格式不兼容）"
        return {
            "ok": ok,
            "error": err,
            "sample_text": resp.text.strip()[:80],
            "prompt_tokens": resp.prompt_tokens,
            **self.sampling_settings(endpoint),
            "latency_ms": resp.latency_ms,
        }

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def list_models(self, endpoint: EndpointConfig) -> set[str] | None:
        """Fetch available model IDs from provider endpoint, or None on error."""
        if endpoint.provider == "mock" or endpoint.base_url.startswith("mock://"):
            return await self._mock.list_models(endpoint)

        client = self._get_client()
        timeout = httpx.Timeout(min(endpoint.timeout_s, 15.0))
        try:
            if endpoint.provider == "anthropic":
                url = _join_url(endpoint.base_url, "/v1/models")
                headers = {
                    "x-api-key": endpoint.api_key,
                    "anthropic-version": "2023-06-01",
                    **endpoint.extra_headers,
                }
                resp = await client.get(url, headers=headers, timeout=timeout)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                return {str(item["id"]) for item in data.get("data", []) if "id" in item}

            if endpoint.provider == "gemini":
                url = _join_url(endpoint.base_url, "/v1beta/models")
                headers = {"x-goog-api-key": endpoint.api_key, **endpoint.extra_headers}
                resp = await client.get(url, headers=headers, timeout=timeout)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                models: set[str] = set()
                for item in data.get("models", []):
                    name = str(item.get("name", ""))
                    if name.startswith("models/"):
                        models.add(name[len("models/") :])
                    elif name:
                        models.add(name)
                return models

            # OpenAI / xAI / OpenAI-compatible
            url = _openai_endpoint_url(endpoint.base_url, "/models")
            headers = {"Authorization": f"Bearer {endpoint.api_key}", **endpoint.extra_headers}
            resp = await client.get(url, headers=headers, timeout=timeout)
            if resp.status_code != 200:
                return None
            data = resp.json()
            return {str(item["id"]) for item in data.get("data", []) if "id" in item}
        except RequestStopped:
            raise
        except Exception:  # noqa: BLE001
            return None

    async def complete(
        self,
        endpoint: EndpointConfig,
        prompt: str,
        *,
        max_tokens: int = 16,
        temperature: float = 1.0,
        probe_id: str = "",
        probe_kind: str = "single_token",
    ) -> LLMResponse:
        """Accept only visible answers and keep echoed credentials out of reports."""
        try:
            response = await self._complete(
                endpoint, prompt, max_tokens=max_tokens, temperature=temperature,
                probe_id=probe_id, probe_kind=probe_kind,
            )
        except (ValueError, AttributeError, IndexError, TypeError):
            return LLMResponse(raw_error="Invalid provider response")
        for field in ("raw_error", "text", "response_id", "echoed_model", "system_fingerprint"):
            value = getattr(response, field)
            if value and endpoint.api_key and endpoint.api_key in value:
                setattr(response, field, value.replace(endpoint.api_key, "[REDACTED]"))
        if response.raw_error:
            response.raw_error = response.raw_error[:240]
        return response

    async def _complete(
        self, endpoint: EndpointConfig, prompt: str, *, max_tokens: int,
        temperature: float, probe_id: str, probe_kind: str,
    ) -> LLMResponse:
        if endpoint.provider == "mock" or endpoint.base_url.startswith("mock://"):
            return await self._mock.complete(
                endpoint,
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                probe_id=probe_id,
                probe_kind=probe_kind,
            )

        caps = self._get_caps(endpoint)
        effective_max = output_limit(caps, probe_kind, max_tokens)

        if endpoint.provider == "anthropic":
            return await self._call_anthropic(
                endpoint, prompt, max_tokens=effective_max, temperature=temperature, probe_kind=probe_kind
            )
        if endpoint.provider == "gemini":
            return await self._call_gemini(
                endpoint, prompt, caps=caps, max_tokens=effective_max, temperature=temperature, probe_kind=probe_kind
            )
        if caps.api_mode == "responses":
            return await self._call_openai_responses(
                endpoint, prompt, caps=caps, max_tokens=effective_max, temperature=temperature, probe_kind=probe_kind
            )
        return await self._call_openai_compat(
            endpoint, prompt, caps=caps, max_tokens=effective_max, temperature=temperature, probe_kind=probe_kind
        )

    def _bump_min_tokens(self, caps: EndpointCapabilities, probe_kind: str, value: int) -> None:
        if probe_kind == "hard":
            caps.min_tokens_hard = max(caps.min_tokens_hard, max(value, 1024))
        elif probe_kind == "behavioral":
            caps.min_tokens_beh = max(caps.min_tokens_beh, value)
        elif probe_kind == "tokenizer":
            caps.min_tokens_tok = max(caps.min_tokens_tok, value)
        else:
            caps.min_tokens_single = max(caps.min_tokens_single, value)

    async def reasoning_probe(self, endpoint: EndpointConfig, prompt: str) -> bytes:
        """One Responses request under the signed pair's pinned controls, without retries."""
        caps = self._scoped_caps.get(id(endpoint))
        if (
            caps is None or not caps.pinned or not caps.fixed_pair_limits
            or endpoint.provider not in ("openai", "openai_compat")
            or endpoint.api_mode != "responses" or caps.api_mode != "responses"
            or caps.reasoning_effort != "low" or caps.supports_temperature
        ):
            raise ReferenceSettingsError("推理用量复核要求固定的 Responses 低推理设置。")
        return await self._bounded_usage_request(
            endpoint, caps, _openai_endpoint_url(endpoint.base_url, "/responses"),
            {"Authorization": f"Bearer {endpoint.api_key}"},
            {"model": endpoint.model, "input": prompt, "store": False,
             "reasoning": {"effort": "low"}, "max_output_tokens": 2048},
        )

    async def native_usage_probe(self, endpoint: EndpointConfig, prompt: str) -> bytes:
        """One fixed native request, without negotiation, fallback or retries."""
        caps = self._scoped_caps.get(id(endpoint))
        if (
            not caps or not caps.pinned or not caps.fixed_pair_limits
            or endpoint.api_mode != "auto" or caps.supports_temperature
        ):
            raise ReferenceSettingsError("原生用量复核要求固定的签名双型号设置。")
        if endpoint.provider == "anthropic" and caps.reasoning_effort is None:
            url = _join_url(endpoint.base_url, "/v1/messages")
            headers = {"x-api-key": endpoint.api_key, "anthropic-version": "2023-06-01"}
            body = {
                "model": endpoint.model, "max_tokens": 2048,
                "messages": [{"role": "user", "content": prompt}],
            }
        elif endpoint.provider == "gemini" and caps.reasoning_effort == "low":
            model = endpoint.model.removeprefix("models/")
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:-]*", model):
                raise ReferenceSettingsError("请使用有效的 Gemini 型号或别名。")
            url = _join_url(endpoint.base_url, f"/v1beta/models/{model}:generateContent")
            headers = {"x-goog-api-key": endpoint.api_key}
            body = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 2048, "thinkingConfig": {"thinkingLevel": "low"}},
            }
        else:
            raise ReferenceSettingsError("原生用量复核设置不匹配。")
        return await self._bounded_usage_request(endpoint, caps, url, headers, body)

    async def _bounded_usage_request(self, endpoint, caps, url, headers, body) -> bytes:
        # Reuse the job's egress checks, request hooks, timeout and connection pool.
        await self._wait_for_pace(endpoint, caps)
        async with self._get_client().stream(
            "POST", url, headers={**headers, **endpoint.extra_headers}, json=body,
            timeout=httpx.Timeout(endpoint.timeout_s),
        ) as response:
            if response.status_code != 200:
                raise httpx.HTTPStatusError("Reasoning probe failed", request=response.request, response=response)
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(chunk) + len(body) > 2_000_000:
                    raise ResponseTooLarge("Reasoning response too large")
                body.extend(chunk)
            return bytes(body)

    async def _call_openai_responses(
        self,
        endpoint: EndpointConfig,
        prompt: str,
        *,
        caps: EndpointCapabilities,
        max_tokens: int,
        temperature: float,
        probe_kind: str,
    ) -> LLMResponse:
        client = self._get_client()
        url = _openai_endpoint_url(endpoint.base_url, "/responses")
        headers = {
            "Authorization": f"Bearer {endpoint.api_key}",
            "Content-Type": "application/json",
            **endpoint.extra_headers,
        }
        cur_limit = max(max_tokens, 16)
        tried_disable_reasoning = False
        tried_bump_tokens = False
        timeout = httpx.Timeout(endpoint.timeout_s)

        for attempt in range(6):
            payload: dict[str, Any] = {
                "model": endpoint.model,
                "input": prompt,
                "store": False,
                "max_output_tokens": cur_limit,
            }
            if caps.supports_temperature:
                payload["temperature"] = temperature
            if caps.reasoning_effort is not None:
                payload["reasoning"] = {"effort": caps.reasoning_effort}

            await self._wait_for_pace(endpoint, caps)
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            except RequestStopped:
                raise
            except Exception as exc:  # noqa: BLE001
                return LLMResponse(
                    raw_error=describe_failure(*classify_failure(exc)),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if caps.single_attempt and resp.status_code != 200:
                return LLMResponse(raw_error="Repeat request failed", latency_ms=latency_ms)
            if attempt < 5 and _switch_route(resp, endpoint, caps):
                caps.switched = True
                caps.api_mode = "chat_completions"
                caps.token_param = "max_completion_tokens" if _is_reasoning_model_name(endpoint.model) or caps.reasoning_effort else "max_tokens"
                return await self._call_openai_compat(
                    endpoint, prompt, caps=caps, max_tokens=cur_limit,
                    temperature=temperature, probe_kind=probe_kind,
                )

            if caps.pinned and resp.status_code == 400:
                return LLMResponse(raw_error="HTTP 400: signed reference settings rejected", latency_ms=latency_ms)
            if resp.status_code == 400 and attempt < 5:
                body_lower = resp.text.lower()
                changed = False
                if ("reasoning" in body_lower) and ("reasoning" in payload):
                    if caps.reasoning_effort == "none" and any(k in body_lower for k in ("low", "minimal", "not supported", "invalid")):
                        caps.reasoning_effort = "low" if "low" in body_lower else None
                    else:
                        caps.reasoning_effort = None
                    changed = True
                if "temperature" in body_lower and ("temperature" in payload):
                    caps.supports_temperature = False
                    changed = True
                if "max_output_tokens" in body_lower and cur_limit < 32:
                    cur_limit = 32
                    self._bump_min_tokens(caps, probe_kind, 32)
                    changed = True
                if changed:
                    continue

            if resp.status_code == 429 and attempt < 5:
                caps.rate_limit_hits += 1
                interval = _parse_rpm_interval(resp)
                caps.min_request_interval_s = max(caps.min_request_interval_s, interval)
                await self._backoff_sleep(min(2.0 * (attempt + 1), 12.0))
                continue

            if resp.status_code in (502, 503, 504) and attempt < 5:
                await self._backoff_sleep(0.5 * (attempt + 1))
                continue

            if resp.status_code >= 300:
                return LLMResponse(
                    raw_error=f"HTTP {resp.status_code}: {resp.text}",
                    latency_ms=latency_ms,
                )

            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001
                return LLMResponse(raw_error=f"Invalid JSON: {exc}", latency_ms=latency_ms)

            if not isinstance(data, dict):
                return LLMResponse(raw_error="Invalid Responses result", latency_ms=latency_ms)
            if _failed_envelope(data) or data.get("refusal"):
                return _rejected_reply(data, "responses", latency_ms, "Invalid Responses result")
            status = data.get("status")
            incomplete = (data.get("incomplete_details") or {}).get("reason")
            is_truncated = incomplete == "max_output_tokens"
            if status not in (None, "completed", "incomplete") or (
                not is_truncated and (status == "incomplete" or incomplete)
            ):
                return _rejected_reply(data, "responses", latency_ms, "Response did not complete")
            # Raw HTTP returns output items. Ignore reasoning and tool calls.
            # Some compatible servers instead expose only the SDK-style output_text.
            chunks: list[str] = []
            for item in data.get("output") or []:
                if not isinstance(item, dict) or item.get("type") == "refusal" or item.get("refusal"):
                    return _rejected_reply(data, "responses", latency_ms)
                if item.get("type") not in (None, "message"):
                    continue
                if item.get("role") not in (None, "assistant"):
                    continue
                if not is_truncated and item.get("status") not in (None, "completed"):
                    return _rejected_reply(data, "responses", latency_ms, "Incomplete output message")
                for part in item.get("content") or []:
                    if not isinstance(part, dict):
                        return _rejected_reply(data, "responses", latency_ms)
                    if part.get("type") == "refusal" or part.get("refusal"):
                        return _rejected_reply(data, "responses", latency_ms, "Response refused")
                    if part.get("type") in ("output_text", "text"):
                        if not isinstance(part.get("text"), str):
                            return _rejected_reply(data, "responses", latency_ms)
                        chunks.append(part["text"])
            text = "".join(chunks)
            if not data.get("output") and "output_text" in data:
                if not isinstance(data["output_text"], str) and not is_truncated:
                    return _rejected_reply(data, "responses", latency_ms)
                text = data["output_text"] if isinstance(data["output_text"], str) else ""
            if is_truncated and caps.fixed_limit(probe_kind):
                return _signed_truncation(
                    data, incomplete, latency_ms,
                    tokenizer=caps.direct_check and probe_kind == "tokenizer" and resp.status_code == 200,
                )
            if is_truncated and (not text.strip() or probe_kind == "single_token") and attempt < 4:
                if not tried_disable_reasoning and not caps.requires_reasoning and caps.reasoning_effort != "none":
                    caps.reasoning_effort = "none"
                    tried_disable_reasoning = True
                    continue
                if not tried_bump_tokens:
                    cur_limit = max(cur_limit * 2, 640 if probe_kind == "behavioral" else 256)
                    self._bump_min_tokens(caps, probe_kind, cur_limit)
                    tried_bump_tokens = True
                    continue
            if is_truncated and probe_kind == "single_token":
                return LLMResponse(
                    raw_error="Output truncated at token limit",
                    finish_reason=incomplete,
                    truncated=True,
                    latency_ms=round(latency_ms, 1),
                )

            caps.negotiated = True
            usage = data.get("usage") or {}
            return LLMResponse(
                text=text,
                prompt_tokens=usage.get("input_tokens"),
                completion_tokens=usage.get("output_tokens"),
                response_id=data.get("id"),
                echoed_model=data.get("model"),
                finish_reason=incomplete,
                truncated=is_truncated,
                latency_ms=round(latency_ms, 1),
            )

        return LLMResponse(raw_error="Exhausted retries")

    async def _call_openai_compat(
        self,
        endpoint: EndpointConfig,
        prompt: str,
        *,
        caps: EndpointCapabilities,
        max_tokens: int,
        temperature: float,
        probe_kind: str,
    ) -> LLMResponse:
        client = self._get_client()
        url = _openai_endpoint_url(endpoint.base_url, "/chat/completions")
        headers = {
            "Authorization": f"Bearer {endpoint.api_key}",
            "Content-Type": "application/json",
            **endpoint.extra_headers,
        }
        cur_limit = max(max_tokens, 16)
        tried_disable_reasoning = False
        tried_bump_tokens = False
        timeout = httpx.Timeout(endpoint.timeout_s)

        for attempt in range(6):
            payload: dict[str, Any] = {
                "model": endpoint.model,
                "messages": [{"role": "user", "content": prompt}],
            }
            if caps.token_param == "max_completion_tokens":
                payload["max_completion_tokens"] = cur_limit
            elif caps.token_param == "max_tokens":
                payload["max_tokens"] = cur_limit
            if caps.supports_temperature:
                payload["temperature"] = temperature
            if caps.reasoning_effort is not None:
                payload["reasoning_effort"] = caps.reasoning_effort

            await self._wait_for_pace(endpoint, caps)
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            except RequestStopped:
                raise
            except Exception as exc:  # noqa: BLE001
                return LLMResponse(
                    raw_error=describe_failure(*classify_failure(exc)),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if caps.single_attempt and resp.status_code != 200:
                return LLMResponse(raw_error="Repeat request failed", latency_ms=latency_ms)
            if attempt < 5 and _switch_route(resp, endpoint, caps):
                caps.switched = True
                caps.api_mode = "responses"
                caps.token_param = "max_output_tokens"
                return await self._call_openai_responses(
                    endpoint,
                    prompt,
                    caps=caps,
                    max_tokens=cur_limit,
                    temperature=temperature,
                    probe_kind=probe_kind,
                )

            if resp.status_code == 400 and attempt < 5:
                body_lower = resp.text.lower()
                changed = False
                if "max_completion_tokens" in body_lower and "max_tokens" in payload:
                    caps.token_param = "max_completion_tokens"
                    changed = True
                elif "max_completion_tokens" in body_lower and "max_completion_tokens" in payload:
                    caps.token_param = "max_tokens"
                    changed = True
                elif "max_tokens" in body_lower and "max_tokens" in payload:
                    caps.token_param = "max_completion_tokens"
                    changed = True
                if "reasoning_effort" in body_lower and ("reasoning_effort" in payload):
                    if caps.reasoning_effort == "none" and any(k in body_lower for k in ("low", "minimal")):
                        caps.reasoning_effort = "low" if "low" in body_lower else "minimal"
                    else:
                        caps.reasoning_effort = None
                    changed = True
                if "temperature" in body_lower and ("temperature" in payload):
                    caps.supports_temperature = False
                    changed = True
                if ("at least" in body_lower or "minimum" in body_lower) and cur_limit < 32:
                    cur_limit = 32
                    self._bump_min_tokens(caps, probe_kind, 32)
                    changed = True
                if changed:
                    continue

            if resp.status_code == 429 and attempt < 5:
                caps.rate_limit_hits += 1
                interval = _parse_rpm_interval(resp)
                caps.min_request_interval_s = max(caps.min_request_interval_s, interval)
                await self._backoff_sleep(min(2.0 * (attempt + 1), 12.0))
                continue

            if resp.status_code in (502, 503, 504) and attempt < 5:
                await self._backoff_sleep(0.5 * (attempt + 1))
                continue

            if resp.status_code >= 300:
                return LLMResponse(
                    raw_error=f"HTTP {resp.status_code}: {resp.text}",
                    latency_ms=latency_ms,
                )

            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001
                return LLMResponse(raw_error=f"Invalid JSON: {exc}", latency_ms=latency_ms)

            choices = data.get("choices") or []
            finish_reason = choices[0].get("finish_reason") if choices else None
            if _unfinished(data, finish_reason == "length"):
                return _rejected_reply(data, "chat", latency_ms)
            text = ""
            if choices:
                msg = choices[0].get("message") or {}
                if (
                    finish_reason not in (None, "stop", "length")
                    or msg.get("role") not in (None, "assistant")
                    or msg.get("refusal") or msg.get("tool_calls") or msg.get("function_call")
                ):
                    return _rejected_reply(data, "chat", latency_ms)
                content = msg.get("content")
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    parts = []
                    for part in content:
                        if not isinstance(part, dict) or part.get("type") == "refusal":
                            return _rejected_reply(data, "chat", latency_ms)
                        if part.get("type") in (None, "text", "output_text"):
                            if not isinstance(part.get("text"), str):
                                return _rejected_reply(data, "chat", latency_ms)
                            parts.append(part["text"])
                    text = "".join(parts)
                elif finish_reason != "length" and "content" in msg:
                    return _rejected_reply(data, "chat", latency_ms)

            is_truncated = finish_reason == "length"
            if is_truncated and caps.single_attempt:
                return LLMResponse(raw_error="Repeat truncated", truncated=True, latency_ms=latency_ms,
                                   prompt_tokens=(data.get("usage") or {}).get("prompt_tokens"),
                                   completion_tokens=(data.get("usage") or {}).get("completion_tokens"))
            if is_truncated and (not text.strip() or probe_kind == "single_token") and attempt < 4:
                if not tried_disable_reasoning and not caps.requires_reasoning and caps.reasoning_effort != "none":
                    caps.reasoning_effort = "none"
                    tried_disable_reasoning = True
                    continue
                if not tried_bump_tokens:
                    cur_limit = max(cur_limit * 2, 640 if probe_kind == "behavioral" else 256)
                    self._bump_min_tokens(caps, probe_kind, cur_limit)
                    tried_bump_tokens = True
                    continue
            if is_truncated and probe_kind == "single_token":
                return LLMResponse(
                    raw_error="Output truncated at token limit",
                    finish_reason=finish_reason,
                    truncated=True,
                    latency_ms=round(latency_ms, 1),
                )

            caps.negotiated = True
            usage = data.get("usage") or {}
            return LLMResponse(
                text=text,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                response_id=data.get("id"),
                echoed_model=data.get("model"),
                system_fingerprint=data.get("system_fingerprint"),
                finish_reason=finish_reason,
                truncated=is_truncated,
                latency_ms=round(latency_ms, 1),
            )

        return LLMResponse(raw_error="Exhausted retries")

    async def _call_anthropic(
        self,
        endpoint: EndpointConfig,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        probe_kind: str,
    ) -> LLMResponse:
        client = self._get_client()
        url = _join_url(endpoint.base_url, "/v1/messages")
        headers = {
            "x-api-key": endpoint.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            **endpoint.extra_headers,
        }
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        timeout = httpx.Timeout(endpoint.timeout_s)

        caps = self._get_caps(endpoint)
        if caps.supports_temperature:
            payload["temperature"] = min(max(temperature, 0.0), 1.0)
        for attempt in range(6):
            await self._wait_for_pace(endpoint, caps)
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            except RequestStopped:
                raise
            except Exception as exc:  # noqa: BLE001
                return LLMResponse(
                    raw_error=describe_failure(*classify_failure(exc)),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if caps.pinned and resp.status_code == 400:
                return LLMResponse(raw_error="HTTP 400: signed reference settings rejected", latency_ms=latency_ms)
            if resp.status_code == 400 and "temperature" in resp.text.lower() and "temperature" in payload:
                caps.supports_temperature = False
                payload.pop("temperature")
                continue

            if resp.status_code == 429 and attempt < 5:
                caps.rate_limit_hits += 1
                interval = _parse_rpm_interval(resp)
                caps.min_request_interval_s = max(caps.min_request_interval_s, interval)
                await self._backoff_sleep(min(2.0 * (attempt + 1), 12.0))
                continue

            if resp.status_code in (529, 502, 503) and attempt < 5:
                await self._backoff_sleep(0.5 * (attempt + 1))
                continue

            if resp.status_code >= 300:
                return LLMResponse(
                    raw_error=f"HTTP {resp.status_code}: {resp.text}",
                    latency_ms=latency_ms,
                )

            data = resp.json()
            stop_reason = data.get("stop_reason")
            is_truncated = stop_reason == "max_tokens"
            if is_truncated and caps.fixed_limit(probe_kind):
                return _signed_truncation(
                    data, stop_reason, latency_ms,
                    tokenizer=caps.direct_check and probe_kind == "tokenizer" and resp.status_code == 200,
                )
            if (
                _unfinished(data, is_truncated) or data.get("role") not in (None, "assistant")
                or stop_reason not in (None, "end_turn", "stop_sequence", "max_tokens")
            ):
                return _rejected_reply(data, "messages", latency_ms)
            chunks = []
            for block in data.get("content") or []:
                if not isinstance(block, dict) or block.get("type") in ("refusal", "tool_use", "server_tool_use"):
                    return _rejected_reply(data, "messages", latency_ms)
                if block.get("type") == "text":
                    if not isinstance(block.get("text"), str):
                        return _rejected_reply(data, "messages", latency_ms)
                    chunks.append(block["text"])
            text = "".join(chunks)
            if is_truncated and (not text.strip() or probe_kind == "single_token"):
                if probe_kind == "behavioral" and caps.min_tokens_beh == OPUS_BEHAVIOR_LIMIT:
                    return LLMResponse(
                        raw_error="Behavioral output truncated at token limit", truncated=True,
                        finish_reason=stop_reason, latency_ms=round(latency_ms, 1),
                    )
                if attempt < 5 and payload["max_tokens"] == max_tokens:
                    payload["max_tokens"] = max(256, 2 * max_tokens)
                    self._bump_min_tokens(caps, probe_kind, payload["max_tokens"])
                    continue
                return LLMResponse(
                    raw_error="Output truncated at token limit" if text.strip() else "Output truncated before visible answer",
                    finish_reason=stop_reason,
                    truncated=True,
                    latency_ms=round(latency_ms, 1),
                )
            caps.negotiated = True
            usage = data.get("usage") or {}
            return LLMResponse(
                text=text,
                prompt_tokens=usage.get("input_tokens"),
                completion_tokens=usage.get("output_tokens"),
                response_id=data.get("id"),
                echoed_model=data.get("model"),
                finish_reason=stop_reason,
                truncated=is_truncated,
                latency_ms=round(latency_ms, 1),
            )

        return LLMResponse(raw_error="Exhausted retries")

    async def _call_gemini(
        self,
        endpoint: EndpointConfig,
        prompt: str,
        *,
        caps: EndpointCapabilities,
        max_tokens: int,
        temperature: float,
        probe_kind: str,
    ) -> LLMResponse:
        client = self._get_client()
        model_id = endpoint.model.removeprefix("models/")
        url = _join_url(endpoint.base_url, f"/v1beta/models/{model_id}:generateContent")
        headers = {
            "x-goog-api-key": endpoint.api_key,
            "content-type": "application/json",
            **endpoint.extra_headers,
        }
        cur_limit = max_tokens
        timeout = httpx.Timeout(endpoint.timeout_s)

        for attempt in range(6):
            gen_cfg: dict[str, Any] = {"maxOutputTokens": cur_limit}
            if caps.supports_temperature:
                gen_cfg["temperature"] = temperature
            if caps.reasoning_effort:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": caps.reasoning_effort}
            elif caps.gemini_disable_thinking:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            await self._wait_for_pace(endpoint, caps)
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            except RequestStopped:
                raise
            except Exception as exc:  # noqa: BLE001
                return LLMResponse(
                    raw_error=describe_failure(*classify_failure(exc)),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if caps.single_attempt and resp.status_code != 200:
                return LLMResponse(raw_error="Repeat request failed", latency_ms=latency_ms)
            if caps.pinned and resp.status_code == 400:
                return LLMResponse(raw_error="HTTP 400: signed reference settings rejected", latency_ms=latency_ms)
            if resp.status_code == 400 and attempt < 5:
                body_lower = resp.text.lower()
                if ("thinkingconfig" in body_lower or "thinkingbudget" in body_lower or "thinking" in body_lower) and ("thinkingConfig" in gen_cfg):
                    caps.gemini_disable_thinking = False
                    caps.reasoning_effort = None
                    # A rejected thinking parameter is not evidence of truncation.
                    # Keep the existing floor without doubling an adequate budget.
                    cur_limit = max(cur_limit, 640 if probe_kind == "behavioral" else 256)
                    self._bump_min_tokens(caps, probe_kind, cur_limit)
                    continue

            if resp.status_code == 429 and attempt < 5:
                caps.rate_limit_hits += 1
                interval = _parse_rpm_interval(resp)
                caps.min_request_interval_s = max(caps.min_request_interval_s, interval)
                await self._backoff_sleep(min(2.0 * (attempt + 1), 12.0))
                continue

            if resp.status_code in (502, 503, 504) and attempt < 5:
                await self._backoff_sleep(0.5 * (attempt + 1))
                continue

            if resp.status_code >= 300:
                return LLMResponse(
                    raw_error=f"HTTP {resp.status_code}: {resp.text}",
                    latency_ms=latency_ms,
                )

            data = resp.json()
            candidates = data.get("candidates") or []
            finish_reason = candidates[0].get("finishReason") if candidates else None
            if (
                _unfinished(data, finish_reason == "MAX_TOKENS")
                or (data.get("promptFeedback") or {}).get("blockReason")
            ):
                return _rejected_reply(data, "gemini", latency_ms)
            text = ""
            if candidates:
                candidate = candidates[0]
                content = candidate.get("content") or {}
                if (
                    finish_reason not in (None, "STOP", "MAX_TOKENS")
                    or content.get("role") not in (None, "model")
                    or any(r.get("blocked") for r in candidate.get("safetyRatings") or [])
                ):
                    return _rejected_reply(data, "gemini", latency_ms)
                chunks = []
                for part in content.get("parts") or []:
                    if not isinstance(part, dict) or "functionCall" in part:
                        return _rejected_reply(data, "gemini", latency_ms)
                    if not part.get("thought") and "text" in part:
                        if not isinstance(part["text"], str):
                            return _rejected_reply(data, "gemini", latency_ms)
                        chunks.append(part["text"])
                text = "".join(chunks)

            is_truncated = finish_reason == "MAX_TOKENS"
            if is_truncated and caps.fixed_limit(probe_kind):
                return _signed_truncation(
                    data, finish_reason, latency_ms,
                    tokenizer=caps.direct_check and probe_kind == "tokenizer" and resp.status_code == 200,
                )
            if is_truncated and (not text.strip() or probe_kind == "single_token") and attempt < 3:
                caps.gemini_disable_thinking = False
                cur_limit = max(cur_limit * 2, 640 if probe_kind == "behavioral" else 256)
                self._bump_min_tokens(caps, probe_kind, cur_limit)
                continue
            if is_truncated and probe_kind == "single_token":
                return LLMResponse(
                    raw_error="Output truncated at token limit",
                    finish_reason=finish_reason,
                    truncated=True,
                    latency_ms=round(latency_ms, 1),
                )

            caps.negotiated = True
            usage = data.get("usageMetadata") or {}
            visible = usage.get("candidatesTokenCount")
            thoughts = usage.get("thoughtsTokenCount", 0)
            generated = visible + thoughts if type(visible) is int and type(thoughts) is int else None
            return LLMResponse(
                text=text,
                prompt_tokens=usage.get("promptTokenCount"),
                completion_tokens=generated,
                response_id=data.get("responseId"),
                echoed_model=data.get("modelVersion"),
                finish_reason=finish_reason,
                truncated=is_truncated,
                latency_ms=round(latency_ms, 1),
            )

        return LLMResponse(raw_error="Exhausted retries")
