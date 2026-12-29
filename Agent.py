import ollama                            # https://github.com/ollama/ollama-python
import numpy as np                       # https://numpy.org/doc/
import requests                          # https://requests.readthedocs.io    # requests.get(URL, params={...}).json()
import feedparser

WORLD_FEEDS = {
    "BBC": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "SCMP China": "https://www.scmp.com/rss/4/feed",
    "NPR": "https://feeds.npr.org/1004/rss.xml",
    "Wall Street Journal": "https://feeds.content.dowjones.io/public/rss/RSSWorldNews",
}

# tools to fetch information =========================================================================================================
def get_weather(location: str = "Toronto") -> str:
    """Get the current weather and forecast of today. Only use when the user asks about weather.

    Args:
        location: City name only, for example Toronto
    """
    # Implement your weather fetching logic here
    result = requests.get("https://geocoding-api.open-meteo.com/v1/search", params={"name" : location, "count" : 1}).json()
    if "results" not in result:
        return f"no results found for {location}."

    place = result["results"][0]

    data = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto",
    }).json()

    now = data["current"]
    today = data["daily"]
    return (f"Now {now['temperature_2m']} C, feels like {now['apparent_temperature']} C. "
            f"Today: low {today['temperature_2m_min'][0]} C, high {today['temperature_2m_max'][0]} C, "
            f"{today['precipitation_probability_max'][0]}% chance of rain or snow.")


def get_news(topic: str = "top stories") -> str:
    """Get today's news headlines from several outlets, only use when user asks about news. Pick around 3-5 headlines
    from outlets, and summarize them in one or two sentences to present a clear image of the news. """
    report = ""
    for outlet, feed_url in WORLD_FEEDS.items():
        try:
            page = requests.get(feed_url, timeout=5)
            stories = feedparser.parse(page.content).entries[:5]  # Get the first 5 stories
        except requests.RequestException:
            continue  # Skip this outlet if there's an error
        report += f"\n{outlet}:\n"
        for story in stories[:3]:  # Get the first 3 stories
            report += f"- {story.title}. {story.get('summary', '')[0:200]}\n"
    print(report)
    return report or "Couldn't reach any news outlet but world is not ending today"


def get_paper(query: str) -> str:
    """Get a summary of a research paper based on a query."""
    # Implement your paper fetching logic here
    return "no papers found"

AGENT = "huihui_ai/qwen3.5-abliterated:9b"

SYSTEM = """You are Jarvis, a personal assistant. Your maker, which you will refer to as sir, is a uoft student in Toronto. 
For question regarding the weather, news or research papers, use the appropriate tools first, then answer in well organized 
sentences, in your own words. When ask about weather, be extremely concise, but informative. When asked about news, explain 
3-5 important deadlines simply and orderly in 2-3 sentences connected.In the end, provide a short conclusion of the world 
situation. For anything else, answer directly without a tool. Do not make up any fake information, if you don't know 
something, say "I don't know". Aviod using astridisks or anything hard to read out loud."""

TOOLS = {
    "get_weather": get_weather,
    "get_news": get_news,
    "get_paper": get_paper
}

def ask(messages, command):
    messages.append({"role": "user", "content": command})
    print("Pondering")
    
    reply = ollama.chat(model=AGENT, messages=messages, tools = [get_weather, get_news, get_paper], think=False)
    
    if reply.message.tool_calls:
        messages.append(reply.message)                    # keep its request
        for call in reply.message.tool_calls:
            print("Using tool:", call.function.name, call.function.arguments)
            result = TOOLS[call.function.name](**call.function.arguments)
            messages.append({"role": "tool", "tool_name": call.function.name, "content": result})
        reply = ollama.chat(model=AGENT, messages=messages, think=False)   # ask again
    
    answer = reply.message.content
    messages.append({"role": "assistant", "content": answer})
    return answer

    