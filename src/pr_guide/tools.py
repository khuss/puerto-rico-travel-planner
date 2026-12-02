"""Functions the agent can call. Each returns plain JSON-serialisable data."""
from __future__ import annotations

import math
from datetime import date, datetime

import requests

from .config import OPENWEATHER_API_KEY
from .retrieve import Retriever


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class TravelTools:
    def __init__(self, retriever: Retriever):
        self.r = retriever
        self.visit_list: list[str] = []  # place ids

    # --- helpers -------------------------------------------------------
    def _find_place(self, name_or_id: str) -> dict | None:
        key = name_or_id.lower().strip()
        for p in self.r.places.values():
            if p["id"] == key or p["name"].lower() == key:
                return p
        hits = self.r.search(name_or_id, k=1, per_place=1)
        return self.r.places.get(hits[0].chunk["place_id"]) if hits else None

    # --- tools ---------------------------------------------------------
    def rank_appropriate_locations(self, user_prompt: str, k: int = 5) -> list[dict]:
        """Landmarks that best match the traveller's interests."""
        return [{"name": p["name"], "id": p["id"], "tags": p["tags"], "score": p["score"],
                 "why": p["evidence"]} for p in self.r.rank_places(user_prompt, k=k)]

    def find_info_on_location(self, user_prompt: str, location: str) -> dict:
        """Relevant passages about one location, for answering a question about it."""
        place = self._find_place(location)
        if not place:
            return {"error": f"Unknown location: {location}"}
        hits = self.r.search(user_prompt, k=3, place_id=place["id"], per_place=3)
        return {"name": place["name"], "summary": place["summary"], "url": place["url"],
                "passages": [h.chunk["text"] for h in hits]}

    def find_weather_forecast(self, date_str: str, location: str) -> dict:
        """OpenWeather 5-day / 3-hour forecast for the location on that date."""
        place = self._find_place(location)
        if not place or place.get("lat") is None:
            return {"error": f"No coordinates for {location}"}
        if not OPENWEATHER_API_KEY:
            return {"error": "OPENWEATHER_API_KEY not set"}
        try:
            target = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            return {"error": "date must be YYYY-MM-DD"}
        days_ahead = (target - date.today()).days
        if days_ahead < 0 or days_ahead > 5:
            return {"location": place["name"], "date": date_str,
                    "note": "Forecast only available for the next 5 days; check closer to the date."}
        resp = requests.get("https://api.openweathermap.org/data/2.5/forecast",
                            params={"lat": place["lat"], "lon": place["lon"], "units": "metric",
                                    "appid": OPENWEATHER_API_KEY}, timeout=10)
        resp.raise_for_status()
        slots = [s for s in resp.json()["list"] if s["dt_txt"].startswith(date_str)]
        if not slots:
            return {"location": place["name"], "date": date_str, "note": "No forecast slots for that date."}
        temps = [s["main"]["temp"] for s in slots]
        rain = max(s.get("pop", 0) for s in slots)
        conditions = sorted({s["weather"][0]["description"] for s in slots})
        return {"location": place["name"], "date": date_str, "temp_min_c": round(min(temps)),
                "temp_max_c": round(max(temps)), "max_rain_probability": round(rain, 2),
                "conditions": conditions}

    def add_location_to_visit_list(self, location: str) -> dict:
        place = self._find_place(location)
        if not place:
            return {"error": f"Unknown location: {location}"}
        if place["id"] not in self.visit_list:
            self.visit_list.append(place["id"])
        return {"added": place["name"], "visit_list": self.get_visit_list()}

    def compute_distance_to_list(self, new_location: str) -> dict:
        """Distance (km, straight line) from a candidate to the closest place already on the list."""
        place = self._find_place(new_location)
        if not place or place.get("lat") is None:
            return {"error": f"No coordinates for {new_location}"}
        others = [self.r.places[i] for i in self.visit_list
                  if i != place["id"] and self.r.places[i].get("lat") is not None]
        if not others:
            return {"location": place["name"], "note": "Visit list is empty."}
        best = min(others, key=lambda o: _haversine_km(place["lat"], place["lon"], o["lat"], o["lon"]))
        km = _haversine_km(place["lat"], place["lon"], best["lat"], best["lon"])
        return {"location": place["name"], "closest": best["name"], "km": round(km, 1)}

    def get_visit_list(self) -> list[dict]:
        return [{"name": self.r.places[i]["name"], "lat": self.r.places[i]["lat"],
                 "lon": self.r.places[i]["lon"]} for i in self.visit_list]


# OpenAI tool schemas
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "rank_appropriate_locations",
        "description": "Suggest Puerto Rico landmarks that match the traveller's interests.",
        "parameters": {"type": "object", "properties": {
            "user_prompt": {"type": "string", "description": "The traveller's interests in their words"},
            "k": {"type": "integer", "default": 5}}, "required": ["user_prompt"]}}},
    {"type": "function", "function": {
        "name": "find_info_on_location",
        "description": "Get grounded information about one location to answer a question about it.",
        "parameters": {"type": "object", "properties": {
            "user_prompt": {"type": "string"}, "location": {"type": "string"}},
            "required": ["user_prompt", "location"]}}},
    {"type": "function", "function": {
        "name": "find_weather_forecast",
        "description": "Weather forecast at a location on a date (YYYY-MM-DD), next 5 days only.",
        "parameters": {"type": "object", "properties": {
            "date_str": {"type": "string"}, "location": {"type": "string"}},
            "required": ["date_str", "location"]}}},
    {"type": "function", "function": {
        "name": "add_location_to_visit_list",
        "description": "Lock a location into the traveller's visit list (only after they confirm).",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}},
                       "required": ["location"]}}},
    {"type": "function", "function": {
        "name": "compute_distance_to_list",
        "description": "Straight-line km from a candidate location to the closest place already on the list.",
        "parameters": {"type": "object", "properties": {"new_location": {"type": "string"}},
                       "required": ["new_location"]}}},
    {"type": "function", "function": {
        "name": "get_visit_list",
        "description": "Return the current visit list.",
        "parameters": {"type": "object", "properties": {}}}},
]

# Same tools in Anthropic's format
ANTHROPIC_TOOLS = [{"name": t["function"]["name"], "description": t["function"]["description"],
                    "input_schema": t["function"]["parameters"]} for t in TOOL_SPECS]
