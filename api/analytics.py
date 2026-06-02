import json
import os
from collections import defaultdict

# Path to events file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVENTS_FILE = os.path.join(BASE_DIR, "events.jsonl")


def load_events():
    try:
        from api.intelligence import IntelligenceStore
        return IntelligenceStore().load_events()
    except Exception:
        pass

    events = []

    if not os.path.exists(EVENTS_FILE):
        print(f"ERROR: {EVENTS_FILE} not found")
        return events

    with open(EVENTS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print("Skipping invalid JSON line")

    return events


def get_metrics():

    events = load_events()

    if not events:
        return {
            "total_visitors": 0,
            "entries": 0,
            "exits": 0,
            "current_occupancy": 0,
            "peak_occupancy": 0,
            "zones": {},
        }

    events.sort(key=lambda x: x["timestamp"])

    entries = 0
    exits = 0

    occupancy = 0
    peak_occupancy = 0

    visitors = set()

    zone_visitors = defaultdict(set)

    for event in events:

        if event.get("is_staff"):
            continue

        visitor_id = event.get("visitor_id")

        if visitor_id:
            visitors.add(visitor_id)

        zone = event.get("zone_id")

        if zone and visitor_id:
            zone_visitors[zone].add(visitor_id)

        if event.get("event_type") == "ENTRY":
            entries += 1
            occupancy += 1

        elif event.get("event_type") == "EXIT":
            exits += 1
            occupancy -= 1

        peak_occupancy = max(peak_occupancy, occupancy)

    return {
        "total_visitors": len(visitors),
        "entries": entries,
        "exits": exits,
        "current_occupancy": occupancy,
        "peak_occupancy": peak_occupancy,
        "zones": {zone: len(zone_visitors[zone]) for zone in zone_visitors},
    }


def get_zone_metrics():

    events = load_events()

    zone_visitors = defaultdict(set)
    zone_dwell = defaultdict(list)

    for event in events:

        if event.get("is_staff"):
            continue

        zone = event.get("zone_id")

        if not zone:
            continue

        visitor_id = event.get("visitor_id")

        if visitor_id:
            zone_visitors[zone].add(visitor_id)

        if event.get("event_type") == "ZONE_EXIT":

            dwell = event.get("dwell_ms", 0)

            if dwell > 0:
                zone_dwell[zone].append(dwell)

    result = {}

    for zone in zone_visitors:

        dwell_times = zone_dwell[zone]

        avg_dwell = sum(dwell_times) / len(dwell_times) if dwell_times else 0

        result[zone] = {
            "visitor_count": len(zone_visitors[zone]),
            "avg_dwell_ms": round(avg_dwell, 2),
        }

    return result


if __name__ == "__main__":

    print("\n====================================")
    print("STORE INTELLIGENCE ANALYTICS")
    print("====================================\n")

    events = load_events()

    print(f"Events loaded: {len(events)}\n")

    metrics = get_metrics()

    print("STORE METRICS")
    print(json.dumps(metrics, indent=4))

    print("\nZONE METRICS")
    print(json.dumps(get_zone_metrics(), indent=4))

    print("\n====================================")
