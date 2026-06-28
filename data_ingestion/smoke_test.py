"""
Quick smoke test: verify all API endpoints are reachable and return valid data.
Run before full ingestion to catch endpoint issues early.
"""

import json
import sys
from data_ingestion.ittf_api import (
    fetch_top100_rankings,
    fetch_rankings_range,
    fetch_all_players,
    fetch_player_profile,
    fetch_player_matches,
    fetch_historical_rankings,
)


def test_all():
    results = {}
    
    # 1. Top 100 rankings (CDN)
    print("1. Top 100 rankings (CDN)...")
    try:
        data = fetch_top100_rankings("SEN", "SINGLES")
        print(f"   OK: {len(data)} entries")
        if data:
            print(f"   Sample: {json.dumps(data[0], indent=2)[:300]}")
        results["top100"] = True
    except Exception as e:
        print(f"   FAIL: {e}")
        results["top100"] = False
    
    # 2. Rankings 101-110 (API Gateway)
    print("\n2. Rankings 101-110 (API Gateway)...")
    try:
        data = fetch_rankings_range(101, 110, "SEN", "MS")
        print(f"   OK: {len(data)} entries")
        if data:
            print(f"   Sample: {json.dumps(data[0], indent=2)[:300]}")
        results["rankings_range"] = True
    except Exception as e:
        print(f"   FAIL: {e}")
        results["rankings_range"] = False
    
    # 3. All players database
    print("\n3. All players database...")
    try:
        data = fetch_all_players()
        print(f"   OK: {len(data)} players")
        if data:
            print(f"   Sample keys: {list(data[0].keys())[:10]}")
        results["all_players"] = True
    except Exception as e:
        print(f"   FAIL: {e}")
        results["all_players"] = False
    
    # 4. Player profile (Fan Zhendong, ittf_id=121404)
    print("\n4. Player profile (Fan Zhendong, id=121404)...")
    try:
        data = fetch_player_profile(121404)
        player = data.get("player", {})
        print(f"   OK: {player.get('Name', '?')}")
        print(f"   Keys: {list(data.keys())}")
        if "stats" in data:
            stats_keys = list(data["stats"].keys()) if isinstance(data["stats"], dict) else "list"
            print(f"   Stats keys: {stats_keys}")
        results["player_profile"] = True
    except Exception as e:
        print(f"   FAIL: {e}")
        results["player_profile"] = False
    
    # 5. Player matches
    print("\n5. Player matches (Fan Zhendong)...")
    try:
        data = fetch_player_matches(121404, size=5)
        if isinstance(data, list):
            print(f"   OK: {len(data)} matches (list)")
        elif isinstance(data, dict):
            print(f"   OK: keys={list(data.keys())}")
            # Print a small sample of the structure
            print(f"   Sample: {json.dumps(data, indent=2)[:400]}")
        results["player_matches"] = True
    except Exception as e:
        print(f"   FAIL: {e}")
        results["player_matches"] = False
    
    # 6. Historical rankings
    print("\n6. Historical rankings (2025 week 20, Men's Singles)...")
    try:
        data = fetch_historical_rankings(2025, 20, "SEN", "M", "SINGLES", size=5)
        if isinstance(data, list):
            print(f"   OK: {len(data)} entries")
            if data:
                print(f"   Sample: {json.dumps(data[0], indent=2)[:300]}")
        elif isinstance(data, dict):
            print(f"   OK: keys={list(data.keys())}")
            print(f"   Sample: {json.dumps(data, indent=2)[:400]}")
        results["historical_rankings"] = True
    except Exception as e:
        print(f"   FAIL: {e}")
        results["historical_rankings"] = False
    
    # Summary
    print("\n" + "=" * 50)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"Results: {passed}/{total} endpoints working")
    for name, ok in results.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    
    return all(results.values())


if __name__ == "__main__":
    success = test_all()
    sys.exit(0 if success else 1)
