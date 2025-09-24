"""
Simple performance tracking for clinical trial matcher
Add this as: src/metrics/performance_tracker.py
"""
import time
import json
from typing import Dict, List

class SimplePerformanceTracker:
    def __init__(self):
        self.metrics = {
            "searches": [],
            "conversations": [],
            "response_times": []
        }
    
    def track_search(self, query: str, results_count: int, response_time: float):
        """Track a single search operation"""
        self.metrics["searches"].append({
            "query": query,
            "results_count": results_count,
            "response_time": response_time,
            "timestamp": time.time()
        })
    
    def track_conversation(self, session_id: str, interaction_count: int, profile_complete: bool):
        """Track conversation metrics"""
        self.metrics["conversations"].append({
            "session_id": session_id,
            "interaction_count": interaction_count,
            "profile_complete": profile_complete,
            "timestamp": time.time()
        })
    
    def get_summary(self):
        """Get simple metrics summary"""
        if not self.metrics["searches"]:
            return "No metrics collected yet"
        
        avg_response_time = sum(s["response_time"] for s in self.metrics["searches"]) / len(self.metrics["searches"])
        avg_results = sum(s["results_count"] for s in self.metrics["searches"]) / len(self.metrics["searches"])
        total_searches = len(self.metrics["searches"])
        total_conversations = len(self.metrics["conversations"])
        
        return f"""
PERFORMANCE METRICS:
- Total searches: {total_searches}
- Average response time: {avg_response_time:.2f}s
- Average results per search: {avg_results:.1f}
- Total conversations: {total_conversations}
        """