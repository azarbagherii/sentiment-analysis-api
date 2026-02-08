from functools import lru_cache
from typing import Tuple, Optional
import hashlib


class SentimentCache:
    """Simple in-memory cache for sentiment results using LRU strategy."""
    
    def __init__(self, maxsize: int = 1000):
        """
        Initialize cache.
        
        Args:
            maxsize: Maximum number of cached items
        """
        self.maxsize = maxsize
        self._cache = {}
        self._access_order = []
    
    def _generate_key(self, text: str) -> str:
        """Generate cache key from text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def get(self, text: str) -> Optional[Tuple[str, float, dict]]:
        """
        Get cached result.
        
        Returns:
            Tuple of (sentiment, confidence, scores) or None if not cached
        """
        key = self._generate_key(text)
        if key in self._cache:
            # Update access order (LRU)
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._cache[key]
        return None
    
    def set(self, text: str, sentiment: str, confidence: float, scores: dict):
        """Cache a result."""
        key = self._generate_key(text)
        
        # If cache is full, remove least recently used
        if len(self._cache) >= self.maxsize and key not in self._cache:
            lru_key = self._access_order.pop(0)
            del self._cache[lru_key]
        
        self._cache[key] = (sentiment, confidence, scores)
        
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
    
    def size(self) -> int:
        """Return current cache size."""
        return len(self._cache)
    
    def clear(self):
        """Clear all cached items."""
        self._cache.clear()
        self._access_order.clear()