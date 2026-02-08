from pydantic import BaseModel, Field, validator
from typing import Dict, Optional
from datetime import datetime


class SentimentRequest(BaseModel):
    """Request model for sentiment analysis."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze (1-5000 characters)",
        example="I love this product! It works great."
    )
    
    @validator('text')
    def validate_text(cls, v):
        """Ensure text is not empty or just whitespace."""
        if not v.strip():
            raise ValueError("Text cannot be empty or just whitespace")
        return v.strip()


class SentimentResponse(BaseModel):
    """Response model for sentiment analysis."""
    text: str = Field(..., description="Original input text")
    sentiment: str = Field(..., description="Predicted sentiment (POSITIVE/NEGATIVE)")
    confidence: float = Field(..., description="Confidence score (0-1)")
    scores: Dict[str, float] = Field(
        ..., 
        description="Detailed scores for each sentiment class"
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    cached: bool = Field(..., description="Whether result was retrieved from cache")
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(),
        description="UTC timestamp of the analysis"
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    cache_size: int
    uptime_seconds: Optional[float] = None