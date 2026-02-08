from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time
import logging
from contextlib import asynccontextmanager

from app.models import SentimentRequest, SentimentResponse, HealthResponse
from app.sentiment import SentimentAnalyzer
from app.cache import SentimentCache

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global instances
analyzer = SentimentAnalyzer()
cache = SentimentCache(maxsize=1000)
start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logger.info("Starting up the application...")
    try:
        analyzer.load_model()
        logger.info("Application startup complete.")
        yield
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise
    finally:
        # Shutdown
        logger.info("Shutting down the application...")


# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="Production-ready REST API for sentiment analysis using Hugging Face Transformers",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if analyzer.is_loaded() else "unhealthy",
        model_loaded=analyzer.is_loaded(),
        cache_size=cache.size(),
        uptime_seconds=round(time.time() - start_time, 2)
    )


@app.post("/api/v1/sentiment", response_model=SentimentResponse, tags=["Analysis"])
async def analyze_sentiment(request: SentimentRequest):
    """
    Analyze sentiment of input text.
    
    Returns sentiment classification (POSITIVE/NEGATIVE) with confidence scores.
    """
    if not analyzer.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start = time.time()
    text = request.text
    
    # Check cache first
    cached_result = cache.get(text)
    if cached_result:
        sentiment, confidence, scores = cached_result
        processing_time = (time.time() - start) * 1000
        
        logger.info(f"Cache hit for text: '{text[:50]}...'")
        
        return SentimentResponse(
            text=text,
            sentiment=sentiment,
            confidence=confidence,
            scores=scores,
            processing_time_ms=round(processing_time, 2),
            cached=True
        )
    
    # Analyze sentiment
    try:
        sentiment, confidence, scores = analyzer.analyze(text)
        processing_time = (time.time() - start) * 1000
        
        # Cache the result
        cache.set(text, sentiment, confidence, scores)
        
        logger.info(f"Analyzed: '{text[:50]}...' → {sentiment} ({confidence:.4f})")
        
        return SentimentResponse(
            text=text,
            sentiment=sentiment,
            confidence=confidence,
            scores=scores,
            processing_time_ms=round(processing_time, 2),
            cached=False
        )
    
    except Exception as e:
        logger.error(f"Error analyzing sentiment: {e}")
        raise HTTPException(status_code=500, detail=f"Error analyzing sentiment: {str(e)}")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )