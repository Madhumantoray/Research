from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

class SearchRequest(BaseModel):
    query: str
    preferred_language: str = "en"
    limit: int = 10
    offset: int = 0
    lambda_param: float = 0.65  # HMDR weight: 1.0 = pure relevance, 0.0 = pure diversity

class RankingDebugInfo(BaseModel):
    semantic_score: Optional[float] = None
    diversity_score: Optional[float] = None
    final_score: Optional[float] = None

class PaperItem(BaseModel):
    paper_id: str
    title: str
    abstract: Optional[str]
    original_language: Optional[str]
    source: str
    url: Optional[str]

    # ML Transparency fields
    confidence: Optional[str] = None          # "⭐ High relevance" / "⚠️ Medium relevance" / "🔵 Low relevance"
    reason: Optional[str] = None              # Explainable AI: "Matched because: ..."
    semantic_score: Optional[float] = None    # Cosine similarity [0,1]
    diversity_score: Optional[float] = None   # MMR penalty [0,1]
    final_score: Optional[float] = None       # λ·semantic − (1−λ)·diversity

    # Clustering fields
    cluster_id: Optional[int] = None
    cluster_label: Optional[str] = None
    cluster_color: Optional[str] = None

    # Translation fields
    is_translated: Optional[bool] = None
    translation_target: Optional[str] = None
    original_title: Optional[str] = None

class MetaInfo(BaseModel):
    source: str
    rate_limited: bool = False
    debug_ranking: bool = False

class SearchResponse(BaseModel):
    query: str
    preferred_language: str
    papers: List[PaperItem]
    meta: Optional[MetaInfo] = None

@router.post("/", response_model=SearchResponse)
async def search_papers_endpoint(request: SearchRequest, http_request: Request):
    """
    Search endpoint for research discovery.
    Calls the global research agent (multilingual → translate → rank → cluster).
    Rate limited to 60/minute per IP via slowapi.
    """
    from app.core.config import settings

    try:
        from app.services.cache_service import cache_service
        cache_key = cache_service.make_search_key(
            query=request.query,
            language=request.preferred_language,
            offset=request.offset,
            limit=request.limit,
            lambda_param=request.lambda_param,
        )

        cached_result = await cache_service.get(cache_key)
        if cached_result:
            logger.info(
                "Cache HIT | query='%s' lang=%s offset=%d limit=%d lambda=%.2f",
                request.query, request.preferred_language, request.offset, request.limit,
                request.lambda_param
            )
            return SearchResponse(**cached_result)

        logger.info(
            "Cache MISS — starting global search | query='%s' lang=%s offset=%d limit=%d lambda=%.2f",
            request.query, request.preferred_language, request.offset, request.limit,
            request.lambda_param
        )

        from app.services.research_agent import research_agent

        global_results = await research_agent.global_search(
            query=request.query,
            user_language=request.preferred_language,
            offset=request.offset,
            limit=request.limit,
            lambda_param=request.lambda_param,
        )

        papers = []
        for item in global_results:
            papers.append(PaperItem(
                paper_id=item.get("link") or item.get("id", "unknown"),
                title=item.get("title") or "Untitled",
                abstract=item.get("snippet"),
                original_language=item.get("source_language", "unknown"),
                source=f"web_search_{item.get('source_language', 'en')}",
                url=item.get("link"),
                # ML Transparency (only populated when DEBUG_RANKING=True)
                confidence=item.get("confidence"),
                reason=item.get("reason"),
                semantic_score=item.get("semantic_score"),
                diversity_score=item.get("diversity_score"),
                final_score=item.get("final_score"),
                # Clustering
                cluster_id=item.get("cluster_id"),
                cluster_label=item.get("cluster_label"),
                cluster_color=item.get("cluster_color"),
                # Translation
                is_translated=item.get("is_translated"),
                translation_target=item.get("translation_target"),
                original_title=item.get("original_title"),
            ))

        meta = MetaInfo(
            source="global_research_agent",
            rate_limited=False,
            debug_ranking=settings.DEBUG_RANKING,
        )
        response = SearchResponse(
            query=request.query,
            preferred_language=request.preferred_language,
            papers=papers,
            meta=meta,
        )

        # Cache for 1 hour
        await cache_service.set(cache_key, response.model_dump(), ttl=3600)

        logger.info(
            "Search complete | query='%s' | papers=%d | debug_ranking=%s",
            request.query, len(papers), settings.DEBUG_RANKING
        )
        return response

    except Exception as e:
        logger.error(
            "Search failed | query='%s' | error=%s",
            request.query, str(e), exc_info=True
        )
        # Graceful fallback: return empty results instead of crashing
        return SearchResponse(
            query=request.query,
            preferred_language=request.preferred_language,
            papers=[],
            meta=MetaInfo(source="error_fallback", rate_limited=False),
        )
